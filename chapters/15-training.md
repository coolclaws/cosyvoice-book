## 第十五章 训练流程与分布式训练

> 训练脚本是把模型、数据、优化器"粘"在一起的胶水——CosyVoice 在这层胶水里塞进了 DDP、DeepSpeed、GAN 交替训练和 DPO 对齐。

### 15.1 入口脚本与参数解析

`bin/train.py` 是训练的唯一入口。它通过 `--model` 参数区分训练目标（llm / flow / hifigan），并用一个巧妙的技巧只加载需要的模型组件：

```python
# 文件: cosyvoice/bin/train.py L106-112
override_dict = {k: None for k in ['llm', 'flow', 'hift', 'hifigan']
                 if k != args.model}
if gan is True:
    override_dict.pop('hift')
with open(args.config, 'r') as f:
    configs = load_hyperpyyaml(f, overrides=override_dict)
```

将不需要的模型设为 `None` 传入 YAML 配置解析器，从而跳过它们的实例化。GAN 训练时需要同时保留 `hifigan` 和 `hift`（声码器），因此从覆盖字典中移除 `hift`。

### 15.2 分布式初始化

`init_distributed` 根据训练引擎选择不同的初始化路径。

```python
# 文件: cosyvoice/utils/train_utils.py L39-50
def init_distributed(args):
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if args.train_engine == 'torch_ddp':
        torch.cuda.set_device(local_rank)
        dist.init_process_group(args.dist_backend)
    else:
        deepspeed.init_distributed(dist_backend=args.dist_backend)
```

环境变量 `WORLD_SIZE`、`LOCAL_RANK`、`RANK` 由 `torchrun` 或 DeepSpeed launcher 自动注入。代码没有显式设置 `MASTER_ADDR` 和 `MASTER_PORT`，依赖 launcher 的默认行为——这简化了使用但要求用户通过标准方式启动。

### 15.3 模型包装

`wrap_cuda_model` 处理 DDP 包装和 DeepSpeed 内存估算。

```python
# 文件: cosyvoice/utils/train_utils.py L94-108
def wrap_cuda_model(args, model):
    if args.train_engine == "torch_ddp":
        model.cuda()
        model = torch.nn.parallel.DistributedDataParallel(
            model, find_unused_parameters=True)
    else:
        if int(os.environ.get('RANK', 0)) == 0:
            estimate_zero2_model_states_mem_needs_all_live(model, ...)
```

`find_unused_parameters=True` 是必须的——CosyVoice 的不同训练模式可能不使用模型的全部参数（例如 LLM 训练不用 flow 部分）。DeepSpeed 模式下仅在 rank 0 执行 ZeRO-2 内存估算并打印日志，帮助用户判断是否需要调整配置。

注意 DeepSpeed 模式下此函数不调用 `model.cuda()`，因为 `deepspeed.initialize` 会自动处理设备放置。

### 15.4 优化器与学习率调度器

`init_optimizer_and_scheduler` 支持三种调度器：WarmupLR、NoamHoldAnnealing 和 ConstantLR。

```python
# 文件: cosyvoice/utils/train_utils.py L111-184
def init_optimizer_and_scheduler(args, configs, model, gan):
    if gan is False:
        optimizer = optim.AdamW(model.parameters(), ...)
        scheduler = NoamHoldAnnealing(optimizer, ...)
    else:
        optimizer = optim.AdamW(model.module.generator.parameters(), ...)
        optimizer_d = optim.AdamW(model.module.discriminator.parameters(), ...)
```

GAN 训练时为生成器和判别器分别创建独立的优化器和调度器——这是 GAN 训练的标本做法，因为两者的学习率策略通常不同。

**WarmupLR** 的公式是 `lr * warmup_steps^0.5 * min(step^-0.5, step * warmup_steps^-1.5)`，在 warmup 阶段线性增长，之后按平方根衰减。

**NoamHoldAnnealing** 来自 SqueezeFormer 论文，分三个阶段：线性 warmup -> 保持峰值 lr -> Noam 衰减。hold 阶段通常占总步数的 30-40%，让模型在高学习率下充分收敛后再快速衰减。

```python
# 文件: cosyvoice/utils/scheduler.py L623-713
class NoamHoldAnnealing(WarmupHoldPolicy):
    def __init__(self, optimizer, *, max_steps, decay_rate=0.5,
                 min_lr=0.0, ...):
        self.decay_rate = decay_rate
```

`decay_rate=0.5` 对应标准 Noam 衰减；设为 1.0 则为 SqueezeFormer 推荐的更快衰减。

### 15.5 Executor：训练循环编排

`Executor` 类封装了训练循环逻辑，通过 `train_one_epoc` 和 `train_one_epoc_gan` 两个方法分别处理标准训练和 GAN 训练。

```python
# 文件: cosyvoice/utils/executor.py L37-86
def train_one_epoc(self, model, optimizer, scheduler,
                   train_data_loader, ...):
    model_context = model.join if info_dict['train_engine'] == 'torch_ddp' \
                    else nullcontext
    with model_context():
        for batch_idx, batch_dict in enumerate(train_data_loader):
            if info_dict['train_engine'] == 'torch_ddp' and \
               (batch_idx + 1) % info_dict["accum_grad"] != 0:
                context = model.no_sync
            else:
                context = nullcontext
            with context():
                info_dict = batch_forward(model, batch_dict, scaler, info_dict)
                info_dict = batch_backward(model, scaler, info_dict)
```

这里有两个重要的上下文管理器。`model.join` 处理不均匀工作负载——当某些 GPU 的数据先用完时，它让这些 GPU 参与其他 GPU 的梯度同步而非直接退出。`model.no_sync` 在梯度累积的中间步骤禁用梯度同步，只在累积完成时执行一次 AllReduce，节省通信开销。

### 15.6 GAN 交替训练

GAN 训练的核心特点是每个 batch 先训判别器、再训生成器。

```python
# 文件: cosyvoice/utils/executor.py L88-144
def train_one_epoc_gan(self, model, optimizer, scheduler,
                        optimizer_d, scheduler_d, ...):
    with context():
        batch_dict['turn'] = 'discriminator'
        info_dict = batch_forward(model, batch_dict, scaler, info_dict)
        info_dict = batch_backward(model, scaler, info_dict)
    info_dict = update_parameter_and_lr(model, optimizer_d, ...)
    optimizer.zero_grad()  # 清除生成器梯度泄漏

    with context():
        batch_dict['turn'] = 'generator'
        info_dict = batch_forward(model, batch_dict, scaler, info_dict)
        info_dict = batch_backward(model, scaler, info_dict)
    info_dict = update_parameter_and_lr(model, optimizer, ...)
    optimizer_d.zero_grad()  # 清除判别器梯度泄漏
```

关键细节是每次更新后要清除另一方优化器的梯度——因为生成器和判别器共享同一个 `HiFiGan` 模型，backward 会同时在两组参数上产生梯度。如果不清除，梯度会跨步骤累积，导致训练不稳定。

### 15.7 混合精度与梯度裁剪

`batch_forward` 统一处理精度转换，支持 fp16、bf16 和 fp32。DDP 模式使用 PyTorch 原生 AMP，DeepSpeed 模式使用其内置的混合精度支持。

```python
# 文件: cosyvoice/utils/train_utils.py L291-320
def update_parameter_and_lr(model, optimizer, scheduler, scaler, info_dict):
    if scaler is not None:
        scaler.unscale_(optimizer)
        grad_norm = clip_grad_norm_(model.parameters(), info_dict['grad_clip'])
        if torch.isfinite(grad_norm):
            scaler.step(optimizer)
```

梯度裁剪在 unscale 之后、step 之前执行。当出现 inf/nan 梯度时，`scaler.step` 会自动跳过更新，代码额外记录了警告日志帮助用户排查数据问题。

### 15.8 检查点与验证

每 `save_per_step` 步触发一次验证和保存。验证时 GAN 模型只计算生成器损失（`batch_dict['turn'] = 'generator'`）。保存时 DDP 模式由 rank 0 导出 `state_dict`，DeepSpeed 模式使用其内置的 `save_checkpoint`。

```python
# 文件: cosyvoice/utils/train_utils.py L195-214
def save_model(model, model_name, info_dict):
    if info_dict["train_engine"] == "torch_ddp":
        if rank == 0:
            torch.save({**model.module.state_dict(),
                        'epoch': info_dict['epoch'],
                        'step': info_dict['step']}, save_model_path)
```

检查点中包含 epoch 和 step 信息，使训练可从断点恢复。同时会写一个同名的 YAML 文件记录元数据（学习率、保存时间等），方便回溯实验配置。

### 本章小结

CosyVoice 的训练系统通过 `bin/train.py` 统一入口支持 LLM、Flow 和 HiFiGAN 三种模型的训练。分布式方面同时支持 PyTorch DDP 和 DeepSpeed，通过梯度累积、no_sync 上下文和 join 机制处理通信效率和不均匀负载。GAN 训练通过 batch 内交替更新实现，并注意清除交叉梯度。三种学习率调度器（WarmupLR、NoamHoldAnnealing、ConstantLR）覆盖了不同的训练需求。整个训练循环通过 `Executor` 类编排，将前向、反向、参数更新、日志、验证和保存组织成清晰的流程。
