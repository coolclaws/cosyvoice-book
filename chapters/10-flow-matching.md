## Flow Matching 原理与实现

> Flow Matching 将语音生成建模为从高斯噪声到目标 mel 频谱的常微分方程（ODE），通过 10 步 Euler 求解即可生成高质量音频。

### 条件流匹配的数学基础

传统扩散模型需要数百步采样，而 Flow Matching（也称 Conditional Flow Matching，CFM）通过直线路径插值大幅减少了所需步数。其核心思想是：给定目标数据 `x1` 和噪声 `z`，构造一条从 `z` 到 `x1` 的线性路径，训练一个网络来预测这条路径上任意时刻的速度场。

```python
# 文件: cosyvoice/flow/flow_matching.py L155-193
def compute_loss(self, x1, mask, mu, spks=None, cond=None, streaming=False):
    t = torch.rand([b, 1, 1], device=mu.device, dtype=mu.dtype)
    z = torch.randn_like(x1)
    y = (1 - (1 - self.sigma_min) * t) * z + t * x1
    u = x1 - (1 - self.sigma_min) * z
    pred = self.estimator(y, mask, mu, t.squeeze(), spks, cond, streaming=streaming)
    loss = F.mse_loss(pred * mask, u * mask, reduction="sum") / (torch.sum(mask) * u.shape[1])
```

这段代码实现了 CFM 的训练损失。`y` 是时刻 `t` 处的插值状态：`(1 - (1-sigma_min)*t)*z + t*x1`。当 `t=0` 时 `y ≈ z`（纯噪声），当 `t=1` 时 `y ≈ x1`（目标数据）。`u` 是路径的恒定速度：`x1 - (1-sigma_min)*z`。网络 `estimator` 学习预测这个速度场。

`sigma_min`（默认 `1e-6`）确保 `t=1` 时的状态不完全等于 `x1`，避免数值不稳定。虽然值极小，但这个技巧在数学上保证了路径的光滑性。

### Classifier-Free Guidance

```python
# 文件: cosyvoice/flow/flow_matching.py L71-124
def solve_euler(self, x, t_span, mu, mask, spks, cond, streaming=False):
    x_in = torch.zeros([2, 80, x.size(2)], device=x.device, dtype=spks.dtype)
    for step in range(1, len(t_span)):
        x_in[:] = x
        mu_in[0] = mu
        spks_in[0] = spks
        cond_in[0] = cond
        dphi_dt = self.forward_estimator(x_in, mask_in, mu_in, t_in, spks_in, cond_in, streaming)
        dphi_dt, cfg_dphi_dt = torch.split(dphi_dt, [x.size(0), x.size(0)], dim=0)
        dphi_dt = ((1.0 + self.inference_cfg_rate) * dphi_dt - self.inference_cfg_rate * cfg_dphi_dt)
        x = x + dt * dphi_dt
```

Classifier-Free Guidance（CFG）是提升生成质量的关键技巧。`solve_euler` 将 batch size 翻倍为 2：第一份包含完整条件（`mu`、`spks`、`cond`），第二份条件全部置零。两次前向的输出按 `(1 + cfg_rate) * conditional - cfg_rate * unconditional` 的公式混合。

`inference_cfg_rate` 默认为 0.7，意味着有条件预测的权重为 1.7，无条件预测的权重为 -0.7。这推动生成结果更贴近条件信号。这里有一个工程细节：为了避免 `torch.concat` 导致内存格式变化从而影响 TensorRT 推理结果，代码使用预分配的固定大小张量 `x_in` 并通过索引赋值（`x_in[:] = x`）。

训练时也有 CFG 支持：

```python
# 文件: cosyvoice/flow/flow_matching.py L185-189
if self.training_cfg_rate > 0:
    cfg_mask = torch.rand(b, device=x1.device) > self.training_cfg_rate
    mu = mu * cfg_mask.view(-1, 1, 1)
    spks = spks * cfg_mask.view(-1, 1)
    cond = cond * cfg_mask.view(-1, 1, 1)
```

默认 `training_cfg_rate=0.2`，即 20% 的训练样本会随机丢弃条件，迫使模型学习无条件生成能力。

### 时间步调度

```python
# 文件: cosyvoice/flow/flow_matching.py L66-69
t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device, dtype=mu.dtype)
if self.t_scheduler == 'cosine':
    t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)
```

时间步调度支持线性和余弦两种方案。余弦调度的特点是在 `t` 接近 0（噪声阶段）和 1（信号阶段）时步长更小，中间步长更大。这符合直觉：噪声-信号过渡的开头和结尾需要更精细的控制，而中间部分变化相对平滑。`n_timesteps=10` 是推理时的默认步数。

### CausalConditionalCFM：流式推理支持

```python
# 文件: cosyvoice/flow/flow_matching.py L196-227
class CausalConditionalCFM(ConditionalCFM):
    def __init__(self, in_channels, cfm_params, ...):
        set_all_random_seed(0)
        self.rand_noise = torch.randn([1, 80, 50 * 300])

    def forward(self, mu, mask, n_timesteps, temperature=1.0, ...):
        z = self.rand_noise[:, :, :mu.size(2)].to(mu.device).to(mu.dtype) * temperature
```

`CausalConditionalCFM` 为流式推理设计，有一个关键区别：它在初始化时用固定种子预生成了一个超长噪声向量（`50 * 300 = 15000` 帧，约 5 分钟音频），推理时直接截取而非重新采样。这确保了分 chunk 推理和整句推理使用相同的初始噪声，从而保证输出一致性。如果每次随机采样，chunk 边界处的噪声不连续会导致拼接伪影。

非流式版本 `ConditionalCFM` 的 `forward` 方法额外实现了 prompt 缓存机制：

```python
# 文件: cosyvoice/flow/flow_matching.py L37-69
def forward(self, mu, mask, n_timesteps, ..., cache=torch.zeros(1, 80, 0, 2)):
    if cache_size != 0:
        z[:, :, :cache_size] = cache[:, :, :, 0]
        mu[:, :, :cache_size] = cache[:, :, :, 1]
    z_cache = torch.concat([z[:, :, :prompt_len], z[:, :, -34:]], dim=2)
    mu_cache = torch.concat([mu[:, :, :prompt_len], mu[:, :, -34:]], dim=2)
    cache = torch.stack([z_cache, mu_cache], dim=-1)
```

cache 保存了 prompt 部分和最后 34 帧的噪声与条件，用于下一次推理时复用。34 帧的重叠窗口确保 chunk 之间有平滑的过渡。

### ConditionalDecoder：UNet 估计器

```python
# 文件: cosyvoice/flow/decoder.py L88-194
class ConditionalDecoder(nn.Module):
    def __init__(self, in_channels, out_channels, channels=(256, 256),
                 dropout=0.05, attention_head_dim=64, n_blocks=1,
                 num_mid_blocks=2, num_heads=4, act_fn="snake"):
```

`ConditionalDecoder` 是 UNet 架构的速度场估计器。输入通道由 `x`（噪声状态）、`mu`（编码器输出）、`spks`（说话人嵌入）和 `cond`（prompt 条件）拼接而成，总共 `80*2 + 80 + 80 = 320` 通道。

每个阶段包含 `ResnetBlock1D` 和 `BasicTransformerBlock`。ResBlock 处理局部时间模式，Transformer 建模全局依赖。下采样使用 `Downsample1D`（stride=2 卷积），上采样使用转置卷积。`num_mid_blocks=12` 说明中间层占了大部分参数。

`CausalConditionalDecoder` 将所有 `ResnetBlock1D` 替换为 `CausalResnetBlock1D`，后者使用左填充卷积确保因果性。同时引入 `static_chunk_size` 控制 Transformer 层的注意力范围，实现分块因果推理。

### 上游 Flow 模块中的条件构造

```python
# 文件: cosyvoice/flow/flow.py L83-89
conds = torch.zeros(feat.shape, device=token.device)
for i, j in enumerate(feat_len):
    if random.random() < 0.5:
        continue
    index = random.randint(0, int(0.3 * j))
    conds[i, :index] = feat[i, :index]
```

训练时条件音频的构造采用了随机策略：50% 的样本完全不提供条件（零张量），另外 50% 提供前 0%~30% 的真实 mel 频谱。这种随机性迫使模型同时学习有条件和无条件两种生成模式，为 CFG 提供基础。

### 本章小结

Flow Matching 是 CosyVoice 将离散语音 token 转化为连续 mel 频谱的核心环节。相比传统扩散模型，CFM 的直线路径插值只需 10 步 Euler 求解就能生成高质量结果。Classifier-Free Guidance 在训练和推理两端协同工作，训练时随机丢弃 20% 的条件，推理时以 0.7 的强度放大条件信号。流式版本通过预生成固定噪声保证 chunk 间一致性，非流式版本通过 34 帧重叠缓存实现平滑过渡。UNet 估计器（`ConditionalDecoder`）在 CosyVoice v2 中被 DiT 替代，但 CFM 的数学框架保持不变。
