# 第四章 CLI 入口与 AutoModel 工厂

> 好的 API 设计隐藏复杂性——CosyVoice 用三层类继承和一个工厂函数，将五种推理模式统一在同一套接口之下。

## 类继承体系

`cli/cosyvoice.py` 定义了三个用户面类，形成清晰的继承链：

```
CosyVoice          # v1 基类
  └── CosyVoice2   # v2，继承 v1
        └── CosyVoice3   # v3，继承 v2
```

# 文件: cosyvoice/cli/cosyvoice.py L27-237

这个继承关系并非"教科书式"的——子类并没有调用 `super().__init__()`，而是完全重写了构造函数。这是因为三个版本的初始化逻辑差异较大（配置文件名、speech tokenizer 版本、模型类不同），强行复用父类构造函数反而会增加复杂度。继承在这里的主要价值是**共享推理方法**：`CosyVoice2` 和 `CosyVoice3` 复用了父类的 `inference_sft`、`inference_zero_shot`、`inference_cross_lingual`、`inference_vc` 等方法。

### CosyVoice（v1）初始化

# 文件: cosyvoice/cli/cosyvoice.py L29-63

v1 的构造函数展现了典型的初始化流程：

```python
def __init__(self, model_dir, load_jit=False, load_trt=False, fp16=False, trt_concurrent=1):
    if not os.path.exists(model_dir):
        model_dir = snapshot_download(model_dir)  # 自动从 ModelScope 下载
    with open('{}/cosyvoice.yaml'.format(model_dir), 'r') as f:
        configs = load_hyperpyyaml(f)
    assert get_model_type(configs) == CosyVoiceModel  # 类型校验
```

几个设计要点值得注意：

1. **自动下载**：如果 `model_dir` 不存在，自动通过 `modelscope.snapshot_download` 下载。这让用户可以直接传入 ModelScope 的模型 ID（如 `iic/CosyVoice-300M`）而非本地路径。
2. **HyperPyYAML 配置**：使用 `hyperpyyaml` 解析 YAML 配置文件，这个库支持在 YAML 中直接实例化 Python 对象，因此 `configs['llm']`、`configs['flow']`、`configs['hift']` 直接返回已构造好的 PyTorch 模块。
3. **类型断言**：通过 `get_model_type()` 确保配置文件与类匹配，防止用户用 v2 的模型初始化 v1 的类。

### CosyVoice2 的差异

# 文件: cosyvoice/cli/cosyvoice.py L139-175

v2 在 v1 基础上有三个关键变化：

首先，配置文件支持 `overrides` 参数，将 Qwen2 预训练路径注入配置：

```python
configs = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': os.path.join(model_dir, 'CosyVoice-BlankEN')})
```

其次，新增了 `load_vllm` 参数，可以加载 vLLM 引擎加速 LLM 推理。最后，v2 独有的 `inference_instruct2()` 方法将指令文本作为 prompt_text 传入，而非 v1 中替换 LLM embedding 的方式。

### CosyVoice3 的进一步简化

# 文件: cosyvoice/cli/cosyvoice.py L189-225

v3 去除了 `load_jit` 参数（不再支持 JIT 加速），并对 TensorRT fp16 引擎给出了性能警告：

```python
if self.fp16 is True:
    logging.warning('DiT tensorRT fp16 engine have some performance issue, use at caution!')
```

这是因为 v3 的 Flow 模块从 U-Net 切换为 DiT 架构，而 DiT 在 TensorRT fp16 模式下存在精度问题——这是一个典型的"架构升级带来的工程适配挑战"。

## AutoModel 工厂函数

# 文件: cosyvoice/cli/cosyvoice.py L228-238

```python
def AutoModel(**kwargs):
    if not os.path.exists(kwargs['model_dir']):
        kwargs['model_dir'] = snapshot_download(kwargs['model_dir'])
    if os.path.exists('{}/cosyvoice.yaml'.format(kwargs['model_dir'])):
        return CosyVoice(**kwargs)
    elif os.path.exists('{}/cosyvoice2.yaml'.format(kwargs['model_dir'])):
        return CosyVoice2(**kwargs)
    elif os.path.exists('{}/cosyvoice3.yaml'.format(kwargs['model_dir'])):
        return CosyVoice3(**kwargs)
    else:
        raise TypeError('No valid model type found!')
```

`AutoModel` 的实现极其简洁——通过检测模型目录中的配置文件名来决定实例化哪个类。这个设计有一个潜在问题：如果目录中同时存在 `cosyvoice.yaml` 和 `cosyvoice2.yaml`，会优先匹配 v1。这在实践中不太可能发生，但说明该工厂函数的健壮性依赖于模型目录的规范性。

注意 `AutoModel` 是一个普通函数而非类，接受 `**kwargs` 并透传给具体的类构造函数。这意味着它的参数集是三个类参数的并集——传入 v1 不支持的 `load_vllm` 参数会导致运行时错误，而非编译时提示。

## 模型类型检测机制

# 文件: cosyvoice/utils/class_utils.py L77-85

`get_model_type()` 函数通过 `isinstance` 检查配置中三个核心模块的类型来判断模型版本：

```python
def get_model_type(configs):
    if isinstance(configs['llm'], TransformerLM) and isinstance(configs['flow'], MaskedDiffWithXvec) and isinstance(configs['hift'], HiFTGenerator):
        return CosyVoiceModel
    if isinstance(configs['llm'], Qwen2LM) and isinstance(configs['flow'], CausalMaskedDiffWithXvec) and isinstance(configs['hift'], HiFTGenerator):
        return CosyVoice2Model
    if isinstance(configs['llm'], CosyVoice3LM) and isinstance(configs['flow'], CausalMaskedDiffWithDiT) and isinstance(configs['hift'], CausalHiFTGenerator):
        return CosyVoice3Model
```

这里有一个值得注意的设计细节：由于 `CosyVoice3LM` 继承自 `Qwen2LM`，如果判断顺序颠倒（先检查 v2），v3 的模型也会匹配 v2 的条件。当前实现通过先检查 v1（最严格）到 v3（最宽松）的顺序避免了这个问题，但这依赖于 flow 和 hift 类型的差异来区分 v2 和 v3。

## 推理模式详解

### inference_sft

# 文件: cosyvoice/cli/cosyvoice.py L80-89

SFT 模式最为简洁——从 `spk2info` 字典中查找预训练说话人的 embedding，无需参考音频：

```python
def inference_sft(self, tts_text, spk_id, stream=False, speed=1.0, text_frontend=True):
    for i in tqdm(self.frontend.text_normalize(tts_text, split=True, text_frontend=text_frontend)):
        model_input = self.frontend.frontend_sft(i, spk_id)
        for model_output in self.model.tts(**model_input, stream=stream, speed=speed):
            yield model_output
```

所有推理方法都是 **generator 函数**（使用 `yield`），支持流式输出。外层循环遍历文本分句结果，内层循环遍历每句的音频 chunk。

### inference_zero_shot

# 文件: cosyvoice/cli/cosyvoice.py L91-103

Zero-shot 模式的特殊之处在于对短文本的警告：

```python
if (not isinstance(i, Generator)) and len(i) < 0.5 * len(prompt_text):
    logging.warning('synthesis text {} too short than prompt text {}...')
```

当合成文本长度不到 prompt 文本的一半时发出警告。这揭示了一个实践中的质量问题：LLM 需要足够的 context 来"理解"要合成的内容，过短的目标文本会导致模型过度依赖 prompt，可能出现重复或跑调。

### UUID Session 追踪

推理过程中，`CosyVoiceModel.tts()` 为每次调用生成一个 UUID，用作 session key 来隔离并发请求的中间状态。这些状态包括：

```python
self.tts_speech_token_dict[this_uuid] = []      # LLM 生成的 token 缓冲
self.llm_end_dict[this_uuid] = False              # LLM 是否结束
self.mel_overlap_dict[this_uuid] = torch.zeros()  # mel overlap 缓存（v1）
self.flow_cache_dict[this_uuid] = torch.zeros()   # flow cache（v1）
self.hift_cache_dict[this_uuid] = None            # hift cache
```

# 文件: cosyvoice/cli/model.py L175-186

推理结束后，所有 session 状态通过 `dict.pop()` 清理。这种基于字典的 session 管理简单但有效，唯一的风险是异常退出时可能导致状态泄漏——不过 `torch.cuda.empty_cache()` 的调用在一定程度上缓解了显存问题。

## 本章小结

CosyVoice 的用户面设计遵循"简单接口、复杂内部"的原则。三个版本的类通过继承共享推理方法，`AutoModel` 工厂函数通过配置文件名自动路由到正确的类。每个推理方法都是 generator 函数，支持流式输出。UUID session 机制实现了并发推理的状态隔离。理解这一层的设计后，接下来我们将深入文本前端——推理管线的真正起点。
