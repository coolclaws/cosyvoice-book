# 附录 B：核心类型速查

> 本附录汇总了 CosyVoice 源码中最重要的类，按功能模块分组。每个条目包含所在文件、继承关系、核心职责与关键方法，方便读者在阅读源码时快速定位。

---

## 1. 顶层推理接口（`cosyvoice/cli/`）

| 类名 | 文件 | 父类 | 核心职责 | 关键方法 |
|:-----|:-----|:-----|:---------|:---------|
| `CosyVoice` | `cosyvoice/cli/cosyvoice.py` | -- | CosyVoice v1 推理入口，加载配置与模型权重，提供 SFT / Zero-Shot / Cross-Lingual / Instruct / VC 五种合成模式 | `inference_sft()`，`inference_zero_shot()`，`inference_cross_lingual()`，`inference_instruct()`，`inference_vc()` |
| `CosyVoice2` | `cosyvoice/cli/cosyvoice.py` | `CosyVoice` | CosyVoice v2 推理入口，新增 vLLM 加速支持与 instruct2 模式 | `inference_instruct2()`，继承父类全部推理方法 |
| `CosyVoice3` | `cosyvoice/cli/cosyvoice.py` | `CosyVoice2` | CosyVoice v3 推理入口，使用 FSQ 语音 Token 与 DiT 解码器 | 继承父类全部推理方法 |
| `CosyVoiceModel` | `cosyvoice/cli/model.py` | -- | v1 推理编排层，管理 LLM / Flow / HiFT 三模块的流式 / 非流式 token-to-waveform 转换 | `tts()`，`llm_job()`，`token2wav()`，`load()`，`load_jit()`，`load_trt()` |
| `CosyVoice2Model` | `cosyvoice/cli/model.py` | `CosyVoiceModel` | v2 推理编排层，引入 chunk 级增量解码与 vLLM 加载 | `tts()`，`token2wav()`，`load_jit()`，`load_vllm()` |
| `CosyVoice3Model` | `cosyvoice/cli/model.py` | `CosyVoice2Model` | v3 推理编排层，使用 DiT 流解码器与因果 HiFi-GAN，支持 FSQ 静音 Token 过滤 | `token2wav()` |
| `CosyVoiceFrontEnd` | `cosyvoice/cli/frontend.py` | -- | 文本前端处理器，负责文本归一化、BPE 分词、Speech Token 提取、说话人嵌入提取以及各推理模式的输入构造 | `text_normalize()`，`frontend_sft()`，`frontend_zero_shot()`，`frontend_cross_lingual()`，`frontend_instruct()`，`frontend_instruct2()`，`frontend_vc()` |

---

## 2. 语言模型（`cosyvoice/llm/`）

| 类名 | 文件 | 父类 | 核心职责 | 关键方法 |
|:-----|:-----|:-----|:---------|:---------|
| `TransformerLM` | `cosyvoice/llm/llm.py` | `torch.nn.Module` | CosyVoice v1 语言模型，使用自定义 Transformer 编码器 + 自回归解码，将文本 Token 序列映射为 Speech Token 序列 | `forward()`，`inference()`，`encode()`，`sampling_ids()` |
| `Qwen2Encoder` | `cosyvoice/llm/llm.py` | `torch.nn.Module` | 封装 `Qwen2ForCausalLM`，提供 `forward()` 与 `forward_one_step()` 接口供 `Qwen2LM` 调用 | `forward()`，`forward_one_step()` |
| `Qwen2LM` | `cosyvoice/llm/llm.py` | `TransformerLM` | CosyVoice v2 语言模型，使用 Qwen2 作为骨干网络，支持 unistream / bistream 混合训练与 vLLM 推理 | `forward()`，`forward_dpo()`，`inference()`，`inference_bistream()`，`inference_wrapper()`，`prepare_lm_input_target()` |
| `CosyVoice3LM` | `cosyvoice/llm/llm.py` | `Qwen2LM` | CosyVoice v3 语言模型，将 SOS / EOS / TaskID / FillToken 统一为 speech embedding 空间中的特殊 Token，解码器输出维度扩展至 `speech_token_size + 200` | 继承 `Qwen2LM` 全部方法，`__init__()` 中重新定义特殊 Token ID |

---

## 3. Flow Matching 声学模型（`cosyvoice/flow/`）

| 类名 | 文件 | 父类 | 核心职责 | 关键方法 |
|:-----|:-----|:-----|:---------|:---------|
| `MaskedDiffWithXvec` | `cosyvoice/flow/flow.py` | `torch.nn.Module` | CosyVoice v1 Flow 模块，将 Speech Token 经编码器 + `InterpolateRegulator` 上采样后送入 `ConditionalCFM` 解码为 Mel 频谱 | `forward()`，`inference()` |
| `CausalMaskedDiffWithXvec` | `cosyvoice/flow/flow.py` | `torch.nn.Module` | CosyVoice v2 Flow 模块，引入因果编码器（`UpsampleConformerEncoder`）实现流式推理，统一 streaming / non-streaming 训练 | `forward()`，`inference()` |
| `CausalMaskedDiffWithDiT` | `cosyvoice/flow/flow.py` | `torch.nn.Module` | CosyVoice v3 Flow 模块，使用 `pre_lookahead_layer` + DiT 替代 Conformer 编码器，通过 `repeat_interleave` 实现 Token 到 Mel 帧的上采样 | `forward()`，`inference()` |
| `ConditionalCFM` | `cosyvoice/flow/flow_matching.py` | `BASECFM` | CosyVoice v1 条件流匹配解码器，使用固定 Euler ODE 求解器与 Classifier-Free Guidance，支持 TensorRT 估计器替换 | `forward()`，`solve_euler()`，`forward_estimator()`，`compute_loss()` |
| `CausalConditionalCFM` | `cosyvoice/flow/flow_matching.py` | `ConditionalCFM` | CosyVoice v2/v3 因果条件流匹配解码器，使用预生成的固定随机噪声保证流式推理的确定性 | `forward()`（重写），`solve_euler()`（继承） |
| `InterpolateRegulator` | `cosyvoice/flow/length_regulator.py` | `nn.Module` | CosyVoice v1 长度调节器，通过线性插值将 Token 级编码上采样到 Mel 帧级，推理时分 head / mid / tail 三段独立插值以保持拼接边界对齐 | `forward()`，`inference()` |

---

## 4. DiT 架构（`cosyvoice/flow/DiT/`）

| 类名 | 文件 | 父类 | 核心职责 | 关键方法 |
|:-----|:-----|:-----|:---------|:---------|
| `DiT` | `cosyvoice/flow/DiT/dit.py` | `nn.Module` | CosyVoice v3 的噪声估计网络，基于 DiT Block 堆叠，使用 RoPE 位置编码、AdaLayerNorm 时间步条件注入，支持流式分块注意力 | `forward()` |
| `DiTBlock` | `cosyvoice/flow/DiT/modules.py` | `nn.Module` | DiT 基本构建块，包含 AdaLayerNorm + 自注意力 + FeedForward | `forward()` |
| `AdaLayerNormZero_Final` | `cosyvoice/flow/DiT/modules.py` | `nn.Module` | 最终层的自适应 LayerNorm，用于输出调制 | `forward()` |
| `TextEmbedding` | `cosyvoice/flow/DiT/dit.py` | `nn.Module` | DiT 中的文本嵌入层，支持可选的 ConvNeXtV2 额外建模 | `forward()` |
| `InputEmbedding` | `cosyvoice/flow/DiT/dit.py` | `nn.Module` | DiT 输入投影层，拼接噪声音频、条件音频、文本嵌入与说话人嵌入后做线性映射 | `forward()` |

---

## 5. Transformer 基础组件（`cosyvoice/transformer/`）

| 类名 | 文件 | 父类 | 核心职责 | 关键方法 |
|:-----|:-----|:-----|:---------|:---------|
| `BaseEncoder` | `cosyvoice/transformer/encoder.py` | `torch.nn.Module` | 编码器基类，定义子采样、位置编码、chunk-based 流式推理的通用逻辑 | `forward()`，`forward_chunk()`，`forward_chunk_by_chunk()` |
| `TransformerEncoder` | `cosyvoice/transformer/encoder.py` | `BaseEncoder` | 纯 Transformer 编码器，使用 `TransformerEncoderLayer` 堆叠 | 继承父类全部方法 |
| `ConformerEncoder` | `cosyvoice/transformer/encoder.py` | `BaseEncoder` | Conformer 编码器，使用 `ConformerEncoderLayer`（自注意力 + 卷积模块 + Macaron FFN）堆叠 | 继承父类全部方法 |
| `UpsampleConformerEncoder` | `cosyvoice/transformer/upsample_encoder.py` | `torch.nn.Module` | CosyVoice v2 的因果上采样编码器，通过 `Upsample1D` 实现 Token 到 Mel 帧的 2x 上采样，结合 Conformer 层提取上下文 | `forward()`，`output_size()` |
| `TransformerDecoder` | `cosyvoice/transformer/decoder.py` | `torch.nn.Module` | Transformer 解码器，支持自注意力 + 交叉注意力，用作 `TransformerLM` 中 LLM 的自回归骨干 | `forward()`，`forward_one_step()` |

---

## 6. HiFi-GAN 声码器（`cosyvoice/hifigan/`）

| 类名 | 文件 | 父类 | 核心职责 | 关键方法 |
|:-----|:-----|:-----|:---------|:---------|
| `HiFiGan` | `cosyvoice/hifigan/hifigan.py` | `nn.Module` | HiFi-GAN 训练框架，封装生成器与判别器的对抗训练，计算 generator loss / discriminator loss / feature matching loss / mel loss / TPR loss | `forward()`，`forward_generator()`，`forward_discriminator()` |
| `HiFTGenerator` | `cosyvoice/hifigan/generator.py` | `nn.Module` | CosyVoice v1/v2 的 HiFi-GAN 生成器（HiFT 变体），从 Mel 频谱生成波形，包含 F0 预测头 | `forward()`，`inference()` |
| `CausalHiFTGenerator` | `cosyvoice/hifigan/generator.py` | `HiFTGenerator` | CosyVoice v3 因果生成器，将所有卷积替换为因果卷积，支持流式波形生成 | `forward()`，`inference()` |
| `MultipleDiscriminator` | `cosyvoice/hifigan/discriminator.py` | `nn.Module` | 组合判别器，包含多周期判别器（MPD）与多分辨率判别器（MRD） | `forward()` |
| `MultiResolutionDiscriminator` | `cosyvoice/hifigan/discriminator.py` | `nn.Module` | 多分辨率频谱判别器，在多种 FFT 窗口长度上计算判别损失 | `forward()` |

---

## 7. 辅助模块

| 类名 | 文件 | 父类 | 核心职责 | 关键方法 |
|:-----|:-----|:-----|:---------|:---------|
| `AutoModel` | `cosyvoice/cli/cosyvoice.py` | -- （函数） | 工厂函数，根据模型目录中的 YAML 文件名自动选择 `CosyVoice` / `CosyVoice2` / `CosyVoice3` | 直接调用 |
| `LabelSmoothingLoss` | `cosyvoice/transformer/label_smoothing_loss.py` | `nn.Module` | 带标签平滑的交叉熵损失，用于 LLM 模块的 Speech Token 预测 | `forward()` |
| `ResBlock` | `cosyvoice/hifigan/generator.py` | `torch.nn.Module` | HiFi-GAN 生成器中的残差卷积块 | `forward()` |
| `SpeechTokenExtractor` | `cosyvoice/utils/onnx.py` | -- | ONNX Runtime 封装，用于在线提取 Speech Token（训练时跳过预处理） | `inference()` |

---

## 类继承关系图

```
CosyVoice
└── CosyVoice2
    └── CosyVoice3

CosyVoiceModel
└── CosyVoice2Model
    └── CosyVoice3Model

TransformerLM (torch.nn.Module)
└── Qwen2LM
    └── CosyVoice3LM

BaseEncoder (torch.nn.Module)
├── TransformerEncoder
└── ConformerEncoder

ConditionalCFM (BASECFM)
└── CausalConditionalCFM

HiFTGenerator (nn.Module)
└── CausalHiFTGenerator
```
