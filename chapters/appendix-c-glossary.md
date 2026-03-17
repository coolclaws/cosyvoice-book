# 附录 C：名词解释

> 本附录收录了全书中出现的关键技术术语，按首字母排序。每个条目包含中文译名（如有）、英文全称与简要解释。

---

### AdaLayerNorm

**自适应层归一化**（Adaptive Layer Normalization）

在标准 LayerNorm 的基础上，通过外部条件（如时间步嵌入）动态生成缩放和偏移参数。CosyVoice3 的 DiT 模块（`cosyvoice/flow/DiT/modules.py`）使用 `AdaLayerNormZero_Final` 将扩散时间步信息注入到每一层 Transformer 块中。

---

### ASR

**自动语音识别**（Automatic Speech Recognition）

将语音信号转录为文本的技术。CosyVoice 本身不做 ASR，但与 FunAudioLLM 生态中的 FunASR 共享 Speech Token 表示。

---

### BPE

**字节对编码**（Byte Pair Encoding）

一种子词分词算法，通过迭代合并高频字符对来构建词表。CosyVoice 的 `CosyVoiceFrontEnd` 使用 tiktoken（基于 BPE）对输入文本进行分词，将文本转换为 Token ID 序列。

---

### CampPlus

**说话人验证模型**

阿里巴巴开发的轻量级说话人嵌入提取模型。CosyVoice 通过 ONNX Runtime 加载 `campplus.onnx`（见 `cosyvoice/cli/frontend.py` 中的 `_extract_spk_embedding()`），从参考音频中提取 192 维说话人嵌入向量，用于控制合成语音的音色。

---

### CFG

**无分类器引导**（Classifier-Free Guidance）

一种在推理时增强条件生成质量的技巧。训练时以一定概率（`training_cfg_rate`）将条件置零；推理时将有条件预测与无条件预测做线性外推（权重由 `inference_cfg_rate` 控制）。在 `ConditionalCFM.solve_euler()`（`cosyvoice/flow/flow_matching.py`）中，每一步 ODE 求解都同时计算有条件和无条件两路输出。

---

### CMVN

**倒谱均值方差归一化**（Cepstral Mean and Variance Normalization）

对语音特征做全局或话语级的均值减除和方差归一化，消除信道差异。`BaseEncoder`（`cosyvoice/transformer/encoder.py`）支持可选的 `global_cmvn` 模块。

---

### Cross-Lingual

**跨语言合成**

用一种语言的参考音频（提供音色），合成另一种语言的文本。CosyVoice 的 `frontend_cross_lingual()` 方法移除了 LLM 端的 prompt 文本和 prompt speech token，仅保留 Flow 端的说话人嵌入与声学提示。

---

### DiT

**扩散 Transformer**（Diffusion Transformer）

将 Transformer 架构用于扩散模型的噪声估计网络。CosyVoice3 中的 `DiT`（`cosyvoice/flow/DiT/dit.py`）使用 `DiTBlock` 堆叠，结合 RoPE 旋转位置编码与 AdaLayerNorm 时间步注入，替代了 v1/v2 中的 UNet 结构。

---

### DPO

**直接偏好优化**（Direct Preference Optimization）

一种无需显式奖励模型的对齐训练方法。`Qwen2LM.forward_dpo()`（`cosyvoice/llm/llm.py`）接收 chosen / rejected 两组 Speech Token 序列，计算偏好对数概率差，用于提升合成语音的自然度与听感质量。

---

### FBANK

**滤波器组特征**（Filter Bank Features）

将语音信号通过一组梅尔尺度的三角滤波器，提取每帧的对数能量。CosyVoice 的说话人嵌入提取使用 80 维 FBANK 特征（通过 `torchaudio.compliance.kaldi.fbank()` 计算）。

---

### Flow Matching

**流匹配**

一种生成模型训练范式，学习从噪声分布到数据分布的连续概率流。与传统扩散模型相比，Flow Matching 直接回归速度场而非噪声，训练更稳定、采样步数更少。CosyVoice 的 `ConditionalCFM` 实现了条件流匹配的训练（`compute_loss()`）与推理（Euler ODE 求解）。

---

### FSQ

**有限标量量化**（Finite Scalar Quantization）

一种将连续向量量化为离散 Token 的方法，通过对每个标量维度独立量化来避免码本崩溃问题。CosyVoice v3 使用 FSQ 作为 Speech Tokenizer v3 的量化策略，码本大小为 `6561`（$3^8$）。`CosyVoice3Model` 中定义的 `silent_tokens` 列表对应 FSQ 码本中的静音与呼吸 Token。

---

### HiFi-GAN

**高保真生成对抗网络**（High Fidelity Generative Adversarial Network）

一种高效的神经声码器，通过多周期判别器与多尺度判别器的对抗训练，从 Mel 频谱生成 24kHz 高质量语音波形。CosyVoice 使用 HiFT（HiFi-GAN with F0 prediction and Transposed convolution）变体，实现见 `cosyvoice/hifigan/generator.py`。

---

### Mel-spectrogram

**梅尔频谱**（梅尔频谱图）

将语音的短时傅里叶变换（STFT）结果映射到梅尔尺度后取对数得到的二维时频表示。CosyVoice 的 Flow 模块输出 80 维 Mel 频谱（`output_size=80`），再由 HiFi-GAN 声码器转换为波形。

---

### Nucleus Sampling

**核采样**（Top-p 采样）

一种文本生成采样策略，从累积概率超过阈值 p 的最小 Token 集合中随机采样。CosyVoice 的 LLM 模块通过 `sampling` 参数控制 Top-k 采样（默认 k=25），在 `sampling_ids()` 中调用。

---

### ODE

**常微分方程**（Ordinary Differential Equation）

Flow Matching 的采样过程本质上是求解一个 ODE 初值问题。`ConditionalCFM.solve_euler()` 使用固定步长 Euler 方法沿时间方向从噪声 $z$ 积分到数据 $x$，步数由 `n_timesteps` 控制（默认 10 步）。

---

### ONNX

**开放神经网络交换格式**（Open Neural Network Exchange）

一种跨框架的模型表示标准。CosyVoice 将 Speech Tokenizer 和 CampPlus 导出为 ONNX 格式（如 `speech_tokenizer_v1.onnx`），使用 ONNX Runtime 推理以获得更好的 CPU/GPU 兼容性。`cosyvoice/bin/export_onnx.py` 提供了导出工具。

---

### RoPE

**旋转位置编码**（Rotary Position Embedding）

一种将绝对位置信息编码为旋转矩阵的方法，天然支持相对位置建模和长度外推。CosyVoice3 的 DiT 模块（`cosyvoice/flow/DiT/dit.py`）使用 `RotaryEmbedding`（来自 x_transformers 库）为自注意力添加位置信息。Qwen2 骨干网络也内置了 RoPE。

---

### SFT

**有监督微调**（Supervised Fine-Tuning）

使用有标注的（文本，语音）配对数据对模型进行微调。CosyVoice 的 SFT 模式（`frontend_sft()`）使用预注册的说话人 ID 直接查表获取嵌入向量，无需参考音频。

---

### Speaker Embedding

**说话人嵌入**

用一个固定维度的向量表征说话人的音色特征。CosyVoice 使用 CampPlus 提取 192 维嵌入，经 `spk_embed_affine_layer` 投影后注入 LLM（控制 Token 生成偏好）和 Flow（控制 Mel 频谱音色）两个模块。

---

### Speech Token

**语音 Token**（语音离散单元）

将连续语音信号量化为离散整数序列的中间表示。CosyVoice 使用有监督训练的 Speech Tokenizer（基于 Whisper 编码器），将语音压缩为约 25 或 50 Token/秒的序列。v1 使用 VQ 码本（4096 码字），v2 使用 VQ 码本（4096 码字），v3 使用 FSQ（6561 码字）。

---

### TensorRT

**TensorRT**

NVIDIA 的高性能深度学习推理优化器。CosyVoice 支持将 Flow 解码器的估计器编译为 TensorRT 引擎（`load_trt()`），通过 `TrtContextWrapper` 实现多并发推理。导出流程见 `cosyvoice/utils/common.py` 中的相关工具函数。

---

### TPR Loss

**真正例率损失**（True Positive Rate Loss）

一种判别器正则化损失，通过鼓励判别器保持较高的真正例识别率来稳定 GAN 训练。`cosyvoice/utils/losses.py` 中的 `tpr_loss()` 函数计算该损失，`HiFiGan`（`cosyvoice/hifigan/hifigan.py`）在生成器和判别器训练中均使用该损失项。

---

### Triton

**Triton Inference Server**

NVIDIA 的模型推理服务框架，支持多模型编排、动态批处理和多后端调度。CosyVoice 在 `runtime/triton_trtllm/` 下提供了完整的 Triton 部署配置，将 LLM、Flow Decoder、Audio Tokenizer、Speaker Embedding 等模块拆分为独立的 Triton 模型。

---

### TTS

**语音合成**（Text-to-Speech）

将文本转换为语音波形的技术。CosyVoice 的 TTS 流水线为：文本 $\xrightarrow{\text{BPE}}$ Text Token $\xrightarrow{\text{LLM}}$ Speech Token $\xrightarrow{\text{Flow Matching}}$ Mel 频谱 $\xrightarrow{\text{HiFi-GAN}}$ 波形。

---

### vLLM

**vLLM**

一个高吞吐量的 LLM 推理引擎，通过 PagedAttention 实现高效的 KV Cache 管理。CosyVoice2 / CosyVoice3 支持将 Qwen2 骨干的自回归推理卸载到 vLLM 引擎（`load_vllm()`），大幅提升多并发场景下的 Token 生成速度。`Qwen2LM.inference_wrapper()` 中实现了 vLLM 与原生 PyTorch 两条推理路径的切换。

---

### Zero-Shot

**零样本**（零样本语音克隆）

仅使用几秒参考音频即可克隆目标说话人音色，无需对该说话人进行任何训练。CosyVoice 的 `inference_zero_shot()` 从参考音频中提取 Speech Token（作为 LLM 的 prompt）、Mel 特征（作为 Flow 的 prompt）和说话人嵌入（注入两个模块），实现即时音色迁移。
