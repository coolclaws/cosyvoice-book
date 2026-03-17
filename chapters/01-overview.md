# 第一章 项目概览与技术定位

> CosyVoice 是阿里巴巴 FunAudioLLM 生态中的语音合成核心引擎，以"LLM + Flow Matching"范式重新定义了 TTS 系统的能力边界。

## 项目背景与 FunAudioLLM 生态

CosyVoice 由阿里巴巴通义实验室开源，隶属于 FunAudioLLM 项目群。该生态包含语音识别（FunASR）、语音编解码（FunCodec）与语音合成（CosyVoice）三大核心组件。三者共享底层的 speech token 表示——一段语音先被量化为离散 token 序列，再由各模块分别处理。这种"万物皆 token"的设计使得语音合成可以直接复用大语言模型的自回归框架，而非传统 TTS 系统中独立的声学模型加声码器的割裂架构。

CosyVoice 的论文标题——"A Scalable Multilingual Zero-shot Text-to-Speech Synthesizer Based on Supervised Semantic Tokens"——已经点明了技术路线：用有监督方式训练 speech tokenizer，而非依赖自监督表征（如 HuBERT），从而获得更强的语义保真度。

## 核心能力矩阵

CosyVoice 提供五种推理模式，覆盖从预训练到零样本的完整场景：

### SFT（Supervised Fine-Tuning）

使用预训练说话人列表中的音色合成语音，通过 `spk2info.pt` 文件存储每个说话人的 embedding 和 prompt token。适用于已知说话人、追求稳定性的生产场景。

### Zero-shot 语音克隆

仅需一段参考音频和对应文本，即可克隆未知说话人的音色。系统从参考音频中提取 speech token（用于 LLM prompt）、speech feat（用于 Flow prompt）和 speaker embedding（用于全局音色条件），三路信息协同工作。

### Cross-lingual 跨语言合成

在 zero-shot 基础上去除 LLM 端的文本和语音 prompt，仅保留 Flow 端的声学条件。这使得系统可以用中文说话人的音色合成英文内容，反之亦然。

### Instruct 指令控制

通过自然语言指令控制合成风格。v1 版本用独立的 instruct text 替代 LLM embedding，v2/v3 版本则将指令文本与 prompt 文本拼接，支持方言、情感、语速等多维控制。

### VC（Voice Conversion）语音转换

绕过 LLM 阶段，直接将源语音的 speech token 送入 Flow Matching 模块，配合目标说话人的 embedding 生成目标音色的语音。

## 版本演进：v1 到 v3

CosyVoice 经历了三个大版本的迭代，每一代都在架构上有实质性变化：

**CosyVoice v1**（2024 年 7 月）采用 TransformerLM 作为语言模型，MaskedDiffWithXvec 作为 Flow 模块，配合 22050Hz 采样率的 HiFi-GAN 声码器。模型规模为 300M 参数，speech token 帧率为 50Hz。这一版本借鉴了 Matcha-TTS 的 Flow Matching 实现和 WeNet 的 Transformer 架构。

**CosyVoice v2**（2024 年 12 月）将语言模型升级为 Qwen2ForCausalLM（`Qwen2LM`），引入了因果流匹配模块 `CausalMaskedDiffWithXvec`，采样率提升至 24000Hz，token 帧率降至 25Hz。关键创新包括双流（bistream）推理模式——文本和语音 token 交错生成，以及 vLLM 推理加速支持。模型规模 0.5B。

**CosyVoice v3**（2025 年 12 月）进一步重构了三个核心模块。LLM 升级为 `CosyVoice3LM`，sos/eos/task_id 等特殊 token 改为从 speech_embedding 中取出而非独立的 llm_embedding。Flow 模块切换为基于 DiT（Diffusion Transformer）的 `CausalMaskedDiffWithDiT`，去除了传统 Conformer encoder。声码器使用因果版本 `CausalHiFTGenerator`，支持真正的流式输出。v3 还新增了发音修正（Pronunciation Inpainting）功能，通过注入拼音/音素 token 精确控制发音。

## 与同类系统的对比

根据仓库中 README 的评测数据，CosyVoice3-0.5B（RL 版本）在 test-zh 上达到 0.81% CER 和 77.4% 说话人相似度，在 0.5B 参数量级下优于 Spark TTS、VibeVoice-Realtime 等同规模模型，与 1.5B 级别的 FireRedTTS2、Index-TTS2 处于同一梯队。

# 文件: README.md L64-81

这一评测结果揭示了 CosyVoice 的核心设计哲学：**不追求极致的模型规模，而是通过 LLM + Flow Matching 的两阶段架构，在 0.5B 参数下实现可扩展的多语言零样本语音合成**。v3 覆盖 9 种常用语言和 18 种以上中文方言，同时支持文本输入流式和音频输出流式的双流模式，首包延迟可低至 150ms。

## 本章小结

CosyVoice 的技术路线可以概括为三个关键词：**有监督语义 token**（区别于自监督方案）、**LLM 自回归**（复用大模型生态）、**条件流匹配**（高质量声学生成）。从 v1 的 300M Transformer 到 v3 的 0.5B Qwen2 + DiT，项目在保持推理架构一致性的同时不断升级子模块，形成了清晰的演进脉络。理解这一全局定位，是深入阅读后续源码章节的前提。
