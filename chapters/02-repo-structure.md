# 第二章 仓库结构与构建指南

> 一个清晰的目录结构是理解大型项目的第一步——CosyVoice 的代码组织反映了其"三阶段管线"的核心架构思想。

## 顶层目录概览

CosyVoice 仓库的顶层目录按功能划分为五个核心区域：

```
CosyVoice/
├── cosyvoice/          # 核心 Python 包
├── runtime/            # 部署运行时（gRPC/FastAPI/Triton）
├── tools/              # 数据预处理脚本
├── third_party/        # 第三方依赖（Matcha-TTS 等）
├── examples/           # 训练示例（libritts 等）
├── docker/             # Docker 构建文件
├── example.py          # 快速体验脚本
├── vllm_example.py     # vLLM 加速示例
├── webui.py            # Gradio Web 界面
└── requirements.txt    # Python 依赖列表
```

这种布局将"模型定义与推理"（cosyvoice/）和"服务部署"（runtime/）显式分离，使得研究人员和工程师可以独立工作。

## cosyvoice/ 核心包结构

核心包是理解 CosyVoice 源码的关键，其子模块与三阶段推理管线一一对应：

### cli/ —— 用户入口层

`cli/cosyvoice.py` 定义了 `CosyVoice`、`CosyVoice2`、`CosyVoice3` 三个用户面类以及 `AutoModel` 工厂函数。`cli/model.py` 封装了推理编排逻辑（`CosyVoiceModel` 及其子类）。`cli/frontend.py` 负责文本预处理和特征提取。

这三个文件构成了"入口 -> 前端 -> 模型"的调用链，是阅读源码的最佳起点。

### llm/ —— 语言模型层

`llm/llm.py` 包含四个 LM 类：`TransformerLM`（v1）、`Qwen2LM`（v2）、`CosyVoice3LM`（v3）和辅助的 `Qwen2Encoder`。这里实现了文本到 speech token 的自回归生成，包括 top-k 采样、KV cache、vLLM 集成和双流推理。

### flow/ —— 流匹配层

`flow/flow.py` 定义了三种 Flow 模块：`MaskedDiffWithXvec`（v1，非因果）、`CausalMaskedDiffWithXvec`（v2，因果 Conformer）和 `CausalMaskedDiffWithDiT`（v3，因果 DiT）。`flow/flow_matching.py` 实现了条件流匹配（CFM）的 ODE 求解器。`flow/decoder.py` 和 `flow/DiT/` 分别是 U-Net 和 DiT 风格的噪声估计器。

### hifigan/ —— 声码器层

`hifigan/generator.py` 实现了 HiFTGenerator（v1/v2）和 CausalHiFTGenerator（v3）。前者是标准的 HiFi-GAN + NSF（Neural Source Filter）架构，后者将所有卷积替换为因果卷积以支持流式推理。`hifigan/f0_predictor.py` 提供基频预测功能。

### tokenizer/ —— 分词器

`tokenizer/tokenizer.py` 定义了三种 tokenizer：基于 Whisper tiktoken 的 v1 版本，以及基于 Qwen2 AutoTokenizer 的 `CosyVoice2Tokenizer` 和 `CosyVoice3Tokenizer`。

### 其他模块

- `transformer/`：Conformer/Transformer 编码器的底层实现，包括注意力机制、位置编码、子采样等
- `utils/`：工具函数集合，包括 `class_utils.py`（模型类型检测）、`frontend_utils.py`（文本处理）、`common.py`（通用工具）
- `dataset/`：训练数据加载与处理
- `bin/`：训练和模型导出脚本
- `vllm/`：vLLM 集成代码

## 第三方依赖与构建

### Matcha-TTS 子模块

CosyVoice 通过 git submodule 引入 Matcha-TTS，主要复用其 `BASECFM` 基类实现。在 `example.py` 第 2 行可以看到：

```python
# 文件: example.py L2
sys.path.append('third_party/Matcha-TTS')
```

这意味着运行前必须确保子模块已正确克隆（`git submodule update --init --recursive`）。这是一个常见的踩坑点——如果子模块缺失，`flow_matching.py` 中的 `from matcha.models.components.flow_matching import BASECFM` 将直接报错。

### requirements.txt 关键依赖

# 文件: requirements.txt L1-43

依赖列表反映了几个重要的设计决策：

- **torch==2.3.1 + torchaudio==2.3.1**：锁定具体版本，避免 API 不兼容
- **openai-whisper==20231117**：用于 speech tokenizer 的 mel spectrogram 提取，不是用于 ASR
- **onnxruntime-gpu / onnxruntime**：speech tokenizer 和 CAMPPlus 说话人模型以 ONNX 格式运行，而非 PyTorch
- **transformers==4.51.3**：提供 Qwen2ForCausalLM，v2/v3 的 LLM 骨干
- **tensorrt-cu12**：可选的 TensorRT 加速，仅 Linux 可用
- **wetext==0.0.4**：文本归一化后备方案
- **inflect==7.3.1**：英文数字拼读

值得注意的是，`deepspeed` 仅在 Linux 下安装（`sys_platform == 'linux'`），macOS/Windows 用户需要注意这一点。

## 安装与运行

标准安装流程分为三步：

```bash
# 1. 克隆仓库（含子模块）
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git

# 2. 创建 Conda 环境
conda create -n cosyvoice -y python=3.10
conda activate cosyvoice
pip install -r requirements.txt

# 3. 下载预训练模型
python -c "from modelscope import snapshot_download; snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', local_dir='pretrained_models/Fun-CosyVoice3-0.5B')"
```

### Docker 部署

`runtime/python/` 目录下提供了 Dockerfile，支持 gRPC 和 FastAPI 两种服务模式。Docker 镜像基于 NVIDIA CUDA 运行时，通过 `--runtime=nvidia` 启用 GPU 支持。

# 文件: README.md L190-199

此外，`runtime/triton_trtllm/` 提供了基于 Triton Inference Server + TensorRT-LLM 的高性能部署方案，可实现 LLM 部分 4 倍加速。

### 模型文件结构

每个预训练模型目录包含以下关键文件：

- `cosyvoice[2|3].yaml`：HyperPyYAML 配置文件，定义模型架构
- `llm.pt`、`flow.pt`、`hift.pt`：三阶段模型权重
- `speech_tokenizer_v[1|2|3].onnx`：语音 tokenizer（ONNX 格式）
- `campplus.onnx`：说话人特征提取模型
- `spk2info.pt`：预训练说话人信息字典

`AutoModel` 工厂函数通过检测配置文件名（`cosyvoice.yaml` / `cosyvoice2.yaml` / `cosyvoice3.yaml`）自动判断模型版本，无需用户手动指定。

## 本章小结

CosyVoice 的仓库结构以"三阶段管线"为骨架，将 LLM、Flow、HiFi-GAN 分别组织为独立子模块。核心代码集中在 `cosyvoice/cli/`（入口）、`cosyvoice/llm/`（语言模型）、`cosyvoice/flow/`（流匹配）和 `cosyvoice/hifigan/`（声码器）四个目录中。构建系统依赖 Conda + pip，第三方 Matcha-TTS 通过 git submodule 引入。理解这一代码地图后，我们可以开始深入每个模块的实现细节。
