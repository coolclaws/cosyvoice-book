# 第三章 三阶段推理管线

> 文本变成语音只需三步：LLM 将文字翻译为语义 token，Flow Matching 将 token 渲染为梅尔频谱，HiFi-GAN 将频谱震动为声波。

## 管线全景

CosyVoice 的推理过程是一个严格的三阶段管线（pipeline）。每个阶段的输入和输出边界清晰，可以独立优化甚至替换。我们以 `CosyVoiceModel.tts()` 方法为入口，追踪一段文本如何变成音频波形。

```
Text Tokens ──LLM──> Speech Tokens ──Flow──> Mel Spectrogram ──HiFi-GAN──> Waveform
 [1, T_text]        [1, T_speech]          [1, 80, T_mel]              [1, T_wav]
```

### 数据流概览

以 v1 为例（v2/v3 在维度上有差异但流程相同）：

1. 文本 token 序列 `[1, T_text]`（int32）经 LLM 自回归生成 speech token 序列 `[1, T_speech]`（int32）
2. Speech token 序列经 Flow Matching 模块生成 80 维梅尔频谱 `[1, 80, T_mel]`（float32）
3. 梅尔频谱经 HiFi-GAN 声码器生成音频波形 `[1, T_wav]`（float32）

其中 T_mel 和 T_speech 的比例关系由 `input_frame_rate` 和采样率决定。v1 中 token 帧率 50Hz，采样率 22050Hz，因此 `T_mel = T_speech / 50 * 22050 / 256`。v2/v3 中 token 帧率 25Hz，采样率 24000Hz，`token_mel_ratio = 2`，即每个 speech token 对应 2 帧 mel。

## 第一阶段：LLM 自回归生成

LLM 阶段的核心任务是将文本语义"翻译"为语音语义 token。其输入序列的拼接方式值得仔细分析。

### TransformerLM（v1）的推理流程

# 文件: cosyvoice/llm/llm.py L162-223

`TransformerLM.inference()` 方法首先将 prompt_text 和目标 text 拼接，经 text_embedding 和 text_encoder 编码后得到文本表征。然后构造 LLM 输入序列：

```
[SOS] [SPK_EMB] [TEXT_ENC] [TASK_ID] [PROMPT_SPEECH_TOKEN...]
```

这个序列设计有明确的语义分区：SOS 标记序列开始，SPK_EMB 注入说话人身份，TEXT_ENC 提供文本内容，TASK_ID 分隔文本和语音域，PROMPT_SPEECH_TOKEN 给出语音风格参考。LLM 随后逐 token 自回归生成，直到输出 EOS 或达到最大长度。

每个生成的 token 通过 `sampling_ids()` 采样：先取 log_softmax，再使用 top-k 采样策略。`min_token_text_ratio`（默认 2）和 `max_token_text_ratio`（默认 20）控制生成长度的上下界，避免过短或无限生成。

### Qwen2LM（v2/v3）的升级

# 文件: cosyvoice/llm/llm.py L458-502

v2/v3 版本将自建 Transformer 替换为预训练的 Qwen2ForCausalLM。关键变化是文本 embedding 直接使用 Qwen2 的 `embed_tokens`，而非独立的 text_encoder：

```python
text_emb = self.llm.model.model.embed_tokens(text)
```

这一设计复用了 Qwen2 的预训练语言理解能力，但也引入了一个权衡：speech_embedding 仍然是随机初始化的，意味着模型需要学习将语言域和语音域的 embedding 对齐。

v2/v3 还引入了 `inference_bistream()` 方法，支持文本流式输入。文本 token 以 `mix_ratio[0]`（默认 5）个为一组，每组对应 `mix_ratio[1]`（默认 15）个语音 token 的生成窗口，实现了文本和语音的交错生成。

## 第二阶段：Flow Matching 声学生成

Flow Matching 阶段将离散的 speech token 转换为连续的梅尔频谱。这是 CosyVoice 区别于纯 AR 系统（如 VALL-E）的关键设计。

### Flow 模块的推理流程

# 文件: cosyvoice/flow/flow.py L102-146

以 `MaskedDiffWithXvec.inference()` 为例，流程如下：

1. **说话人投影**：将 192 维的 speaker embedding 归一化并投影到 80 维，与 mel 维度对齐
2. **Token 编码**：将 speech token 通过 `input_embedding` 映射为连续向量，经 encoder 和 length_regulator 调整到 mel 帧级别的时间分辨率
3. **条件构造**：用 prompt_feat（参考音频的 mel 特征）作为条件前缀，后续位置用零填充
4. **ODE 求解**：调用 `decoder`（ConditionalCFM）执行 10 步 Euler 求解，从高斯噪声 z 沿条件向量场走到目标 mel

### 条件流匹配的 ODE 求解

# 文件: cosyvoice/flow/flow_matching.py L37-69

`ConditionalCFM.forward()` 方法是 Flow Matching 的核心。它首先从标准正态分布采样噪声 z，然后通过 10 步 Euler 方法求解 ODE：

```python
t_span = torch.linspace(0, 1, n_timesteps + 1)
# 余弦调度
t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)
```

余弦时间调度使得前期步长较大（快速脱离噪声），后期步长较小（精细雕琢细节），这比均匀调度在感知质量上有明显优势。

求解过程中使用了 Classifier-Free Guidance（CFG）：同时对有条件和无条件两路进行估计，然后加权融合。`inference_cfg_rate`（默认 0.7）控制引导强度——值越大，生成结果越"听从"条件，但多样性降低。

### v2/v3 的因果流匹配

# 文件: cosyvoice/flow/flow_matching.py L196-227

`CausalConditionalCFM` 的关键改进是使用**固定随机噪声**：

```python
self.rand_noise = torch.randn([1, 80, 50 * 300])
```

在推理时，不同长度的输入截取同一噪声的前缀，确保流式推理中每个 chunk 的噪声起点一致，避免拼接处的不连续。这是一个巧妙的工程技巧——牺牲了噪声的随机性，换取了因果推理的确定性。

## 第三阶段：HiFi-GAN 波形生成

最后一个阶段由 HiFTGenerator 将 mel 频谱转换为时域波形。

### HiFTGenerator 的推理流程

# 文件: cosyvoice/hifigan/generator.py L557-569

```python
def inference(self, speech_feat, cache_source=torch.zeros(1, 1, 0)):
    f0 = self.f0_predictor(speech_feat)         # mel -> F0
    s = self.f0_upsamp(f0[:, None]).transpose(1, 2)
    s, _, _ = self.m_source(s)                    # F0 -> 正弦激励
    s = s.transpose(1, 2)
    if cache_source.shape[2] != 0:
        s[:, :, :cache_source.shape[2]] = cache_source
    generated_speech = self.decode(x=speech_feat, s=s)
    return generated_speech, s
```

HiFTGenerator 的设计融合了 Neural Source Filter（NSF）和 iSTFTNet 两种思路：先从 mel 预测基频 F0，再由 F0 生成正弦激励信号，最后将 mel 特征和激励信号在多尺度残差网络中融合，通过逆 STFT 输出波形。`cache_source` 参数用于流式推理时避免激励信号在 chunk 边界的相位不连续。

## 编排层：tts() 方法的并行设计

# 文件: cosyvoice/cli/model.py L175-242

`CosyVoiceModel.tts()` 方法通过多线程实现 LLM 和 Flow+HiFi-GAN 的流水线并行：

```python
this_uuid = str(uuid.uuid1())
# LLM 在独立线程中运行
p = threading.Thread(target=self.llm_job, args=(...))
p.start()
```

LLM 线程将生成的 token 逐个写入 `tts_speech_token_dict[uuid]`，主线程在 `while True` 循环中不断检查是否积累了足够的 token（`token_min_hop_len` 到 `token_max_hop_len`），一旦满足就立即调用 `token2wav()` 执行 Flow + HiFi-GAN 转换并 yield 结果。

使用 UUID 作为 session key 的设计允许多个推理请求并发执行，每个请求的中间状态（token 缓冲、mel overlap、hift cache）互不干扰。推理结束后，所有 session 状态被清理，并调用 `torch.cuda.empty_cache()` 释放显存。

## 本章小结

CosyVoice 的三阶段管线将语音合成分解为"语义理解"（LLM）、"声学建模"（Flow）和"波形生成"（HiFi-GAN）三个独立阶段。LLM 通过自回归采样生成离散 speech token，Flow Matching 通过 10 步 ODE 求解将 token 映射为梅尔频谱，HiFi-GAN 通过 NSF + iSTFT 将频谱转换为波形。三个阶段通过 `tts()` 方法的多线程编排实现流水线并行，UUID 机制支持并发推理。这一架构既保持了各阶段的独立性（可以单独替换或优化），又通过巧妙的工程设计实现了低延迟流式输出。
