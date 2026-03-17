# 第五章 文本前端与归一化

> 在语音合成中，"说什么"和"怎么说"同样重要——文本前端的工作就是确保模型收到的每一个字符都是可以"发音"的。

## CosyVoiceFrontEnd 的职责

`CosyVoiceFrontEnd` 是连接用户输入和模型推理的桥梁，承担四项核心职责：文本归一化、文本 token 化、语音特征提取和说话人特征提取。

# 文件: cosyvoice/cli/frontend.py L30-75

### 初始化与依赖注入

构造函数通过 Callable 参数注入 tokenizer 和特征提取器，而非硬编码具体实现：

```python
def __init__(self, get_tokenizer: Callable, feat_extractor: Callable,
             campplus_model: str, speech_tokenizer_model: str,
             spk2info: str = '', allowed_special: str = 'all'):
    self.tokenizer = get_tokenizer()
    self.feat_extractor = feat_extractor
```

这种依赖注入设计使得同一个 FrontEnd 类可以服务 v1（Whisper tiktoken）、v2（Qwen2Tokenizer）和 v3（Qwen2Tokenizer + 拼音扩展）三种不同的 tokenizer，无需修改类本身。

### ONNX 推理的选择

speech tokenizer 和 CAMPPlus 说话人模型使用 ONNX Runtime 而非 PyTorch 执行推理：

```python
self.campplus_session = onnxruntime.InferenceSession(campplus_model, sess_options=option, providers=["CPUExecutionProvider"])
self.speech_tokenizer_session = onnxruntime.InferenceSession(speech_tokenizer_model, ...)
```

CAMPPlus 固定在 CPU 上运行（计算量较小），而 speech tokenizer 优先使用 CUDA。这一设计避免了将辅助模型加载到 GPU 上占用显存——当主模型（LLM + Flow + HiFi-GAN）已经占满显存时，辅助模型在 CPU 上运行不会造成瓶颈。

## 文本归一化策略

文本归一化是 TTS 前端最复杂的环节——数字、特殊符号、标点都需要转换为模型可以处理的文本形式。

### 双后端策略：ttsfrd 与 wetext

# 文件: cosyvoice/cli/frontend.py L56-75

CosyVoice 支持两种文本归一化后端，按优先级降序排列：

1. **ttsfrd**：阿里自研的 TTS 前端引擎，提供专业级的中文文本归一化（数字读法、多音字消歧等）。需要额外安装 whl 包和资源文件。
2. **wetext**：开源的文本归一化库，作为 ttsfrd 不可用时的后备方案。

```python
try:
    import ttsfrd
    self.frd = ttsfrd.TtsFrontendEngine()
    self.text_frontend = 'ttsfrd'
except:
    try:
        from wetext import Normalizer as ZhNormalizer
        self.text_frontend = 'wetext'
    except:
        self.text_frontend = ''
```

如果两个后端都不可用，`text_frontend` 设为空字符串，文本将不经归一化直接送入 tokenizer。这种"优雅降级"的设计保证了系统在任何环境下都能运行，但质量会有差异。

### text_normalize 方法详解

# 文件: cosyvoice/cli/frontend.py L127-160

```python
def text_normalize(self, text, split=True, text_frontend=True):
    if isinstance(text, Generator):
        return [text]  # 流式文本直接返回
    if '<|' in text and '|>' in text:
        text_frontend = False  # 包含 SSML 标记时跳过归一化
```

方法开头的两个 early return 条件揭示了重要的设计决策：

1. **Generator 输入**：v2/v3 的双流模式中，文本以 generator 形式流入，此时无法预先归一化，直接透传。
2. **SSML 标记检测**：当文本包含 `<|...|>` 格式的特殊标记（如 `<|en|>`、`[laughter]`）时，跳过归一化以避免破坏这些控制符号。

中文和英文走不同的归一化路径：

```python
if contains_chinese(text):
    text = self.zh_tn_model.normalize(text)
    text = replace_blank(text)         # 删除中文间的多余空格
    text = replace_corner_mark(text)   # ² -> 平方，³ -> 立方
    text = remove_bracket(text)        # 删除括号
    texts = list(split_paragraph(text, tokenize, "zh", token_max_n=80, token_min_n=60, merge_len=20))
else:
    text = spell_out_number(text, self.inflect_parser)  # 123 -> one hundred twenty-three
    texts = list(split_paragraph(text, tokenize, "en", ...))
```

## 文本分句策略

# 文件: cosyvoice/utils/frontend_utils.py L65-117

`split_paragraph()` 函数实现了一个精心设计的分句算法，核心参数是 `token_max_n=80` 和 `token_min_n=60`：

```python
def split_paragraph(text, tokenize, lang="zh", token_max_n=80, token_min_n=60, merge_len=20):
```

算法逻辑分为三步：

1. **按标点切分**：在句号、问号、感叹号等标点处断句
2. **按 token 数合并**：逐句累积，当总 token 数超过 `token_max_n` 且当前累积超过 `token_min_n` 时断开
3. **短尾合并**：如果最后一段的 token 数少于 `merge_len`（20），将其合并到前一段

为什么选择 80/60 这对参数？这与 LLM 的 attention 窗口和 speech token 的生成长度有关。每个文本 token 大约对应 2-20 个 speech token（由 `min/max_token_text_ratio` 控制），80 个文本 token 最多生成 1600 个 speech token，大约对应 64 秒的语音（25Hz 帧率）。这个长度在大多数 LLM 的有效上下文范围内，同时也不会因为太短导致 prosody 断裂。

中文和英文的长度计算方式不同——中文直接用字符数（每个汉字约 1 个 token），英文用 tokenizer 编码后的 token 数（一个英文单词可能对应多个 BPE token）。

## 特征提取方法

### 文本 Token 提取

# 文件: cosyvoice/cli/frontend.py L78-93

```python
def _extract_text_token(self, text):
    if isinstance(text, Generator):
        return self._extract_text_token_generator(text), torch.tensor([0], dtype=torch.int32)
    else:
        text_token = self.tokenizer.encode(text, allowed_special=self.allowed_special)
        text_token = torch.tensor([text_token], dtype=torch.int32).to(self.device)
        return text_token, text_token_len
```

`allowed_special='all'` 允许所有特殊 token 通过编码，这对于 CosyVoice 至关重要——`[laughter]`、`[breath]`、`<|endofprompt|>` 等控制标记必须被编码为对应的特殊 token ID，而非被 BPE 拆分为普通子词。

### 语音 Token 提取

# 文件: cosyvoice/cli/frontend.py L95-106

```python
def _extract_speech_token(self, prompt_wav):
    speech = load_wav(prompt_wav, 16000)
    assert speech.shape[1] / 16000 <= 30, 'do not support extract speech token for audio longer than 30s'
    feat = whisper.log_mel_spectrogram(speech, n_mels=128)
    speech_token = self.speech_tokenizer_session.run(None, {...})
```

语音 token 提取使用 Whisper 的 128 维 mel spectrogram 作为输入特征，通过 ONNX 格式的 speech tokenizer 模型生成离散 token。30 秒的长度限制源于 Whisper 的设计——其 mel spectrogram 固定为 3000 帧（30 秒 * 100 帧/秒）。

### 说话人 Embedding 提取

# 文件: cosyvoice/cli/frontend.py L108-118

CAMPPlus 模型从 80 维 fbank 特征中提取 192 维说话人 embedding。与 speech token 的 128 维 mel 不同，这里使用 Kaldi 风格的 fbank 提取，说明两个模型的训练数据和特征配置是独立的。

## 前端路由函数

`frontend_sft`、`frontend_zero_shot`、`frontend_cross_lingual`、`frontend_instruct`、`frontend_instruct2`、`frontend_vc` 六个方法本质上是"特征组装工厂"——根据推理模式选择性地提取和组合不同的特征，输出统一格式的 `model_input` 字典。

例如 `frontend_cross_lingual` 基于 `frontend_zero_shot` 实现，但删除了 LLM 端的 prompt：

```python
def frontend_cross_lingual(self, tts_text, prompt_wav, resample_rate, zero_shot_spk_id):
    model_input = self.frontend_zero_shot(tts_text, '', prompt_wav, resample_rate, zero_shot_spk_id)
    del model_input['prompt_text']
    del model_input['llm_prompt_speech_token']
```

# 文件: cosyvoice/cli/frontend.py L191-198

这种"先构造完整输入，再删除不需要的字段"的模式虽然不够高效，但代码意图极为清晰——读者可以立即看出 cross-lingual 和 zero-shot 的区别在于"去掉了哪些 prompt"。

## 本章小结

CosyVoiceFrontEnd 通过依赖注入实现了 tokenizer 和特征提取器的可替换性，通过 ttsfrd/wetext 双后端策略提供了文本归一化的优雅降级。分句算法以 80/60 token 为窗口平衡了语音质量和上下文长度。六个前端路由函数将不同推理模式的特征需求封装为统一的字典接口。理解前端后，下一章我们将深入 tokenizer——连接文本世界和语音世界的编码桥梁。
