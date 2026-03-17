# 第六章 Tokenizer 与词表设计

> Tokenizer 是 TTS 系统中最容易被忽视却最关键的组件——它定义了模型"看到"的文本长什么样，直接决定了模型能理解什么、能控制什么。

## 三代 Tokenizer 的演进

CosyVoice 在三个版本中使用了两种截然不同的 tokenizer 架构，反映了项目从"语音专用"到"语言模型复用"的技术路线转变。

# 文件: cosyvoice/tokenizer/tokenizer.py L1-328

### v1：基于 Whisper 的 tiktoken BPE

v1 的 tokenizer 直接沿用了 OpenAI Whisper 的 BPE 实现，使用 tiktoken 库进行编码。核心实现在 `get_encoding()` 和 `get_tokenizer()` 两个函数中。

### v2/v3：基于 Qwen2 的 AutoTokenizer

v2 引入了 `CosyVoice2Tokenizer`，v3 进一步扩展为 `CosyVoice3Tokenizer`。两者都基于 HuggingFace 的 `AutoTokenizer` 加载 Qwen2 预训练词表，然后通过 `add_special_tokens` 注入 TTS 领域的特殊标记。

## tiktoken BPE 实现详解

### 词表加载

# 文件: cosyvoice/tokenizer/tokenizer.py L169-206

```python
@lru_cache(maxsize=None)
def get_encoding(name: str = "gpt2", num_languages: int = 99):
    vocab_path = os.path.join(os.path.dirname(__file__), "assets", f"{name}.tiktoken")
    ranks = {
        base64.b64decode(token): int(rank)
        for token, rank in (line.split() for line in open(vocab_path) if line)
    }
    n_vocab = len(ranks)
```

词表文件存储在 `tokenizer/assets/` 目录下，每行包含一个 base64 编码的 token 及其排名。对于多语言模型，使用名为 `multilingual_zh_ja_yue_char_del` 的词表——这个名字暗示该词表针对中文、日文、粤语做了字符级别的特殊处理。

`@lru_cache(maxsize=None)` 确保词表只加载一次，后续调用直接返回缓存结果。这是一个重要的性能优化——词表加载涉及大量的 base64 解码和字典构建，重复加载会严重影响启动速度。

### 特殊 Token 的分层设计

# 文件: cosyvoice/tokenizer/tokenizer.py L179-194

v1 的特殊 token 按功能分为六层：

```python
specials = [
    "<|endoftext|>",                                           # 序列终止
    "<|startoftranscript|>",                                   # 转录开始
    *[f"<|{lang}|>" for lang in list(LANGUAGES.keys())[:99]],  # 99 种语言标记
    *[f"<|{audio_event}|>" for audio_event in AUDIO_EVENT],    # 音频事件
    *[f"<|{emotion}|>" for emotion in EMOTION],                # 情感标记
    "<|translate|>", "<|transcribe|>",                         # 任务标记
    "<|startoflm|>", "<|startofprev|>",                        # LM 控制
    "<|nospeech|>", "<|notimestamps|>",                        # 静音/时间戳
    *[f"<|SPECIAL_TOKEN_{i}|>" for i in range(1, 31)],         # ASR 保留位
    *[f"<|{tts}|>" for tts in TTS_Vocal_Token],                # TTS 发声控制
    *[f"<|{i * 0.02:.2f}|>" for i in range(1501)],             # 时间戳（0-30 秒）
]
```

最值得关注的是 `TTS_Vocal_Token` 字典定义的发声控制标记：

# 文件: cosyvoice/tokenizer/tokenizer.py L157-166

```python
TTS_Vocal_Token = {
    "TTS/B": "TTS/B",      # 呼吸
    "TTS/O": "TTS/O",      # 口头语
    "TTS/Q": "TTS/Q",      # 疑问
    "TTS/A": "TTS/A",      # 回答
    "TTS/CO": "TTS/CO",    # 咳嗽
    "TTS/CL": "TTS/CL",    # 清嗓
    "TTS/H": "TTS/H",      # 犹豫
    **{f"TTS/SP{i:02d}": f"TTS/SP{i:02d}" for i in range(1, 14)}  # 13 种语速档位
}
```

13 种语速档位（SP01-SP13）的设计说明 v1 就已经考虑了语速控制能力。不过实际推理代码中通过 `speed` 参数和 mel 频谱插值实现语速调整，这些 token 更多用于训练阶段的条件标注。

### 语言覆盖

# 文件: cosyvoice/tokenizer/tokenizer.py L11-117

`LANGUAGES` 字典包含 99 种语言代码，远超 Whisper 原始的 97 种——额外增加了 `"yue": "cantonese"`、`"minnan": "minnan"`、`"wuyu": "wuyu"`、`"dialect": "dialect"` 以及混合语言标记 `"zh/en"` 和 `"en/zh"`。这反映了 CosyVoice 对中文方言的重视。

### 音频事件与情感标记

# 文件: cosyvoice/tokenizer/tokenizer.py L136-155

```python
AUDIO_EVENT = {
    "ASR": "ASR", "AED": "AED", "SER": "SER",
    "Speech": "Speech", "/Speech": "/Speech",
    "BGM": "BGM", "/BGM": "/BGM",
    "Laughter": "Laughter", "/Laughter": "/Laughter",
    "Applause": "Applause", "/Applause": "/Applause",
}

EMOTION = {"HAPPY": "HAPPY", "SAD": "SAD", "ANGRY": "ANGRY", "NEUTRAL": "NEUTRAL"}
```

音频事件使用 XML 风格的开闭标记（如 `<|Laughter|>` 和 `<|/Laughter|>`），情感则只有四种基础类别。这个设计在 v2/v3 中通过 instruct 文本得到了更灵活的替代。

## CosyVoice2Tokenizer 设计

# 文件: cosyvoice/tokenizer/tokenizer.py L241-271

v2 切换到 Qwen2 的 AutoTokenizer，核心原因是 LLM 骨干从自建 Transformer 变为了 Qwen2ForCausalLM。使用同一套 tokenizer 确保文本 embedding 的一致性。

```python
class CosyVoice2Tokenizer():
    def __init__(self, token_path, skip_special_tokens=True):
        special_tokens = {
            'eos_token': '<|endoftext|>',
            'pad_token': '<|endoftext|>',
            'additional_special_tokens': [
                '<|im_start|>', '<|im_end|>', '<|endofprompt|>',
                '[breath]', '<strong>', '</strong>', '[noise]',
                '[laughter]', '[cough]', '[clucking]', '[accent]',
                '[quick_breath]', "<laughter>", "</laughter>",
                "[hissing]", "[sigh]", "[vocalized-noise]",
                "[lipsmack]", "[mn]"
            ]
        }
        self.tokenizer = AutoTokenizer.from_pretrained(token_path)
        self.tokenizer.add_special_tokens(special_tokens)
```

特殊 token 的设计从 v1 的"分类标记"风格转变为更自然的"标注标记"风格：`[breath]`、`[laughter]`、`[cough]` 等标记可以直接嵌入到文本中，描述说话人在特定位置的非语言行为。`<strong>` 和 `</strong>` 用于重音标注。

`eos_token` 和 `pad_token` 被设为同一个值 `<|endoftext|>`。这是一个常见的实践——在自回归生成中，padding 只出现在 batch 训练场景，单条推理时不需要区分两者。

### encode 方法的简洁性

```python
def encode(self, text, **kwargs):
    tokens = self.tokenizer([text], return_tensors="pt")
    tokens = tokens["input_ids"][0].cpu().tolist()
    return tokens
```

注意这里先将结果移到 CPU 再转为 list，与 `CosyVoiceFrontEnd._extract_text_token()` 中再转回 tensor 的操作形成了一次冗余转换。这是"接口兼容性"与"性能"之间的权衡——`encode` 返回 list 保持了与 tiktoken 相同的接口，避免了上层代码的修改。

## CosyVoice3Tokenizer 的拼音扩展

# 文件: cosyvoice/tokenizer/tokenizer.py L274-313

v3 在 v2 的基础上新增了大量特殊 token，最引人注目的是**完整的中文拼音和英文 CMU 音素集合**：

```python
'additional_special_tokens': [
    # ... v2 的标记 ...
    "<|endofsystem|>",
    # 英文 CMU 音素
    "[AA]", "[AA0]", "[AA1]", "[AA2]", "[AE]", ...
    "[B]", "[CH]", "[D]", "[DH]", ...
    # 中文拼音（含声调）
    "[a]", "[ai]", "[an]", "[ang]", "[ao]", ...
    "[à]", "[ài]", "[àn]", "[àng]", "[ào]", ...
    "[ā]", "[āi]", "[ān]", "[āng]", "[āo]", ...
]
```

这就是 v3 的**发音修正（Pronunciation Inpainting）**功能的基础。用户可以在文本中直接嵌入拼音标注来覆盖默认发音，例如：

```python
# 文件: example.py L94
'报道[j][ǐ]予好评'  # 将"给"强制读为 jǐ 而非 gěi
```

中文拼音带有四声标注（`[à]` / `[á]` / `[ǎ]` / `[ā]`），英文音素包含重音标记（`[AA0]` / `[AA1]` / `[AA2]`），覆盖了两种语言的完整发音空间。

`<|endofsystem|>` 标记的引入则呼应了 v3 的 system prompt 设计——v3 的 instruct 模式使用类似 ChatGPT 的 system prompt 格式，如 `You are a helpful assistant. 请用广东话表达。<|endofprompt|>`。

## 工厂函数与版本路由

# 文件: cosyvoice/tokenizer/tokenizer.py L316-327

```python
@lru_cache(maxsize=None)
def get_qwen_tokenizer(token_path, skip_special_tokens, version='cosyvoice2'):
    if version == 'cosyvoice2':
        return CosyVoice2Tokenizer(token_path=token_path, skip_special_tokens=skip_special_tokens)
    elif version == 'cosyvoice3':
        return CosyVoice3Tokenizer(token_path=token_path, skip_special_tokens=skip_special_tokens)
```

`@lru_cache` 确保同一路径和版本的 tokenizer 只实例化一次。这与前面 `get_encoding()` 的缓存策略一致，形成了"配置驱动 + 单例缓存"的统一模式。

## 本章小结

CosyVoice 的 tokenizer 经历了从 Whisper tiktoken（v1）到 Qwen2 AutoTokenizer（v2/v3）的演进。v1 通过 `<|...|>` 格式的特殊 token 实现语言、情感和发声控制；v2 转向方括号标记（`[laughter]`、`[breath]`）的自然嵌入风格；v3 进一步引入完整的中文拼音和英文 CMU 音素集合，实现了字符级别的发音精确控制。这一演进轨迹清晰地展示了 TTS tokenizer 设计的核心挑战：如何在"通用语言理解"和"精细语音控制"之间找到平衡点。
