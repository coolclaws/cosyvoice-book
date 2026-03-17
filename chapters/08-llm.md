## LLM 模块：文本到语音 Token

> TransformerLM 是 CosyVoice v1 的语言模型，它将文本编码与说话人嵌入拼接后，自回归地逐个预测语音 token，直到生成结束符。

### TransformerLM 的整体定位

```python
# 文件: cosyvoice/llm/llm.py L34-79
class TransformerLM(torch.nn.Module):
    def __init__(self, text_encoder_input_size, llm_input_size, llm_output_size,
                 text_token_size, speech_token_size,
                 text_encoder, llm, sampling, ...):
        self.text_embedding = torch.nn.Embedding(text_token_size, text_encoder_input_size)
        self.text_encoder = text_encoder
        self.text_encoder_affine_layer = nn.Linear(self.text_encoder.output_size(), llm_input_size)
        self.sos = 0
        self.task_id = 1
        self.eos_token = self.speech_token_size
        self.speech_embedding = torch.nn.Embedding(speech_token_size, llm_input_size)
        self.spk_embed_affine_layer = torch.nn.Linear(spk_embed_dim, llm_input_size)
```

`TransformerLM` 的设计思路可以概括为"条件拼接"：把文本信息、说话人信息和任务标识全部投影到同一维度（`llm_input_size`），然后拼成一个序列送入语言模型。这里有一个值得注意的设计——文本和语音使用不同的 Embedding 表。文本先经过 `text_embedding` 嵌入，再过 `text_encoder`（一个 Transformer 编码器）提取上下文特征，最后用 `text_encoder_affine_layer` 对齐维度。而语音 token 直接使用 `speech_embedding` 查表。

这种分离设计的原因在于两类输入的语义层次不同。文本 token 需要上下文建模——例如"我"在不同句子中的韵律和重音完全不同，必须通过编码器捕获上下文依赖。而语音 token 作为自回归解码的输入，其上下文关系由语言模型内部的注意力机制自然建模，无需额外的独立编码器。此外，文本编码器的输出维度可能与语言模型的输入维度不一致，所以需要 `text_encoder_affine_layer` 做投影对齐。

### 文本编码流水线

```python
# 文件: cosyvoice/llm/llm.py L81-89
def encode(self, text, text_lengths):
    encoder_out, encoder_mask = self.text_encoder(
        text, text_lengths, decoding_chunk_size=1, num_decoding_left_chunks=-1)
    encoder_out_lens = encoder_mask.squeeze(1).sum(1)
    encoder_out = self.text_encoder_affine_layer(encoder_out)
    return encoder_out, encoder_out_lens
```

`encode` 方法固定使用 `decoding_chunk_size=1`，意味着文本编码始终以最小粒度的流式模式运行。配合 `num_decoding_left_chunks=-1`（使用全部左侧上下文），这实际上等价于因果编码——每个位置只能看到自己和之前的位置。这种设计使得文本编码可以增量进行，为后续的双流推理（bistream）奠定基础。

### 训练阶段的序列构造

```python
# 文件: cosyvoice/llm/llm.py L100-148
def forward(self, batch, device):
    # 构造 lm_target：[IGNORE] * (2 + text_len) + speech_tokens + [EOS]
    lm_target = [torch.tensor([IGNORE_ID] * (2 + text_token_len[i]) +
                 speech_token[i, :speech_token_len[i]].tolist() +
                 [self.speech_token_size]) for i in range(text_token.size(0))]
```

训练时的输入序列按以下顺序拼接：`[SOS] + [speaker_embedding] + [text_tokens] + [TASK_ID] + [speech_tokens]`。对应的目标序列前面用 `IGNORE_ID`（值为 -1）填充，表示 SOS、说话人嵌入和文本部分不参与损失计算。只有语音 token 和最终的 EOS 才贡献交叉熵损失。

`llm_embedding` 只有 2 个嵌入向量（索引 0 和 1），分别用于 SOS 和 TASK_ID 两个特殊标记。这种极简的设计将控制信号与语音词表彻底分离，避免了在有限的语音 token 空间中浪费位置。从语义上看，SOS 标记语言模型序列的起始位置，而 TASK_ID 标记从文本条件区域到语音生成区域的切换边界——模型看到 TASK_ID 后就"知道"接下来需要生成语音 token 了。

### 自回归生成流程

```python
# 文件: cosyvoice/llm/llm.py L162-223
@torch.inference_mode()
def inference(self, text, text_len, prompt_text, prompt_text_len,
              prompt_speech_token, prompt_speech_token_len, embedding,
              sampling=25, max_token_text_ratio=20, min_token_text_ratio=2, ...):
    lm_input = torch.concat([sos_emb, embedding, text, task_id_emb,
                              prompt_speech_token_emb], dim=1)
    # step by step decode
    for i in range(max_len):
        y_pred, att_cache, cnn_cache = self.llm.forward_chunk(lm_input, ...)
        logp = self.llm_decoder(y_pred[:, -1]).log_softmax(dim=-1)
        top_ids = self.sampling_ids(logp.squeeze(dim=0), out_tokens, sampling,
                                     ignore_eos=True if i < min_len else False)
        if top_ids == self.eos_token:
            break
        yield top_ids
```

推理流程使用 `forward_chunk` 实现增量解码，每一步只处理新增的一个 token。`att_cache` 和 `cnn_cache` 在步骤间传递，避免重复计算历史 token。每个生成的 token 通过 `yield` 返回，实现流式输出。

`min_token_text_ratio` 和 `max_token_text_ratio` 控制生成长度的上下界。默认值 2 和 20 意味着：对于 10 个文本 token 的输入，最少生成 20 个、最多生成 200 个语音 token。在最少长度之前，`ignore_eos=True` 会将 EOS 的概率设为负无穷，强制模型继续生成。这是防止模型过早停止的重要保护机制。

### 采样策略

```python
# 文件: cosyvoice/utils/common.py L138-167
def ras_sampling(weighted_scores, decoded_tokens, sampling, top_p=0.8, top_k=25,
                 win_size=10, tau_r=0.1):
    top_ids = nucleus_sampling(weighted_scores, top_p=top_p, top_k=top_k)
    rep_num = (torch.tensor(decoded_tokens[-win_size:]).to(weighted_scores.device) == top_ids).sum().item()
    if rep_num >= win_size * tau_r:
        weighted_scores[top_ids] = -float('inf')
        top_ids = random_sampling(weighted_scores, decoded_tokens, sampling)
    return top_ids
```

CosyVoice 提供三种采样策略。`nucleus_sampling` 实现了 top-p + top-k 联合采样，同时限制累积概率和候选数量。`ras_sampling`（Repetition Aware Sampling，来自 VALL-E 2 论文）在此基础上增加了重复检测：检查最近 `win_size=10` 个 token 中是否有超过 `tau_r=10%` 的重复，如果有则禁止该 token 并退化为随机采样。这有效缓解了自回归模型的"卡循环"问题。

`random_sampling` 是最简单的方案，直接按完整的概率分布进行多项式采样，不做任何截断或重排。这种方案的多样性最高但质量最不可控，通常只在 RAS 检测到重复时作为后备策略使用。

从采样策略的选择上可以看出 CosyVoice 团队的设计哲学：在正常情况下使用 nucleus sampling 保证生成质量，一旦检测到重复征兆就果断切换到随机采样打破循环。这种"优雅降级"的方式比简单增加温度参数更有针对性。

### 设计局限性

TransformerLM 有几个值得注意的限制。首先，它使用 `forward_chunk` 而非标准的 KV cache 做增量解码。虽然 `forward_chunk` 在流式语音识别场景中被充分验证，但对于自回归生成任务来说效率不够理想——每一步仍然需要处理整个 chunk 的注意力计算，而 KV cache 只需计算新增一个 token 的注意力。

其次，`sampling_ids` 的接口设计不够统一。`sampling` 参数在 `ras_sampling` 路径中被传递给 `random_sampling`，但 `random_sampling` 的实现并未使用该参数。而 `nucleus_sampling` 的 `top_k=25` 是硬编码的默认值，外部无法直接控制。这种接口的不一致性在后续版本中通过 `SamplingParams` 封装得到改善。

第三，文本编码器使用 `decoding_chunk_size=1` 强制因果模式，意味着文本编码无法利用未来上下文。这对于朗读型语音合成影响不大，但对于需要全局韵律规划的场景（如诗歌朗诵、新闻播报）可能产生韵律不自然的问题。

### 本章小结

TransformerLM 定义了 CosyVoice v1 的文本到语音 token 生成范式：文本经过独立编码器提取上下文特征，与说话人嵌入和任务标识拼接后送入自回归语言模型，逐步生成语音 token 直到 EOS。生成长度通过 `min/max_token_text_ratio` 约束，采样策略通过 RAS 机制抑制重复。这套框架为 v2 的 Qwen2LM 和 v3 的 CosyVoice3LM 提供了清晰的继承基础。
