## Qwen2LM 与双流训练

> Qwen2LM 用预训练的 Qwen2ForCausalLM 替代了自定义 Transformer，引入双流交织训练和 DPO 对齐，是 CosyVoice v2/v3 的核心语言模型。

### Qwen2Encoder：包装预训练 LLM

```python
# 文件: cosyvoice/llm/llm.py L226-254
class Qwen2Encoder(torch.nn.Module):
    def __init__(self, pretrain_path):
        self.model = Qwen2ForCausalLM.from_pretrained(pretrain_path)

    def forward(self, xs, xs_lens):
        T = xs.size(1)
        masks = ~make_pad_mask(xs_lens, T)
        outs = self.model(inputs_embeds=xs, attention_mask=masks,
                          output_hidden_states=True, return_dict=True)
        return outs.hidden_states[-1], masks.unsqueeze(1)

    def forward_one_step(self, xs, masks, cache=None):
        outs = self.model(inputs_embeds=xs, attention_mask=input_masks,
                          output_hidden_states=True, return_dict=True,
                          use_cache=True, past_key_values=cache)
        return outs.hidden_states[-1], outs.past_key_values
```

`Qwen2Encoder` 是对 HuggingFace `Qwen2ForCausalLM` 的薄封装。关键设计选择是使用 `inputs_embeds` 而非 `input_ids`——因为输入是文本嵌入和语音嵌入的混合序列，无法用整数 token ID 表示。`output_hidden_states=True` 取最后一层隐藏状态作为输出，而非 logits。

`forward_one_step` 启用了 `use_cache=True` 和 `past_key_values`，实现标准的 KV cache 增量解码。相比 TransformerLM 的 `forward_chunk` 方式，这种方案的计算效率显著更高：每一步只需计算一个 token 的注意力，而非整个 chunk。

### Qwen2LM：架构升级

```python
# 文件: cosyvoice/llm/llm.py L257-300
class Qwen2LM(TransformerLM):
    def __init__(self, llm_input_size, llm_output_size, speech_token_size,
                 llm, sampling, ..., mix_ratio=[5, 15]):
        self.eos_token = speech_token_size
        self.fill_token = speech_token_size + 2
        self.llm_decoder = nn.Linear(llm_output_size, speech_token_size + 3)
        self.speech_embedding = torch.nn.Embedding(speech_token_size + 3, llm_input_size)
        self.mix_ratio = mix_ratio
        self.stop_token_ids = [speech_token_size + i for i in range(3)]
```

Qwen2LM 继承自 TransformerLM 但做了重大修改。词表从 `speech_token_size + 1` 扩展到 `speech_token_size + 3`，新增了 `fill_token`（索引 `speech_token_size + 2`）用于双流训练中的文本-语音交织边界标记。`stop_token_ids` 包含三个终止 token，供 vLLM 推理使用。

注意 Qwen2LM 删除了 TransformerLM 中的 `text_encoder` 和 `text_encoder_affine_layer`——文本嵌入直接使用 Qwen2 自带的 `embed_tokens`：

```python
# 文件: cosyvoice/llm/llm.py L366
text_token_emb = self.llm.model.model.embed_tokens(text_token)
```

这意味着文本和语音共享 Qwen2 的嵌入空间，语言模型的预训练知识被直接复用。

### 双流训练机制

```python
# 文件: cosyvoice/llm/llm.py L302-349
def prepare_lm_input_target(self, sos_emb, text_token, text_token_emb,
                             text_token_len, task_id_emb, speech_token,
                             speech_token_emb, speech_token_len, ...):
    for i in range(len(text_token)):
        if random.random() < 0.5 and speech_token_len[i] / text_token_len[i] > self.mix_ratio[1] / self.mix_ratio[0]:
            # bistream sequence
            for j in range(((text_token_len[i] + 1) / self.mix_ratio[0]).ceil().int().item()):
                this_text_token = text_token[i][j * self.mix_ratio[0]: (j + 1) * self.mix_ratio[0]].tolist()
                this_speech_token = speech_token[i][j * self.mix_ratio[1]: (j + 1) * self.mix_ratio[1]].tolist()
```

双流训练（bistream）是 CosyVoice v2 的核心创新。默认 `mix_ratio=[5, 15]` 表示每 5 个文本 token 对应 15 个语音 token。训练时以 50% 的概率选择双流模式：将文本和语音 token 按比例交织排列，形成 `[text_5] [speech_15] [fill] [text_5] [speech_15] [fill] ... [text_remain] [task_id] [speech_remain] [eos]` 的序列。

触发双流的前提条件是 `speech_token_len / text_token_len > 15/5 = 3`，即语音 token 数量至少是文本 token 的 3 倍。这个条件确保有足够的语音 token 进行有意义的交织。不满足条件时退化为单流模式（unistream），即传统的"先文本后语音"排列。

`fill_token` 在双流序列中标记每个交织段的结束。推理时模型预测到 `fill_token` 就知道需要切换到下一个文本段。这种设计让模型可以边读文本边生成语音，大幅降低了首包延迟。

### DPO 训练

```python
# 文件: cosyvoice/llm/llm.py L407-456
def forward_dpo(self, batch, device):
    speech_token_combined = speech_token + reject_speech_token
    # ...
    chosen_logps = torch.gather(chosen_logits.log_softmax(dim=-1), dim=2,
                                 index=chosen_lm_target.masked_fill(chosen_lm_mask, 0).unsqueeze(dim=-1))
    rejected_logps = torch.gather(rejected_logits.log_softmax(dim=-1), dim=2,
                                   index=rejected_lm_target.masked_fill(rejected_lm_mask, 0).unsqueeze(dim=-1))
    chosen_logps = (chosen_logps * chosen_lm_mask).sum(dim=-1) / chosen_lm_mask.sum(dim=-1)
    rejected_logps = (rejected_logps * rejected_lm_mask).sum(dim=-1) / rejected_lm_mask.sum(dim=-1)
```

`forward_dpo` 实现了 Direct Preference Optimization。输入包含 chosen（高质量）和 rejected（低质量）两组语音 token，拼成一个 batch 一次前向计算。返回的 `chosen_logps` 和 `rejected_logps` 用于外部计算 DPO 损失。注意 log 概率使用 `IGNORE_ID` mask 进行长度归一化，避免短序列被不公平地偏好。

### CosyVoice3LM：FSQ Token 与指令嵌入

```python
# 文件: cosyvoice/llm/llm.py L664-706
class CosyVoice3LM(Qwen2LM):
    def __init__(self, ..., mix_ratio=[5, 15]):
        self.sos = speech_token_size + 0
        self.eos_token = speech_token_size + 1
        self.task_id = speech_token_size + 2
        self.fill_token = speech_token_size + 3
        self.llm_decoder = nn.Linear(llm_output_size, speech_token_size + 200, bias=False)
        self.speech_embedding = torch.nn.Embedding(speech_token_size + 200, llm_input_size)
        self.stop_token_ids = [speech_token_size + i for i in range(200)]
```

CosyVoice3LM 的最大变化是将特殊 token（SOS、EOS、TASK_ID、FILL）全部移到 `speech_embedding` 中，不再使用独立的 `llm_embedding`。词表扩展了 200 个位置，其中前 4 个用于特殊 token，其余预留给未来的控制 token（如静音标记、韵律标记等）。所有 200 个扩展位置都被加入 `stop_token_ids`。

`llm_decoder` 使用 `bias=False`，减少参数量的同时也避免了偏置项在大词表上带来的过拟合风险。

### vLLM 集成

```python
# 文件: cosyvoice/llm/llm.py L505-549
def inference_wrapper(self, lm_input, sampling, min_len, max_len, uuid):
    if hasattr(self, 'vllm'):
        sampling_params = SamplingParams(top_k=sampling,
                                          stop_token_ids=self.stop_token_ids,
                                          min_tokens=min_len, max_tokens=max_len)
        self.vllm.add_request(uuid, {"prompt_embeds": lm_input.squeeze(0).to(torch.bfloat16)},
                               sampling_params)
```

当挂载了 vLLM 引擎时，`inference_wrapper` 将请求分发到 vLLM 进行高效批量推理。输入使用 `prompt_embeds` 而非 `prompt_token_ids`，因为输入是混合嵌入。vLLM 通过队列机制异步返回结果，支持多用户并发。`self.lock` 保护了请求添加和结果读取的线程安全。

### 本章小结

从 TransformerLM 到 Qwen2LM 再到 CosyVoice3LM，语言模型经历了三次重要升级：骨干网络从自定义 Transformer 切换到预训练 Qwen2，引入了双流交织训练降低首包延迟，增加了 DPO 对齐提升生成质量。每一次迭代都保持了输入序列"条件拼接"的核心设计，同时在词表设计、特殊 token 管理和推理后端上持续优化。双流训练的 `mix_ratio=[5, 15]` 比例需要根据具体语言和语速调优，是生产部署中的关键超参数。
