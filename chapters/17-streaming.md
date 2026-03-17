## 第十七章 流式推理与缓存管理

> 流式推理是 TTS 系统走向实时交互的关键——CosyVoice 用线程异步、动态 hop 和多级缓存实现了"边想边说"。

### 17.1 流式推理的整体架构

CosyVoice 的流式推理基于生产者-消费者模式：LLM 在独立线程中生成 speech token，主线程轮询 token 缓冲区，积累到足够数量后调用 Flow + HiFT 合成音频片段。

```python
# 文件: cosyvoice/cli/model.py L175-233
def tts(self, ..., stream=False, speed=1.0, **kwargs):
    this_uuid = str(uuid.uuid1())
    with self.lock:
        self.tts_speech_token_dict[this_uuid] = []
        self.llm_end_dict[this_uuid] = False
        self.hift_cache_dict[this_uuid] = None
        self.mel_overlap_dict[this_uuid] = torch.zeros(1, 80, 0)
    p = threading.Thread(target=self.llm_job, args=(..., this_uuid))
    p.start()
```

每次推理用 `uuid.uuid1()` 生成唯一会话 ID，所有中间状态通过这个 UUID 索引到字典中。这种设计支持多个推理请求并发执行——每个请求有自己的 token 缓冲区、缓存和结束标志。

### 17.2 LLM 异步生成

LLM 在后台线程中运行，逐 token 将结果追加到共享列表。

```python
# 文件: cosyvoice/cli/model.py L101-129
def llm_job(self, text, prompt_text, llm_prompt_speech_token,
            llm_embedding, uuid):
    cur_silent_token_num, max_silent_token_num = 0, 5
    with self.llm_context, torch.cuda.amp.autocast(...):
        token_generator = self.llm.inference(...)
        for i in token_generator:
            if i in self.silent_tokens:
                cur_silent_token_num += 1
                if cur_silent_token_num > max_silent_token_num:
                    continue
            else:
                cur_silent_token_num = 0
            self.tts_speech_token_dict[uuid].append(i)
    self.llm_end_dict[uuid] = True
```

静默 token 过滤机制限制连续静默不超过 5 个——这防止 LLM 生成过长的停顿。`self.llm_context` 是一个独立的 CUDA stream，使 LLM 计算与 Flow/HiFT 计算在 GPU 上并行执行。

CosyVoice 3 定义了明确的静默 token 列表 `[1, 2, 28, 29, 55, 248, 494, 2241, 2242, 2322, 2323]`，这些值来自 FSQ 编码中对应静默和呼吸的码本索引。

### 17.3 CosyVoiceModel：overlap 窗口策略

CosyVoice 1 的流式推理（`CosyVoiceModel`）使用 mel 域的 overlap-and-fade 策略。

```python
# 文件: cosyvoice/cli/model.py L41-53
self.token_min_hop_len = 2 * self.flow.input_frame_rate
self.token_max_hop_len = 4 * self.flow.input_frame_rate
self.token_overlap_len = 20
self.mel_overlap_len = int(self.token_overlap_len /
                           self.flow.input_frame_rate * 22050 / 256)
self.mel_window = np.hamming(2 * self.mel_overlap_len)
```

每次合成 `token_hop_len + token_overlap_len` 个 token 的音频。overlap 区域（20 个 token，约 34 个 mel 帧）使用 Hamming 窗做淡入淡出，消除 chunk 边界的拼接伪影。`token_hop_len` 从 `token_min_hop_len` 开始，按 `stream_scale_factor` 倍增长到 `token_max_hop_len`。

```python
# 文件: cosyvoice/cli/model.py L192-209
if stream is True:
    token_hop_len = self.token_min_hop_len
    while True:
        time.sleep(0.1)
        if len(self.tts_speech_token_dict[this_uuid]) >= \
           token_hop_len + self.token_overlap_len:
            this_tts_speech_token = torch.tensor(
                self.tts_speech_token_dict[this_uuid][
                    :token_hop_len + self.token_overlap_len])
            ...
            self.tts_speech_token_dict[this_uuid] = \
                self.tts_speech_token_dict[this_uuid][token_hop_len:]
            token_hop_len = min(self.token_max_hop_len,
                               int(token_hop_len * self.stream_scale_factor))
```

消费后从列表头部移除已处理的 token，保留 overlap 部分用于下一次合成。

### 17.4 CosyVoice2Model：无 overlap 的流式架构

CosyVoice 2 采用了完全不同的流式策略——不再使用 mel overlap 窗口，而是利用 Flow 模型的流式推理能力和 token offset 机制。

```python
# 文件: cosyvoice/cli/model.py L245-275
class CosyVoice2Model(CosyVoiceModel):
    def __init__(self, llm, flow, hift, fp16=False):
        self.token_hop_len = 25
        self.token_max_hop_len = 4 * self.token_hop_len  # 100
        self.stream_scale_factor = 2
        self.mel_cache_len = 8
        self.source_cache_len = int(self.mel_cache_len * 480)
```

核心区别在于 `token_offset` 的引入。每次合成时传入完整的历史 token 序列和当前偏移量，Flow 模型内部通过流式编码器处理增量部分。

```python
# 文件: cosyvoice/cli/model.py L343-361
if stream is True:
    token_offset = 0
    prompt_token_pad = int(np.ceil(
        flow_prompt_speech_token.shape[1] / self.token_hop_len
    ) * self.token_hop_len - flow_prompt_speech_token.shape[1])
    while True:
        this_token_hop_len = self.token_hop_len + prompt_token_pad \
            if token_offset == 0 else self.token_hop_len
        if len(self.tts_speech_token_dict[this_uuid]) - token_offset >= \
           this_token_hop_len + self.flow.pre_lookahead_len:
            ...
            token_offset += this_token_hop_len
            self.token_hop_len = min(self.token_max_hop_len,
                                     self.token_hop_len * self.stream_scale_factor)
```

`prompt_token_pad` 将 prompt token 长度对齐到 `token_hop_len` 的倍数——这是 Flow 流式编码器的 chunk 大小要求。第一个 chunk 需要额外处理 padding，后续 chunk 固定为 `token_hop_len`。`pre_lookahead_len` 是 Flow 编码器的前瞻帧数，每次需要多取这么多 token 以保证编码质量。

### 17.5 token2wav：mel 缓存与波形缓存

`token2wav` 是将 speech token 转为波形的桥梁。CosyVoice 1 和 2 的实现差异体现了架构演进。

CosyVoice 1 使用三级缓存：mel overlap、hift mel cache、hift source cache。

```python
# 文件: cosyvoice/cli/model.py L135-173
def token2wav(self, token, ..., uuid, finalize=False, speed=1.0):
    tts_mel, self.flow_cache_dict[uuid] = self.flow.inference(...)
    if self.mel_overlap_dict[uuid].shape[2] != 0:
        tts_mel = fade_in_out(tts_mel, self.mel_overlap_dict[uuid],
                              self.mel_window)
    if self.hift_cache_dict[uuid] is not None:
        hift_cache_mel = self.hift_cache_dict[uuid]['mel']
        tts_mel = torch.concat([hift_cache_mel, tts_mel], dim=2)
    if finalize is False:
        self.mel_overlap_dict[uuid] = tts_mel[:, :, -self.mel_overlap_len:]
        self.hift_cache_dict[uuid] = {
            'mel': tts_mel[:, :, -self.mel_cache_len:],
            'source': tts_source[:, :, -self.source_cache_len:],
            'speech': tts_speech[:, -self.source_cache_len:]}
        tts_speech = tts_speech[:, :-self.source_cache_len]
```

`hift_cache_dict` 保存了三个缓存：mel（8 帧）用于声码器的上下文、source（8*480 采样点）用于激励信号连续性、speech（同样长度）用于波形域的淡入淡出。每次输出时截掉尾部 `source_cache_len` 长度的波形，留给下一个 chunk 做窗口混合。

`finalize=True` 时不保留缓存，直接输出全部波形。此时还支持 `speed` 参数——通过对 mel 频谱做线性插值改变语速，但这只在非流式模式下有效。

### 17.6 会话生命周期管理

推理结束后必须清理会话状态，否则会导致内存泄漏。

```python
# 文件: cosyvoice/cli/model.py L234-242
with self.lock:
    self.tts_speech_token_dict.pop(this_uuid)
    self.llm_end_dict.pop(this_uuid)
    self.mel_overlap_dict.pop(this_uuid)
    self.hift_cache_dict.pop(this_uuid)
    self.flow_cache_dict.pop(this_uuid)
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.current_stream().synchronize()
```

所有字典操作都在 `self.lock` 保护下进行，防止并发请求间的竞态条件。清理后调用 `torch.cuda.empty_cache()` 释放 GPU 显存缓存，`synchronize()` 确保所有异步 CUDA 操作完成。

### 17.7 批次推理与流式推理的对比

非流式模式下，主线程调用 `p.join()` 等待 LLM 完成全部 token 生成，然后一次性调用 `token2wav` 处理所有 token。这种模式延迟高但质量最好，因为 Flow 模型能看到完整的 token 序列。

流式模式的代价是：首包延迟取决于 `token_min_hop_len`（CosyVoice 1 约 100ms，CosyVoice 2 约 1s）；合成质量因 chunk 边界效应略有下降；GPU 利用率因 sleep 轮询而降低。但它支持实时交互，这在语音助手场景中是硬需求。

### 本章小结

CosyVoice 的流式推理采用 LLM 后台线程生产 token、主线程轮询消费的异步架构。CosyVoice 1 使用 mel overlap 窗口和 Hamming 淡入淡出消除拼接伪影；CosyVoice 2 通过 Flow 流式编码器和 token offset 机制避免了 overlap 需求。三级缓存（mel / source / speech）保证了声码器的上下文连续性。UUID 会话跟踪和线程锁支持并发推理，但 `time.sleep(0.1)` 的轮询间隔意味着最坏情况下增加 100ms 延迟——这是一个可优化的权衡点。
