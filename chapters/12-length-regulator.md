## 长度调节器与对齐机制

> InterpolateRegulator 通过线性插值将离散语音 token 序列拉伸到目标 mel 帧长度，是连接 LLM 输出和 Flow Matching 输入的关键桥梁。

### 为什么需要长度调节器

LLM 模块输出的语音 token 序列长度与最终 mel 频谱的帧数并不相等。在 CosyVoice v1 中，token 帧率为 50Hz（每秒 50 个 token），而 mel 频谱帧率为 86Hz（22050Hz 采样率 / 256 hop length），比率约为 1:1.72。v2 使用 `token_mel_ratio=2`（每个 token 对应 2 帧 mel），v3 使用 `token_mel_ratio=1`。长度调节器的职责就是将 token 级别的表示对齐到 mel 级别。

### InterpolateRegulator 的结构

```python
# 文件: cosyvoice/flow/length_regulator.py L21-42
class InterpolateRegulator(nn.Module):
    def __init__(self, channels, sampling_ratios, out_channels=None, groups=1):
        self.sampling_ratios = sampling_ratios
        out_channels = out_channels or channels
        model = nn.ModuleList([])
        if len(sampling_ratios) > 0:
            for _ in sampling_ratios:
                module = nn.Conv1d(channels, channels, 3, 1, 1)
                norm = nn.GroupNorm(groups, channels)
                act = nn.Mish()
                model.extend([module, norm, act])
        model.append(nn.Conv1d(channels, out_channels, 1, 1))
        self.model = nn.Sequential(*model)
```

`InterpolateRegulator` 的结构分为两部分。第一部分是根据 `sampling_ratios` 数量决定的卷积块堆叠：每个块包含 `Conv1d(kernel=3, padding=1)` + `GroupNorm` + `Mish` 激活。第二部分是一个 `Conv1d(kernel=1)` 的投影层，将通道数从 `channels` 映射到 `out_channels`。

`sampling_ratios` 参数实际上只控制卷积块的数量，并不直接参与采样比率的计算。这个命名可能造成误解——真正的长度变换由 `F.interpolate` 完成，卷积块只是对插值结果做平滑和特征变换。

`Mish` 激活函数（`x * tanh(softplus(x))`）相比 ReLU 具有更平滑的梯度，适合处理连续的频谱特征。`GroupNorm` 在 batch size 较小时比 `BatchNorm` 更稳定，`groups=1` 时等价于 LayerNorm 在通道维度上的操作。

### 训练时的 forward 方法

```python
# 文件: cosyvoice/flow/length_regulator.py L44-50
def forward(self, x, ylens=None):
    # x in (B, T, D)
    mask = (~make_pad_mask(ylens)).to(x).unsqueeze(-1)
    x = F.interpolate(x.transpose(1, 2).contiguous(), size=ylens.max(), mode='linear')
    out = self.model(x).transpose(1, 2).contiguous()
    olens = ylens
    return out * mask, olens
```

训练时的流程很直接：使用 `F.interpolate` 的 `linear` 模式将输入从 token 长度拉伸到目标 mel 长度 `ylens.max()`。线性插值是最简单的方案——对于相邻的两个 token 特征，中间帧通过加权平均生成。

这里有一个需要注意的点：`ylens.max()` 意味着整个 batch 统一拉伸到最长样本的长度，然后用 `mask` 遮盖填充部分。这种方式避免了逐样本插值的循环开销，但对 batch 内长度差异很大的情况浪费了计算。

选择线性插值而非学习型上采样（如转置卷积）是一个有意识的设计取舍：线性插值无参数、确定性强、不会引入上采样伪影，而后续的卷积块可以学习对插值结果做进一步的非线性变换。

### 推理时的分段处理

```python
# 文件: cosyvoice/flow/length_regulator.py L52-70
def inference(self, x1, x2, mel_len1, mel_len2, input_frame_rate=50):
    # NOTE 20 corresponds to token_overlap_len in cosyvoice/cli/model.py
    if x2.shape[1] > 40:
        x2_head = F.interpolate(x2[:, :20].transpose(1, 2).contiguous(),
                                 size=int(20 / input_frame_rate * 22050 / 256), mode='linear')
        x2_mid = F.interpolate(x2[:, 20:-20].transpose(1, 2).contiguous(),
                                size=mel_len2 - int(20 / input_frame_rate * 22050 / 256) * 2,
                                mode='linear')
        x2_tail = F.interpolate(x2[:, -20:].transpose(1, 2).contiguous(),
                                 size=int(20 / input_frame_rate * 22050 / 256), mode='linear')
        x2 = torch.concat([x2_head, x2_mid, x2_tail], dim=2)
    else:
        x2 = F.interpolate(x2.transpose(1, 2).contiguous(), size=mel_len2, mode='linear')
```

推理时的 `inference` 方法将输入分为 `x1`（prompt token）和 `x2`（新生成的 token），分别插值到 `mel_len1` 和 `mel_len2` 帧。

`x2` 的分段处理是这个方法最精妙的部分。当 token 数量超过 40 时，序列被分为三段：head（前 20 个 token）、mid（中间部分）和 tail（后 20 个 token）。每段独立插值，然后拼接。

为什么要分段？因为头部和尾部的 token 对应的 mel 帧数是确定的——20 个 token 在 `input_frame_rate=50` 下对应 `20/50 * 22050/256 ≈ 34` 帧 mel。中间部分则"吸收"剩余长度的误差。这种设计确保了：

1. **头部对齐**：前 20 个 token 的插值比率固定，保证与 prompt 部分的平滑衔接
2. **尾部对齐**：最后 20 个 token 的插值比率固定，避免结尾处的拉伸失真
3. **中间弹性**：长度误差只影响中间部分，中间部分通常足够长，微小的比率变化不会产生可察觉的失真

20 这个魔术数字对应 `cosyvoice/cli/model.py` 中的 `token_overlap_len`，是流式推理 chunk 之间的重叠长度。

### 在不同版本中的使用

```python
# 文件: cosyvoice/flow/flow.py L80-81
h, h_lengths = self.length_regulator(h, feat_len)
```

在 `MaskedDiffWithXvec`（v1 非因果模型）中，length_regulator 直接将编码器输出 `h` 拉伸到 mel 长度。

```python
# 文件: cosyvoice/flow/flow.py L346-348
h = self.pre_lookahead_layer(token)
h = h.repeat_interleave(self.token_mel_ratio, dim=1)
```

而在 `CausalMaskedDiffWithDiT`（v3 因果模型）中，长度调节变成了简单的 `repeat_interleave`——每个 token 重复 `token_mel_ratio` 次。v3 的 `token_mel_ratio=1` 时甚至不需要任何长度变换，token 序列直接等长于 mel 序列。这种简化之所以可行，是因为 v3 的语音 tokenizer（FSQ）本身就输出了与 mel 等长的 token。

v2 的 `token_mel_ratio=2` 意味着每个 token 简单复制两份。这比 v1 的线性插值更粗糙，但计算开销几乎为零，且后续的 DiT 有足够的建模能力来平滑这种离散的跳变。

### 设计权衡

InterpolateRegulator 的设计反映了几个重要的工程考量：

第一，线性插值 + 卷积平滑的组合方案在简单性和质量之间取得了平衡。更复杂的方案（如基于注意力的对齐）在速度上不可接受，而更简单的重复（v2/v3 方案）在 v1 的帧率比上会产生明显的阶梯效应。

第二，推理时的三段式分段保证了 chunk 边界的一致性，这是流式 TTS 中的关键挑战。如果头尾的 mel 长度不固定，chunk 拼接时会出现时移，导致音频不连贯。

第三，从 v1 到 v3 的演进方向是逐步消除长度调节器的复杂度——通过改变上游 tokenizer 的帧率使其与 mel 帧率匹配，从而让长度变换退化为恒等映射。

### 本章小结

InterpolateRegulator 解决了语音 token 序列与 mel 频谱帧之间的长度不匹配问题。训练时使用 `F.interpolate` 线性插值加卷积平滑；推理时分为 head/mid/tail 三段独立插值以保证边界对齐。从 v1 到 v3，长度调节策略从线性插值（v1，约 1:1.72）简化为整数复制（v2，1:2）再到恒等映射（v3，1:1），反映了系统设计向端到端简化的趋势。20 个 token 的重叠窗口是流式推理一致性的关键保障，这个数值与上层的 `token_overlap_len` 紧密耦合。
