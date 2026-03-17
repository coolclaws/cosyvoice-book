## Diffusion Transformer (DiT)

> DiT 用纯 Transformer 架构替代了 UNet，配合旋转位置编码和自适应层归一化，成为 CosyVoice v2/v3 的 Flow Matching 估计器。

### 从 UNet 到 DiT 的动机

前一章的 `ConditionalDecoder` 使用 UNet 架构（ResBlock + Transformer + 下采样/上采样），这种设计在图像生成领域被广泛验证。但在语音场景中，UNet 的下采样-上采样结构引入了不必要的信息损失，而且多尺度特征融合对一维时序信号的收益有限。DiT（Diffusion Transformer）直接在原始分辨率上堆叠 Transformer 块，用自适应归一化注入时间步和条件信息。

### DiT 主体结构

```python
# 文件: cosyvoice/flow/DiT/dit.py L104-143
class DiT(nn.Module):
    def __init__(self, *, dim, depth=8, heads=8, dim_head=64, dropout=0.1,
                 ff_mult=4, mel_dim=80, mu_dim=None, long_skip_connection=False,
                 spk_dim=None, out_channels=None,
                 static_chunk_size=50, num_decoding_left_chunks=2):
        self.time_embed = TimestepEmbedding(dim)
        self.input_embed = InputEmbedding(mel_dim, mu_dim, dim, spk_dim)
        self.rotary_embed = RotaryEmbedding(dim_head)
        self.transformer_blocks = nn.ModuleList(
            [DiTBlock(dim=dim, heads=heads, dim_head=dim_head, ...) for _ in range(depth)])
        self.long_skip_connection = nn.Linear(dim * 2, dim, bias=False) if long_skip_connection else None
        self.norm_out = AdaLayerNormZero_Final(dim)
        self.proj_out = nn.Linear(dim, mel_dim)
```

DiT 的结构极其简洁：`TimestepEmbedding` 编码扩散时间步，`InputEmbedding` 融合所有条件信号，`depth` 层 `DiTBlock` 处理序列，最后 `AdaLayerNormZero_Final` 做最终调制并投影回 mel 维度。

`long_skip_connection` 是可选的残差连接，将第一层输入与最后一层输出拼接后线性映射。这种 U-Net 风格的长跳连在深层 Transformer 中有助于梯度传播，但增加了内存开销。使用 `bias=False` 的线性层减少参数。

### TextEmbedding：ConvNeXt 增强的文本嵌入

```python
# 文件: cosyvoice/flow/DiT/dit.py L33-70
class TextEmbedding(nn.Module):
    def __init__(self, text_num_embeds, text_dim, conv_layers=0, conv_mult=2):
        self.text_embed = nn.Embedding(text_num_embeds + 1, text_dim)  # use 0 as filler token
        if conv_layers > 0:
            self.precompute_max_pos = 4096
            self.register_buffer("freqs_cis", precompute_freqs_cis(text_dim, self.precompute_max_pos))
            self.text_blocks = nn.Sequential(
                *[ConvNeXtV2Block(text_dim, text_dim * conv_mult) for _ in range(conv_layers)])

    def forward(self, text, seq_len, drop_text=False):
        text = text + 1  # use 0 as filler token
        text = text[:, :seq_len]
        text = F.pad(text, (0, seq_len - text_len), value=0)
```

`TextEmbedding` 将文本 token 映射到 mel 序列长度。嵌入表大小为 `text_num_embeds + 1`，索引 0 保留为填充 token，所有输入 token 先加 1 偏移。如果文本比 mel 短，用 0 填充；如果更长，直接截断。

当 `conv_layers > 0` 时，文本嵌入会经过 ConvNeXtV2 块的额外建模。这些块使用深度可分离卷积（`kernel_size=7`）提取局部模式，GELU 激活加 GRN（Global Response Normalization）层增强特征：

```python
# 文件: cosyvoice/flow/DiT/modules.py L195-223
class ConvNeXtV2Block(nn.Module):
    def __init__(self, dim, intermediate_dim, dilation=1):
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=padding, groups=dim, dilation=dilation)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.grn = GRN(intermediate_dim)
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
```

GRN 计算每个通道的 L2 范数并归一化，类似于 Instance Normalization 但更轻量。

### InputEmbedding：多条件融合

```python
# 文件: cosyvoice/flow/DiT/dit.py L76-98
class InputEmbedding(nn.Module):
    def __init__(self, mel_dim, text_dim, out_dim, spk_dim=None):
        self.proj = nn.Linear(mel_dim * 2 + text_dim + spk_dim, out_dim)
        self.conv_pos_embed = CausalConvPositionEmbedding(dim=out_dim)

    def forward(self, x, cond, text_embed, spks):
        to_cat = [x, cond, text_embed]
        if self.spk_dim > 0:
            spks = repeat(spks, "b c -> b t c", t=x.shape[1])
            to_cat.append(spks)
        x = self.proj(torch.cat(to_cat, dim=-1))
        x = self.conv_pos_embed(x) + x
```

`InputEmbedding` 将四路信号——噪声状态 `x`（80 维）、条件 mel `cond`（80 维）、文本嵌入 `text_embed` 和说话人嵌入 `spks`——拼接后投影到模型维度。说话人嵌入通过 `repeat` 扩展到序列长度，使每个时间步都能感知说话人身份。

`CausalConvPositionEmbedding` 使用两层因果卷积（左填充，`kernel_size=31`）提供位置信息。相比正弦编码，卷积位置编码具有相对性和局部感知能力，且天然支持因果约束——这对流式推理至关重要。

### DiTBlock：自适应层归一化

```python
# 文件: cosyvoice/flow/DiT/modules.py L500-530
class DiTBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, ff_mult=4, dropout=0.1):
        self.attn_norm = AdaLayerNormZero(dim)
        self.attn = Attention(processor=AttnProcessor(), dim=dim, heads=heads, dim_head=dim_head)
        self.ff_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = FeedForward(dim=dim, mult=ff_mult, dropout=dropout, approximate="tanh")

    def forward(self, x, t, mask=None, rope=None):
        norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.attn_norm(x, emb=t)
        attn_output = self.attn(x=norm, mask=mask, rope=rope)
        x = x + gate_msa.unsqueeze(1) * attn_output
        ff_norm = self.ff_norm(x) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        x = x + gate_mlp.unsqueeze(1) * ff_output
```

`DiTBlock` 的核心是 `AdaLayerNormZero`——自适应层归一化。时间步嵌入 `t` 经过 SiLU + Linear 生成六个调制参数：`shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp`。`gate` 参数控制子模块输出对主路径的贡献程度，初始值接近 0，让训练早期更稳定。

这种设计来自 DiT 论文（Peebles & Xie, 2023），核心观点是：在扩散模型中，时间步信息应该深度渗透到每一层的归一化中，而不仅仅作为额外输入拼接。

### RoPE 旋转位置编码

```python
# 文件: cosyvoice/flow/DiT/dit.py L158
rope = self.rotary_embed.forward_from_seq_len(seq_len)
```

DiT 使用 RoPE（Rotary Position Embedding）而非传统位置编码。RoPE 通过旋转查询和键向量来编码位置，具有相对位置感知能力，且天然支持序列长度外推。在注意力计算中：

```python
# 文件: cosyvoice/flow/DiT/modules.py L368-373
if rope is not None:
    freqs, xpos_scale = rope
    query = apply_rotary_pos_emb(query, freqs, q_xpos_scale)
    key = apply_rotary_pos_emb(key, freqs, k_xpos_scale)
```

RoPE 只作用于 Q 和 K，不影响 V，保持值向量的位置无关性。

### 流式推理支持

```python
# 文件: cosyvoice/flow/DiT/dit.py L163-166
if streaming is True:
    attn_mask = add_optional_chunk_mask(x, mask.bool(), False, False, 0,
                                         self.static_chunk_size, -1).unsqueeze(dim=1)
else:
    attn_mask = add_optional_chunk_mask(x, mask.bool(), False, False, 0, 0, -1)
                .repeat(1, x.size(1), 1).unsqueeze(dim=1)
```

DiT 复用了 Transformer 编码器的 `add_optional_chunk_mask` 来实现流式推理。`static_chunk_size=50` 对应 1 秒的 mel 帧（50 帧/秒）。流式模式下每个位置只能看到当前 chunk 及之前的 chunk；非流式模式使用全注意力（`static_chunk_size=0`）。mask 增加一个维度以适配多头注意力的 `(B, H, T, T)` 格式。

### 本章小结

DiT 将 Flow Matching 的速度场估计从 UNet 迁移到纯 Transformer，获得了更简洁的架构和更好的扩展性。`AdaLayerNormZero` 让时间步信息通过六路调制参数深度控制每一层的行为；`CausalConvPositionEmbedding` 提供了因果兼容的位置感知；RoPE 保证了长度外推能力。流式推理通过与编码器共享的分块掩码机制实现，`static_chunk_size=50`（1 秒）在延迟和质量间取得平衡。整个 DiT 模块没有任何下采样操作，所有计算在 mel 频谱的原始分辨率上进行。
