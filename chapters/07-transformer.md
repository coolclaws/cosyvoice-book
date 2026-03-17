## Transformer 编码器与解码器

> CosyVoice 的 Transformer 层直接继承自 ESPnet/WeNet 体系，通过子采样、分块掩码和缓存机制同时支持离线和流式推理。

### 总体架构

`transformer/` 目录包含了 CosyVoice 所有基于 Transformer 的编码器和解码器组件。这些组件主要服务于两个上层模块：LLM 模块中的文本编码器负责将文本 token 序列转化为上下文感知的语义表示，Flow 模块中的条件编码器则将语音 token 编码为频谱生成的条件信号。整个目录的代码源自 ESPnet 和 WeNet 两个成熟的语音处理框架，经过阿里巴巴达摩院语音团队的适配和扩展。

核心类的继承关系很清晰：`BaseEncoder` 是编码器基类，定义了前向传播、分块推理和梯度检查点等通用逻辑；`TransformerEncoder` 和 `ConformerEncoder` 分别继承它，区别在于编码器层的内部结构——前者只有注意力和前馈网络，后者额外引入了卷积模块。解码器侧，`TransformerDecoder` 是基类，`BiTransformerDecoder` 组合了两个 `TransformerDecoder` 实例，支持左到右和右到左的双向解码。

### BaseEncoder：编码器基类

```python
# 文件: cosyvoice/transformer/encoder.py L37-107
class BaseEncoder(torch.nn.Module):
    def __init__(self, input_size, output_size=256, attention_heads=4,
                 linear_units=2048, num_blocks=6, ...
                 static_chunk_size=0, use_dynamic_chunk=False, ...):
```

`BaseEncoder` 的构造函数有两个关键设计选择。第一，子采样层和位置编码通过字符串参数选择，由 `COSYVOICE_SUBSAMPLE_CLASSES` 和 `COSYVOICE_EMB_CLASSES` 两个字典查表实例化。这种注册表模式让配置文件可以灵活切换组件，而无需改动代码。

第二，`static_chunk_size` 和 `use_dynamic_chunk` 两个参数控制流式行为。训练时设置 `use_dynamic_chunk=True`，模型会随机选择 chunk 大小（1 到 25 之间），从而学习在不同延迟约束下都能工作。推理时则使用固定的 `static_chunk_size`。

### 子采样策略

```python
# 文件: cosyvoice/transformer/subsampling.py L173-227
class Conv2dSubsampling4(BaseSubsampling):
    def __init__(self, idim, odim, dropout_rate, pos_enc_class):
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(1, odim, 3, 2), torch.nn.ReLU(),
            torch.nn.Conv2d(odim, odim, 3, 2), torch.nn.ReLU(),
        )
        self.subsampling_rate = 4
        self.right_context = 6  # (3-1)*1 + (3-1)*2
```

子采样模块提供了四种时间压缩比率：`Conv2dSubsampling4`（4 倍）、`Conv2dSubsampling6`（6 倍）、`Conv2dSubsampling8`（8 倍）和 `Conv1dSubsampling2`（2 倍，为 Whisper 设计）。每种方案的 `right_context` 值不同，表示当前帧需要"偷看"未来多少帧才能正确计算——这直接影响流式推理的延迟。

4 倍下采样使用两层 `Conv2d(kernel=3, stride=2)`，将时间维度压缩到原来的四分之一。在 mask 处理上使用两次 `x_mask[:, :, 2::2]` 进行级联下采样，每次丢弃一半时间步。6 倍方案则混合使用 `stride=2` 和 `stride=3` 的卷积，实现不对称的压缩比。8 倍方案使用三层 `stride=2` 卷积，右上下文达到 14 帧，延迟较大但压缩效率最高。对于语音合成任务，通常选择 4 倍下采样作为精度与效率的最佳折中点。

### 位置编码

```python
# 文件: cosyvoice/transformer/embedding.py L26-57
class PositionalEncoding(torch.nn.Module):
    def __init__(self, d_model, dropout_rate, max_len=5000):
        self.xscale = math.sqrt(self.d_model)
```

位置编码提供五种方案：绝对正弦编码（`PositionalEncoding`）、相对位置编码（`RelPositionalEncoding`）、ESPnet 风格的相对编码（`EspnetRelPositionalEncoding`）、Whisper 正弦编码和可学习编码。值得注意的是，所有方案都使用 `xscale = sqrt(d_model)` 对输入进行缩放——这是原始 Transformer 论文的做法，防止位置编码的幅度淹没词嵌入信号。

`EspnetRelPositionalEncoding` 的实现同时预计算正向和负向位置编码，拼接成长度为 `2*T-1` 的张量，以支持相对位置 attention 中"左看"和"右看"两个方向。

### 多头注意力

```python
# 文件: cosyvoice/transformer/attention.py L36-50
class MultiHeadedAttention(nn.Module):
    def __init__(self, n_head, n_feat, dropout_rate, key_bias=True):
        self.d_k = n_feat // n_head
        self.linear_k = nn.Linear(n_feat, n_feat, bias=key_bias)
```

`MultiHeadedAttention` 的 `key_bias` 参数值得关注：Whisper 模型中 Key 投影不使用偏置项，因此这个参数默认为 `True` 但可以关闭。缓存机制的实现很巧妙——将 K 和 V 拼接到同一个张量的最后一个维度（`d_k * 2`），在流式推理时通过 `torch.split` 拆分、`torch.cat` 追加来实现增量更新。这种设计减少了缓存张量的数量，简化了缓存管理逻辑。

注意力分数计算完成后，如果存在 mask（`mask.size(2) > 0`），会先将被遮盖位置的分数设为负无穷，再做 softmax，最后再次用 mask 将对应位置的注意力权重清零。这种"双重遮盖"策略确保了数值稳定性：即使 softmax 在极端情况下产生了微小的非零值，第二次遮盖也能将其消除。

`RelPositionMultiHeadedAttention` 继承自基础多头注意力，额外引入了两个可学习偏置向量 `pos_bias_u` 和 `pos_bias_v`，分别用于计算内容相关和位置相关的注意力分数。这对应 Transformer-XL 论文中将注意力矩阵分解为四个子矩阵（a、b、c、d）的方法，使模型能够同时感知内容和相对位置信息。

### 编码器层与解码器层

```python
# 文件: cosyvoice/transformer/encoder_layer.py L109-158
class ConformerEncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward,
                 feed_forward_macaron=None, conv_module=None, ...):
        if feed_forward_macaron is not None:
            self.ff_scale = 0.5
```

Conformer 编码器层采用经典的"马卡龙"结构（macaron style）：前半前馈网络、自注意力模块、卷积模块、后半前馈网络，最后经过一层 `LayerNorm` 做最终归一化。两个前馈网络各乘以 `0.5` 的缩放因子，确保它们的总贡献量与单个前馈网络相当。这种对称结构使得模型在局部特征提取（卷积）和全局依赖建模（注意力）之间达到平衡。

解码器层（`DecoderLayer`）包含三个子模块：自注意力、交叉注意力和前馈网络。交叉注意力通过 `src_attn` 参数控制，设为 `None` 时整个层退化为仅有自注意力的 decoder-only 模型，这种灵活性为不同的模型配置提供了便利。缓存机制方面，解码器的 `forward_one_step` 方法在自注意力中使用缓存来避免重复计算，每一步只计算最新一帧的查询，而键值对从缓存中获取。

### 流式分块掩码

```python
# 文件: cosyvoice/utils/mask.py L127-158
def subsequent_chunk_mask(size, chunk_size, num_left_chunks=-1, device=...):
    pos_idx = torch.arange(size, device=device)
    block_value = (torch.div(pos_idx, chunk_size, rounding_mode='trunc') + 1) * chunk_size
    ret = pos_idx.unsqueeze(0) < block_value.unsqueeze(1)
    return ret
```

流式推理的关键在于 `subsequent_chunk_mask`。它生成一个 `(L, L)` 的布尔矩阵，其中每个位置只能看到自己所在 chunk 以及之前所有 chunk 的内容。具体实现上，先计算每个位置所属的块索引，再将块索引转换为该位置能看到的最大位置值。

注释中特别指出，这个实现为了满足 ONNX 导出要求而进行了重写——原始的 for 循环版本虽然支持 `num_left_chunks` 参数限制左侧上下文窗口大小，但循环结构无法被 ONNX 的静态追踪机制处理。当前的向量化实现牺牲了 `num_left_chunks` 的支持能力，换取了导出兼容性。这是工程实用性对算法完整性的一次典型妥协。

`add_optional_chunk_mask` 函数在此基础上封装了动态分块和静态分块的统一接口。训练时使用动态分块，随机选择 1 到 25 之间的块大小，使模型学习适应不同的延迟约束。当随机值超过序列长度的一半时，以百分之五十的概率退化为全注意力模式，确保模型同时保持离线和在线两种能力。

### 本章小结

CosyVoice 的 Transformer 组件是一套成熟的、面向语音场景优化的实现。子采样模块通过不同卷积配置提供 2x/4x/6x/8x 的时间压缩；位置编码支持绝对和相对两大类共五种方案；分块掩码机制让同一个模型可以在训练时使用动态 chunk、推理时使用固定 chunk，实现了离线精度和流式延迟之间的平衡。这些组件的设计体现了语音领域对延迟敏感性的深刻理解——每一个 `right_context` 的计算都直接对应着用户感知到的延迟毫秒数。
