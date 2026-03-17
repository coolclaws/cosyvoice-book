## 第十三章 HiFi-GAN 声码器

> 从 mel 频谱到波形的"最后一公里"，HiFi-GAN 声码器决定了 CosyVoice 输出语音的最终音质。

### 13.1 HiFTGenerator：NSF 与 iSTFT 的融合

CosyVoice 的声码器并非原版 HiFi-GAN，而是基于 HiFTNet 论文的改进实现——将神经源滤波器（Neural Source Filter）与 iSTFTNet 相结合。核心类 `HiFTGenerator` 接收 mel 频谱，先由 F0 预测器提取基频，再经源模块生成激励信号，最后通过多级上采样与 iSTFT 还原波形。

```python
# 文件: cosyvoice/hifigan/generator.py L541-555
def forward(self, batch, device):
    speech_feat = batch['speech_feat'].transpose(1, 2).to(device)
    f0 = self.f0_predictor(speech_feat)
    s = self.f0_upsamp(f0[:, None]).transpose(1, 2)
    s, _, _ = self.m_source(s)
    s = s.transpose(1, 2)
    generated_speech = self.decode(x=speech_feat, s=s)
    return generated_speech, f0
```

这个流程揭示了设计意图：将 F0 预测从声码器外部移到内部，使声码器能端到端训练 F0 准确性，而非依赖外部工具的预测结果。

### 13.2 ResBlock 与膨胀卷积

ResBlock 是声码器的基本构建单元，采用膨胀卷积序列 `[1, 3, 5]` 来扩大感受野。每个 ResBlock 包含两组卷积——第一组使用不同膨胀率捕获多尺度特征，第二组固定膨胀率为 1 进行局部精炼。

```python
# 文件: cosyvoice/hifigan/generator.py L46-117
class ResBlock(torch.nn.Module):
    def __init__(self, channels=512, kernel_size=3,
                 dilations=[1, 3, 5], causal=False):
```

值得注意的是激活函数选择了 `Snake` 而非传统的 LeakyReLU。Snake 激活函数 `x + sin^2(alpha * x) / alpha` 对周期性信号有天然的建模优势，这在语音合成场景中尤为重要。同时，所有卷积层都使用了 weight normalization 来稳定训练。

### 13.3 源模块与正弦激励信号

`SourceModuleHnNSF` 负责根据 F0 生成正弦激励信号。它通过 `SineGen` 将基频转换为谐波正弦波，再用线性层将多个谐波合并为单一激励信号。

```python
# 文件: cosyvoice/hifigan/generator.py L338-375
class SourceModuleHnNSF(torch.nn.Module):
    def __init__(self, sampling_rate, upsample_scale, harmonic_num=0,
                 sine_amp=0.1, add_noise_std=0.003, ...):
```

设计上有一个巧妙的区分：CosyVoice 1 使用 22050Hz 采样率时选择 `SineGen`（简单版），而 CosyVoice 2/3 使用 24000Hz 时选择 `SineGen2`（支持因果推理的增强版）。`SineGen2` 在非因果模式下使用 linear 插值进行相位计算，而因果模式下切换为 nearest 插值以避免使用未来帧信息。

### 13.4 多级上采样与源-滤波器融合

`HiFTGenerator` 的解码路径采用 `[8, 8]` 的上采样率配合 `[16, 16]` 的卷积核。上采样使用转置卷积，核大小为步长的 2 倍是标准做法——确保输出长度精确且避免棋盘效应。

```python
# 文件: cosyvoice/hifigan/generator.py L507-539
def decode(self, x, s=torch.zeros(1, 1, 0)):
    s_stft_real, s_stft_imag = self._stft(s.squeeze(1))
    s_stft = torch.cat([s_stft_real, s_stft_imag], dim=1)
    x = self.conv_pre(x)
    for i in range(self.num_upsamples):
        x = F.leaky_relu(x, self.lrelu_slope)
        x = self.ups[i](x)
        si = self.source_downs[i](s_stft)
        si = self.source_resblocks[i](si)
        x = x + si
```

关键设计是源信号的融合方式：源信号先做 STFT 转到频域，再通过下采样卷积匹配特征图尺度后直接相加。这种频域融合比时域拼接更高效，因为 STFT 域的表示更紧凑。最终输出不是直接生成波形，而是预测 iSTFT 的幅度和相位，再通过逆变换还原。

### 13.5 因果变体：CausalHiFTGenerator

流式推理需要因果声码器。`CausalHiFTGenerator` 继承自 `HiFTGenerator`，将所有标准卷积替换为 `CausalConv1d`，转置卷积替换为 `CausalConv1dUpsample`。

```python
# 文件: cosyvoice/hifigan/generator.py L572-727
class CausalHiFTGenerator(HiFTGenerator):
    def __init__(self, ..., conv_pre_look_right=4, ...):
```

`conv_pre_look_right=4` 参数允许第一层卷积向右看 4 帧——这是精度与延迟的折中。因果推理时 F0 预测器精度至关重要，代码中甚至将其提升到 float64 精度以避免累积误差。

### 13.6 判别器架构

判别器采用 `MultipleDiscriminator` 组合两种子判别器。`MultiResolutionDiscriminator` 在频域操作，使用三种 FFT 窗口 `(2048, 1024, 512)` 分析不同时频分辨率，并将频谱分为 5 个频段独立判别。`MultiResSpecDiscriminator` 则使用不同的 FFT/hop/window 参数组合提供互补的判别视角。

```python
# 文件: cosyvoice/hifigan/discriminator.py L15-35
class MultipleDiscriminator(nn.Module):
    def __init__(self, mpd, mrd):
        self.mpd = mpd
        self.mrd = mrd
```

### 13.7 F0 预测器

F0 预测器有两个变体：`ConvRNNF0Predictor` 用于非因果场景，5 层标准 Conv1d；`CausalConvRNNF0Predictor` 用于流式场景，第一层使用 `causal_type='right'`（向右看 3 帧），其余使用 `causal_type='left'`。

```python
# 文件: cosyvoice/hifigan/f0_predictor.py L62-103
class CausalConvRNNF0Predictor(nn.Module):
    def forward(self, x, finalize=True):
        if finalize is True:
            x = self.condnet[0](x)
        else:
            x = self.condnet[0](x[:, :, :-self.condnet[0].causal_padding],
                                x[:, :, -self.condnet[0].causal_padding:])
```

`finalize` 参数控制最后一个 chunk 是否使用右侧填充——非最终 chunk 需要截掉右侧 lookahead 部分以保持因果性。

### 本章小结

CosyVoice 的声码器基于 HiFTNet 架构，融合了 NSF 源激励和 iSTFT 波形重建。ResBlock 使用 Snake 激活和膨胀卷积扩大感受野，源模块通过正弦谐波合成提供基频先验。因果变体通过 CausalConv1d 和右侧 lookahead 控制实现流式推理，以少量延迟换取音质保持。多分辨率判别器从时频两个维度确保生成质量。这种"分析-合成"的设计哲学使声码器能在 24kHz 采样率下实现高质量的实时语音合成。
