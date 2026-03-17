## 第十六章 损失函数设计

> 损失函数是训练的"指挥棒"——CosyVoice 的多种损失函数各司其职，从频谱重建到对抗学习，从时域相位到偏好对齐。

### 16.1 HiFiGAN 的多损失联合训练

HiFiGAN 的生成器训练包含五项损失，权重经过精心调配：

```python
# 文件: cosyvoice/hifigan/hifigan.py L9-20
class HiFiGan(nn.Module):
    def __init__(self, generator, discriminator, mel_spec_transform,
                 multi_mel_spectral_recon_loss_weight=45,
                 feat_match_loss_weight=2.0,
                 tpr_loss_weight=1.0,
                 tpr_loss_tau=0.04):
```

生成器的总损失公式为：

`loss = loss_gen + 2.0 * loss_fm + 45 * loss_mel + 1.0 * loss_tpr + loss_f0`

其中 `loss_gen` 是对抗损失（权重 1.0），`loss_fm` 是特征匹配损失（权重 2.0），`loss_mel` 是多尺度 mel 重建损失（权重 45），`loss_tpr` 是时间相位重建损失（权重 1.0），`loss_f0` 是基频 L1 损失（权重 1.0）。

### 16.2 为什么 mel 损失权重是 45？

mel 重建损失的权重 45 看似突兀，但有其工程逻辑。对抗损失和特征匹配损失通常在 1-10 的数量级，而 mel L1 损失本身的数值很小（通常在 0.01-0.1 量级）。如果不放大 mel 损失，生成器会过度依赖对抗信号而忽略频谱精度，导致"听起来流畅但细节失真"。45 倍放大将 mel 损失拉到与对抗损失相当的量级，迫使生成器同时优化可感知质量和频谱准确性。

```python
# 文件: cosyvoice/hifigan/hifigan.py L32-51
def forward_generator(self, batch, device):
    loss = loss_gen + self.feat_match_loss_weight * loss_fm + \
        self.multi_mel_spectral_recon_loss_weight * loss_mel + \
        self.tpr_loss_weight * loss_tpr + loss_f0
```

### 16.3 TPR 损失：时间相位重建

TPR（Temporal Phase Reconstruction）损失是 CosyVoice 声码器训练的一个特色，用于改善相位预测质量。

```python
# 文件: cosyvoice/utils/losses.py L6-12
def tpr_loss(disc_real_outputs, disc_generated_outputs, tau):
    loss = 0
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        m_DG = torch.median((dr - dg))
        L_rel = torch.mean((((dr - dg) - m_DG) ** 2)[dr < dg + m_DG])
        loss += tau - F.relu(tau - L_rel)
    return loss
```

这段代码实现了一种"相对判别损失"。`m_DG` 是真实与生成判别分数差的中位数，`L_rel` 只在"真实样本得分低于生成样本加中位数"的区域计算方差。`tau` 是容忍阈值（默认 0.04），当 `L_rel < tau` 时损失为 0——也就是说只要判别器区分能力在可接受范围内就不施加额外惩罚。

TPR 损失同时用于生成器和判别器训练，但计算方式略有不同。生成器端传入 `(y_d_gs, y_d_rs)`，判别器端传入 `(y_d_rs, y_d_gs)`——参数顺序反转意味着两方从相反方向优化同一个指标。

```python
# 文件: cosyvoice/hifigan/hifigan.py L53-67
def forward_discriminator(self, batch, device):
    loss_disc, _, _ = discriminator_loss(y_d_rs, y_d_gs)
    if self.tpr_loss_weight != 0:
        loss_tpr = tpr_loss(y_d_rs, y_d_gs, self.tpr_loss_tau)
    loss = loss_disc + self.tpr_loss_weight * loss_tpr
```

### 16.4 mel 损失：多尺度频谱重建

mel 损失使用多个 mel 变换在不同分辨率上计算 L1 距离。

```python
# 文件: cosyvoice/utils/losses.py L15-21
def mel_loss(real_speech, generated_speech, mel_transforms):
    loss = 0
    for transform in mel_transforms:
        mel_r = transform(real_speech)
        mel_g = transform(generated_speech)
        loss += F.l1_loss(mel_g, mel_r)
    return loss
```

`mel_transforms` 是一个变换列表，每个变换使用不同的 FFT 大小和 hop 长度。多尺度设计的原因是：大窗口捕获低频基音结构，小窗口捕获高频细节和瞬态。单一尺度会在某些频率范围上"欠拟合"。使用 L1 而非 L2 是因为 L2 对离群值敏感，容易产生过度平滑的频谱。

### 16.5 GAN 交替训练中的损失分离

`HiFiGan` 的 `forward` 方法通过 `batch['turn']` 区分生成器和判别器的前向传播。

```python
# 文件: cosyvoice/hifigan/hifigan.py L22-30
def forward(self, batch, device):
    if batch['turn'] == 'generator':
        return self.forward_generator(batch, device)
    else:
        return self.forward_discriminator(batch, device)
```

判别器前向传播时用 `torch.no_grad()` 包裹生成器推理——生成器此时不需要梯度，这节省了大量显存。而生成器前向传播时判别器照常计算梯度（因为需要计算对抗损失和特征匹配损失的梯度流经判别器特征层）。

### 16.6 LabelSmoothingLoss：LLM 的标签平滑

LLM 模块使用 `LabelSmoothingLoss` 替代标准交叉熵，将部分概率分散到非目标类别。

```python
# 文件: cosyvoice/transformer/label_smoothing_loss.py L54-96
class LabelSmoothingLoss(nn.Module):
    def __init__(self, size, padding_idx, smoothing,
                 normalize_length=False):
        self.criterion = nn.KLDivLoss(reduction="none")
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
```

实现上使用 KL 散度而非直接构造平滑标签的交叉熵。目标分布构造过程为：先填充均匀概率 `smoothing / (size - 1)`，再在正确位置放置 `confidence = 1 - smoothing`。`padding_idx` 对应的位置被掩码为 0，不参与损失计算。

`normalize_length` 参数控制归一化方式：设为 True 按有效 token 数归一化（适合变长序列），设为 False 按 batch size 归一化（适合固定长度场景）。CosyVoice 中 speech token 序列长度变化很大，选择哪种归一化会显著影响梯度尺度。

### 16.7 DPO 损失：偏好对齐

DPO（Direct Preference Optimization）损失是 CosyVoice 支持 RLHF 风格训练的关键组件。

```python
# 文件: cosyvoice/utils/losses.py L24-57
class DPOLoss(torch.nn.Module):
    def __init__(self, beta=0.01, label_smoothing=0.0, ipo=False):
        self.beta = beta
        self.label_smoothing = label_smoothing
        self.ipo = ipo

    def forward(self, policy_chosen_logps, policy_rejected_logps,
                reference_chosen_logps, reference_rejected_logps):
        pi_logratios = policy_chosen_logps - policy_rejected_logps
        ref_logratios = reference_chosen_logps - reference_rejected_logps
        logits = pi_logratios - ref_logratios
```

核心公式计算策略模型与参考模型在偏好对（chosen/rejected）上的对数概率比差异。`beta=0.01` 控制正则化强度——值越小，策略模型与参考模型偏离越多。

代码支持两种变体：标准 DPO 使用 `logsigmoid` 损失，IPO（Identity Preference Optimization）使用 `(logits - 1/(2*beta))^2` 的二次损失。标准 DPO 还支持 `label_smoothing`（cDPO 的实现），通过在 sigmoid 两端混合来处理标注噪声。

```python
# 文件: cosyvoice/utils/losses.py L49-57
losses = (
    -F.logsigmoid(self.beta * logits) * (1 - self.label_smoothing)
    - F.logsigmoid(-self.beta * logits) * self.label_smoothing
)
chosen_rewards = self.beta * (policy_chosen_logps - reference_chosen_logps).detach()
rejected_rewards = self.beta * (policy_rejected_logps - reference_rejected_logps).detach()
```

`chosen_rewards` 和 `rejected_rewards` 用 `detach()` 停止梯度——它们仅作为监控指标，不参与反向传播。训练脚本中通过 `(chosen_reward > reject_reward).float().mean()` 计算 DPO 准确率，用于判断模型是否学会了偏好区分。

### 16.8 DPO 在训练循环中的集成

DPO 损失在 `batch_forward` 中与 SFT 损失叠加。参考模型以 `torch.no_grad()` 推理，其参数在整个训练过程中冻结。

```python
# 文件: cosyvoice/utils/train_utils.py L254-271
with torch.no_grad():
    ref_loss_dict = ref_model(batch, device)
preference_loss, chosen_reward, reject_reward = dpo_loss(
    chosen_logps, rejected_logps,
    reference_chosen_logps, reference_rejected_logps)
info_dict['loss_dict']["loss"] = preference_loss + sft_loss
```

最终损失是 `preference_loss + sft_loss`——两者等权相加。这意味着模型同时被拉向"正确预测 chosen token"和"区分 chosen 与 rejected"两个目标。

### 本章小结

CosyVoice 的损失函数体系涵盖了声码器训练和语言模型训练两大场景。HiFiGAN 使用五项损失联合训练，mel 损失权重 45 用于平衡频谱精度与对抗质量，TPR 损失通过相对判别增强相位重建。LLM 部分使用标签平滑的 KL 散度损失，DPO 损失支持标准 DPO 和 IPO 两种变体实现偏好对齐。各损失的权重设定反映了不同信号源在不同数量级上的平衡需求，是经验调优的结果。
