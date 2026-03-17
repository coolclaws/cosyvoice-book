## 第十四章 数据集与数据处理管线

> 数据管线是训练系统的血脉——CosyVoice 用函数组合式管道将 Parquet 文件一步步变成可训练的 batch。

### 14.1 DistributedSampler：多卡多 worker 的数据分片

分布式训练中最容易出错的地方是数据分片。`DistributedSampler` 负责确保每个 GPU 上每个 DataLoader worker 看到的数据互不重叠。

```python
# 文件: cosyvoice/dataset/dataset.py L51-104
class DistributedSampler:
    def __init__(self, shuffle=True, partition=True):
        self.epoch = -1
        self.update()

    def sample(self, data):
        data = list(range(len(data)))
        if self.partition:
            if self.shuffle:
                random.Random(self.epoch).shuffle(data)
            data = data[self.rank::self.world_size]
        data = data[self.worker_id::self.num_workers]
        return data
```

分片策略是两级步进采样：先按 `rank` 在 `world_size` 间分配，再按 `worker_id` 在 `num_workers` 间分配。使用 `random.Random(self.epoch)` 创建独立随机实例确保所有进程在同一 epoch 使用相同的 shuffle 顺序。当数据量不足以均分时，通过重复数据来补齐——这比丢弃数据更安全，因为丢弃可能导致某些进程提前结束引发死锁。

### 14.2 DataList：可迭代的数据源

`DataList` 包装了数据文件列表，将其转化为 `IterableDataset`。每次迭代时它调用 sampler 获取当前 worker 应处理的文件索引，然后 yield 包含文件路径和 sampler 信息的字典。

```python
# 文件: cosyvoice/dataset/dataset.py L107-122
class DataList(IterableDataset):
    def __iter__(self):
        sampler_info = self.sampler.update()
        indexes = self.sampler.sample(self.lists)
        for index in indexes:
            data = dict(src=self.lists[index])
            data.update(sampler_info)
            yield data
```

为什么用 `IterableDataset` 而非 `MapDataset`？因为语音数据通常存储在 Parquet 文件中，每个文件包含多条样本。`IterableDataset` 允许流式读取，避免一次性加载全部数据到内存。`update()` 在每次迭代开头调用，确保能正确获取当前 worker 信息。

### 14.3 Processor：函数组合式管道

`Processor` 是整个数据管线的核心抽象——一个接受数据源和处理函数的可迭代包装器。

```python
# 文件: cosyvoice/dataset/dataset.py L26-48
class Processor(IterableDataset):
    def __init__(self, source, f, *args, **kw):
        assert callable(f)
        self.source = source
        self.f = f

    def __iter__(self):
        return self.f(iter(self.source), *self.args, **self.kw)
```

这是经典的装饰器/管道模式。每个处理函数接收一个迭代器并返回一个新迭代器，通过 `Processor` 链式组合。`Dataset` 工厂函数将所有处理步骤串联起来：

```python
# 文件: cosyvoice/dataset/dataset.py L125-155
def Dataset(data_list_file, data_pipeline, mode='train',
            gan=False, dpo=False, ...):
    lists = read_lists(data_list_file)
    dataset = DataList(lists, shuffle=shuffle, partition=partition)
    for func in data_pipeline:
        dataset = Processor(dataset, func, mode=mode)
    return dataset
```

值得注意的是 GAN 和 DPO 模式对管线的修改：GAN 训练时 `compute_fbank` 的 `token_mel_ratio` 设为 0（不需要对齐 speech token 和 mel），而 `padding` 函数需要额外处理 `speech` 和 `pitch_feat` 字段。

### 14.4 处理函数详解

`processor.py` 中的每个函数都是生成器，接收迭代器 `data` 并 yield 处理后的样本。

**parquet_opener** 从 Parquet 文件中批量读取数据（batch_size=64），将每行转换为字典。代码中特别注释了"不要直接返回 sample，必须初始化新字典"——因为 sample 是对外部字典的引用，直接 yield 会导致后续修改影响已 yield 的数据。

```python
# 文件: cosyvoice/dataset/processor.py L31-52
def parquet_opener(data, mode='train'):
    for sample in data:
        for df in pq.ParquetFile(url).iter_batches(batch_size=64):
            df = df.to_pandas()
            for i in range(len(df)):
                sample.update(dict(df.loc[i]))
                yield {**sample}  # 必须创建新字典
```

**filter** 对样本进行多维度过滤：帧长度范围 `[10, 10240]`（即 0.1s-102.4s），token 长度范围 `[1, 200]`，以及输入输出比率约束。当 `speech_token` 为空且未启用在线特征提取时也会过滤掉样本。

**compute_f0** 使用 pyworld 库提取基频。代码先尝试 harvest 算法，如果有效帧少于 5 帧则回退到 dio 算法，最后通过 stonemask 精炼。提取结果通过线性插值对齐到 mel 频谱的帧数。

```python
# 文件: cosyvoice/dataset/processor.py L200-222
def compute_f0(data, sample_rate, hop_size, mode='train'):
    _f0, t = pw.harvest(waveform..., sample_rate, frame_period=frame_period)
    if sum(_f0 != 0) < 5:
        _f0, t = pw.dio(waveform..., sample_rate, frame_period=frame_period)
    f0 = pw.stonemask(waveform..., _f0, t, sample_rate)
```

### 14.5 shuffle 与排序策略

局部 shuffle 使用 10000 大小的缓冲区，每次满后随机打乱并释放一半。这是流式数据的标准做法——无法全局 shuffle，但局部 shuffle 已足够打破数据的时间相关性。

排序在 shuffle 之后、batch 之前执行，缓冲区大小 500（小于 shuffle 的 10000）。排序按 `speech_feat` 长度升序排列，使相近长度的样本聚在一起，减少 padding 浪费。

### 14.6 batch 与 padding

动态 batch 根据 `max_frames_in_batch`（默认 12000）控制每个 batch 的总帧数。核心逻辑是跟踪当前 batch 中最长样本的长度，乘以 batch 大小后的"虚拟帧数"不超过阈值。

```python
# 文件: cosyvoice/dataset/processor.py L340-366
def dynamic_batch(data, max_frames_in_batch=12000, mode='train'):
    longest_frames = max(longest_frames, new_sample_frames)
    frames_after_padding = longest_frames * (len(buf) + 1)
    if frames_after_padding > max_frames_in_batch:
        yield buf
```

`padding` 函数将 batch 中的变长序列对齐。它首先按语音长度降序排列（`torch.argsort(..., descending=True)`），然后对 text_token、speech_feat、speech_token 等字段分别使用 `pad_sequence`。GAN 模式额外处理原始波形和 pitch 特征；DPO 模式额外处理 reject_speech_token。

```python
# 文件: cosyvoice/dataset/processor.py L380-431
def padding(data, use_spk_embedding, mode='train', gan=False, dpo=False):
    if use_spk_embedding is True:
        batch["embedding"] = batch["spk_embedding"]
    else:
        batch["embedding"] = batch["utt_embedding"]
```

最后一个细节：`embedding` 字段根据 `use_spk_embedding` 开关选择使用说话人级别还是语句级别的 embedding，这影响了克隆语音时的风格一致性。

### 本章小结

CosyVoice 的数据管线基于 `Processor` 的函数组合模式，将 Parquet 读取、过滤、特征提取、shuffle、排序、batch、padding 串联为流式处理链。`DistributedSampler` 通过两级步进采样保证多卡多 worker 的数据不重叠。动态 batch 策略以总帧数为约束，配合按长度排序，有效减少计算浪费。GAN 和 DPO 训练模式通过管线的条件分支获得所需的额外字段，体现了管线设计的可扩展性。
