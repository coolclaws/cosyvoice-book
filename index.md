---
layout: home

hero:
  name: CosyVoice 源码解析
  text: 阿里开源语音合成框架
  tagline: 流式 TTS 与零样本克隆架构深度剖析
  actions:
    - theme: brand
      text: 开始阅读
      link: /chapters/01-overview
    - theme: alt
      text: 完整目录
      link: /contents
    - theme: alt
      text: GitHub
      link: https://github.com/FunAudioLLM/CosyVoice

features:
  - icon:
      src: /icons/pipeline.svg
    title: 三阶段管线
    details: LLM → Flow Matching → HiFi-GAN，从文本到语音的完整推理链路解析
  - icon:
      src: /icons/streaming.svg
    title: 流式推理
    details: 基于线程的异步 Token 生成、动态 hop 长度与重叠窗口拼接机制
  - icon:
      src: /icons/voice-clone.svg
    title: 零样本克隆
    details: 3 秒极速音色复刻，跨语种语音转换，说话人嵌入与 prompt 编码设计
  - icon:
      src: /icons/architecture.svg
    title: 架构演进
    details: CosyVoice v1 → v2 → v3，从 TransformerLM 到 Qwen2LM + DiT 的迭代之路
---
