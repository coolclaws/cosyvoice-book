import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'CosyVoice 源码解析',
  description: '阿里开源语音合成框架，流式 TTS 与零样本克隆架构',
  lang: 'zh-CN',
  base: '/',

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/favicon.svg' }],
  ],

  themeConfig: {
    logo: { src: '/logo.png', alt: 'CosyVoice' },
    nav: [
      { text: '开始阅读', link: '/chapters/01-overview' },
      { text: '目录', link: '/contents' },
      { text: 'GitHub', link: 'https://github.com/coolclaws/cosyvoice-book' },
    ],
    sidebar: [
      {
        text: '第一部分：宏观认知',
        items: [
          { text: '01 项目概览与技术定位', link: '/chapters/01-overview' },
          { text: '02 仓库结构与构建指南', link: '/chapters/02-repo-structure' },
        ],
      },
      {
        text: '第二部分：推理管线',
        items: [
          { text: '03 三阶段推理管线', link: '/chapters/03-pipeline' },
          { text: '04 CLI 入口与 AutoModel 工厂', link: '/chapters/04-cli-automodel' },
          { text: '05 文本前端与归一化', link: '/chapters/05-frontend' },
          { text: '06 Tokenizer 与词表设计', link: '/chapters/06-tokenizer' },
        ],
      },
      {
        text: '第三部分：核心模型',
        items: [
          { text: '07 Transformer 编码器与解码器', link: '/chapters/07-transformer' },
          { text: '08 LLM 模块：文本到语音 Token', link: '/chapters/08-llm' },
          { text: '09 Qwen2LM 与双流训练', link: '/chapters/09-qwen2lm' },
        ],
      },
      {
        text: '第四部分：声学模型',
        items: [
          { text: '10 Flow Matching 原理与实现', link: '/chapters/10-flow-matching' },
          { text: '11 Diffusion Transformer (DiT)', link: '/chapters/11-dit' },
          { text: '12 长度调节器与对齐机制', link: '/chapters/12-length-regulator' },
          { text: '13 HiFi-GAN 声码器', link: '/chapters/13-hifigan' },
        ],
      },
      {
        text: '第五部分：训练体系',
        items: [
          { text: '14 数据集与数据处理管线', link: '/chapters/14-dataset' },
          { text: '15 训练流程与分布式训练', link: '/chapters/15-training' },
          { text: '16 损失函数设计', link: '/chapters/16-losses' },
        ],
      },
      {
        text: '第六部分：部署与集成',
        items: [
          { text: '17 流式推理与缓存管理', link: '/chapters/17-streaming' },
          { text: '18 部署：vLLM / ONNX / TensorRT / Triton', link: '/chapters/18-deployment' },
        ],
      },
      {
        text: '附录',
        items: [
          { text: '附录 A：推荐阅读路径', link: '/chapters/appendix-a-reading-path' },
          { text: '附录 B：核心类型速查', link: '/chapters/appendix-b-type-reference' },
          { text: '附录 C：名词解释', link: '/chapters/appendix-c-glossary' },
        ],
      },
    ],
    outline: { level: [2, 3], label: '本页目录' },
    search: { provider: 'local' },
    footer: {
      message: '基于 MIT 协议发布',
      copyright: 'Copyright © 2025-present',
    },
  },

  markdown: { lineNumbers: true },

  vite: {
    css: {
      preprocessorOptions: {
        scss: {
          api: 'modern',
        },
      },
    },
  },
})
