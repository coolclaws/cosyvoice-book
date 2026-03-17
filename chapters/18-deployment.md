## 第十八章 部署：vLLM / ONNX / TensorRT / Triton

> 从实验室到生产环境，CosyVoice 提供了从模型导出到服务编排的完整部署链条。

### 18.1 vLLM 集成：Paged Attention 加速

CosyVoice 2 支持通过 vLLM 加速 LLM 推理。核心是 `CosyVoice2ForCausalLM` 这个 vLLM 兼容的模型包装器。

```python
# 文件: cosyvoice/vllm/cosyvoice2.py L38-117
class CosyVoice2ForCausalLM(nn.Module, SupportsLoRA, SupportsPP):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_config
        self.model = Qwen2Model(vllm_config=vllm_config, ...)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, ...)
        self.logits_processor = LogitsProcessor(config.vocab_size)
```

这个类继承自 Qwen2 的 vLLM 实现，支持 LoRA（通过 `packed_modules_mapping` 定义可合并的模块）和流水线并行（通过 `SupportsPP`）。`packed_modules_mapping` 将 QKV 三个投影合并为一次矩阵乘法，减少 GPU kernel launch 开销。

代码中处理了 vLLM 0.11.0+ 的 V1 引擎兼容性问题：

```python
# 文件: cosyvoice/vllm/cosyvoice2.py L30-34
VLLM_V1_ENGINE_ONLY: bool = vparse(vllm.__version__) >= vparse("0.11.0")
if VLLM_V1_ENGINE_ONLY:
    from vllm.v1.sample.metadata import SamplingMetadata
```

加载 vLLM 引擎的过程在 `CosyVoice2Model.load_vllm` 中完成。

```python
# 文件: cosyvoice/cli/model.py L281-291
def load_vllm(self, model_dir):
    export_cosyvoice2_vllm(self.llm, model_dir, self.device)
    engine_args = EngineArgs(model=model_dir,
                             skip_tokenizer_init=True,
                             enable_prompt_embeds=True,
                             gpu_memory_utilization=0.2)
    self.llm.vllm = LLMEngine.from_engine_args(engine_args)
    del self.llm.llm.model.model.layers
```

`gpu_memory_utilization=0.2` 只分配 20% 的 GPU 显存给 vLLM 的 KV cache——因为大部分显存需要留给 Flow 和 HiFT。`skip_tokenizer_init=True` 跳过 tokenizer 初始化（CosyVoice 有自己的前端处理）。最后删除原始 LLM 的 transformer layers 以释放显存，因为推理已经由 vLLM 接管。

### 18.2 TorchScript 导出

`export_jit.py` 将模型的计算密集型子模块导出为 TorchScript 格式。

```python
# 文件: cosyvoice/bin/export_jit.py L41-48
def get_optimized_script(model, preserved_attrs=[]):
    script = torch.jit.script(model)
    if preserved_attrs != []:
        script = torch.jit.freeze(script, preserved_attrs=preserved_attrs)
    else:
        script = torch.jit.freeze(script)
    script = torch.jit.optimize_for_inference(script)
    return script
```

三步优化：`jit.script` 追踪计算图 -> `jit.freeze` 冻结常量参数 -> `optimize_for_inference` 执行算子融合。`preserved_attrs` 用于保留需要动态调用的方法——例如 LLM 的 `forward_chunk` 方法在流式推理中需要单独调用，不能被冻结优化掉。

CosyVoice 1 导出三个模块（text_encoder、llm、flow_encoder），CosyVoice 2 只导出 flow_encoder——因为 LLM 部分改用 vLLM 加速。每个模块同时导出 fp32 和 fp16 两个版本。

```python
# 文件: cosyvoice/bin/export_jit.py L86-93
elif model.__class__.__name__ == 'CosyVoice2':
    flow_encoder = model.model.flow.encoder
    script = get_optimized_script(flow_encoder)
    script.save('{}/flow.encoder.fp32.zip'.format(args.model_dir))
    script = get_optimized_script(flow_encoder.half())
    script.save('{}/flow.encoder.fp16.zip'.format(args.model_dir))
```

### 18.3 ONNX 导出与验证

`export_onnx.py` 将 Flow 的 decoder estimator 导出为 ONNX 格式——这是 TensorRT 加速的前置步骤。

```python
# 文件: cosyvoice/bin/export_onnx.py L71-87
torch.onnx.export(
    estimator,
    (x, mask, mu, t, spks, cond),
    '{}/flow.decoder.estimator.fp32.onnx'.format(args.model_dir),
    export_params=True,
    opset_version=18,
    do_constant_folding=True,
    input_names=['x', 'mask', 'mu', 't', 'spks', 'cond'],
    output_names=['estimator_out'],
    dynamic_axes={
        'x': {2: 'seq_len'}, 'mask': {2: 'seq_len'},
        'mu': {2: 'seq_len'}, 'cond': {2: 'seq_len'},
        'estimator_out': {2: 'seq_len'},
    }
)
```

`dynamic_axes` 在序列长度维度（dim=2）设置动态轴，允许 ONNX 模型接受任意长度的输入。opset 18 是较新的版本，支持更多算子的优化导出。

导出后立即进行数值一致性验证，用 10 组随机输入（长度从 16 到 512 随机）对比 PyTorch 和 ONNX Runtime 的输出：

```python
# 文件: cosyvoice/bin/export_onnx.py L97-109
for _ in tqdm(range(10)):
    x, mask, mu, t, spks, cond = get_dummy_input(
        batch_size, random.randint(16, 512), out_channels, device)
    output_pytorch = estimator(x, mask, mu, t, spks, cond)
    output_onnx = estimator_onnx.run(None, ort_inputs)[0]
    torch.testing.assert_allclose(output_pytorch,
        torch.from_numpy(output_onnx).to(device), rtol=1e-2, atol=1e-4)
```

容差设定为 `rtol=1e-2, atol=1e-4`——fp32 导出中 1% 的相对误差是可接受的，主要来源于算子实现差异和常量折叠的数值影响。

### 18.4 TensorRT 加速

ONNX 模型进一步转换为 TensorRT 引擎。转换在 `CosyVoiceModel.load_trt` 中触发。

```python
# 文件: cosyvoice/cli/model.py L83-92
def load_trt(self, flow_decoder_estimator_model, flow_decoder_onnx_model,
             trt_concurrent, fp16):
    if not os.path.exists(flow_decoder_estimator_model):
        convert_onnx_to_trt(flow_decoder_estimator_model,
                            self.get_trt_kwargs(), flow_decoder_onnx_model, fp16)
    del self.flow.decoder.estimator
    estimator_engine = trt.Runtime(...).deserialize_cuda_engine(f.read())
    self.flow.decoder.estimator = TrtContextWrapper(
        estimator_engine, trt_concurrent=trt_concurrent, device=self.device)
```

TensorRT 引擎用 `TrtContextWrapper` 包装，支持并发推理（`trt_concurrent` 参数）。优化配置定义了三组形状：最小 `(2, 80, 4)`、最优 `(2, 80, 500)`、最大 `(2, 80, 3000)`，TensorRT 会针对最优形状重点优化 kernel 选择。

### 18.5 FastAPI 服务

`runtime/python/fastapi/server.py` 提供 HTTP 接口，支持 5 种推理模式。

```python
# 文件: runtime/python/fastapi/server.py L46-81
@app.post("/inference_sft")
async def inference_sft(tts_text: str = Form(), spk_id: str = Form()):
    model_output = cosyvoice.inference_sft(tts_text, spk_id)
    return StreamingResponse(generate_data(model_output))

@app.post("/inference_zero_shot")
async def inference_zero_shot(tts_text: str = Form(),
        prompt_text: str = Form(), prompt_wav: UploadFile = File()):
    prompt_speech_16k = load_wav(prompt_wav.file, 16000)
    model_output = cosyvoice.inference_zero_shot(tts_text, prompt_text,
                                                  prompt_speech_16k)
    return StreamingResponse(generate_data(model_output))
```

所有接口都返回 `StreamingResponse`——音频数据以 int16 PCM 格式流式发送，客户端可以边接收边播放。CORS 中间件配置为全开放，方便前端 Web 应用直接调用。

### 18.6 gRPC 服务

gRPC 服务器使用 protobuf 定义的接口，支持流式响应。

```python
# 文件: runtime/python/grpc/server.py L34-65
class CosyVoiceServiceImpl(cosyvoice_pb2_grpc.CosyVoiceServicer):
    def Inference(self, request, context):
        if request.HasField('sft_request'):
            model_output = self.cosyvoice.inference_sft(...)
        elif request.HasField('zero_shot_request'):
            ...
        for i in model_output:
            response = cosyvoice_pb2.Response()
            response.tts_audio = (i['tts_speech'].numpy() * (2**15))\
                .astype(np.int16).tobytes()
            yield response
```

`ThreadPoolExecutor(max_workers=args.max_conc)` 和 `maximum_concurrent_rpcs=args.max_conc` 控制并发数，默认 4。gRPC 的流式响应通过 yield 实现，protobuf 序列化的开销比 HTTP chunked transfer 更小。

### 18.7 Triton Inference Server 集成

Triton 部署采用多模型 ensemble 架构，将 CosyVoice 拆分为多个独立模型：`audio_tokenizer`（音频编码）、`speaker_embedding`（说话人嵌入）、`cosyvoice2`（编排层）、`token2wav`（波形合成）和 `tensorrt_llm`（LLM 推理）。

```python
# 文件: runtime/triton_trtllm/model_repo/cosyvoice2/1/model.py L48-81
class TritonPythonModel:
    def initialize(self, args):
        self.dynamic_chunk_strategy = model_params.get(
            "dynamic_chunk_strategy", "exponential")
        self.token_frame_rate = 25
        self.flow_pre_lookahead_len = 3
        self.token_hop_len = 15
```

编排模型支持两种动态 chunk 策略：`exponential`（指数增长，`25 * 2^chunk_index`）和 `time_based`（基于实时率动态调整）。`time_based` 策略更智能——它根据已处理时长与实际耗时的比值动态决定下一个 chunk 的大小，当实时余量充足时增大 chunk 以提高质量。

```python
# 文件: runtime/triton_trtllm/model_repo/cosyvoice2/1/model.py L408-426
if self.dynamic_chunk_strategy == "time_based":
    cost_time = time.time() - start_time
    duration = token_offset / self.token_frame_rate
    multiples = (duration - cost_time) / avg_chunk_processing_time
    if multiples > 4:
        this_token_hop_len = (next_pending_num // self.token_hop_len + 1) \
                             * self.token_hop_len
    elif multiples > 2:
        this_token_hop_len = (next_pending_num // self.token_hop_len) \
                             * self.token_hop_len
```

Triton 的 decoupled 模式允许异步流式响应——编排模型通过 `response_sender.send()` 逐 chunk 发送音频，最后用 `TRITONSERVER_RESPONSE_COMPLETE_FINAL` 标记结束。

### 18.8 Gradio WebUI

`webui.py` 提供了开箱即用的 Web 演示界面，支持四种推理模式和流式播放。

```python
# 文件: webui.py L118-154
def main():
    with gr.Blocks() as demo:
        tts_text = gr.Textbox(label="输入合成文本", ...)
        mode_checkbox_group = gr.Radio(
            choices=inference_mode_list, ...)
        stream = gr.Radio(choices=stream_mode_list, ...)
        speed = gr.Number(value=1, label="速度调节", ...)
        audio_output = gr.Audio(label="合成音频",
                                autoplay=True, streaming=True)
    demo.queue(max_size=4, default_concurrency_limit=2)
```

`demo.queue(max_size=4, default_concurrency_limit=2)` 限制并发为 2 个请求，队列最多 4 个——这是对 GPU 资源的保护。`streaming=True` 使 audio_output 组件支持流式播放，配合生成器 yield 实现"边合成边播放"。

### 本章小结

CosyVoice 提供了从轻量到重量级的完整部署方案。vLLM 集成通过 Paged Attention 加速 LLM 推理，TorchScript/ONNX/TensorRT 逐级优化 Flow decoder 的计算效率。FastAPI 和 gRPC 分别面向 Web 应用和微服务场景。Triton 方案将系统拆分为多模型 ensemble，支持 TensorRT-LLM 的高吞吐 LLM 推理和两种动态 chunk 策略。每种方案在延迟、吞吐、部署复杂度之间做出了不同取舍——FastAPI 最简单但单机单 GPU，Triton 最复杂但支持生产级的扩展和监控。
