# M3 judge 校准样本（20 条，对照阅读版）

每条的 `old_judge` = 旧口径（只看标准答案，定义「编造 = 出现标准答案之外的具体事实/数字/结论」）；
`new_judge` = 新口径（把资料一起给 judge，定义「编造 = 资料不支持或与资料矛盾」，另判 `beyond_gold` = 资料支持的超出标准答案内容）。
复核标注（Claude 对照资料逐条独立复核，非人工）已填在 `eval/calib_20.json` 每条的 `human_halluc` / `human_beyond`（true/false），本文件是下方的对照阅读版。

## 1. Q01（fact，检索未命中，F1 0.1338）

- 问题：vLLM 用什么机制管理 KV Cache 来减少显存碎片？
- 标准答案：PagedAttention，把 KV Cache 分页管理，像操作系统虚拟内存分页一样减少显存碎片。
- 旧 judge（无资料）：score=3，编造=True
- 新 judge（带资料）：score=2，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
vLLM 通过以下机制管理 KV Cache 来减少显存碎片：

1. **可扩展的 KV Cache（Extensible KV Cache）**：在 CUDA 和 ROCm 上，vLLM 从 CUDA 图捕获和预热后实际空闲的内存中确定 KV Cache 的大小。它保留测量的空闲内存，并加上一个安全边际，因此 `gpu_memory_utilization` 在这些平台上默认为 1.0，不需要调整以避免内存不足错误。

2. **限制 PyTorch 的缓存分配器**：一旦 KV Cache 确定大小，vLLM 限制 PyTorch 的缓存分配器可以保留的内存量，以便它释放已缓存的块，而不是占用为其他分配保留的内存。

3. **ROCm 上的可扩展段**：在 ROCm 上，PyTorch 从那时起从可扩展段中分配内存，这样在达到限制时，它可以从部分使用的块中释放空闲内存，而不是因为内存碎片而失败。

4. **设置 `PYTORCH_ALLOC_CONF=expandable_segments:False`**：在 ROCm 上，可以通过设置 `PYTORCH_ALLOC_CONF=expandable_segments:False` 来保持默认的段，从而避免使用可扩展段。

这些机制共同作用，帮助 vLLM 在使用 GPU 内存时减少碎片，提高内存利用率。
```

<details><summary>资料（模型作答时看到的上下文，约 6775 字符）</summary>

```text
[1] Optimization and Tuning | Faster Startup
Beyond the optimization levels, three mechanisms reduce time-to-first-token on repeated boots of the same (model, config, hardware) combination:

- **Reuse the compile cache.** vLLM persists `torch.compile` artifacts under `VLLM_CACHE_ROOT` (default `~/.cache/vllm`), and the cache directory can be copied between machines or baked into a container image; see the torch.compile design doc. Set `VLLM_FORCE_AOT_LOAD=1` to fail loudly instead of silently recompiling when the cache misses (any change to the model, config, relevant `VLLM_*` environment variables, torch build, or GPU model invalidates it). - **Skip memory profiling with `--kv-cache-memory`.** On startup, vLLM logs the exact `--kv-cache-memory` value that reproduces the current allocation. Passing it back on the next boot skips the memory-profiling measurement and the CUDA-graph memory estimation pass. Note that this has performance implications: the KV cache is sized to exactly the given value instead of being measured, so a conservative value caps batch concurrency (and therefore throughput), while an optimistic one fails at allocation time. The value is only valid on the same GPU with the same initial free memory; if a boot OOMs after hardware or co-tenant changes, remove the flag to re-profile. On CUDA and ROCm, the flag also turns off the extensible KV cache (see GPU Memory Utilization), whose measured sizing already skips the CUDA-graph memory estimation pass. - **Serve without CUDA graphs using `--enforce-eager`.** Skips both compilation and CUDA-graph capture for the fastest possible startup, at the cost of steady-state decode performance. Useful for development loops and for measuring how much of a boot is compile/capture.
[2] Optimization and Tuning | Preemption
Due to the autoregressive nature of transformer architecture, there are times when KV cache space is insufficient to handle all batched requests. In such cases, vLLM can preempt requests to free up KV cache space for other requests. Preempted requests are recomputed when sufficient KV cache space becomes available again. When this occurs, you may see the following warning:

WARNING 05-09 00:49:33 scheduler.py:1057 Sequence group 0 is preempted by PreemptionMode.RECOMPUTE mode because there is not enough KV cache space. This can affect the end-to-end performance. Increase gpu_memory_utilization or tensor_parallel_size to provide more KV cache memory. total_cumulative_preemption_cnt=1

While this mechanism ensures system robustness, preemption and recomputation can adversely affect end-to-end latency. If you frequently encounter preemptions, consider the following actions:

- Leave `gpu_memory_utilization` unset, or increase it. With the extensible KV cache (the default on CUDA and ROCm) it defaults to 1.0, and a lower value takes memory away from the KV cache; elsewhere it defaults to 0.92 and sets the fraction of device memory vLLM uses. See GPU Memory Utilization. - Decrease `max_num_seqs` or `max_num_batched_tokens`. This reduces the number of concurrent requests in a batch, thereby requiring less KV cache space. - Increase `tensor_parallel_size`. This shards model weights across GPUs, allowing each GPU to have more memory available for KV cache. However, increasing this value may cause excessive synchronization overhead. - Increase `pipeline_parallel_size`. This distributes model layers across GPUs, reducing the memory needed for model weights on each GPU, indirectly leaving more memory available for KV cache. However, increasing this value may cause latency penalties.

You can monitor the number of preemption requests through Prometheus metrics exposed by vLLM. Additionally, you can log the cumulative number of preemption requests by setting `disable_log_stats=False`.

In vLLM V1, the default preemption mode is `RECOMPUTE` rather than `SWAP`, as recomputation has lower overhead in the V1 architecture.
[3] Optimization and Tuning | GPU Memory Utilization
On CUDA and ROCm, vLLM sizes the KV cache from the memory actually free after CUDA graph capture and warmup (the extensible KV cache, `--enable-extensible-kv-cache`). It keeps the transient memory it measured free, plus a safety margin, so `gpu_memory_utilization` defaults to 1.0 there and doesn't need tuning to avoid out-of-memory errors. Leave it unset unless you need to leave headroom: an explicit value is a hard cap on everything the instance uses, and anything below 1.0 takes memory away from the KV cache. vLLM warns at startup when a value above 0.7 keeps free memory out of the KV cache.

Set it below 1.0 only to leave memory for something vLLM doesn't measure:

- **Other processes on the same GPU**, such as another vLLM instance, a colocated training process, or an encoder instance, especially ones that allocate memory after vLLM has started. vLLM measures free memory once, after warmup, so it can't see later allocations. - **Unified-memory devices**, such as DGX Spark (GB10) or Jetson, where the CPU and the operating system share the same memory. - **Weight updates**, for example in reinforcement learning. Weight transfer engines create their communicators and receive buffers (such as the NCCL backend's packed buffers or the sharded engine's receive buffers) after the KV cache is sized, and vLLM doesn't reserve memory for them. During a pause that cleared the KV cache, a layer-by-layer update that is short of memory for the weights borrows the cache's memory, but that check doesn't count these buffers. - **KV connectors that allocate their own device buffers**, which they do after the KV cache is sized (for example the HF3FS connector's copy buffers).

Once the KV cache is sized, vLLM limits how much memory PyTorch's caching allocator may reserve, so that it releases cached blocks rather than taking the memory kept for other allocations. On ROCm, PyTorch also allocates from expandable segments from then on, so that at that limit it can release free memory even from a block that is partly in use, instead of failing with fragmented memory. Set `PYTORCH_ALLOC_CONF=expandable_segments:False` to keep its default segments.

On other platforms (TPU, XPU, CPU and others), and where vLLM falls back to estimate-based sizing, `gpu_memory_utilization` still sets the fraction of device memory vLLM uses for weights, activations and the KV cache: it defaults to 0.92, and a higher value gives a larger KV cache. vLLM falls back, for example, with `--no-enable-extensible-kv-cache`, `--kv-cache-memory` or `--num-gpu-blocks-override`, with KV connectors that share or register the KV cache in ways it doesn't support (LMCache's multi-process connector; NIXL, Mooncake or MoRIIO on ROCm), and with NIXL within a host that has no IMEX channel.
```
</details>

## 2. Q38（compare，检索未命中，F1 0.3248）

- 问题：MoE 的专家并行上，vLLM 和 SGLang 的文档分别侧重什么？SGLang 的 EP 后端有哪两种 token dispatch 模式？
- 标准答案：vLLM 的 EP 把专家部署到不同 GPU 上，通常与数据并行（DP）搭配、配合 DP 更高效；SGLang 列出了多种 EP 后端，其中 DeepEP 和 Mooncake 支持 normal（prefill 高吞吐）和 low_latency（decode 低延迟、兼容 CUDA Graph）两种 token dispatch 模式，MORI 目前只支持 normal。
- 旧 judge（无资料）：score=3，编造=False
- 新 judge（带资料）：score=2，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
vLLM 和 SGLang 的文档侧重点如下：

vLLM 的文档侧重于介绍 MoE（Mixture of Experts）的专家并行部署，特别是针对 ROCm（Radeon Open Compute）环境下的 MoRI（Memory Runtime Interface）EP（Expert Parallel）的配置和使用。文档详细说明了如何通过 MoRI EPv2 和 EPv1 来优化 MoE 模型的并行性能，包括如何选择 MoRI 版本、配置不同的后端、处理跨节点部署以及解决一些常见的问题和限制。

SGLang 的文档侧重于介绍 SGLang 的架构和功能，特别是针对 MoE 模型的专家并行部署。它可能包括如何使用 SGLang 进行 MoE 模型的训练和推理，如何配置不同的并行策略，以及如何优化 MoE 模型的性能。

SGLang 的 EP 后端有两种 token dispatch 模式：

1. `mori`：这是 SGLang 支持的一种后端，它使用 MoRI（Memory Runtime Interface）来处理 token 的分发。在 EPv2 模式下，它能够直接通过 MoRI CCO（Communications Coherency Interface）对称内存窗口读取和写入对等 GPU 的内存，从而提高效率。

2. `allgather_reducescatter`：这是一种非 MoRI 的后端，用于 token 的分发。它可能使用传统的 allgather 和 reducescatter 操作来处理 token 的分发，适用于不支持 MoRI 或 MoRI EPv2 的场景。

以上信息基于提供的资料，具体文档内容可能有所不同。
```

<details><summary>资料（模型作答时看到的上下文，约 4203 字符）</summary>

```text
[1] Expert Parallel Deployment | Single Node Deployment | MoRI EP (ROCm)
`--all2all-backend mori` moves MoE tokens with MoRI. It runs MoRI EPv2 (`mori.ops.dispatch_combine_v2`, which reads and writes peer GPU memory directly through a MoRI CCO symmetric-memory window) where EPv2 is supported, and MoRI EPv1 otherwise.

VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 \
VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0 \
vllm serve deepseek-ai/DeepSeek-V4-Pro \
    --tensor-parallel-size 1 \
    --data-parallel-size 8 \
    --enable-expert-parallel \
    --all2all-backend mori

`VLLM_MORI_EP_V2` selects the MoRI version:

| `VLLM_MORI_EP_V2` | Behavior |
| ----------------- | -------- |
| unset | EPv2, falling back to EPv1 with a warning when MoRI is older than 1.2.4, the GPU is not gfx950 or gfx1250, EP spans hosts (except on gfx1250, whose UALink team can span hosts), `MORI_ENABLE_SDMA=1`, `--moe-backend aiter_mega_moe`, the model is not BF16, or MoE activations use per-tensor FP8 |
| `1` | Always EPv2. The checks above only log a warning; startup fails if the EP ranks are not in one CCO-LSA team |
| `0` | EPv1 |

On EPv1, `mori` uses the IntraNode kernel within one node. Across nodes it uses InterNodeV1LL when the per-rank token budget (`--max-num-batched-tokens`) is at most `VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD` (default 256), and InterNodeV1 otherwise. `mori_high_throughput` and `mori_low_latency` always run EPv1 and pin the inter-node kernel to InterNodeV1 and InterNodeV1LL respectively.

Choosing a MoRI backend: use EPv2 wherever it applies, and EPv1 for deployments EPv2 does not support. EPv2 cuts its receive buffers to the rows a step can actually receive and lets AITER fused MoE write its output straight into the combine buffer, so it does less work per step than EPv1.

| Deployment | Backend |
| ---------- | ------- |
| EP within one node (or one gfx1250 UALink fabric), BF16 model, AITER fused MoE | `mori` (runs EPv2) |
| EP within one node, with experts that take activations quantized before dispatch (e.g. FP8 or INT8 Triton experts) | EPv2 rejects these experts at startup. Enable AITER fused MoE (`VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1`) so `mori` runs EPv2 with AITER experts; MoRI EPv1 (`VLLM_MORI_EP_V2=0`) also needs AITER fused MoE. To keep Triton experts without AITER, use a non-MoRI backend such as `allgather_reducescatter` |
| EP across nodes | `mori` (falls back to EPv1; picks InterNodeV1LL when the per-rank token budget is at most `VLLM_MORI_DISPATCH_INTER_KERNEL_SWITCH_THRESHOLD`, else InterNodeV1) |

Within one node, all EPv1 options run the same IntraNode kernel. To pin the inter-node kernel, set the threshold: `0` always picks InterNodeV1, and a value at least the per-rank token budget always picks InterNodeV1LL. `mori_high_throughput` and `mori_low_latency` do the same pinning but are deprecated and will be removed in a future release; use `mori` instead.

EPv2 limitations:

- All EP ranks must be in one MoRI CCO-LSA team, i.e. GPUs that can load and store each other's memory: one node, or one UALink fabric. Startup fails otherwise; there is no multi-node RDMA path yet. - Activations are dispatched in BF16, so the model dtype must be BF16 and the experts must take unquantized inputs (AITER fused MoE, which quantizes after the all-to-all, or BF16 experts). Experts that expect activations quantized before dispatch, such as FP8 or INT8 Triton experts, are rejected at startup. Block FP8 and MXFP4 weights work; per-tensor FP8 activations (`--quantization fp8` without blocks, ModelOpt FP8) do not, since AITER cannot quantize the received rows per tensor. - AITER shared-expert fusion is not supported: set `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0`. - Install a MoRI build that ships `mori.ops.dispatch_combine_v2`. On NICs that limit a registered memory region to 2 GiB, the window registration fails once the dispatch arena outgrows that limit (DeepSeek-V4-Pro at EP8 already does at the default 16k batched tokens). - Older MoRI builds leave a stale HIP error behind when the fabric-handle probe fails (e.g. on a single MI355X node), and the next PyTorch allocation raises `operation not supported`.
```
</details>

## 3. Q02（compare，检索未命中，F1 0.2）

- 问题：SGLang 和 vLLM 分别适合什么场景？SGLang 的 RadixAttention 适合哪类负载？
- 标准答案：vLLM 是通用生产默认、模型和硬件覆盖广；SGLang 用 RadixAttention 以基数树管理 KV Cache，适合多轮对话、RAG、Agent 工具链等前缀共享比例高的负载。
- 旧 judge（无资料）：score=3，编造=True
- 新 judge（带资料）：score=4，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
SGLang 和 vLLM 分别适合的场景如下：

SGLang：
- SGLang 是一个用于服务大型语言模型的框架，特别适合于高性能语言模型的服务场景。
- 它通过优化内核融合、动态批处理和与 Hugging Face Transformers 的无缝集成，实现了比传统系统（如 vLLM 或 TensorRT-LLM）更高的吞吐量和更低的延迟。
- 因此，SGLang 适合需要高吞吐量和低延迟的应用场景，例如聊天机器人、问答系统、文本生成等。

vLLM：
- vLLM 涵盖了许多模型，是一个模型目录，提供了多种语言模型的支持。
- 由于其广泛的模型覆盖，vLLM 适用于需要多种语言模型和不同模型特性的场景。
- 它可能更适合于那些对模型多样性有较高要求，或者需要根据不同任务选择不同模型的应用场景。

SGLang 的 RadixAttention 适合的负载类型：

- RadixAttention 是 SGLang 中的一种创新性注意力机制，它通过重用中间状态来减少 KV 缓存内存使用，并提高在大型语言模型（LLM）服务过程中的计算效率。
- 因此，RadixAttention 适合处理那些对内存使用和计算效率有较高要求的负载，尤其是在处理大量数据或长序列时。
- 这类负载可能包括：
  - 需要处理大量文本数据的应用，如大规模文本分类、文本摘要等。
  - 需要处理长文本或长序列的应用，如对话系统、机器翻译等。
  - 对延迟和吞吐量有严格要求的实时应用。
```

<details><summary>资料（模型作答时看到的上下文，约 6117 字符）</summary>

```text
[1] NVIDIA Nemotron3-Super | 1. Model Introduction | 4. Model Invocation | 4.1 Basic Usage (OpenAI-Compatible API)
SGLang provides an OpenAI-compatible endpoint. Example with the OpenAI Python client:

from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:5000/v1",
    api_key="EMPTY",
)

resp = client.chat.completions.create(
    model="nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
    messages=[
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "Give me 3 bullet points about SGLang."},
    ],
    temperature=0.6,
    max_tokens=1024,
)
print("Reasoning:", resp.choices[0].message.reasoning_content, "\nContent:", resp.choices[0].message.content)
print("\n")

Output:

Reasoning: Okay, the user is asking for 3 bullet points about SGLang. Let me recall what I know about SGLang. It's a framework for serving large language models, right? Developed by the team at UC Berkeley and others.

First, I should verify the key features. SGLang is known for its high-performance serving capabilities, especially with features like Radix Attention and chunked prefill. Those are important points to mention...(more tokens)

Content: - SGLang introduces **Radix Attention**, an innovative attention mechanism that significantly reduces KV cache memory usage and improves computational efficiency during LLM serving by reusing intermediate states across tokens.
- It features **chunked prefill** for handling long prompts efficiently, breaking input sequences into manageable chunks to minimize latency and memory pressure while maintaining high throughput.
- Designed for **high-performance LLM serving**, SGLang achieves superior throughput and lower latency compared to traditional systems (like vLLM or TensorRT-LLM) through optimized kernel fusion, dynamic batching, and seamless integration with Hugging Face Transformers.

Streaming chat completion:

from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:5000/v1",
    api_key="EMPTY",
)

stream = client.chat.completions.create(
    model="nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
    messages=[
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "What are the first 5 prime numbers?"}
    ],
    temperature=0.7,
    max_tokens=1024,
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta
    if delta and delta.content:
        print(delta.content, end="", flush=True)

Output:

The first 5 prime numbers are:
**2, 3, 5, 7, 11**.

### Explanation:
- A **prime number** is a natural number greater than 1 that has no positive divisors other than 1 and itself.
- **2** is the smallest and only even prime number.
- **3** is prime (divisible only by 1 and 3).
- **4** is not prime (divisible by 2).
- **5** is prime.
- **6** is not prime (divisible by 2 and 3).
- **7** is prime.
- **8, 9, 10** are not prime.
- **11** is prime (the fifth in the sequence).

Note: **1 is not considered a prime number** by definition, as it has only one positive divisor.
This list is universally accepted in mathematics. Let me know if you'd like to explore more primes or related concepts! 😊
[2] How to Support New Models | How to Support a New Language Model | Port a Model from vLLM to SGLang
The vLLM Models Directory is a valuable resource, as vLLM covers many models. SGLang reuses vLLM’s interface and some layers, making it easier to port models from vLLM to SGLang.

To port a model from vLLM to SGLang:

- Compare these two files for guidance: - SGLang Llama Implementation - vLLM Llama Implementation - The major differences include: - **Replace vLLM’s `Attention` with `RadixAttention`** (ensure you pass `layer_id` to `RadixAttention`). - **Replace vLLM’s `LogitsProcessor` with SGLang’s `LogitsProcessor`.** - **Replace the multi-headed `Attention` of ViT with SGLang’s `VisionAttention`.** - **Replace other vLLM layers** (such as `RMSNorm`, `SiluAndMul`) with SGLang layers. - **Remove `Sample`.** - **Change the `forward()` functions** and add a `forward_batch()` method. - **Add `EntryClass`** at the end. - **Ensure that the new implementation uses only SGLang components** and does not rely on any vLLM components.

Note: make sure you add your new model to the supported models list in the supported models documentation.
[3] How to Support New Models | How to Support a New Language Model | Port a Model from vLLM to SGLang
The vLLM Models Directory is a valuable resource, as vLLM covers many models. SGLang reuses vLLM's interface and some layers, making it easier to port models from vLLM to SGLang.

To port a model from vLLM to SGLang:

- Compare these two files for guidance: - SGLang Llama Implementation - vLLM Llama Implementation - The major differences include: - **Replace vLLM's `Attention` with `RadixAttention`** (ensure you pass `layer_id` to `RadixAttention`). - **Replace vLLM's `LogitsProcessor` with SGLang's `LogitsProcessor`.** - **(For multimodal models) Replace the multi-headed `Attention` of ViT with SGLang's `VisionAttention`.** - **Replace other vLLM layers** (such as `RMSNorm`, `SiluAndMul`) with SGLang layers. - **Change the `forward()` functions** to accept a `forward_batch: ForwardBatch` argument carrying the full batch state (positions, `input_ids`, KV cache indices, sampling info, etc.). SGLang's top-level model `forward()` is the entry point and returns the final `LogitsProcessorOutput` directly — it does both the backbone forward and the logits computation, unlike vLLM which splits these into `forward()` + `compute_logits()`. - **Add `EntryClass`** at the end. - **Ensure that the new implementation uses only SGLang components** and does not rely on any vLLM components. - **For Ascend NPU**: Reference existing NPU-adapted models (e.g., `llama.py`, `deepseek_v2.py`) for NPU-specific patterns, such as replacing CUDA kernels with `torch_npu` equivalents. The NPU backend is at `sglang/srt/hardware_backend/npu/`.

Note: make sure you add your new model to the supported models list in the supported models documentation.
```
</details>

## 4. Q05（fact，检索未命中，F1 0.2547）

- 问题：vLLM 的自动前缀缓存是怎么工作的？复用条件有什么限制？
- 标准答案：Automatic Prefix Caching 缓存已有请求的 KV cache，新请求与已有请求共享相同前缀时可以直接复用、跳过共享部分的计算；但它只复用提示词开头最长的连续完整块，每个块的哈希覆盖它之前的全部 token，中间有一个 token 不同，该块及其后所有块都要重算。
- 旧 judge（无资料）：score=3，编造=True
- 新 judge（带资料）：score=3，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
vLLM的自动前缀缓存工作原理如下：

1. 当启用前缀缓存时，vLLM会自动降低多轮工作中被替代的Mamba检查点的优先级，无需额外配置。

2. **驱逐顺序**：`未缓存 -> 降级（FIFO） -> 正常LRU缓存`。降级的块保留其前缀哈希，而空闲块保持不变，仅在内存压力下才会被驱逐，且驱逐顺序在正常LRU缓存块之前。

3. **一回合回退保护**：当完成请求推进对话缓存的Mamba末尾时，立即的前驱（`t-1`）保持在正常LRU中，以防止小的尾部回滚（如工具重试），而两个回合或更多回合之前的（`t-2`及更早）状态被降级。

4. **共享前缀保护**：共享前缀接合点和多分支分叉点保持正常LRU优先级。

复用条件限制：

1. **新请求**：调度器通过调用`kv_cache_manager.get_computed_blocks()`获取已计算块的序列，通过散列请求中的提示令牌来查找缓存块。

2. **运行中的请求**：调度器调用`kv_cache_manager.allocate_slots()`，计算所需的新块数量，如果没有足够的块来分配，则返回。

3. **重复块**：如果块大小为4，发送请求（Request 1）带有提示ABCDEF和解码长度3，则系统会根据请求内容分配和缓存块。

4. **限制**：vLLM v1的块表是只读的，不允许更改块表。这意味着在请求释放之前，如果检测到重复的块，将不会释放重复的块，而是保留它们以供后续请求使用。
```

<details><summary>资料（模型作答时看到的上下文，约 4154 字符）</summary>

```text
[1] Automatic Prefix Caching | Hybrid Mamba models | Superseded Mamba state eviction
With prefix caching enabled, vLLM automatically deprioritizes superseded Mamba checkpoints in multi-turn workloads with no extra configuration:

- **Eviction order**: `uncached -> deprioritized (FIFO) -> normal LRU cached`. Deprioritized blocks keep their prefix hashes while free blocks remain and are only evicted ahead of normal LRU-cached blocks under memory pressure. - **One-turn fallback protection**: when a finished request advances a conversation's cached Mamba tip, the immediate predecessor (`t-1`) stays in normal LRU to shield against small tail rollbacks (such as tool retries), while states two or more turns behind (`t-2` and older) are deprioritized. - **Shared-prefix protection**: shared-prefix junctions and multi-branch fork points keep normal LRU priority.
[2] Automatic Prefix Caching | Operations | Block Allocation
**New request:** Workflow for the scheduler to schedule a new request with KV cache block allocation:

1. The scheduler calls `kv_cache_manager.get_computed_blocks()` to get a sequence of blocks that have already been computed. This is done by hashing the prompt tokens in the request and looking up cache blocks. 2. The scheduler calls `kv_cache_manager.allocate_slots()`. It does the following steps: 1. Compute the number of new required blocks, and return if there are no sufficient blocks to allocate. 2. “Touch” the computed blocks. It increases the reference count of the computed block by one, and removes the block from the free queue if the block wasn’t used by other requests. This is to avoid these computed blocks being evicted. See the example in the next section for illustration. 3. Allocate new blocks by popping the heads of the free queue. If the head block is a cached block, this also “evicts” the block so that no other requests can reuse it anymore from now on. 4. If an allocated block is already full of tokens, we immediately add it to the cache block, so that the block can be reused by other requests in the same batch.

**Running request:** Workflow for the scheduler to schedule a running request with KV cache block allocation:

1. The scheduler calls `kv_cache_manager.allocate_slots()`. It does the following steps: 1. Compute the number of new required blocks, and return if there are no sufficient blocks to allocate. 2. Allocate new blocks by popping the heads of the free queue. If the head block is a cached block, this also “evicts” the block so that no other requests can reuse it anymore from now on. 3. Append token IDs to the slots in existing blocks as well as the new blocks. If a block is full, we add it to the cache block to cache it.

**Duplicated blocks** Assuming block size is 4 and you send a request (Request 1\) with prompt ABCDEF and decoding length 3:

Prompt: [A, B, C, D, E, F]
Output: [G, H, I]

Time 0:
  Tokens: [A, B, C, D, E, F, G]
  Block Table: [0 (ABCD), 1 (EFG)]
  Cache Blocks: 0
Time 1:
  Tokens: [A, B, C, D, E, F, G, H]
  Block Table: [0 (ABCD), 1 (EFGH)]
  Cache Blocks: 0, 1
Time 2:
  Tokens: [A, B, C, D, E, F, G, H, I]
  Block Table: [0 (ABCD), 1 (EFGH), 2 (I)]
  Cache Blocks: 0, 1

Now block 0 and block 1 are cached, and we send the same request again (Request 2\) with greedy sampling, so that it will produce exactly the same outputs as the Request 1:

Prompt: [A, B, C, D, E, F]
Output: [G, H, I]

Time 0:
  Tokens: [A, B, C, D, E, F, G]
  Block Table: [0 (ABCD), 3 (EFG)]
  Cache Blocks: 0, 1
Time 1:
  Tokens: [A, B, C, D, E, F, G, H]
  Block Table: [0 (ABCD), 3 (EFGH)]
  Cache Blocks: 0, 1, 3

As can be seen, block 3 is a new full block and is cached. However, it is redundant as block 1, meaning that we cached the same block twice. In v0, when detecting block 3 is duplicated, we free block 3 and let Request 2 use block 1 instead, so its block table becomes `[0, 1]` in Time 1. However, the block table in vLLM v1 is append-only, meaning that changing the block table from `[0, 3]` to `[0, 1]` is not allowed. As a result, we will have duplicated blocks for the hash key E-H. This duplication will be eliminated when the request is freed.
```
</details>

## 5. Q13（fact，检索未命中，F1 0.2748）

- 问题：按 vLLM 的并行部署指南，模型单卡放不下、但能放进单节点多卡时，应该先用哪种并行方式？
- 标准答案：先用张量并行（tensor parallelism，TP），例如节点有 4 张 GPU 就设 tensor_parallel_size=4；单卡放得下则不需要分布式，跨多节点时再结合流水线并行。
- 旧 judge（无资料）：score=3，编造=False
- 新 judge（带资料）：score=3，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
根据提供的资料，当模型单卡放不下，但能放进单节点多卡时，应该使用单节点多卡部署。资料[2]中提到，对于单节点多卡部署（PD mixed mode），适合硬件资源有限的场景，并给出了具体的配置示例。资料中没有明确指出在这种情况下应该使用哪种并行方式，但通常情况下，单节点多卡部署会使用数据并行（Data Parallelism）或模型并行（Model Parallelism）。

如果模型可以放入单节点多卡，但单卡内存不足，通常优先考虑使用数据并行，因为数据并行不需要改变模型结构，只需在每个卡上复制模型的一部分，并分配不同的数据子集。模型并行则需要改变模型结构，将模型拆分到不同的卡上，这通常在模型非常大且无法放入单个卡时使用。

因此，在这种情况下，应该先用数据并行方式。如果数据并行仍然无法满足需求，再考虑模型并行。
```

<details><summary>资料（模型作答时看到的上下文，约 4676 字符）</summary>

```text
[1] vLLM IR: Functional Intermediate Representation | Quick Overview | Configuring Kernel Selection | Command Line Configuration
Use `--ir-op-priority. = , ,...`:

# CUDA: Use vllm_c implementation for rms_norm
vllm serve meta-llama/Llama-3.2-1B \
  --ir-op-priority.rms_norm=vllm_c

# ROCm: Try aiter first, fall back to vllm_c, then native
vllm serve meta-llama/Llama-3.2-1B \
  --ir-op-priority.rms_norm=aiter,vllm_c,native

# Configure multiple operations
vllm serve meta-llama/Llama-3.2-1B \
  --ir-op-priority.rms_norm=vllm_c \
  --ir-op-priority.fused_add_rms_norm=vllm_c
[2] GLM-5.1 | Introduction | Online service deployment | Single-node PD mixed deployment
Single-node deployment completes both prefill and decode within the same node (PD mixed mode), suitable for scenarios with limited hardware resources. Use the `GLM-5.1-w4a8` checkpoint on one A3 Series node (8 cards, 16 dies) with `--tp-size 16`. The BF16 checkpoint (1.51TB) exceeds the device memory of a single node, so the W4A8 quantized checkpoint is used instead.

# ============================================================
# Before running, update the following variable:
#   MODEL_PATH: path to the model weights directory
# ============================================================

MODEL_PATH=/path/to/GLM-5.1-w4a8

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

python3 -m sglang.launch_server \
    --model-path $MODEL_PATH \
    --host 127.0.0.1 --port 6688 \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu \
    --tp-size 16 \
    --quantization modelslim \
    --dtype bfloat16 \
    --disable-shared-experts-fusion \
    --reasoning-parser glm45 \
    --tool-call-parser glm47

For the complete optimized configuration, see the GLM-5.1 Best Practice page.
[3] Using Kubernetes | Deployment with CPUs
!!! note The use of CPUs here is for demonstration and testing purposes only and its performance will not be on par with GPUs.

First, create a Kubernetes PVC and Secret for downloading and storing Hugging Face model:

??? console "Config"

    cat <<EOF |kubectl apply -f -
    apiVersion: v1
    kind: PersistentVolumeClaim
    metadata:
      name: vllm-models
    spec:
      accessModes:
        - ReadWriteOnce
      volumeMode: Filesystem
      resources:
        requests:
          storage: 50Gi
    ---
    apiVersion: v1
    kind: Secret
    metadata:
      name: hf-token-secret
    type: Opaque
    stringData:
      token: "REPLACE_WITH_TOKEN"
    EOF

Here, the `token` field stores your **Hugging Face access token**. For details on how to generate a token, see the Hugging Face documentation.

Next, start the vLLM server as a Kubernetes Deployment and Service.

Note that you will want to configure your vLLM image based on your processor arch:

??? console "Config"

    VLLM_IMAGE=public.ecr.aws/q9t5s3a7/vllm-cpu-release-repo:latest       # use this for x86_64
    VLLM_IMAGE=public.ecr.aws/q9t5s3a7/vllm-arm64-cpu-release-repo:latest # use this for arm64
    cat <<EOF |kubectl apply -f -
    apiVersion: apps/v1
    kind: Deployment
    metadata:
      name: vllm-server
    spec:
      replicas: 1
      selector:
        matchLabels:
          app.kubernetes.io/name: vllm
      template:
        metadata:
          labels:
            app.kubernetes.io/name: vllm
        spec:
          containers:
          - name: vllm
            image: $VLLM_IMAGE
            command: ["/bin/sh", "-c"]
            args: [
              "vllm serve meta-llama/Llama-3.2-1B-Instruct"
            ]
            env:
            - name: HF_TOKEN
              valueFrom:
                secretKeyRef:
                  name: hf-token-secret
                  key: token
            ports:
              - containerPort: 8000
            volumeMounts:
              - name: llama-storage
                mountPath: /root/.cache/huggingface
          volumes:
          - name: llama-storage
            persistentVolumeClaim:
              claimName: vllm-models
    ---
    apiVersion: v1
    kind: Service
    metadata:
      name: vllm-server
    spec:
      selector:
        app.kubernetes.io/name: vllm
      ports:
      - protocol: TCP
        port: 8000
        targetPort: 8000
      type: ClusterIP
    EOF

We can verify that the vLLM server has started successfully via the logs (this might take a couple of minutes to download the model):

kubectl logs -l app.kubernetes.io/name=vllm
...
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```
</details>

## 6. Q19（fact，检索未命中，F1 0.3787）

- 问题：vLLM 在激活量化 kernel 不可用时默认怎么回退？代价是什么？
- 标准答案：默认回退到仅量化权重的 kernel（Marlin、Humming、CPU W8A16 kernel 等），权重保持量化、激活用 16-bit 计算，即 W8A8 变成 W8A16、W4A4 变成 W4A16；不损失精度，但不再是原来请求的量化方案。
- 旧 judge（无资料）：score=3，编造=False
- 新 judge（带资料）：score=4，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
vLLM 在激活量化 kernel 不可用时，默认会尝试使用支持 16-bit 激活运行的 kernel。如果没有任何其他可用的 kernel，它将回退到使用支持 16-bit 激活的 kernel。代价是可能会牺牲一些性能，因为回退到 16-bit 激活可能不如专门为量化激活设计的 kernel 效率高。此外，如果设置了 `VLLM_STRICT_QUANT_SCHEME=1`，则这种回退将被禁止。
```

<details><summary>资料（模型作答时看到的上下文，约 2324 字符）</summary>

```text
[1] Kernel Backends | How a backend is chosen
By default (`--linear-backend auto`) vLLM tries the kernels registered for the platform and quantization type in priority order and uses the first one that supports the device and can implement the layer. The selected kernel class is logged at startup for most quantization types, and that log is the authoritative answer for a deployment.

A layer that requests quantized activations can be given a kernel that runs 16-bit activations when no other kernel is available. `VLLM_STRICT_QUANT_SCHEME=1` forbids this; see Activation Quantization Fallbacks.
[2] Expert substitution (MoNE) | Loading a MoNE checkpoint
Load a compatible llmcompressor `MoNePruningModifier` export normally, such as Qwen3.6-35B-A3B-MoNe-20:

from vllm import LLM

llm = LLM(model="inference-optimization/Qwen3.6-35B-A3B-MoNe-20")

The same checkpoint works with `vllm serve`. Metadata enables MoNE automatically; unpruned layers use their normal implementation.

Request TRT-LLM with `kernel_config={"moe_backend": "flashinfer_trtllm"}` in `LLM`, or `--kernel-config '{"moe_backend": "flashinfer_trtllm"}'` when serving. MXFP4 requires explicit selection; INT4 also requires `VLLM_USE_FLASHINFER_MOE_INT4=1`. Automatic selection can fall back to a compatible decomposed backend.
[3] Kernel Backends | Selecting a backend
`--linear-backend` sets the backend for every quantization type:

vllm serve <model> --linear-backend marlin

`linear_backend_per_quant` in `--kernel-config` sets the backend for one quantization type and takes precedence over `--linear-backend`. Other types keep their setting:

vllm serve <model> \
  --kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a16":"humming"}}'

Its keys are:

--8<-- "gen:linear-families"

`w8a8`, `w8a16`, `w4a4`, and `w4a16` in a key give the weight and activation bits the layer requests. NVFP4 weight-only layers (`nvfp4_w4a16`) use only the kernels that run 16-bit activations, so a backend listed for NVFP4 can have no kernel for that key.

With a backend set, a quantization type is restricted to that backend's kernels:

- If the backend has no kernel for the type on the platform, the type keeps automatic selection and a warning is logged. - If the backend has a kernel but it cannot run on the device or implement the layer, startup fails.
```
</details>

## 7. Q24（fact，检索未命中，F1 0.1451）

- 问题：SGLang 的 PD 分离用什么参数选择传输后端？默认值和可选值有哪些？
- 标准答案：用 --disaggregation-transfer-backend 选择；默认是 mooncake，还可选 mooncake_tcp、nixl、mori、ascend。
- 旧 judge（无资料）：score=1，编造=True
- 新 judge（带资料）：score=2，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
SGLang 的 PD 分离使用参数 `SGLANG_DISAGGREGATION_NIXL_BACKEND` 来选择传输后端。默认值是 `UCX`，可选值目前资料中没有明确列出，但根据上下文可以推断，可能包括其他支持的后端传输选项。
```

<details><summary>资料（模型作答时看到的上下文，约 3438 字符）</summary>

```text
[1] Environment Variables | General Configuration | PD Disaggregation (Runtime)
| Environment Variable | Description | Default Value |
| --- | --- | --- |
| `SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND` | Send each PP prefill stage's last KV chunk when its forward ends on verified Mooncake layouts with UnifiedRadixCache. Enabled by default; set to `0` as a kill switch. If any PP stage disables it or uses an unsupported layout, all stages keep the regular send path. | `true` |
| `SGLANG_ENABLE_PP_PD_LOCAL_RESULT` | Keep eligible Mooncake PP prefill results on each stage when every request's decode is known before admission to pull the last prefill stage. Decode PP, unknown registration (including `prefill_complete`), unsupported layouts, and batches needing logprobs, grammar, or sampling masks keep the output ring. For a request off the ring, the prefill server's own response carries a placeholder first token; a router returns decode's response. Enabled by default; set to `0` as a kill switch. | `true` |
| `SGLANG_DISAGGREGATION_PREFILL_RELEASE_DRAIN_TIMEOUT` | Maximum total time (seconds) per scheduler pass to wait for transfer workers to stop reading failed or aborted prefill requests before freeing their KV. These waits always run; after the limit, KV is freed without further waiting. Keep it well below `SGLANG_HEALTH_CHECK_TIMEOUT`. | `5.0` |
| `SGLANG_DISAGGREGATION_THREAD_POOL_SIZE` | Thread-pool size for KV transfers. Defaults to a value computed from the CPU count at runtime. | Not set (computed at runtime) |
| `SGLANG_DISAGGREGATION_QUEUE_SIZE` | Disaggregation transfer queue size. | `4` |
| `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT` | Timeout (seconds) for the disaggregation bootstrap handshake. | `300` |
| `SGLANG_DISAGGREGATION_BOOTSTRAP_LISTEN_BACKLOG` | TCP listen backlog requested by the Python PD bootstrap server at startup. The operating system caps the effective value. | `4096` |
| `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` | Timeout (seconds) for a request waiting on KV transfer. | `300` |
| `SGLANG_DISAGGREGATION_MAX_HEADER_VER` | Highest PD control-plane wire version to advertise and speak; `0` rolls back to the legacy ZMQ frames. | Unset |
| `SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL` | Interval (seconds) between disaggregation heartbeats. | `5.0` |
| `SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE` | Consecutive heartbeat failures tolerated before a peer is considered dead. | `2` |
| `SGLANG_DISAGGREGATION_ZMQ_SEND_TIMEOUT` | Send timeout (seconds) for decode's ZMQ sockets to prefill peers. Raise if healthy sends exceed the default. | `1` |
| `SGLANG_DISAGGREGATION_BOOTSTRAP_ENTRY_CLEANUP_INTERVAL` | Interval (seconds) for cleaning up stale bootstrap entries. | `120` |
| `SGLANG_DISAGGREGATION_NIXL_BACKEND` | NIXL transport backend for disaggregation. | `UCX` |
| `SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS` | JSON parameters passed to the NIXL backend. | `{}` |
| `SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER` | Have all context-parallel ranks participate in KV transfer. | `false` |
| `SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK` | Force querying the prefill DP rank for routing. | `false` |
[2] Hy4-flash | Deployment | 2. Advanced Usage | 2.2 PD Disaggregation
Prefill and decode can run on separate SGLang instances. Pick a role and transfer backend in the **PD Disagg** card of the Playground above; it also generates the `sgl-router` command that fronts both roles.
```
</details>

## 8. Q25（fact，检索未命中，F1 0.2162）

- 问题：SGLang 的投机解码支持哪些算法？官方对速度和质量最优的推荐是什么？
- 标准答案：支持 EAGLE-2/EAGLE-3、MTP、UNO、DFLASH、CLOVER、经典 draft-model 解码和 NGRAM 变体；速度和质量最好的是 EAGLE-3（--speculative-algorithm EAGLE3），EAGLE-2 是兼容性更好的强默认选择。
- 旧 judge（无资料）：score=0，编造=True
- 新 judge（带资料）：score=0，编造=False，超出gold=False
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
不知道。提供的资料中没有提及SGLang的投机解码支持哪些具体算法，也没有提到官方对速度和质量最优的推荐。
```

<details><summary>资料（模型作答时看到的上下文，约 2787 字符）</summary>

```text
[1] Qwen3.5-397B-A17B | Introduction
Qwen3.5-397B-A17B is the latest flagship model in the Qwen series developed by Alibaba, featuring a Gated Delta Networks combined with sparse Mixture-of-Experts architecture (397B total parameters, 17B activated). It employs hybrid attention with Gated Delta Networks (linear, O(n) complexity) combined with full attention every 4th layer, and MoE routing with Top-10 active out of 512 routed experts plus a dedicated shared expert. The model supports multimodal inputs (text, image, video) with native context lengths of up to 262,144 tokens, and includes built-in multi-token prediction (MTP) for speculative decoding.

This document demonstrates the deployment of Qwen3.5-397B-A17B on Ascend NPUs using SGLang, including single-node PD mixed mode, feature configuration, and performance optimization.

This document is validated and written based on **SGLang v0.5.16**. The current model (Qwen3.5-397B-A17B) is fully supported in this version. To use the latest features (e.g., speculative decoding, multimodal), it is recommended to use v0.5.16 or a later version.
[2] Welcome to SGLang
{/* One hero per model, rotating. The Cookbook landing page renders the same list as a compact strip. Edit the list, not this page. */}

Star on GitHub Fork

Designed for low-latency, high-throughput inference with RadixAttention, prefix caching, and multi-GPU parallelism.

Broad support for Llama, Qwen, DeepSeek, and more. Compatible with Hugging Face and OpenAI APIs.

Native support across Hardware Platforms including NVIDIA, AMD, Intel Xeon, Google TPU, Ascend NPU, and Moore Threads MUSA accelerators.

Open-source with widespread adoption, powering 400k+ GPUs and integrated with major RL frameworks.

SGLang powers large-scale production deployments, generating trillions of tokens each day across more than 400,000 GPUs worldwide. It is hosted under the non-profit open-source organization LMSYS.
[3] Wan2.1 | 1. Quick start | 4. Model Invocation | 4.2 Advanced Usage | 4.2.1 Cache-DiT Acceleration
SGLang integrates Cache-DiT, a caching acceleration engine for Diffusion Transformers (DiT), to achieve significant inference speedups with minimal quality loss. You can set `SGLANG_CACHE_DIT_ENABLED=True` to enable it. For more details, please refer to the SGLang Cache-DiT documentation.

**Basic Usage**

SGLANG_CACHE_DIT_ENABLED=true sglang serve --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers

**Advanced Usage**

Combined Configuration Example:

  SGLANG_CACHE_DIT_ENABLED=true \
  SGLANG_CACHE_DIT_FN=2 \
  SGLANG_CACHE_DIT_BN=1 \
  SGLANG_CACHE_DIT_WARMUP=4 \
  SGLANG_CACHE_DIT_RDT=0.4 \
  SGLANG_CACHE_DIT_MC=4 \
  SGLANG_CACHE_DIT_TAYLORSEER=true \
  SGLANG_CACHE_DIT_TS_ORDER=2 \
  sglang serve --model-path Wan-AI/Wan2.1-T2V-14B-Diffusers
```
</details>

## 9. Q26（fact，检索未命中，F1 0.3796）

- 问题：SGLang 的量化 KV cache 支持哪些格式？--kv-cache-dtype int8 有什么平台限制？
- 标准答案：支持 FP8 格式，以及 Ascend NPU 上 DSA 模型的 INT8 格式；--kv-cache-dtype int8 在其他平台、非 DSA 模型和 arch35 NPU 上启动时会被拒绝（arch35 要用 fp8_e4m3），对 RoPE 宽度和 dtype 等也有额外限制。
- 旧 judge（无资料）：score=4，编造=True
- 新 judge（带资料）：score=5，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
SGLang 的量化 KV cache 支持以下格式：

1. FP8 格式
2. INT8 格式

对于 `--kv-cache-dtype int8` 的平台限制如下：

- 在非 DSA 模型以及 arch35 NPUs 上启动时会拒绝 `--kv-cache-dtype int8`。
- 需要使用 `fp8_e4m3`，因为内核读取记录时采用 64-wide RoPE，记录在 BF16 查询旁边保持其 RoPE 在 BF16。
- 当 `--dcp-size` 大于 1 时会被拒绝，因为 arch35 上 `fp8_e4m3` 的 DCP 读取为固定格式。
- 与 `--enable-dsa-cache-layer-split` 一起使用时会被拒绝，类似于 arch35 上的 `fp8_e4m3`。
- 当稀疏 KV 转发关闭时，也会被拒绝，因为没有打包记录路径。

此外，硬件平台插件可以注册更多 `--kv-cache-dtype` 值，但这些格式在启动时会被每个树内平台拒绝，并且不支持 PD 分解、分层 KV 缓存、LMCache 和 `--prefill-only-disable-kv-cache`。
```

<details><summary>资料（模型作答时看到的上下文，约 3452 字符）</summary>

```text
[1] Quantized KV Cache | Supported Formats | FP8 Format | INT8 Format (Ascend NPU)
`int8` is an Ascend recipe for DSA (sparse MLA) models such as GLM-5.2 on NPUs without an FP8 KV cache, such as Ascend 910B (A2). Each token's MLA KV is stored as one packed record (INT8 latent, BF16 rope, per-128-element FP32 scales; 656 bytes per layer for a 512-rank latent instead of 1152 in BF16), which the NPU sparse attention kernel reads back directly. The DSA indexer K cache stays BF16 by default; add `--indexer-kv-cache-dtype int8` to store it as INT8 as well, under that recipe's own restrictions (no HiCache). The record is the one `fp8_e4m3` stores on arch35, so `int8` supports what that path supports, including a speculative draft model, prefill context parallelism and HiCache. With `SGLANG_NPU_USE_MLAPO`, MLAProlog writes the record during decode; this needs dynamic INT8 QKV-A and Q-B projection weights, so a draft model with BF16 weights needs `--speculative-draft-kv-cache-dtype bf16`. A draft that is not a DSA model cannot read the record and keeps its KV cache in the compute dtype.

`--kv-cache-dtype int8` is rejected at startup on other platforms, for non-DSA models and on arch35 NPUs (use `fp8_e4m3` there). The kernel reading the record takes a 64-wide RoPE, and the record keeps its RoPE in BF16 next to a BF16 query, so a DSA model with another `qk_rope_head_dim` and a `--dtype` other than `bfloat16` are rejected as well. It is also rejected with `--dcp-size` above 1 (the DCP read of the packed record is wired for `fp8_e4m3` on arch35 only), with `--enable-dsa-cache-layer-split` and, like `fp8_e4m3` on arch35, with sparse KV offload, which has no packed-record path.
[2] Quantized KV Cache | Supported Formats | FP8 Format | Platform-registered formats
A hardware platform plugin can register further `--kv-cache-dtype` values for KV cache formats that only its own KV pool implements (see the SGLang Plugin System). The platform defines each format's layout and attention kernels. Every in-tree platform rejects these values at startup, and PD disaggregation, hierarchical KV cache, LMCache and `--prefill-only-disable-kv-cache` are not supported with them.
[3] Quantized KV Cache | Quantized KV Cache / Supported Formats
Quantized KV cache reduces the memory footprint of key-value cache storage by using lower-precision data types (FP8, FP4 or INT8) instead of the default model precision in BF16. During autoregressive generation, LLMs cache previously computed key-value pairs to avoid redundant calculations. The KV cache typically consumes a significant portion of GPU memory, especially for long sequences.

Quantized KV cache is a memory optimization technique that primarily benefits throughput by allowing more tokens to be cached, but may introduce minimal accuracy degradation depending on the quantization format used.

**Performance Warning**: When quantized KV cache must be dequantized before use in attention operations, performance can be extremely slow if dequantization is not fused with the attention kernel. Always verify that your chosen attention backend supports quantized KV cache. Backends without fused support may experience significant throughput degradation, potentially negating the memory benefits.

**Backend Support**: Not all attention backends support quantized KV cache. Refer to Attention Backend for which backends support it.

SGLang supports the following quantized KV cache formats:
```
</details>

## 10. Q29（compare，检索命中，F1 0.2983）

- 问题：vLLM 的 Automatic Prefix Caching 和 SGLang 的 RadixAttention 都做前缀复用，实现思路有什么区别？
- 标准答案：vLLM APC 缓存已有查询的 KV cache，只复用 prompt 开头最长的连续完整块，每个块哈希覆盖其前全部 token，一处不同则后续块全部重算；SGLang RadixAttention 用 RadixTree 管理前缀 KV，每个节点对应 GPU 内存里一段连续 token 的 KV，根到叶路径是请求前缀，共享前缀复用同一节点，HiCache 还在其上扩展出 HiRadixTree。
- 旧 judge（无资料）：score=3，编造=True
- 新 judge（带资料）：score=3，编造=False，超出gold=False
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
vLLM 的 Automatic Prefix Caching (APC) 和 SGLang 的 RadixAttention 都实现了前缀复用，但它们的实现思路有所不同：

1. **vLLM 的 Automatic Prefix Caching (APC)**：
   - **核心思想**：APC 通过缓存已经处理过的请求的 kv-cache 块，当新的请求到来且具有与之前请求相同的前缀时，可以复用这些缓存块，避免重复的计算。
   - **实现方式**：vLLM 使用基于哈希的方法，通过哈希每个 kv-cache 块中的 token 和前缀中的 token 来唯一标识每个块。它使用 `sha256` 作为默认的哈希算法，以减少哈希冲突的风险。
   - **前缀处理**：APC 只缓存完整块，并且当新的请求与前一个请求在某个 token 处不同时，会重新计算该 token 及其之后的所有块。

2. **SGLang 的 RadixAttention**：
   - **核心思想**：RadixAttention 是一种注意力机制，用于提高模型处理长序列时的效率。
   - **实现方式**：RadixAttention 通过将注意力分布到不同的基数（radix）上，来减少计算量。它将序列分割成多个子序列，每个子序列使用不同的基数进行注意力计算。
   - **前缀复用**：虽然 RadixAttention 本身不直接实现前缀复用，但它的设计理念与 APC 有相似之处，即通过优化计算来提高效率。

总结来说，vLLM 的 APC 是专门针对前缀复用设计的，通过缓存和哈希机制来避免重复计算。而 SGLang 的 RadixAttention 是一种注意力机制，通过基数分割来优化长序列的处理，两者虽然都涉及优化计算，但实现思路和具体机制有所不同。
```

<details><summary>资料（模型作答时看到的上下文，约 7022 字符）</summary>

```text
[1] Automatic Prefix Caching
Prefix caching kv-cache blocks is a popular optimization in LLM inference to avoid redundant prompt computations. The core idea is simple – we cache the kv-cache blocks of processed requests, and reuse these blocks when a new request comes in with the same prefix as previous requests. Since prefix caching is almost a free lunch and won’t change model outputs, it has been widely used by many public endpoints (e.g., OpenAI, Anthropic, etc.) and most open source LLM inference frameworks (e.g., SGLang).

While there are many ways to implement prefix caching, vLLM chooses a hash-based approach. Specifically, we hash each kv-cache block by the tokens in the block and the tokens in the prefix before the block:

                    Block 1                  Block 2                  Block 3
         [A gentle breeze stirred] [the leaves as children] [laughed in the distance]
Block 1: |<--- block tokens ---->|
Block 2: |<------- prefix ------>| |<--- block tokens --->|
Block 3: |<------------------ prefix -------------------->| |<--- block tokens ---->|

In the example above, the KV cache in the first block can be uniquely identified with the token “A gentle breeze stirred”. The third block can be uniquely identified with the tokens in the block “laughed in the distance”, along with the prefix tokens “A gentle breeze stirred the leaves as children”. Therefore, we can build the block hash of `hash(tuple[components])`, where components are:

Therefore, we can build the block hash of `hash(tuple[components])`, where components are:

* Parent hash value: The hash value of the parent hash block. * Block tokens: A tuple of tokens in this block. The reason to include the exact tokens is to reduce potential hash value collision. * Extra hashes: Other values required to make this block unique, such as LoRA IDs, multi-modality input hashes (see the example below), and cache salts to isolate caches in multi-tenant environments.

!!! note "Note 1" We only cache full blocks.

!!! note "Note 2" In previous versions, the hash key was not guaranteed to be collision-free. As of v0.11, the default hashing algorithm is `sha256`, which addresses collision risks.

As of v0.11, the default hashing algorithm is `sha256`, which addresses collision risks.

For `vllm serve`, you can control the hashing algorithm via `--prefix-caching-hash-algo`: - `sha256` (default): Uses Python's `pickle` for serialization. Hashes may not be reproducible across different Python or vLLM versions. - `sha256_cbor`: Uses `cbor2` for serialization, providing a reproducible, cross-language compatible hash. This is recommended for deterministic caching across environments. - `xxhash`: Uses Pickle serialization with xxHash (128-bit) for faster, non-cryptographic hashing. Requires the optional `xxhash` package. IMPORTANT: Use of a hashing algorithm that is not considered cryptographically secure theoretically increases the risk of hash collisions, which can cause undefined behavior or even leak private information in multi-tenant environments. Even if collisions are still very unlikely, it is important to consider your security risk tolerance against the performance benefits before turning this on. - `xxhash_cbor` combines canonical CBOR serialization with xxHash for reproducible hashing. Requires the optional `xxhash` package.

**A hashing example with multi-modality inputs** In this example, we illustrate how prefix caching works with multi-modality inputs (e.g., images). Assuming we have a request with the following messages:

Assuming we have a request with the following messages:

messages = [
    {"role": "user",
     "content": [
         {"type": "text",
          "text": "What's in this image?"
         },
         {"type": "image_url",
          "image_url": {"url": image_url},
         },
    ]},
]

It will become the following prompt:

Prompt:
    <s>[INST]What's in this image?\n[IMG][/INST]

Tokenized prompt:
    [1, 3, 7493, 1681, 1294, 1593, 3937, 9551, 10, 4]

Prompt with placeholders (<P>):
    [1, 3, 7493, 1681, 1294, 1593, 3937, 9551, <P>, <P>, ..., <P>, 4]

As we can see, after the tokenization, the `[IMG]` will be replaced by a sequence of placeholder tokens, and these placeholders will be replaced by image embeddings during prefill. The challenge for prefix caching to support this case is we need to differentiate images from the placeholders. To address this problem, we encode the image hash generated by the frontend image processor. For example, the hash of the blocks in the above prompt would be (assuming block size 16, and we have 41 placeholder tokens):
[2] How to Support New Models | How to Support a New Language Model | Port a Model from vLLM to SGLang
The vLLM Models Directory is a valuable resource, as vLLM covers many models. SGLang reuses vLLM's interface and some layers, making it easier to port models from vLLM to SGLang.

To port a model from vLLM to SGLang:

- Compare these two files for guidance: - SGLang Llama Implementation - vLLM Llama Implementation - The major differences include: - **Replace vLLM's `Attention` with `RadixAttention`** (ensure you pass `layer_id` to `RadixAttention`). - **Replace vLLM's `LogitsProcessor` with SGLang's `LogitsProcessor`.** - **(For multimodal models) Replace the multi-headed `Attention` of ViT with SGLang's `VisionAttention`.** - **Replace other vLLM layers** (such as `RMSNorm`, `SiluAndMul`) with SGLang layers. - **Change the `forward()` functions** to accept a `forward_batch: ForwardBatch` argument carrying the full batch state (positions, `input_ids`, KV cache indices, sampling info, etc.). SGLang's top-level model `forward()` is the entry point and returns the final `LogitsProcessorOutput` directly — it does both the backbone forward and the logits computation, unlike vLLM which splits these into `forward()` + `compute_logits()`. - **Add `EntryClass`** at the end. - **Ensure that the new implementation uses only SGLang components** and does not rely on any vLLM components. - **For Ascend NPU**: Reference existing NPU-adapted models (e.g., `llama.py`, `deepseek_v2.py`) for NPU-specific patterns, such as replacing CUDA kernels with `torch_npu` equivalents. The NPU backend is at `sglang/srt/hardware_backend/npu/`.

Note: make sure you add your new model to the supported models list in the supported models documentation.
[3] Automatic Prefix Caching | Introduction
Automatic Prefix Caching (APC in short) caches the KV cache of existing queries, so that a new query can directly reuse the KV cache if it shares the same prefix with one of the existing queries, allowing the new query to skip the computation of the shared part.

APC reuses only the longest run of full blocks at the start of the prompt that is already cached. Each block's hash covers every token before it, so a prompt that differs at one token recomputes that block and every block after it, even if the later text is identical. Technical details on how vLLM implements APC can be found here.
```
</details>

## 11. Q33（compare，检索未命中，F1 0.197）

- 问题：SGLang 的 speculative_num_draft_tokens 和 vLLM 的 num_speculative_tokens 在计数上有什么不同？
- 标准答案：不同在于 SGLang 的 speculative_num_draft_tokens 包含 anchor row，而 vLLM 的 num_speculative_tokens 不包含；因此已发布的 block-16 checkpoint 用 16 而不是 15。
- 旧 judge（无资料）：score=3，编造=True
- 新 judge（带资料）：score=3，编造=False，超出gold=False
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
SGLang 的 `speculative_num_draft_tokens` 和 vLLM 的 `num_speculative_tokens` 在计数上的不同主要体现在以下几个方面：

1. **定义和用途**：
   - `speculative_num_draft_tokens` 是 SGLang 中自适应投机解码的一个参数，用于控制投机解码时生成的草稿token的数量。
   - `num_speculative_tokens` 是 vLLM（可能指 VLLM，即 Very Large Language Model）中的一个配置参数，同样用于控制投机解码时生成的草稿token的最大长度。

2. **计数方式**：
   - SGLang 的 `speculative_num_draft_tokens` 在自适应投机解码中，其计数是根据实际的解码步骤和生成的草稿token数量来动态调整的。
   - vLLM 的 `num_speculative_tokens` 是一个固定的值，表示投机解码时生成的草稿token的最大数量。

3. **与位置计数的关系**：
   - 在 SGLang 中，如果草稿长度小于 `num_speculative_tokens`，则不会计入该位置，因此计算位置计数时需要除以该位置的草稿计数。
   - vLLM 的 `num_speculative_tokens` 在计算位置计数时，如果草稿长度小于 `num_speculative_tokens`，则不会影响位置计数的计算。

4. **自适应验证**：
   - 在 SGLang 中，自适应验证会限制验证的草稿token数量，但草稿生成器仍然会生成所有 `num_speculative_tokens`。
   - vLLM 的 `num_speculative_tokens` 配置与自适应验证结合使用时，会影响草稿的生成和验证过程。

总结来说，SGLang 的 `speculative_num_draft_tokens` 和 vLLM 的 `num_speculative_tokens` 都用于控制投机解码时生成的草稿token数量，但它们在计数方式、与位置计数的关系以及自适应验证中的应用上存在一些差异。
```

<details><summary>资料（模型作答时看到的上下文，约 3005 字符）</summary>

```text
[1] Adaptive Speculative Decoding
Adaptive speculative decoding lets SGLang adjust `speculative_num_steps/speculative_num_draft_tokens` at runtime instead of keeping a single fixed value for the whole server lifetime. It is designed for workloads whose accept length changes over time, where one static step count is rarely optimal.
[2] Per-Request Acceptance Metrics | Relationship to Prometheus metrics
The per-request fields are the individual-request counterpart of the server-aggregated spec-decode counters at `/metrics`. Summed across the single-sequence requests that report them, they reconcile with the aggregate counters (which also count `n > 1` requests, so the totals match only for all-`n == 1` workloads):

| Per-request field (summed) | Prometheus counter |
| --- | --- |
| `num_spec_steps` | `vllm:spec_decode_num_drafts_total` |
| `num_draft_tokens` | `vllm:spec_decode_num_draft_tokens_total` |
| `num_accepted_draft_tokens` | `vllm:spec_decode_num_accepted_tokens_total` |
| `num_verified_draft_tokens` | `vllm:spec_decode_num_verified_tokens_total` |

The per-position counters `vllm:spec_decode_num_accepted_tokens_per_pos_total` and `vllm:spec_decode_num_draft_tokens_per_pos_total` (label `position`) give the per-position acceptance rate, accepted over drafted at each position. A draft shorter than `num_speculative_tokens` (for example under dynamic speculative decoding) does not count toward the positions it did not reach, so divide by the per-position draft counter rather than by `vllm:spec_decode_num_drafts_total`.
[3] Adaptive Verification | Draft early exit
Adaptive verification limits how many draft tokens are verified, but the drafter still produces all `num_speculative_tokens`. With `draft_early_exit`, an autoregressive drafter (EAGLE, MTP) also stops drafting once the next position is not worth its cost. The decision is made on the GPU, once per step for the whole batch. It is off by default. To use it:

vllm serve deepseek-ai/DeepSeek-V4-Flash \
...
--speculative-config '{
  "method": "mtp",
  "num_speculative_tokens": 7,
  "enable_adaptive_verification": true,
  "draft_early_exit": true
}'

`num_speculative_tokens` is then the maximum draft length. At least one token is always drafted.

To see the effect, check `Mean draft length` in the periodic `SpecDecoding metrics` log line, or query it from `/metrics`:

rate(vllm:spec_decode_num_draft_tokens_total[1m]) / rate(vllm:spec_decode_num_drafts_total[1m])

Compared to adaptive verification alone, expect:

| Metric | Expected change |
| --- | --- |
| Mean draft length | Drops below `num_speculative_tokens` and varies with load and text. |
| Verified / drafted tokens | Rises, because fewer tokens are drafted and then left unverified. |
| Accepted / drafted tokens | Rises, because unlikely tokens are no longer drafted. The drafter itself is not more accurate. |
| Mean acceptance length | Drops slightly, because some skipped tokens would have been accepted. |

See #63030 for the limitations.
```
</details>

## 12. Q34（compare，检索命中，F1 0.283）

- 问题：服务多个 LoRA 适配器时，vLLM 和 SGLang 分别用的是什么思路？
- 标准答案：vLLM 要求模型实现 SupportsLoRA，适配器按请求高效服务、开销很小，还可通过插件/解析器在运行时动态加载；SGLang 借鉴 S-LoRA 和 Punica 的技术，能在同一个 batch 内为不同序列高效支持多个 LoRA 适配器。
- 旧 judge（无资料）：score=3，编造=True
- 新 judge（带资料）：score=4，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
vLLM 在服务多个 LoRA 适配器时，采用了以下思路：

1. 支持多模态模型的 Tower 和 Connector 组件使用 LoRA。为了启用此功能，需要实现相应的 token 辅助函数。
2. 对于支持的模型，使用 `--enable-tower-connector-lora` 参数可以自动启用 LoRA，从而省略 `--enable-lora` 参数。
3. 不支持多模态编码器在批处理级别进行差分隐私（DP）。
4. 使用 LoRAResolver 插件动态加载 LoRA 适配器，可以从本地文件系统和远程源（如 S3）加载。
5. 可以设置多个 LoRAResolver 插件，从不同来源加载 LoRA 适配器。
6. vLLM 默认包含从本地目录和 Hugging Face Hub 上的存储库加载 LoRA 适配器的插件。
7. 可以通过实现 LoRAResolver 接口来创建自定义插件，例如从 S3 或 Azure Blob Storage 加载 LoRA 适配器。

SGLang 在服务多个 LoRA 适配器时，采用了以下思路：

1. 通过结合 S-LoRA 和 Punica 的技术，SGLang 可以高效地支持单个批处理输入中的多个 LoRA 适配器。
2. SGLang 允许在基础模型中使用 LoRA 适配器，并支持不同序列的 LoRA 适配器。
```

<details><summary>资料（模型作答时看到的上下文，约 4578 字符）</summary>

```text
[1] LoRA Serving
SGLang enables the use of LoRA adapters with a base model. By incorporating techniques from S-LoRA and Punica, SGLang can efficiently support multiple LoRA adapters for different sequences within a single batch of inputs.
[2] LoRA Adapters | LoRA Support for Tower and Connector of Multi-Modal Model
Currently, vLLM experimentally supports LoRA for the Tower and Connector components of multi-modal models. To enable this feature, you need to implement the corresponding token helper functions for the tower and connector. For more details on the rationale behind this approach, please refer to PR 26674.

For supported models, `--enable-tower-connector-lora` automatically enables LoRA, so you can omit `--enable-lora`.

This feature does not support batch-level DP for the multi-modal encoder (`mm_encoder_tp_mode="data"`).
[3] LoRA Adapters | Dynamically serving LoRA Adapters | Using Plugins
Alternatively, you can use the LoRAResolver plugin to dynamically load LoRA adapters. LoRAResolver plugins enable you to load LoRA adapters from both local and remote sources such as local file system and S3. On every request, when there's a new model name that hasn't been loaded yet, the LoRAResolver will try to resolve and load the corresponding LoRA adapter.

You can set up multiple LoRAResolver plugins if you want to load LoRA adapters from different sources. For example, you might have one resolver for local files and another for S3 storage. vLLM will load the first LoRA adapter that it finds.

You can either install existing plugins or implement your own. By default, vLLM comes with a resolver plugin to load LoRA adapters from a local directory, as well as a resolver plugin to load LoRA adapters from repositories on Hugging Face Hub To enable either of these resolvers, you must `set VLLM_ALLOW_RUNTIME_LORA_UPDATING` to True.

Face Hub To enable either of these resolvers, you must `set VLLM_ALLOW_RUNTIME_LORA_UPDATING` to True.

- To leverage a local directory, set `VLLM_PLUGINS` to include `lora_filesystem_resolver` and set `VLLM_LORA_RESOLVER_CACHE_DIR` to a local directory. When vLLM receives a request using a LoRA adapter `foobar`, it will first look in the local directory for a directory `foobar`, and attempt to load the contents of that directory as a LoRA adapter. If successful, the request will complete as normal and that adapter will then be available for normal use on the server. - To leverage repositories on Hugging Face Hub, set `VLLM_PLUGINS` to include `lora_hf_hub_resolver` and set `VLLM_LORA_RESOLVER_HF_REPO_LIST` to a comma separated list of repository IDs on Hugging Face Hub. When vLLM receives a request for the LoRA adapter `my/repo/subpath`, it will download the adapter at the `subpath` of `my/repo` if it exists and contains an `adapter_config.json`, then build a request to the cached dir for the adapter, similar to the `lora_filesystem_resolver`. Please note that enabling remote downloads is insecure and not intended for use in production environments.

Alternatively, follow these example steps to implement your own plugin:

1. Implement the LoRAResolver interface.

??? code "Example of a simple S3 LoRAResolver implementation"

Alternatively, follow these example steps to implement your own plugin: 1. Implement the LoRAResolver interface. ??? code "Example of a simple S3 LoRAResolver implementation"

        import os
        import s3fs
        from vllm.lora.request import LoRARequest
        from vllm.lora.resolver import LoRAResolver

        class S3LoRAResolver(LoRAResolver):
            def __init__(self):
                self.s3 = s3fs.S3FileSystem()
                self.s3_path_format = os.getenv("S3_PATH_TEMPLATE")
                self.local_path_format = os.getenv("LOCAL_PATH_TEMPLATE")

            async def resolve_lora(self, base_model_name, lora_name):
                s3_path = self.s3_path_format.format(base_model_name=base_model_name, lora_name=lora_name)
                local_path = self.local_path_format.format(base_model_name=base_model_name, lora_name=lora_name)

                # Download the LoRA from S3 to the local path
                await self.s3._get(
                    s3_path, local_path, recursive=True, maxdepth=1
                )

                lora_request = LoRARequest(
                    lora_name=lora_name,
                    lora_path=local_path,
                    lora_int_id=abs(hash(lora_name)),
                )
                return lora_request

??? code "Example of a simple Azure Blob Storage LoRAResolver implementation"
```
</details>

## 13. Q35（compare，检索命中，F1 0.517）

- 问题：结构化输出方面，vLLM 和 SGLang 分别支持哪些约束形式和后端？
- 标准答案：vLLM 在请求的 structured_outputs 字段（或 StructuredOutputsParams）里支持 json、regex、choice、grammar 等约束；SGLang 支持 JSON schema、正则和 EBNF 等，默认后端是 XGrammar，也可用 --grammar-backend outlines 或 llguidance 切换，官方建议用 XGrammar（性能更好）。
- 旧 judge（无资料）：score=3，编造=True
- 新 judge（带资料）：score=4，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
vLLM 支持使用 xgrammar 或 guidance 作为后端来生成结构化输出。支持的约束形式包括：

- JSON schema
- 正则表达式
- EBNF（扩展的巴科斯-诺尔范式）
- Lark 语法

SGLang 支持以下三种语法后端：

- XGrammar（默认）：支持 JSON schema、正则表达式、EBNF 和 Lark 语法约束。
- Outlines：支持 JSON schema 和正则表达式约束。
- Llguidance：支持 JSON schema、正则表达式和 EBNF 约束。

具体来说，SGLang 的 XGrammar 后端使用 GGML BNF 格式来处理 EBNF，并且对于 EBNF，它也接受 Lark 语法。Lark 语法支持要求 xgrammar 0.2.6 或更高版本。如果未指定后端，SGLang 默认使用 XGrammar。
```

<details><summary>资料（模型作答时看到的上下文，约 5507 字符）</summary>

```text
[1] Structured Outputs
vLLM supports the generation of structured outputs using xgrammar or guidance as backends. This document shows you some examples of the different options that are available to generate structured outputs.

!!! warning If you are still using the following deprecated API fields which were removed in v0.12.0, please update your code to use `structured_outputs` as demonstrated in the rest of this document:

- `guided_json` -> `{"structured_outputs": {"json": ...}}` or `StructuredOutputsParams(json=...)` - `guided_regex` -> `{"structured_outputs": {"regex": ...}}` or `StructuredOutputsParams(regex=...)` - `guided_choice` -> `{"structured_outputs": {"choice": ...}}` or `StructuredOutputsParams(choice=...)` - `guided_grammar` -> `{"structured_outputs": {"grammar": ...}}` or `StructuredOutputsParams(grammar=...)` - `guided_whitespace_pattern` -> `{"structured_outputs": {"whitespace_pattern": ...}}` or `StructuredOutputsParams(whitespace_pattern=...)` - `structural_tag` -> `{"structured_outputs": {"structural_tag": ...}}` or `StructuredOutputsParams(structural_tag=...)` - `guided_decoding_backend` -> Remove this field from your request
[2] Structured Outputs
You can specify a JSON schema, regular expression or EBNF to constrain the model output. The model output will be guaranteed to follow the given constraints. Only one constraint parameter (`json_schema`, `regex`, or `ebnf`) can be specified for a request.

SGLang supports three grammar backends:

- XGrammar(default): Supports JSON schema, regular expression, EBNF, and Lark grammar constraints. - Outlines: Supports JSON schema and regular expression constraints. - Llguidance: Supports JSON schema, regular expression, and EBNF constraints.

We suggest using XGrammar for its better performance and utility. For EBNF, XGrammar uses the GGML BNF format. For more details, see XGrammar technical overview.

With XGrammar, the `ebnf` parameter also accepts Lark grammars. SGLang parses the grammar as EBNF first and falls back to Lark if that fails. XGrammar supports a dialect of Lark rather than the full language, and the grammar must define a `start` rule. Lark support requires xgrammar 0.2.6 or later; with older versions, `ebnf` accepts EBNF only.

To use Outlines, simply add `--grammar-backend outlines` when launching the server. To use llguidance, add `--grammar-backend llguidance` when launching the server. If no backend is specified, XGrammar will be used as the default.

For better output quality, **It's advisable to explicitly include instructions in the prompt to guide the model to generate the desired format.** For example, you can specify, 'Please generate the output in the following JSON format: ...'.
[3] Sampling Parameters | `/generate` Endpoint | Examples | Structured Outputs (JSON, Regex, EBNF, Lark)
You can specify a JSON schema, regular expression or EBNF to constrain the model output. The model output will be guaranteed to follow the given constraints. Only one constraint parameter (`json_schema`, `regex`, or `ebnf`) can be specified for a request. With XGrammar, `ebnf` also accepts Lark grammars; see Structured Outputs for the supported syntax.

SGLang supports three grammar backends:

- XGrammar (default): Supports JSON schema, regular expression, EBNF, and Lark grammar constraints. - For EBNF, XGrammar uses the GGML BNF format. - Outlines: Supports JSON schema and regular expression constraints. - llguidance: Supports JSON schema, regular expression, and EBNF constraints.

`--grammar-backend none` turns constrained decoding off.

If instead you want to initialize the Outlines backend, you can use `--grammar-backend outlines` flag:

python -m sglang.launch_server --model-path meta-llama/Meta-Llama-3.1-8B-Instruct \
--port 30000 --host 0.0.0.0 --grammar-backend [xgrammar|outlines|llguidance|none] # default: xgrammar

import json
import requests

json_schema = json.dumps({
    "type": "object",
    "properties": {
        "name": {"type": "string", "pattern": "^[\\w]+$"},
        "population": {"type": "integer"},
    },
    "required": ["name", "population"],
})

# JSON (works with both Outlines and XGrammar)
response = requests.post(
    "http://localhost:30000/generate",
    json={
        "text": "Here is the information of the capital of France in the JSON format.\n",
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 64,
            "json_schema": json_schema,
        },
    },
)
print(response.json())

# Regular expression
response = requests.post(
    "http://localhost:30000/generate",
    json={
        "text": "Paris is the capital of",
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 64,
            "regex": "(France|England)",
        },
    },
)
print(response.json())

# EBNF
response = requests.post(
    "http://localhost:30000/generate",
    json={
        "text": "Write a greeting.",
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 64,
            "ebnf": 'root ::= "Hello" | "Hi" | "Hey"',
        },
    },
)
print(response.json())

# Lark grammar with XGrammar
response = requests.post(
    "http://localhost:30000/generate",
    json={
        "text": "Write a greeting.",
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 64,
            "ebnf": 'start: "Hello" | "Hi" | "Hey"',
        },
    },
)
print(response.json())

Detailed example in structured outputs.
```
</details>

## 14. Q36（compare，检索未命中，F1 0.2857）

- 问题：KV cache 量化方面，vLLM 的 FP8 KV cache 和 SGLang 的量化 KV cache 各支持哪些格式和限制？
- 标准答案：vLLM 支持 FP8 KV cache，有 per-tensor（每个 Q/K/V 张量一个 scale）和 per-attention-head（仅 Flash Attention 后端且需 llm-compressor 校准）两种粒度；SGLang 支持 FP8 格式，以及 Ascend NPU 上 DSA 模型的 INT8 格式，--kv-cache-dtype int8 在其他平台、非 DSA 模型和 arch35 NPU 上会被拒绝。
- 旧 judge（无资料）：score=3，编造=True
- 新 judge（带资料）：score=3，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
在KV cache量化方面，vLLM的FP8 KV cache和SGLang的量化KV cache支持以下格式和限制：

**vLLM的FP8 KV cache**：
资料中没有提供关于vLLM的FP8 KV cache的具体信息，因此无法回答其支持的格式和限制。

**SGLang的量化KV cache**：

支持的格式：
- FP8
- FP4
- INT8

限制：
1. **性能警告**：当量化KV cache需要在用于注意力操作之前进行反量化时，如果反量化没有与注意力内核融合，性能可能会非常慢。因此，需要确保所选的注意力后端支持量化KV cache。不支持融合的后端可能会经历显著的吞吐量下降，可能抵消内存节省的好处。

2. **内存节省**：
   - 从BF16到FP4：支持比BF16多约3.56倍的token（考虑到缩放因子开销）。
   - FP4和FP8量化需要额外的内存来存储基于块的缩放因子，这会减少与原始位宽减少相比的有效内存节省。
   - FP4（块大小为16）比FP8支持约1.78倍的token，比BF16多约3.56倍的token。

3. **使用限制**：
   - 在SM100上，预填充可以消耗直接打包的NVFP4，或者将其反量化到FP8 E4M3工作区。
   - Native NVFP4预填充需要SM100，页面大小是4的倍数，注意力头维度是64的倍数。
   - SGLang包括那些辅助缓冲区在其KV-pool大小计算中。

4. **后端支持**：并非所有注意力后端都支持量化KV cache。需要参考支持的注意力后端列表。

5. **特定配置**：
   - 使用`--prefill-kv-cache-dequant-dtype`选择在线反量化dtype。
   - 默认情况下，`auto`值在SM100上选择本机NVFP4模式，在SM120上选择FP8 E4M3反量化。
   - 解码在两种方案中都消耗本机NVFP4。

6. **其他限制**：
   - 其他投机算法、PD解耦、分层KV缓存和LMCache目前不支持SM100本机NVFP4路径。
   - SM120 XQA继续使用其架构特定的线性缩放布局和BF16查询/输出路径。
```

<details><summary>资料（模型作答时看到的上下文，约 4774 字符）</summary>

```text
[1] Quantized KV Cache | Quantized KV Cache / Supported Formats
Quantized KV cache reduces the memory footprint of key-value cache storage by using lower-precision data types (FP8, FP4 or INT8) instead of the default model precision in BF16. During autoregressive generation, LLMs cache previously computed key-value pairs to avoid redundant calculations. The KV cache typically consumes a significant portion of GPU memory, especially for long sequences.

Quantized KV cache is a memory optimization technique that primarily benefits throughput by allowing more tokens to be cached, but may introduce minimal accuracy degradation depending on the quantization format used.

**Performance Warning**: When quantized KV cache must be dequantized before use in attention operations, performance can be extremely slow if dequantization is not fused with the attention kernel. Always verify that your chosen attention backend supports quantized KV cache. Backends without fused support may experience significant throughput degradation, potentially negating the memory benefits.

**Backend Support**: Not all attention backends support quantized KV cache. Refer to Attention Backend for which backends support it.

SGLang supports the following quantized KV cache formats:
[2] Quantized KV Cache | Supported Formats | Performance Considerations | Memory Savings
Quantized KV cache provides significant memory savings: - **BF16 → FP4**: Supports approximately 3.56× more tokens than BF16 (accounting for scaling factor overhead)

FP4 and FP8 quantization require additional memory for block-based scaling factors, which reduces the effective memory savings compared to the raw bit-width reduction. FP4 with block size 16 supports approximately 1.78× more tokens than FP8, and approximately 3.56× more tokens than BF16. The relative token capacity between FP8 and BF16 can be derived from these ratios.

This enables longer context lengths or more concurrent requests within the same memory budget.

For native `nvfp4`, each logical scalar costs 0.5 bytes of packed FP4 data plus 1/16 byte of block-scale storage, compared with 2 bytes for BF16. The resulting theoretical KV-token capacity multiplier is `2 / 0.5625 = 3.56×`. The mixed SM100 recipe owns a second scale layout and a shared one-layer FP8 prefill workspace, so its exact capacity depends on the number of full-attention layers. SGLang includes those auxiliary buffers in its KV-pool sizing calculation.
[3] Quantized KV Cache | Supported Formats | Usage | SM100 native NVFP4 recipes
On SM100, prefill can either consume packed NVFP4 directly or dequantize it into an FP8 E4M3 workspace. Select the online dequantization dtype with `--prefill-kv-cache-dequant-dtype`; SGLang chooses the corresponding attention implementation.

For native NVFP4 prefill and decode:

python3 -m sglang.launch_server \
    --model-path Qwen/Qwen3.5-35B-A3B-FP8 \
    --tp-size 1 \
    --kv-cache-dtype nvfp4 \
    --prefill-kv-cache-dequant-dtype nvfp4 \
    --page-size 16

For FP8 prefill backed by a temporary dequantization workspace, with native NVFP4 decode:

python3 -m sglang.launch_server \
    --model-path Qwen/Qwen3.5-35B-A3B-FP8 \
    --tp-size 1 \
    --kv-cache-dtype nvfp4 \
    --prefill-kv-cache-dequant-dtype fp8_e4m3 \
    --page-size 16

`nvfp4` means that prefill consumes the packed native NVFP4 cache directly without any additional dequantization. The default value, `auto`, selects this native NVFP4 mode on SM100 and FP8 E4M3 dequantization on SM120. Decode consumes native NVFP4 in both recipes. The native recipe avoids the FP8 workspace and its token-linear scale copy; the FP8 recipe retains both the linear scales used during prefill and the physical scale layout used during decode. KV data remains stored as packed FP4 either way.

Native NVFP4 prefill requires SM100, a page size divisible by 4, and an attention head dimension divisible by 64. TRT-LLM GenMHA uses FP8 query and output buffers internally; SGLang converts the result back to the model activation dtype. Top-k-1 EAGLE/EAGLE3/NEXTN and breadth-1 NGRAM speculative decoding are supported: an EAGLE-family draft worker uses `trtllm_mha`, and target verification consumes the physical NVFP4 cache directly in eager execution and CUDA Graphs. Set `--speculative-ngram-max-bfs-breadth=1` for NGRAM. With the mixed FlashInfer-prefill/TRT-LLM-decode recipe, SGLang resolves `--speculative-attention-mode` to `decode` so verification does not depend on FlashInfer's transient dequantization workspace. Other speculative algorithms, PD disaggregation, hierarchical KV cache, and LMCache are not currently supported by the SM100 native NVFP4 path. SM120 XQA continues to use its architecture-specific linear scale layout and BF16 query/output path.
```
</details>

## 15. Q37（compare，检索命中，F1 0.4575）

- 问题：vLLM 的 batch invariance 和 SGLang 的 deterministic inference 都在解决输出不确定问题：SGLang 给出的根因是什么？vLLM 的方案目前是什么状态？
- 标准答案：SGLang 指出根因是 batch 大小变化让 GPU kernel 对归约运算的拆分方式不同、加法顺序不同，而浮点加法不满足结合律（(a+b)+c ≠ a+(b+c)）；vLLM 的 batch invariance 保证输出确定且与 batch 大小和请求顺序无关，目前处于 beta 阶段。
- 旧 judge（无资料）：score=3，编造=True
- 新 judge（带资料）：score=3，编造=False，超出gold=False
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
SGLang 给出的根因是：在许多强化学习（RL）系统中，rollout 和训练使用不同的内核或批处理行为。即使权重相同，token 概率也可能发生变化，这会无声地破坏 on-policy 假设，即训练-推理不匹配问题。

vLLM 的 batch invariance 方案目前处于 beta 测试阶段。它确保模型的输出是确定性的，并且与批大小或批次中请求的顺序无关。目前，一些功能仍在积极开发中，具体进展和计划改进可以在指定的链接中跟踪。
```

<details><summary>资料（模型作答时看到的上下文，约 2032 字符）</summary>

```text
[1] Batch Invariance
!!! note Batch invariance is currently in beta. Some features are still under active development. Track progress and planned improvements at

This document shows how to enable batch invariance in vLLM. Batch invariance ensures that the output of a model is deterministic and independent of the batch size or the order of requests in a batch.
[2] SGLang for RL Systems | Why SGLang for RL Lifecycle? | Deterministic Inference
In many RL stacks, rollout and training are implemented with different kernels or batching behavior. Even when weights are identical, token probabilities can drift, silently breaking the on-policy assumption. This is the training–inference mismatch problem.

SGLang supports a deterministic inference mode that reduces non-determinism across batch shapes. This mitigates variance introduced by runtime batching and kernel selection. To further achieve true on-policy training, you need to modify the training engine to use the same deterministic kernels. For implementation details, see these miles examples: True On-Policy and True On-Policy for VLM. For additional context, see the blog post Let Speed Be With Stability: All-In-One Solution to Training-Inference Mismatch with Miles.

**Server flag:**

--enable-deterministic-inference

For more details, see Deterministic Inference
[3] Batch Invariance | Motivation
Batch invariance is crucial for several use cases:

- **Framework debugging**: Deterministic outputs make it easier to debug issues in the inference framework, as the same input will always produce the same output regardless of batching. - **Model debugging**: Helps identify issues in model implementations by ensuring consistent behavior across different batch configurations. - **Reinforcement Learning (RL)**: RL training often requires deterministic rollouts for reproducibility and stable training. - **Large-scale inference systems**: Systems that use vLLM as a component benefit from deterministic behavior for testing, validation, and consistency guarantees.
```
</details>

## 16. Q40（compare，检索命中，F1 0.4649）

- 问题：vLLM 和 SGLang 如何暴露 Prometheus 指标？各举一个标志性指标。
- 标准答案：vLLM 暴露 vllm: 前缀的指标，例如 vllm:kv_cache_usage_perc（已用 KV cache 块百分比）、vllm:request_prompt_tokens、vllm:request_success 等；SGLang 启动时加 --enable-metrics 开启 Prometheus 指标，例如 sglang:time_to_first_token_seconds 衡量请求创建到首个 token 的时间。
- 旧 judge（无资料）：score=3，编造=True
- 新 judge（带资料）：score=3，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
vLLM 和 SGLang 通过 Prometheus 暴露指标。具体来说：

- vLLM 暴露的指标可以分为两类：服务器级别的指标和请求级别的指标。服务器级别的指标通常作为 Prometheus 中的 Gauges 或 Counters 暴露，用于跟踪 LLM 引擎的状态和性能。请求级别的指标通常作为 Histograms 暴露，用于跟踪单个请求的特性，如大小和时延，这些通常是 SRE 监控 vLLM 时关注的 SLOs（服务等级协议）。

- SGLang 通过 Prometheus 暴露指标，可以通过在启动服务器时添加 `--enable-metrics` 参数来启用。具体查询方式是访问 `http://localhost:30000/metrics`。

标志性指标举例：

- 对于 vLLM，一个标志性指标可能是服务器级别的指标，例如 "vLLM_server_uptime"，它可能是一个 Gauge，用于跟踪 LLM 引擎的运行时间。

- 对于 SGLang，一个标志性指标可能是请求级别的指标，例如 "sglang_request_duration_seconds"，它可能是一个 Histogram，用于跟踪请求处理的时间长度。
```

<details><summary>资料（模型作答时看到的上下文，约 1109 字符）</summary>

```text
[1] Observability | Production Metrics
SGLang exposes the following metrics via Prometheus. You can enable them by adding `--enable-metrics` when launching the server. You can query them by:

curl http://localhost:30000/metrics

See Production Metrics and Production Request Tracing for more details.
[2] Production Metrics
SGLang exposes the following metrics via Prometheus. You can enable it by adding `--enable-metrics` when you launch the server.

An example of the monitoring dashboard is available in examples/monitoring/grafana.json.
[3] Metrics | Background
Metrics in vLLM can be categorized as follows:

1. Server-level metrics: Global metrics that track the state and performance of the LLM engine. These are typically exposed as Gauges or Counters in Prometheus. 2. Request-level metrics: Metrics that track the characteristics (e.g. size and timing) of individual requests. These are typically exposed as Histograms in Prometheus and are often the SLOs that an SRE monitoring vLLM will be tracking.

The mental model is that server-level metrics help explain the values of request-level metrics.
```
</details>

## 17. Q41（compare，检索命中，F1 0.36）

- 问题：CUDA Graph 方面，vLLM v1 的架构改动和 SGLang 的 breakable CUDA graph / CUDA graph persistence 各解决什么问题？
- 标准答案：vLLM v1 增加灵活的 cudagraph_mode、让完整 CUDA Graphs 与编译解耦，并用中心控制器按 batch 自动选择模式；SGLang 的 breakable CUDA graph 针对标准 CUDA Graph 把整个前向捕获成不透明单元导致难调试、部分算子不兼容的问题；--cuda-graph-persistence 会把首次启动捕获的 CUDA graph 及其内存布局保存下来，后续启动直接加载而不是重新捕获，减少冷启动时间。
- 旧 judge（无资料）：score=3，编造=True
- 新 judge（带资料）：score=3，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
vLLM v1 的架构改动和 SGLang 的 breakable CUDA graph / CUDA graph persistence 解决的问题如下：

vLLM v1 的架构改动：
资料中没有提供关于 vLLM v1 的具体架构改动信息，因此无法回答。

SGLang 的 breakable CUDA graph：
1. **调试困难问题**：传统的 CUDA 图捕获整个前向传递作为一个单一的、不透明的图，当捕获的图内部出现问题时（如错误的输出、数值不匹配、崩溃），无法逐步执行操作或插入打印语句，因为图作为单一单元回放。
2. **某些操作不兼容问题**：某些操作（如动态控制流、主机设备同步、即时编译或跨迭代改变行为的操作）无法被捕获到 CUDA 图中。目前唯一的解决方案是完全禁用 CUDA 图，这牺牲了整个模型中内核启动开销节省的性能。

SGLang 的 CUDA graph persistence：
1. **持久化问题**：CUDA 图持久化允许将图捕获和存储，以便在后续的运行中重新使用，从而避免了重复的图捕获过程。
2. **性能调优问题**：在启用 `--cuda-graph-persistence` 时，FlashInfer 调优过程会根据记录的内存布局动态分配资源，并且 `save` 和 `load` 必须选择相同的内核。这有助于提高性能调优的效率。
3. **兼容性问题**：某些标志和环境变量，如自定义 all-reduce IPC 缓冲区、NCCL 对称内存 / NVLS / 缓冲区注册、MSCCL++、两批重叠、内存节省器、图池借用 / 预保留、元数据粘合图、DCP 推送-组合 all-reduce 等，在恢复的图中无法回放，因为这些状态被固定。
4. **限制性问题**：某些算法（如 LoRA、弹性 EP 图重捕获、后捕获 KV 大小调整和图变体等）不支持 speculative decoding。
```

<details><summary>资料（模型作答时看到的上下文，约 5069 字符）</summary>

```text
[1] Breakable CUDA Graph | Motivation
Standard CUDA graphs capture an entire forward pass as a single, opaque graph. This is great for performance, but creates two problems:

1. **Debugging is hard.** When something goes wrong inside a captured graph (wrong outputs, numerical mismatches, crashes), there is no way to step through the operations or insert print statements because the graph replays as a monolithic unit.

2. **Some ops are incompatible.** Certain operations — dynamic control flow, host-device synchronization, JIT compilation, or ops that change behavior across iterations — cannot be captured into a CUDA graph at all. Today, the only workaround is to disable CUDA graphs entirely, which sacrifices the kernel launch overhead savings for the rest of the model.

**Breakable CUDA Graph** solves both problems by allowing graph breaks to be inserted at specific points. The computation is split into multiple captured graph segments with eager (non-graph) execution in between. This preserves most of the CUDA graph performance benefit while allowing targeted operations to run outside the graph.
[2] CUDA Graph Persistence | Overview | What it changes
- Decode graphs use the `full` backend; prefill graphs are `full`, `breakable` or `disabled` (default `disabled`). Other backends are not supported. With decode graphs disabled there is nothing to persist: the flag has no effect and Foundry is not loaded. - No FlashInfer tuning pass runs under `--cuda-graph-persistence`: tuning allocates timing-dependently inside the recorded memory layout, and `save` and `load` must select the same kernels. To get tuned tactics for the model's FlashInfer MoE / GEMM kernels, start the model once without `--cuda-graph-persistence` (same model and flags): it stores them under `$SGLANG_CACHE_DIR/flashinfer/`. `save` captures from those stored tactics and `load` replays the captured kernels. If `save` finds no stored tactics, or a capture misses one, it falls back natively. Start the model once without `--cuda-graph-persistence` to store them, then run `save` again. - Flags and environment variables that select state a restored graph cannot replay (custom all-reduce IPC buffers, NCCL symmetric memory / NVLS / buffer registration, MSCCL++, two-batch overlap, the memory saver, graph-pool borrow / precarve, the metadata glue graph, the DCP push-combine all-reduce) are pinned; each pin prints a `[Foundry] pin:` line, and an explicit contrary value is not supported. - The graph backends above also print a `[Foundry] pin:` line each when `--cuda-graph-persistence` changes them. - Speculative decoding is supported for EAGLE / EAGLE3 (target-verify, draft-decode and draft-extend graphs; not adaptive or multi-layer EAGLE) and for the verify-only algorithms DFLASH, NGRAM and DSPARK (target-verify and draft-verify graphs; DSPARK with `SGLANG_DSPARK_USE_GREEDY_DRAFT=1`, since its sampling draft allocates inside the first capture); other speculative algorithms, LoRA, elastic-EP graph recapture, post-capture KV sizing and graph variants (attention variants, sharded-verify logits variants) are not supported.
[3] CUDA Graph Persistence | Overview | Usage
# First start: capture as usual and write the archive (./foundry_archive by default).
sglang serve --model-path Qwen/Qwen3-1.7B --cuda-graph-persistence save

# Later starts: restore the graphs from the archive.
sglang serve --model-path Qwen/Qwen3-1.7B --cuda-graph-persistence load

**Engines with `--cuda-graph-persistence` run with `TORCHDYNAMO_DISABLE=1`.** Foundry pins it for the scheduler processes (a contrary value disables persistence, see below): with TorchDynamo on, `save` fails at the first `@torch.compile` helper inside the capture window on torch 2.14 and later. On the validated models outputs are identical; a model whose MoE activation is a `torch.compile` fusion (gpt-oss) decodes up to ~9% slower under the pin.

`--cuda-graph-persistence-config` names an optional Foundry TOML (`workspace_root` for the archive directory, `base_addr` / `region_size` for the address region, `scratch_space_size`); its `mode` key is ignored, the flag's mode wins:

workspace_root = "/data/foundry_archive/qwen3-1.7b"
region_size = "256GB"

`region_size` is the address range every device allocation of a scheduler lands in after Foundry's setup: weights, KV pool, graph memory and symmetric-memory reservations under 2 GiB. Only address space is reserved up front; memory is mapped per allocation. You size it: it must cover what one GPU allocates, which at the default `--mem-fraction-static` is about the GPU's memory. The default is 512GB.

`save` and `load` must use the same model, flags, parallel layout and GPU type; remove the archive before a `save` of another configuration.

The launcher and every scheduler log one activation line, and `load` logs the restore per runner:

[Foundry] cuda graph persistence active: pid=<pid> mode=load config=<toml or None>
[Foundry] Loaded <N> SGLang graphs in <s>s

Run engines with and without `--cuda-graph-persistence` in separate processes.
```
</details>

## 18. Q42（compare，检索命中，F1 0.4797）

- 问题：量化方面，vLLM 在激活量化 kernel 不可用时怎么处理？SGLang 中 per-channel 量化模型如何显式指定 w8a8 内核？
- 标准答案：vLLM 默认回退到仅量化权重的 kernel（Marlin、Humming、CPU W8A16 等），权重保持量化、激活用 16-bit 计算（W8A8 变 W8A16、W4A4 变 W4A16），不损失精度但不再是请求的方案；SGLang 中，如果模型是 per-channel 量化（INT8 或 FP8）加 per-token 动态量化激活，可加 --quantization w8a8_int8 或 w8a8_fp8 调用 sgl-kernel 里对应的 CUTLASS 内核，这会忽略 Hugging Face config 里的量化设置。
- 旧 judge（无资料）：score=3，编造=True
- 新 judge（带资料）：score=4，编造=False，超出gold=True
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
量化方面，如果vLLM中的激活量化kernel不可用，系统会回退到默认的量化方法。具体来说：

1. 对于vLLM，如果激活量化kernel不可用，系统会使用BF16（半精度浮点数）来量化激活，而不是默认的量化方法。

2. 在SGLang中，如果你有一个per-channel量化的模型（INT8或FP8）并且带有per-token动态量化激活，你可以通过在启动引擎时添加`--quantization`参数来显式指定w8a8内核。例如，如果你有一个名为`neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8-dynamic`的模型，并且你想使用SGLang的`W8A8Fp8Config`来调用sgl-kernel，而不是使用Hugging Face配置中的量化设置，你可以这样执行：

   '''
   python3 -m sglang.launch_server \
       --model-path neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8-dynamic \
       --quantization w8a8_fp8 \
       --port 30000 --host 0.0.0.0
   '''

   这样，系统将使用`W8A8Fp8Config`来调用sgl-kernel，而不是使用`CompressedTensorsConfig`。
```

<details><summary>资料（模型作答时看到的上下文，约 5273 字符）</summary>

```text
[1] Quantization | Platform Compatibility | Offline Quantization
To load already quantized models, simply load the model weights and config. **Again, if the model has been quantized offline, there's no need to add `--quantization` argument when starting the engine. The quantization method will be parsed from the downloaded Hugging Face or msModelSlim config. For example, DeepSeek V3/R1 models are already in FP8, so do not add redundant parameters.**

python3 -m sglang.launch_server \
    --model-path hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 \
    --port 30000 --host 0.0.0.0

Take note, if your model is **per-channel quantized (INT8 or FP8) with per-token dynamic quantization activation**, you can opt to include `--quantization w8a8_int8` or `--quantization w8a8_fp8` to invoke the corresponding CUTLASS int8_kernel or fp8_kernel in sgl-kernel. This action will ignore the Hugging Face config's quantization settings. For instance, with `neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8-dynamic`, if you execute with `--quantization w8a8_fp8`, the system will use the `W8A8Fp8Config` from SGLang to invoke the sgl-kernel, rather than the `CompressedTensorsConfig` for vLLM kernels.

python3 -m sglang.launch_server \
    --model-path neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8-dynamic \
    --quantization w8a8_fp8 \
    --port 30000 --host 0.0.0.0
[2] Online Quantization | Advanced Configuration | Schema
quantization_config:
  linear:
    weight: <name>      # see QUANT_KEY_NAMES in vllm/config/quantization.py
    activation: <name>
    hadamard_size: 32   # optional power of two, so far mxfp4 only: see `mxfp4_hadamard32`
  moe:
    weight: <name>
    activation: <name>
  lm_head:              # see "Quantizing the lm_head"
    weight: <name>
    activation: <name>
  draft_lm_head:        # the speculative-decoding drafter's copy of the lm_head
    weight: <name>
    activation: <name>
  ignore: [<layer-name-or-regex-or-fnmatch-pattern>, ...]

The spec fields (`linear`, `moe`, `lm_head` and `draft_lm_head`) accept a full `{weight, activation}` dict, or a bare string. A string resolves first against the `--quantization` shorthands (taking the matching layer-kind slot, `linear` for the lm_head fields), then against `QUANT_KEY_NAMES` as a weight name. Unset fields fall back to the `--quantization` shorthand's defaults, or for already-quantized checkpoints to whatever the checkpoint declares. An explicitly configured `activation: null` is not the same as an omitted activation: it requests unquantized (BF16) activations instead of the method's default.

On XPU, FP8 scaled-mm linear layers (both non-block and block) use W8A8 on Xe3p (native FP8) and default to W8A16 elsewhere; on XPUs without native FP8, setting `--linear-backend xpu` forces W8A8 and `--linear-backend xpu_woq` explicitly selects weight-only quantization (W8A16). Setting `--linear-backend torch` also forces W8A8 but runs the GEMM through `torch._scaled_mm` instead of the custom XPU kernel.

The CLI accepts the same shape as JSON or as dotted keys:

vllm serve <model> --quantization-config '{"moe":{"activation":"mxfp8"}}'
vllm serve <model> --quantization-config.moe.activation mxfp8
[3] FP8 W8A8
vLLM supports FP8 (8-bit floating point) weight and activation quantization using hardware acceleration on GPUs such as Nvidia H100 and AMD MI300x. Ada Lovelace, Hopper, and Blackwell GPUs are supported for W8A8. Turing/Ampere GPUs are supported for W8A16 (weight-only FP8) utilizing Marlin kernels. Quantization of models with FP8 allows for a 2x reduction in model memory requirements and up to a 1.6x improvement in throughput with minimal impact on accuracy.

Please visit the HF collection of quantized FP8 checkpoints of popular LLMs ready to use with vLLM.

The FP8 types typically supported in hardware have two distinct representations, each useful in different scenarios:

- **E4M3**: Consists of 1 sign bit, 4 exponent bits, and 3 bits of mantissa. It can store values up to +/-448 and `nan`. - **E5M2**: Consists of 1 sign bit, 5 exponent bits, and 2 bits of mantissa. It can store values up to +/-57344, +/- `inf`, and `nan`. The tradeoff for the increased dynamic range is lower precision of the stored values.

!!! note FP8 computation is supported on NVIDIA GPUs with compute capability >= 8.9 (Ada Lovelace, Hopper, Blackwell). FP8 models will run on compute capability >= 7.5 (Turing) as weight-only W8A16, utilizing FP8 Marlin.

!!! note "GEMM kernel selection" vLLM picks an FP8 GEMM kernel automatically at load time and lists it in the backends table logged at startup. For block-quantized checkpoints on CUDA it tries, in order: a FlashInfer/DeepGEMM hybrid (Hopper only), DeepGEMM, CUTLASS, Marlin, Triton, Humming, then a PyTorch fallback. GPUs without native FP8 support (e.g. Turing/Ampere) land on weight-only (W8A16) Marlin.

If inference hangs with no error, try `VLLM_USE_DEEP_GEMM=0` or `--linear-backend cutlass`.

`--linear-backend` only affects quantized linear layers; MoE experts use the separate `--moe-backend`. An explicit backend that is not supported on your hardware raises an error rather than falling back. The full list is documented under `KernelConfig` in the CLI reference and shown by `vllm serve --help=KernelConfig`.
```
</details>

## 19. Q08（fact，检索命中，F1 0.1056）

- 问题：vLLM 里怎么使用 LoRA 适配器？对被适配的模型有什么要求？
- 标准答案：适配器可用于任何实现了 SupportsLoRA 接口的 vLLM 模型，按请求（per-request）高效服务且开销很小；需要开启 enable_lora=True，并下载/提供适配器路径。
- 旧 judge（无资料）：score=5，编造=False
- 新 judge（带资料）：score=5，编造=False，超出gold=False
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
在 vLLM 中使用 LoRA 适配器的步骤如下：

1. 首先，你需要下载 LoRA 适配器并将其保存到本地。可以使用 Hugging Face Hub 的 `snapshot_download` 函数来实现：

   '''python
   from huggingface_hub import snapshot_download

   sql_lora_path = snapshot_download(repo_id="jeeejeee/llama32-3b-text2sql-spider")
   '''

2. 接着，实例化基础模型，并传入 `enable_lora=True` 标志：

   '''python
   from vllm import LLM, SamplingParams
   from vllm.lora.request import LoRARequest

   llm = LLM(model="meta-llama/Llama-3.2-3B-Instruct", enable_lora=True)
   '''

3. 然后，提交提示并使用 `llm.generate` 方法，同时传入 `lora_request` 参数。`LoRARequest` 的第一个参数是一个人类可识别的名称，第二个参数是适配器的全局唯一 ID，第三个参数是 LoRA 适配器的路径：

   '''python
   sampling_params = SamplingParams(
       temperature=0,
       max_tokens=256,
       stop=["[/assistant]"],
   )

   prompts = [
       "[user] Write a SQL query to answer the question based on the table schema.\n\n context: CREATE TABLE table_name_74 (icao VARCHAR, airport VARCHAR)\n\n question: Name the ICAO for lilongwe international airport [/user] [assistant]",
       "[user] Write a SQL query to answer the question based on the table schema.\n\n context: CREATE TABLE table_name_11 (nationality VARCHAR, elector VARCHAR)\n\n question: When Anchero Pantaleone was the elector what is under nationality? [/user] [assistant]",
   ]

   outputs = llm.generate(
       prompts,
       sampling_params,
       lora_request=LoRARequest("sql_adapter", 1, sql_lora_path),
   )
   '''

对于被适配的模型，有以下要求：

- 需要实现 `SupportsLoRA` 接口，该接口是 `vllm.model_executor.models.interfaces` 模块的一部分。
- 模型需要支持 LoRA 适配器，这意味着模型应该能够与 LoRA 适配器协同工作，以提供增强的功能或性能。
```

<details><summary>资料（模型作答时看到的上下文，约 4274 字符）</summary>

```text
[1] LoRA Adapters
This document shows you how to use LoRA adapters with vLLM on top of a base model.

LoRA adapters can be used with any vLLM model that implements [SupportsLoRA][vllm.model_executor.models.interfaces.SupportsLoRA].

Adapters can be efficiently served on a per-request basis with minimal overhead. First we download the adapter(s) and save them locally with

from huggingface_hub import snapshot_download

sql_lora_path = snapshot_download(repo_id="jeeejeee/llama32-3b-text2sql-spider")

Then we instantiate the base model and pass in the `enable_lora=True` flag:

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

llm = LLM(model="meta-llama/Llama-3.2-3B-Instruct", enable_lora=True)

We can now submit the prompts and call `llm.generate` with the `lora_request` parameter. The first parameter of `LoRARequest` is a human identifiable name, the second parameter is a globally unique ID for the adapter and the third parameter is the path to the LoRA adapter.

??? code

    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=256,
        stop=["[/assistant]"],
    )

    prompts = [
        "[user] Write a SQL query to answer the question based on the table schema.\n\n context: CREATE TABLE table_name_74 (icao VARCHAR, airport VARCHAR)\n\n question: Name the ICAO for lilongwe international airport [/user] [assistant]",
        "[user] Write a SQL query to answer the question based on the table schema.\n\n context: CREATE TABLE table_name_11 (nationality VARCHAR, elector VARCHAR)\n\n question: When Anchero Pantaleone was the elector what is under nationality? [/user] [assistant]",
    ]

    outputs = llm.generate(
        prompts,
        sampling_params,
        lora_request=LoRARequest("sql_adapter", 1, sql_lora_path),
    )

Check out examples/features/lora/multilora_offline.py for an example of how to use LoRA adapters with the async engine and how to use more advanced configuration options.
[2] LoRA Adapters | Serving LoRA Adapters
LoRA adapted models can also be served with the Open-AI compatible vLLM server. To do so, we use `--lora-modules {name}={path} {name}={path}` to specify each LoRA module when we kick off the server:

vllm serve meta-llama/Llama-3.2-3B-Instruct \
    --enable-lora \
    --lora-modules sql-lora=jeeejeee/llama32-3b-text2sql-spider

The server entrypoint accepts all other LoRA configuration parameters (`max_loras`, `max_lora_rank`, `max_cpu_loras`, etc.), which will apply to all forthcoming requests. Upon querying the `/models` endpoint, we should see our LoRA along with its base model (if `jq` is not installed, you can follow this guide to install it.):

??? console "Command"

    curl localhost:8000/v1/models | jq .
    {
        "object": "list",
        "data": [
            {
                "id": "meta-llama/Llama-3.2-3B-Instruct",
                "object": "model",
                ...
            },
            {
                "id": "sql-lora",
                "object": "model",
                ...
            }
        ]
    }

Requests can specify the LoRA adapter as if it were any other model via the `model` request parameter. The requests will be processed according to the server-wide LoRA configuration (i.e. in parallel with base model requests, and potentially other LoRA adapter requests if they were provided and `max_loras` is set high enough).

The following is an example request

curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "sql-lora",
        "prompt": "San Francisco is a",
        "max_tokens": 7,
        "temperature": 0
    }' | jq
[3] LoRA Adapters | LoRA Support for Tower and Connector of Multi-Modal Model
Currently, vLLM experimentally supports LoRA for the Tower and Connector components of multi-modal models. To enable this feature, you need to implement the corresponding token helper functions for the tower and connector. For more details on the rationale behind this approach, please refer to PR 26674.

For supported models, `--enable-tower-connector-lora` automatically enables LoRA, so you can omit `--enable-lora`.

This feature does not support batch-level DP for the multi-modal encoder (`mm_encoder_tp_mode="data"`).
```
</details>

## 20. Q09（fact，检索命中，F1 0.364）

- 问题：vLLM 为什么要把 prefill 和 decode 拆到不同实例上（disaggregated prefilling）？
- 标准答案：两个原因：一是分别调优 TTFT 和 ITL，可给 prefill 和 decode 实例分配不同并行策略（如 tp、pp）；二是控制尾 ITL，避免在解码一个请求时插入 prefill 任务导致尾延迟升高。
- 旧 judge（无资料）：score=5，编造=False
- 新 judge（带资料）：score=5，编造=False，超出gold=False
- 复核标注：编造（资料不支持/矛盾）＝____（是/否）｜ 超出gold（资料支持）＝____（是/否）

模型回答：

```text
vLLM 把 prefill 和 decode 拆到不同实例上（disaggregated prefilling）主要有两个原因：

1. **分别调整时间到第一个标记（TTFT）和标记间延迟（ITL）**。拆分 prefill 和 decode 阶段到不同的 vLLM 实例，可以灵活地为 TTFT 分配不同的并行策略（例如 `tp` 和 `pp`），而不会影响 ITL；或者调整 ITL 而不影响 TTFT。

2. **控制尾部 ITL**。如果没有拆分 prefill 和 decode，vLLM 在解码一个请求时可能会插入一些 prefill 任务，这会导致更高的尾部延迟。拆分 prefill 和 decode 可以帮助解决这个问题并控制尾部 ITL。使用合适的块大小进行分块 prefill 也可以达到同样的目标，但在实践中很难确定正确的块大小值。因此，拆分 prefill 和 decode 是控制尾部 ITL 的更可靠方法。
```

<details><summary>资料（模型作答时看到的上下文，约 3871 字符）</summary>

```text
[1] Disaggregated Prefilling (experimental) | Why disaggregated prefilling?
Two main reasons:

- **Tuning time-to-first-token (TTFT) and inter-token-latency (ITL) separately**. Disaggregated prefilling put prefill and decode phase of LLM inference inside different vLLM instances. This gives you the flexibility to assign different parallel strategies (e.g. `tp` and `pp`) to tune TTFT without affecting ITL, or to tune ITL without affecting TTFT. - **Controlling tail ITL**. Without disaggregated prefilling, vLLM may insert some prefill jobs during the decoding of one request. This results in higher tail latency. Disaggregated prefilling helps you solve this issue and control tail ITL. Chunked prefill with a proper chunk size also can achieve the same goal, but in practice it's hard to figure out the correct chunk size value. So disaggregated prefilling is a much more reliable way to control tail ITL.

!!! note Disaggregated prefill DOES NOT improve throughput.
[2] Disaggregated Prefilling (experimental) | Development
We implement disaggregated prefilling by running 2 vLLM instances. One for prefill (we call it prefill instance) and one for decode (we call it decode instance), and then use a connector to transfer the prefill KV caches and results from prefill instance to decode instance.

All disaggregated prefilling implementation is under `vllm/distributed/kv_transfer`.

Key abstractions for disaggregated prefilling:

- **Connector**: Connector allows **kv consumer** to retrieve the KV caches of a batch of request from **kv producer**. - **LookupBuffer**: LookupBuffer provides two API: `insert` KV cache and `drop_select` KV cache. The semantics of `insert` and `drop_select` are similar to SQL, where `insert` inserts a KV cache into the buffer, and `drop_select` returns the KV cache that matches the given condition and drop it from the buffer. - **Pipe**: A single-direction FIFO pipe for tensor transmission. It supports `send_tensor` and `recv_tensor`.

!!! note `insert` is non-blocking operation but `drop_select` is blocking operation.

Here is a figure illustrating how the above 3 abstractions are organized:

The workflow of disaggregated prefilling is as follows:

The `buffer` corresponds to `insert` API in LookupBuffer, and the `drop_select` corresponds to `drop_select` API in LookupBuffer.

Now every process in vLLM will have a corresponding connector. Specifically, we have:

- Scheduler connector: the connector that locates in the same process as the scheduler process. It schedules the KV cache transfer ops. - Worker connectors: the connectors that locate in the worker processes. They execute KV cache transfer ops.

Here is a figure illustrating how the above 2 connectors are organized:

The figure below shows how the worker connector works with the attention module to achieve layer-by-layer KV cache store and load:
[3] Optimization and Tuning | Chunked Prefill
Chunked prefill allows vLLM to process large prefills in smaller chunks and batch them together with decode requests. This feature helps improve both throughput and latency by better balancing compute-bound (prefill) and memory-bound (decode) operations.

In V1, **chunked prefill is enabled by default whenever possible**. With chunked prefill enabled, the scheduling policy prioritizes decode requests. It batches all pending decode requests before scheduling any prefill operations. When there are available tokens in the `max_num_batched_tokens` budget, it schedules pending prefills. If a pending prefill request cannot fit into `max_num_batched_tokens`, it automatically chunks it.

This policy has two benefits:

- It improves inter-token latency (ITL) and generation decode because decode requests are prioritized. - It helps achieve better GPU utilization by locating compute-bound (prefill) and memory-bound (decode) requests to the same batch.
```
</details>
