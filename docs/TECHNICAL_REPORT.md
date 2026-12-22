# mini-engine: Technical Report on a From-Scratch PyTorch & Triton LLM Inference Engine for Qwen2.5

## 1. Overview & Motivation
**mini-engine** is a self-hosted LLM inference engine implemented from scratch in PyTorch and Triton for serving dense **Qwen2.5** models (`0.5B`, `1.5B`, `3B`, `7B`) to interactive chat applications and multi-turn AI agents on consumer/cloud GPUs (verified on NVIDIA Tesla T4, 16 GB VRAM).

Unlike single-turn chatbots, multi-turn AI agents repeatedly resend a long, growing prompt prefix on every tool call. `mini-engine` focuses on four core serving mechanisms:
1. **Zero-spike `meta`-device sharded loading** (`5.86 GB` peak VRAM for `Qwen2.5-3B-Instruct` FP16, eliminating the `~13.6 GB` FP32 initialization spike).
2. **Paged KV Caching & Continuous Batching** with reference-counted 16-token blocks, rolling-hash block-level prefix sharing, chunked prefill, request limits, mid-flight cancellation, and clear HTTP `503` OOM handling.
3. **Custom Triton GPU Kernels** (`RMSNorm`, `SwiGLU`, and FlashDecoding-style online-softmax `Paged Decode Attention`) eliminating Python per-request attention loops and block-gather memory copies.
4. **Exact Speculative Decoding** (`Qwen2.5-0.5B-Instruct` drafting for `Qwen2.5-3B-Instruct`) with rejection sampling and KV-cache rollback.

All **36 automated unit, numerical, and Hugging Face parity tests** pass (`pytest -v tests`).

---

## 2. Custom Triton GPU Kernel Results (Tesla T4, FP16)
Replacing PyTorch's multi-kernel normalization/activation ops and Python-looped paged attention with 3 fused Triton 3.6 kernels yielded major speedups on `Qwen2.5-3B-Instruct`:

| Benchmark | PyTorch Baseline | Custom Triton | Speedup |
|---|---:|---:|---:|
| RMSNorm (`8x256x2048`) | 0.731 ms | 0.072 ms | **10.18x** |
| SwiGLU (`8x256x11008`) | 0.911 ms | 0.539 ms | **1.69x** |
| Paged Decode Attn (`6 users x 256 ctx`) | 2.231 ms | 0.202 ms | **11.04x** |
| End-to-End 3B Decode (`Batch=1`, 40 tok) | 19.3 tok/s | 25.9 tok/s | **1.34x** |
| End-to-End 3B Decode (`Batch=4`, 40 tok) | 39.3 tok/s | 96.7 tok/s | **2.46x** |
| End-to-End 3B Decode (`Batch=6`, 40 tok) | 44.4 tok/s | 144.9 tok/s | **3.26x** |

---

## 3. Speculative Decoding Results (`Qwen2.5-0.5B` -> `Qwen2.5-3B`, Tesla T4)
Combined target + draft VRAM on GPU 0: **6.78 GB**. Exact target-distribution preservation was verified via a 25,000-trial Monte Carlo rejection-sampling test (`TVD < 0.02`) and full-sequence 3B greedy parity checks.

| Workload | Mode | Decode (tok/s) | Speedup | Accept Rate | Tokens / Target Pass | Target Passes |
|---|---|---:|---:|---:|---:|---:|
| Python Code | standard_3b | 23.7 | 1.00x | - | 1.00 | 80 |
| Python Code | spec_g2 | 28.5 | 1.20x | 98.1% | 2.93 | 27 |
| Python Code | spec_g4 | 28.5 | 1.20x | 88.4% | 4.39 | 18 |
| Python Code | spec_g6 | 29.5 | 1.25x | 88.0% | 6.08 | 13 |
| Technical Q&A | standard_3b | 23.7 | 1.00x | - | 1.00 | 80 |
| Technical Q&A | spec_g2 | 20.2 | 0.85x | 51.9% | 2.03 | 39 |
| Technical Q&A | spec_g4 | 14.9 | 0.63x | 33.1% | 2.32 | 34 |
| Technical Q&A | spec_g6 | 12.9 | 0.54x | 29.1% | 2.72 | 29 |
| Creative Story | standard_3b | 23.5 | 1.00x | - | 1.00 | 80 |
| Creative Story | spec_g2 | 19.0 | 0.81x | 46.9% | 1.93 | 41 |
| Creative Story | spec_g4 | 14.3 | 0.61x | 29.2% | 2.14 | 37 |
| Creative Story | spec_g6 | 11.5 | 0.49x | 23.0% | 2.32 | 34 |

### Key Finding & Negative Result (Speculative Decoding)
* **Positive result (Python Code):** High draft-target alignment (`88.0%–98.1%` acceptance) yielded up to **6.08 tokens per target pass** and a **1.25x wall-clock speedup** (`23.7 -> 29.5 tok/s`).
* **Negative result (Technical Q&A & Creative Story):** When acceptance fell to `23%–52%`, speculative decoding was **15%–51% slower** than standard 3B decoding (`0.49x–0.85x`). On a Tesla T4 in eager PyTorch, running 24 draft layers per speculative token carries Python kernel-launch overhead that outweighs saved target passes unless acceptance stays high or draft launch overhead is eliminated via CUDA Graphs.

---

## 4. Controlled Prefix-Cache Eviction Study (LRU vs. LFU)
When GPU KV cache blocks fill up, eviction drops unreferenced cached blocks (`ref_count == 0`) and recomputes them later if needed—affecting **latency, never model accuracy**. We evaluated **No Prefix Cache**, **LRU**, and **LFU** under two contrasting constrained-pool workloads:
* **`hot_plus_noise`:** A frequently reused agent system prompt interleaved with one-off scan/noise prompts.
* **`phase_shift`:** Heavy early traffic to an old topic (building high frequency counts) followed by a permanent shift to two new alternating topics.

| Workload | Mode | Requests | Hit Rate | Hit / Total Prompt Tokens | Evictions | Avg Prefill (ms) | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `trace:hot_plus_noise` | LRU | 15 | 11.9% | 16/135 | 22 | 0.00 | 0.00 |
| `trace:hot_plus_noise` | LFU | 15 | 35.6% | 48/135 | 14 | 0.00 | 0.00 |
| `trace:phase_shift` | LRU | 18 | 74.1% | 120/162 | 2 | 0.00 | 0.00 |
| `trace:phase_shift` | LFU | 18 | 24.7% | 40/162 | 22 | 0.00 | 0.00 |
| `gpu3b:hot_plus_noise` | NO_CACHE | 12 | 0.0% | 0/672 | 0 | 66.24 | 3.03 |
| `gpu3b:hot_plus_noise` | LRU | 12 | 14.3% | 96/672 | 24 | 64.58 | 3.05 |
| `gpu3b:hot_plus_noise` | LFU | 12 | 35.7% | 240/672 | 15 | 63.35 | 3.00 |
| `gpu3b:phase_shift` | NO_CACHE | 13 | 0.0% | 0/728 | 0 | 66.43 | 3.48 |
| `gpu3b:phase_shift` | LRU | 13 | 65.9% | 480/728 | 3 | 61.34 | 3.44 |
| `gpu3b:phase_shift` | LFU | 13 | 26.4% | 192/728 | 21 | 63.10 | 3.39 |

### Key Finding & Negative Result (Eviction Policies)
* **Where LFU wins (`hot_plus_noise`):** LFU protects high-frequency shared prefixes from being flushed by one-off noise scans, achieving higher cache hit rates and lower average prefill latency than LRU.
* **Where naive LFU fails (`phase_shift` — negative result):** Because naive LFU never decays historical frequency counts, obsolete Phase-1 blocks with high counts remain pinned in the evictable pool, causing Phase-2 working-set blocks to thrash repeatedly. LRU immediately evicts the stale Phase-1 blocks and locks the active Phase-2 working set into cache. A production hybrid policy (such as **W-TinyLFU** or **decayed LFU**) is required to handle both scan resistance and phase shifts cleanly.

---

## 5. Known Limitations & Future Work
1. **Prefill Attention Path:** Our custom Triton kernel accelerates pure decode steps; mixed prefill/decode steps still fall back to per-sequence PyTorch attention. Adding a fused FlashAttention/varlen prefill kernel would reduce TTFT on long prompts.
2. **Eager Python Launch Overhead:** Without CUDA Graphs, single-user decode (`25.9 tok/s`) and small-model speculative drafting (`0.5B`) still pay per-layer Python dispatch overhead.
3. **Quantization & Multi-GPU Tensor Parallelism:** FP16 caps a single 16 GB T4 at `Qwen2.5-3B-Instruct`. Adding INT4/INT8 weight quantization or 2-GPU tensor parallelism would unlock `7B–14B` models on `2x T4`.
4. **vLLM Comparison:** `vllm` was not pre-installed in the Kaggle Python 3.13 / PyTorch 2.11 image; `mini-engine benchmark --vllm-url` is provided to run apples-to-apples comparisons on any Linux GPU host where vLLM is installed.
