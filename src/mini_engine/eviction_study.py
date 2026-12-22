# Cell 1: Controlled LRU vs LFU eviction study (positive & negative results) on CPU & Qwen2.5-3B GPU
import argparse
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import time
from typing import Dict, List, Sequence

import torch
from transformers import AutoTokenizer

from mini_engine.config import DEFAULT_MODEL_DIR, ModelConfig
from mini_engine.engine import EngineConfig, LLMEngine
from mini_engine.paged_cache import EvictionPolicy, PagedKVCache
from mini_engine.sampler import SamplingParams
from mini_engine.weights import load_qwen2_model


@dataclass
class EvictionRunResult:
    workload: str
    mode: str
    requests: int
    total_prompt_tokens: int
    cached_hit_tokens: int
    hit_rate_pct: float
    evictions: int
    wall_time_s: float
    avg_prefill_ms: float
    decode_tok_per_s: float


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=1000,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
    )


def run_trace_eviction_experiment(
    workload: str,
    policy: EvictionPolicy,
    block_size: int = 4,
    num_blocks: int = 5,
) -> EvictionRunResult:
    """
    Deterministic cache-level trace experiment on a tight 5-block pool (block_size=4).
    Each prompt has 2 full prefix blocks (8 tokens) + 1 query token (9 tokens -> 3 active blocks).
    """
    cache = PagedKVCache(
        _tiny_config(),
        num_blocks=num_blocks,
        block_size=block_size,
        device="cpu",
        dtype=torch.float16,
        enable_prefix_caching=True,
        eviction_policy=policy,
    )

    hot_prefix = [10, 11, 12, 13, 14, 15, 16, 17]
    old_prefix = [20, 21, 22, 23, 24, 25, 26, 27]
    new_b_prefix = [30, 31, 32, 33, 34, 35, 36, 37]
    new_c_prefix = [40, 41, 42, 43, 44, 45, 46, 47]

    prompts: List[List[int]] = []
    if workload == "hot_plus_noise":
        # Warm hot prefix 3x, then interleave 2-request noise bursts with hot queries
        for i in range(3):
            prompts.append(hot_prefix + [100 + i])
        for cycle in range(4):
            base = 200 + cycle * 20
            prompts.append([base + k for k in range(8)] + [901])
            prompts.append([base + 10 + k for k in range(8)] + [902])
            prompts.append(hot_prefix + [300 + cycle])
    elif workload == "phase_shift":
        # Phase 1: heavily hit old_prefix (builds high LFU count=6), then never touch it again
        for i in range(6):
            prompts.append(old_prefix + [100 + i])
        # Phase 2: traffic shifts completely to alternating new_b and new_c
        for i in range(6):
            prompts.append(new_b_prefix + [200 + i])
            prompts.append(new_c_prefix + [300 + i])
    else:
        raise ValueError(f"Unknown trace workload: {workload!r}")

    t0 = time.perf_counter()
    for idx, p_ids in enumerate(prompts):
        sid = f"req_{idx}"
        cache.allocate_sequence_with_prefix(sid, p_ids, initial_tokens=len(p_ids))
        cache.set_seq_len(sid, len(p_ids))
        cache.register_prefix_blocks(sid, p_ids)
        cache.free(sid)
    dt = time.perf_counter() - t0

    assert cache.num_used_blocks == 0
    return EvictionRunResult(
        workload=f"trace:{workload}",
        mode=policy.upper(),
        requests=len(prompts),
        total_prompt_tokens=cache.prefix_cache_total_prompt_tokens,
        cached_hit_tokens=cache.prefix_cache_hit_tokens,
        hit_rate_pct=cache.prefix_cache_hit_rate_pct,
        evictions=cache.total_evictions,
        wall_time_s=round(dt, 4),
        avg_prefill_ms=0.0,
        decode_tok_per_s=0.0,
    )


def _exact_len_ids(tokenizer, text: str, target_len: int) -> List[int]:
    """Encode text and pad/trim to an exact token length for controlled block alignment."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    pad_ids = tokenizer.encode(" context details", add_special_tokens=False)
    while len(ids) < target_len:
        ids.extend(pad_ids)
    return ids[:target_len]


@torch.no_grad()
def run_gpu_eviction_experiment(
    model,
    tokenizer,
    workload: str,
    enable_prefix_caching: bool,
    policy: EvictionPolicy,
    device: str = "cuda:0",
) -> EvictionRunResult:
    """
    Controlled Qwen2.5-3B-Instruct GPU experiment with exact 3-block (48-token) prefixes
    + 8-token queries (56 prompt tokens) + 6 generated tokens (62 < 64 -> always 3 full cached blocks + 1 tail).
    A 7-block pool holds 2 full prefixes (6 blocks) + 1 free block for the active tail.
    """
    block_size = 16
    num_kv_blocks = 7
    prefix_len = 48
    query_len = 8
    max_new_tokens = 6

    hot_prefix = _exact_len_ids(
        tokenizer,
        "You are a systems engineering agent inspecting a PyTorch LLM serving stack with paged KV caching, "
        "continuous batching, prefix sharing, and Triton kernels. Follow strict concise reporting rules.",
        prefix_len,
    )
    old_prefix = _exact_len_ids(
        tokenizer,
        "Legacy database migration assistant analyzing SQL schemas, index cardinality, transaction isolation, "
        "and vacuum schedules for version one deployments across archival nodes.",
        prefix_len,
    )
    new_b_prefix = _exact_len_ids(
        tokenizer,
        "Frontend deployment assistant configuring HTTPS reverse proxies, CORS preflight headers, "
        "Bearer token validation, and Server-Sent Events streaming parsers for browser clients.",
        prefix_len,
    )
    new_c_prefix = _exact_len_ids(
        tokenizer,
        "GPU kernel optimization assistant profiling warp occupancy, shared memory tiling, "
        "online softmax rescaling, and FP16 precision tolerances on NVIDIA Turing architectures.",
        prefix_len,
    )

    prompts: List[List[int]] = []
    if workload == "hot_plus_noise":
        for i in range(3):
            q = _exact_len_ids(tokenizer, f" Question {i}: summarize KV block status.", query_len)
            prompts.append(hot_prefix + q)
        for cycle in range(3):
            n1 = _exact_len_ids(
                tokenizer,
                f"Unique audit ticket ALPHA-{cycle * 97 + 11}: inspect warehouse sensor logs and report anomaly code.",
                prefix_len,
            )
            n2 = _exact_len_ids(
                tokenizer,
                f"Unique audit ticket BETA-{cycle * 89 + 23}: inspect shipping manifests and verify checksums.",
                prefix_len,
            )
            q_n = _exact_len_ids(tokenizer, " Reply with one brief status line.", query_len)
            q_h = _exact_len_ids(tokenizer, f" Check {cycle}: summarize Triton status.", query_len)
            prompts.append(n1 + q_n)
            prompts.append(n2 + q_n)
            prompts.append(hot_prefix + q_h)
    elif workload == "phase_shift":
        for i in range(5):
            q = _exact_len_ids(tokenizer, f" Schema check {i}: report index health.", query_len)
            prompts.append(old_prefix + q)
        for i in range(4):
            qb = _exact_len_ids(tokenizer, f" Web check {i}: verify SSE headers.", query_len)
            qc = _exact_len_ids(tokenizer, f" Kernel check {i}: verify tile size.", query_len)
            prompts.append(new_b_prefix + qb)
            prompts.append(new_c_prefix + qc)
    else:
        raise ValueError(f"Unknown GPU workload: {workload!r}")

    engine = LLMEngine(
        model,
        tokenizer,
        config=EngineConfig(
            max_active_requests=1,
            block_size=block_size,
            num_kv_blocks=num_kv_blocks,
            enable_prefix_caching=enable_prefix_caching,
            eviction_policy=policy,
            chunked_prefill_size=None,
            use_triton=True,
        ),
        device=device,
    )

    params = SamplingParams(max_new_tokens=max_new_tokens, do_sample=False)
    prefill_times_ms: List[float] = []
    total_gen = 0

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t_wall0 = time.perf_counter()

    for p_ids in prompts:
        req_id = engine.add_request(p_ids, params=params)

        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t_pre0 = time.perf_counter()
        outs = engine.step()  # Step 0 = prefill + first token
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        prefill_times_ms.append(1000.0 * (time.perf_counter() - t_pre0))
        total_gen += sum(1 for o in outs if o.token_id is not None)

        while engine.has_unfinished_requests():
            outs = engine.step()
            total_gen += sum(1 for o in outs if o.token_id is not None)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t_wall0

    stats = engine.stats()
    assert stats["kv_blocks_used"] == 0
    mode_label = "NO_CACHE" if not enable_prefix_caching else policy.upper()

    return EvictionRunResult(
        workload=f"gpu3b:{workload}",
        mode=mode_label,
        requests=len(prompts),
        total_prompt_tokens=stats["prefix_cache_total_prompt_tokens"],
        cached_hit_tokens=stats["prefix_cache_hit_tokens"],
        hit_rate_pct=stats["prefix_cache_hit_rate_pct"],
        evictions=stats["kv_evictions"],
        wall_time_s=round(wall_s, 2),
        avg_prefill_ms=round(sum(prefill_times_ms) / len(prefill_times_ms), 2),
        decode_tok_per_s=round(total_gen / wall_s, 1) if wall_s > 0 else 0.0,
    )


def print_table(rows: Sequence[EvictionRunResult]) -> None:
    print(
        f"{'Workload':<24} | {'Mode':<9} | {'Reqs':>4} | {'Hit%':>6} | "
        f"{'Hit/Tot Tok':>12} | {'Evicts':>6} | {'Prefill(ms)':>11} | {'Wall(s)':>7}"
    )
    print("-" * 96)
    for r in rows:
        tok_pair = f"{r.cached_hit_tokens}/{r.total_prompt_tokens}"
        print(
            f"{r.workload:<24} | {r.mode:<9} | {r.requests:>4} | {r.hit_rate_pct:>5.1f}% | "
            f"{tok_pair:>12} | {r.evictions:>6} | {r.avg_prefill_ms:>11.2f} | {r.wall_time_s:>7.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled LRU vs LFU Eviction Study")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out", type=str, default="benchmarks/eviction_study_results.json")
    args = parser.parse_args()

    all_rows: List[EvictionRunResult] = []

    # 1. Deterministic CPU cache-trace workloads
    for wl in ("hot_plus_noise", "phase_shift"):
        for pol in ("lru", "lfu"):
            all_rows.append(run_trace_eviction_experiment(wl, pol))  # type: ignore[arg-type]

    # 2. Real Qwen2.5-3B-Instruct GPU workloads
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR)
    model = load_qwen2_model(DEFAULT_MODEL_DIR, device=args.device, dtype=torch.float16)
    try:
        # Warmup Triton kernels once
        _ = run_gpu_eviction_experiment(model, tokenizer, "hot_plus_noise", True, "lru", args.device)

        for wl in ("hot_plus_noise", "phase_shift"):
            all_rows.append(
                run_gpu_eviction_experiment(model, tokenizer, wl, False, "lru", args.device)
            )
            all_rows.append(
                run_gpu_eviction_experiment(model, tokenizer, wl, True, "lru", args.device)
            )
            all_rows.append(
                run_gpu_eviction_experiment(model, tokenizer, wl, True, "lfu", args.device)
            )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n=== CONTROLLED EVICTION STUDY RESULTS (LRU vs LFU) ===\n")
    print_table(all_rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object] = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "results": [asdict(r) for r in all_rows],
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved eviction study report to {out_path}")


if __name__ == "__main__":
    main()
