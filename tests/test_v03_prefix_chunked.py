# Cell 1: Unit and GPU tests for prefix caching, LRU vs LFU eviction, and chunked prefill
import gc

import pytest
import torch
from transformers import AutoTokenizer

from mini_engine.config import DEFAULT_MODEL_DIR, ModelConfig
from mini_engine.engine import EngineConfig, LLMEngine
from mini_engine.paged_cache import PagedKVCache
from mini_engine.sampler import SamplingParams
from mini_engine.weights import load_qwen2_model


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
    )


def test_lru_vs_lfu_eviction_policy():
    def run_policy(policy: str) -> tuple[bool, bool, int]:
        # 3-block pool (block_size=4):
        #   A (full block + 1 tail) -> block A stays cached after free (1 cached, 2 free)
        #   B (full block + 1 tail) -> block B stays cached after free (2 cached, 1 free)
        #   C (full block + 1 tail, needs 2 blocks) -> uses 1 free + evicts 1 cached block
        cache = PagedKVCache(
            _tiny_config(),
            num_blocks=3,
            block_size=4,
            device="cpu",
            dtype=torch.float16,
            enable_prefix_caching=True,
            eviction_policy=policy,
        )
        prompt_a = [10, 11, 12, 13, 99]
        prompt_b = [20, 21, 22, 23, 99]
        prompt_c = [30, 31, 32, 33, 99]

        # Touch A three times (hot, older than B)
        for i in range(3):
            sid = f"a_{i}"
            cache.allocate_sequence_with_prefix(sid, prompt_a, initial_tokens=5)
            cache.set_seq_len(sid, 5)
            cache.register_prefix_blocks(sid, prompt_a)
            cache.free(sid)

        # Touch B once (cold, more recent than A)
        cache.allocate_sequence_with_prefix("b_0", prompt_b, initial_tokens=5)
        cache.set_seq_len("b_0", 5)
        cache.register_prefix_blocks("b_0", prompt_b)
        cache.free("b_0")

        assert cache.num_cached_blocks == 2
        assert cache.total_evictions == 0

        # C requires 2 blocks; only 1 unallocated block is free -> must evict 1 cached block
        cache.allocate_sequence_with_prefix("c_0", prompt_c, initial_tokens=5)
        assert cache.total_evictions == 1
        cache.free("c_0")

        a_survived = len(cache._preview_prefix_match(prompt_a)) == 1
        b_survived = len(cache._preview_prefix_match(prompt_b)) == 1
        return a_survived, b_survived, cache.total_evictions

    lru_a, lru_b, lru_ev = run_policy("lru")
    lfu_a, lfu_b, lfu_ev = run_policy("lfu")

    # LRU evicts older A and keeps newer B
    assert lru_ev == 1 and (lru_a is False) and (lru_b is True)
    # LFU evicts low-frequency B and keeps hot A
    assert lfu_ev == 1 and (lfu_a is True) and (lfu_b is False)


@pytest.fixture(scope="module")
def loaded_model():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR)
    model = load_qwen2_model(DEFAULT_MODEL_DIR, device="cuda:0", dtype=torch.float16)
    yield model, tokenizer
    del model
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def test_prefix_caching_matches_uncached_and_hits(loaded_model):
    model, tokenizer = loaded_model
    shared_system = (
        "You are a precise coding assistant. Always answer concisely in one sentence. "
        "Follow instructions carefully and do not add extra commentary. "
    )
    prompt_1 = shared_system + "Question: What is the capital of Japan?"
    prompt_2 = shared_system + "Question: What is the capital of France?"

    ids_1 = tokenizer.encode(prompt_1, add_special_tokens=False)
    ids_2 = tokenizer.encode(prompt_2, add_special_tokens=False)
    params = SamplingParams(max_new_tokens=16, do_sample=False)

    # Baseline without prefix caching
    no_cache_engine = LLMEngine(
        model,
        tokenizer,
        config=EngineConfig(
            block_size=8,
            num_kv_blocks=128,
            enable_prefix_caching=False,
            chunked_prefill_size=None,
        ),
        device="cuda:0",
    )
    r_base = no_cache_engine.add_request(ids_2, params=params)
    while no_cache_engine.has_unfinished_requests():
        no_cache_engine.step()
    baseline_ids = no_cache_engine.requests[r_base].generated_ids

    # Prefix-cached engine: run prompt_1 first, then prompt_2
    cached_engine = LLMEngine(
        model,
        tokenizer,
        config=EngineConfig(
            block_size=8,
            num_kv_blocks=128,
            enable_prefix_caching=True,
            eviction_policy="lru",
            chunked_prefill_size=None,
        ),
        device="cuda:0",
    )
    r1 = cached_engine.add_request(ids_1, params=params)
    while cached_engine.has_unfinished_requests():
        cached_engine.step()

    assert cached_engine.requests[r1].cached_prefix_tokens == 0
    assert cached_engine.kv_cache.num_cached_blocks > 0

    r2 = cached_engine.add_request(ids_2, params=params)
    while cached_engine.has_unfinished_requests():
        cached_engine.step()

    assert cached_engine.requests[r2].cached_prefix_tokens >= 16
    assert cached_engine.requests[r2].generated_ids == baseline_ids
    assert cached_engine.stats()["prefix_cache_hit_rate_pct"] > 0.0
    assert cached_engine.kv_cache.num_used_blocks == 0


@torch.no_grad()
def test_chunked_prefill_matches_full_prefill_and_interleaves(loaded_model):
    model, tokenizer = loaded_model
    long_prompt = (
        "Summarize the following note in one short sentence: "
        "Modern LLM inference engines split GPU memory into fixed-size KV cache blocks "
        "and process long prompts in smaller chunks so active streaming users do not stall "
        "while a new long prompt is being read."
    )
    short_prompt = "Count: 1, 2, 3,"
    long_ids = tokenizer.encode(long_prompt, add_special_tokens=False)
    short_ids = tokenizer.encode(short_prompt, add_special_tokens=False)
    assert len(long_ids) > 32

    params = SamplingParams(max_new_tokens=16, do_sample=False)

    # Full prefill baseline
    full_engine = LLMEngine(
        model,
        tokenizer,
        config=EngineConfig(
            block_size=16,
            num_kv_blocks=128,
            enable_prefix_caching=False,
            chunked_prefill_size=None,
        ),
        device="cuda:0",
    )
    rf = full_engine.add_request(long_ids, params=params)
    while full_engine.has_unfinished_requests():
        full_engine.step()
    full_out = full_engine.requests[rf].generated_ids

    # Chunked prefill (chunk_size=16) interleaved with a concurrent short decode request
    chunk_engine = LLMEngine(
        model,
        tokenizer,
        config=EngineConfig(
            block_size=16,
            num_kv_blocks=128,
            enable_prefix_caching=True,
            chunked_prefill_size=16,
        ),
        device="cuda:0",
    )
    r_short = chunk_engine.add_request(short_ids, params=params)
    r_long = chunk_engine.add_request(long_ids, params=params)

    # First step processes only 16 tokens of r_long, so r_long must still be prefilling
    chunk_engine.step()
    assert chunk_engine.requests[r_long].prefill_done is False
    assert chunk_engine.requests[r_long].prefill_pos == 16
    assert chunk_engine.requests[r_short].prefill_done is True

    while chunk_engine.has_unfinished_requests():
        chunk_engine.step()

    assert chunk_engine.requests[r_long].generated_ids == full_out
    assert chunk_engine.kv_cache.num_used_blocks == 0


@torch.no_grad()
def test_eviction_and_recompute_under_tight_gpu_pool(loaded_model):
    model, tokenizer = loaded_model
    p1 = "Topic Alpha: " + "alpha " * 20 + "Answer with one word:"
    p2 = "Topic Beta: " + "beta " * 20 + "Answer with one word:"
    ids1 = tokenizer.encode(p1, add_special_tokens=False)
    ids2 = tokenizer.encode(p2, add_special_tokens=False)
    params = SamplingParams(max_new_tokens=6, do_sample=False)

    # Tight pool: enough for 1 request at a time, forces eviction when p2 arrives
    needed_blocks = max((len(ids1) + 6 + 7) // 8, (len(ids2) + 6 + 7) // 8)
    engine = LLMEngine(
        model,
        tokenizer,
        config=EngineConfig(
            block_size=8,
            num_kv_blocks=needed_blocks + 1,
            enable_prefix_caching=True,
            eviction_policy="lfu",
            chunked_prefill_size=16,
        ),
        device="cuda:0",
    )

    r1 = engine.add_request(ids1, params=params)
    while engine.has_unfinished_requests():
        engine.step()
    out1_first = engine.requests[r1].generated_ids

    # p2 forces eviction of p1's cached blocks
    r2 = engine.add_request(ids2, params=params)
    while engine.has_unfinished_requests():
        engine.step()
    assert engine.kv_cache.total_evictions > 0

    # Re-running p1 recomputes evicted blocks cleanly and matches first run identically
    r1_again = engine.add_request(ids1, params=params)
    while engine.has_unfinished_requests():
        engine.step()
    assert engine.requests[r1_again].generated_ids == out1_first
    assert engine.kv_cache.num_used_blocks == 0
