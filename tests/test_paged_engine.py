# Cell 4: Unit and GPU parity tests for PagedKVCache and continuous batching LLMEngine
import gc

import pytest
import torch
from transformers import AutoTokenizer

from mini_engine.cli import TextGenerator
from mini_engine.config import DEFAULT_MODEL_DIR, ModelConfig
from mini_engine.engine import (
    EngineConfig,
    LLMEngine,
    RequestLimitError,
    RequestStatus,
)
from mini_engine.paged_cache import OutOfKVCacheMemoryError, PagedKVCache
from mini_engine.sampler import SamplingParams
from mini_engine.weights import load_qwen2_model


def test_paged_cache_allocation_free_and_oom():
    tiny_cfg = ModelConfig(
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
    cache = PagedKVCache(tiny_cfg, num_blocks=3, block_size=4, device="cpu", dtype=torch.float16)

    cache.ensure_capacity("s1", 5)  # needs 2 blocks
    assert cache.num_used_blocks == 2
    assert cache.num_free_blocks == 1

    cache.ensure_capacity("s2", 4)  # needs 1 block
    assert cache.num_free_blocks == 0

    with pytest.raises(OutOfKVCacheMemoryError):
        cache.ensure_capacity("s3", 1)
    assert "s3" not in cache.block_tables  # Failed allocation must not leak table entry

    cache.free("s1")
    assert cache.num_free_blocks == 2
    cache.free("s2")
    assert cache.num_used_blocks == 0


@pytest.fixture(scope="module")
def loaded_model():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR)
    model = load_qwen2_model(DEFAULT_MODEL_DIR, device="cuda:0", dtype=torch.float16)
    yield model, tokenizer
    del model
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def test_paged_engine_matches_v01_simple_cache(loaded_model):
    model, tokenizer = loaded_model
    prompt = "Explain why paged KV caching prevents GPU memory fragmentation:"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    params = SamplingParams(max_new_tokens=20, do_sample=False)

    # v0.1 baseline
    v01_gen = TextGenerator(model, tokenizer, device="cuda:0")
    v01_ids, _, _ = v01_gen.generate(prompt, params=params)

    # v0.2 paged engine (use small block_size=8 to force multi-block crossing)
    engine = LLMEngine(
        model,
        tokenizer,
        config=EngineConfig(block_size=8, num_kv_blocks=64),
        device="cuda:0",
    )
    req_id = engine.add_request(prompt_ids, params=params)
    while engine.has_unfinished_requests():
        engine.step()

    v02_ids = engine.requests[req_id].generated_ids
    assert v02_ids == v01_ids, f"Paged engine diverged!\nPaged: {v02_ids}\nv0.1:  {v01_ids}"
    assert engine.kv_cache.num_used_blocks == 0


@torch.no_grad()
def test_continuous_batching_mixed_prefill_decode_and_cancellation(loaded_model):
    model, tokenizer = loaded_model
    prompts = [
        "1 + 1 equals",
        "List three colors in a rainbow:",
        "Write a short one-line Python loop:",
    ]
    params = SamplingParams(max_new_tokens=16, do_sample=False)

    # Compute single-user v0.1 baselines for prompt 0 and prompt 2
    v01_gen = TextGenerator(model, tokenizer, device="cuda:0")
    baseline_0, _, _ = v01_gen.generate(prompts[0], params=params)
    baseline_2, _, _ = v01_gen.generate(prompts[2], params=params)

    engine = LLMEngine(
        model,
        tokenizer,
        config=EngineConfig(max_active_requests=4, block_size=8, num_kv_blocks=128),
        device="cuda:0",
    )

    # Start with requests 0 and 1
    r0 = engine.add_request(tokenizer.encode(prompts[0], add_special_tokens=False), params=params)
    r1 = engine.add_request(tokenizer.encode(prompts[1], add_special_tokens=False), params=params)
    r2 = None

    step_num = 0
    while engine.has_unfinished_requests():
        # At step 3, inject request 2 (tests mixed prefill + decode) and cancel request 1
        if step_num == 3:
            r2 = engine.add_request(
                tokenizer.encode(prompts[2], add_special_tokens=False), params=params
            )
            assert engine.cancel_request(r1) is True
            assert engine.requests[r1].status == RequestStatus.CANCELLED
        engine.step()
        step_num += 1

    assert r2 is not None
    assert engine.requests[r0].generated_ids == baseline_0
    assert engine.requests[r2].generated_ids == baseline_2
    assert engine.requests[r1].finish_reason == "cancelled"
    assert engine.kv_cache.num_used_blocks == 0


@torch.no_grad()
def test_request_limits_and_runtime_oom(loaded_model):
    model, tokenizer = loaded_model
    engine = LLMEngine(
        model,
        tokenizer,
        config=EngineConfig(
            max_active_requests=2,
            max_waiting_requests=1,
            max_prompt_tokens=32,
            max_new_tokens_limit=64,
            block_size=8,
            num_kv_blocks=2,  # Only 16 total tokens of KV space
        ),
        device="cuda:0",
    )

    # Prompt exceeds max_prompt_tokens
    with pytest.raises(RequestLimitError):
        engine.add_request([1] * 40, params=SamplingParams(max_new_tokens=4))

    # Prompt fits max_prompt_tokens (24 <= 32) but exceeds total KV pool (16 tokens)
    with pytest.raises(OutOfKVCacheMemoryError):
        engine.add_request([1] * 24, params=SamplingParams(max_new_tokens=4))

    # Runtime decode OOM: prompt takes 10 tokens (2 blocks), generating 10 more overflows 16-token pool
    prompt_ids = tokenizer.encode("Count from one to twenty carefully:", add_special_tokens=False)[:10]
    req_id = engine.add_request(prompt_ids, params=SamplingParams(max_new_tokens=20, do_sample=False))

    oom_seen = False
    while engine.has_unfinished_requests():
        for out in engine.step():
            if out.request_id == req_id and out.finish_reason == "oom":
                oom_seen = True

    assert oom_seen, "Expected runtime decode OOM finish_reason='oom'"
    assert engine.requests[req_id].status == RequestStatus.FAILED
    assert engine.kv_cache.num_used_blocks == 0
