# Cell 5: Unit and parity tests for sampling, KV cache, HF generation, and multi-turn chat
import gc

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_engine.cache import SimpleKVCache
from mini_engine.cli import ChatSession, TextGenerator
from mini_engine.config import DEFAULT_MODEL_DIR
from mini_engine.sampler import SamplingParams, sample_next_token
from mini_engine.weights import load_qwen2_model


def test_sampler_greedy_temperature_and_top_p():
    logits = torch.tensor([[1.0, 5.0, 2.0, -10.0]])

    # Greedy and temperature=0 must pick index 1
    assert sample_next_token(logits, SamplingParams(do_sample=False)).item() == 1
    assert sample_next_token(logits, SamplingParams(temperature=0.0)).item() == 1

    # Low top_p keeps only the dominant token (prob of index 1 is > 0.93)
    rng = torch.Generator().manual_seed(42)
    picks = [
        sample_next_token(
            logits, SamplingParams(temperature=1.0, top_p=0.5, do_sample=True), generator=rng
        ).item()
        for _ in range(20)
    ]
    assert all(p == 1 for p in picks)

    # Seeded sampling is reproducible
    flat_logits = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    seq1 = [
        sample_next_token(flat_logits, SamplingParams(temperature=1.0, top_p=1.0), g1).item()
        for _ in range(15)
    ]
    seq2 = [
        sample_next_token(flat_logits, SamplingParams(temperature=1.0, top_p=1.0), g2).item()
        for _ in range(15)
    ]
    assert seq1 == seq2


@pytest.fixture(scope="module")
def engine_bundle(qwen_model_bundle):
    return qwen_model_bundle


@torch.no_grad()
def test_kv_cache_matches_full_recompute(engine_bundle):
    model, tokenizer = engine_bundle
    prompt = "KV caching speeds up LLM decoding because"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    steps = 10

    cache = SimpleKVCache(model.config, max_seq_len=128, device="cuda:0", dtype=torch.float16)
    seq = list(prompt_ids)

    # Step 0: prefill vs full forward
    inp0 = torch.tensor([seq], dtype=torch.long, device="cuda:0")
    cached_logits = model(inp0, kv_cache=cache, last_token_only=True)[:, -1, :].float()
    uncached_logits = model(inp0, kv_cache=None, last_token_only=True)[:, -1, :].float()

    for step_idx in range(steps):
        cos_sim = F.cosine_similarity(cached_logits, uncached_logits, dim=-1).item()
        max_diff = (cached_logits - uncached_logits).abs().max().item()
        assert cos_sim > 0.9999, f"Step {step_idx} cosine sim dropped: {cos_sim}"
        assert max_diff < 0.1, f"Step {step_idx} max logit diff too large: {max_diff}"

        next_id = int(cached_logits.argmax(dim=-1).item())
        seq.append(next_id)

        step_in = torch.tensor([[next_id]], dtype=torch.long, device="cuda:0")
        full_in = torch.tensor([seq], dtype=torch.long, device="cuda:0")
        cached_logits = model(step_in, kv_cache=cache, last_token_only=True)[:, -1, :].float()
        uncached_logits = model(full_in, kv_cache=None, last_token_only=True)[:, -1, :].float()


@torch.no_grad()
def test_kv_cache_generation_matches_huggingface(engine_bundle):
    model, tokenizer = engine_bundle
    prompt = "Write a Python function to compute factorial:\n```python\n"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    steps = 15

    # Our engine on GPU 0
    gen = TextGenerator(model, tokenizer, device="cuda:0")
    our_ids = [
        tid
        for tid, _ in gen.stream_tokens(
            prompt_ids,
            params=SamplingParams(max_new_tokens=steps, do_sample=False),
        )
    ]

    # Hugging Face reference on GPU 1
    hf_device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    hf_model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_DIR,
        torch_dtype=torch.float16,
        device_map=hf_device,
    ).eval()

    hf_in = torch.tensor([prompt_ids], dtype=torch.long, device=hf_device)
    hf_out = hf_model.generate(
        hf_in,
        max_new_tokens=steps,
        do_sample=False,
    )
    hf_ids = hf_out[0, len(prompt_ids) :].tolist()

    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    assert our_ids == hf_ids, (
        f"HF generation mismatch!\nOurs: {tokenizer.decode(our_ids)!r}\n"
        f"HF:   {tokenizer.decode(hf_ids)!r}"
    )


@torch.no_grad()
def test_chat_session_reuses_kv_cache_across_turns(engine_bundle):
    model, tokenizer = engine_bundle
    gen = TextGenerator(model, tokenizer, device="cuda:0")
    session = ChatSession(gen, max_seq_len=1024)
    params = SamplingParams(max_new_tokens=20, do_sample=False)

    reply1 = session.reply("Remember this code word: BLUE-42. Just say OK.", params=params)
    stats1 = gen.last_stats
    assert reply1.strip() != ""
    assert stats1 is not None and stats1.cached_prefix_tokens == 0

    reply2 = session.reply("What was the code word?", params=params)
    stats2 = gen.last_stats
    assert stats2 is not None
    assert stats2.cached_prefix_tokens > 0, "Expected turn 2 to reuse turn 1 KV cache"
    assert stats2.prefill_tokens < stats2.prompt_tokens
    assert "BLUE-42" in reply2
