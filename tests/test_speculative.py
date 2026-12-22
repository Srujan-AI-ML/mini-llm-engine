# Cell 3: Mathematical, KV-rollback, and GPU parity tests for Speculative Decoding
import gc

import pytest
import torch
import torch.nn.functional as F

from mini_engine.sampler import SamplingParams
from mini_engine.settings import AppSettings, ensure_model_downloaded
from mini_engine.speculative import SpeculativeDecoder, speculative_verify_step
from mini_engine.weights import load_qwen2_model


def test_rejection_sampling_preserves_exact_target_distribution():
    """Monte Carlo verification that speculative sampling output matches target p(x) exactly."""
    p_target = torch.tensor([0.50, 0.25, 0.15, 0.10], dtype=torch.float32)
    q_draft = torch.tensor([0.15, 0.55, 0.20, 0.10], dtype=torch.float32)  # deliberately skewed

    # Construct exact log-probs for temperature=1.0, top_p=1.0
    target_logits = torch.log(p_target).unsqueeze(0).repeat(2, 1)  # shape (2, 4)
    params = SamplingParams(temperature=1.0, top_p=1.0, do_sample=True)

    rng_draft = torch.Generator().manual_seed(100)
    rng_verify = torch.Generator().manual_seed(200)

    counts = torch.zeros(4, dtype=torch.long)
    trials = 25000
    for _ in range(trials):
        d_tok = int(torch.multinomial(q_draft, num_samples=1, generator=rng_draft).item())
        emitted, _, _ = speculative_verify_step(
            draft_token_ids=[d_tok],
            draft_probs=[q_draft],
            target_logits=target_logits,
            params=params,
            generator=rng_verify,
        )
        # First emitted token must follow p_target exactly
        counts[emitted[0]] += 1

    empirical = counts.float() / trials
    tvd = 0.5 * (empirical - p_target).abs().sum().item()
    assert tvd < 0.02, f"Empirical distribution drifted from target! empirical={empirical}, p={p_target}, tvd={tvd}"


@pytest.fixture(scope="module")
def draft_05b_model():
    settings = AppSettings(model_id="Qwen/Qwen2.5-0.5B-Instruct", device="cuda:0")
    model_dir = ensure_model_downloaded(settings)
    draft = load_qwen2_model(model_dir, device="cuda:0", dtype=torch.float16)
    yield draft
    del draft
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def test_speculative_greedy_matches_target_3b_and_zero_cache_drift(
    qwen_model_bundle, draft_05b_model
):
    target_model, tokenizer = qwen_model_bundle
    decoder = SpeculativeDecoder(target_model, draft_05b_model, tokenizer, gamma=4)

    prompt = "Write a Python function to check if a number is prime:\n```python\ndef is_prime(n):\n"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    params = SamplingParams(max_new_tokens=24, do_sample=False)

    spec_ids, spec_text, stats = decoder.generate(prompt, params=params, gamma=4)
    assert len(spec_ids) == 24
    assert stats.drafted_tokens > 0
    assert stats.acceptance_rate > 0.4
    assert stats.tokens_per_target_pass > 1.5

    # Verify every emitted token against a single full-sequence forward pass of target 3B
    full_seq = torch.tensor([prompt_ids + spec_ids[:-1]], dtype=torch.long, device="cuda:0")
    full_logits = target_model(full_seq, kv_cache=None, last_token_only=False)[0]
    target_preds = full_logits[len(prompt_ids) - 1 :].argmax(dim=-1).tolist()

    matches = sum(1 for a, b in zip(spec_ids, target_preds) if a == b)
    # Allow at most 1 GEMM-vs-GEMV FP16 tie across 24 tokens; expect near-100% agreement
    assert matches >= len(spec_ids) - 1, (
        f"Speculative greedy diverged from target 3B! matches={matches}/{len(spec_ids)}\n"
        f"Spec:   {spec_ids}\nTarget: {target_preds}"
    )


@torch.no_grad()
def test_speculative_sampling_with_rollbacks(qwen_model_bundle, draft_05b_model):
    target_model, tokenizer = qwen_model_bundle
    decoder = SpeculativeDecoder(target_model, draft_05b_model, tokenizer, gamma=4)

    prompt = "Explain speculative decoding in two clear sentences:"
    params = SamplingParams(max_new_tokens=20, temperature=0.7, top_p=0.9, do_sample=True, seed=42)

    out_ids, text, stats = decoder.generate(prompt, params=params, gamma=4)
    assert 1 <= len(out_ids) <= 20
    assert text.strip() != ""
    assert stats.target_passes >= 1
    assert 0.0 <= stats.acceptance_rate <= 1.0


@torch.no_grad()
def test_speculative_boundary_lengths_and_gamma_1(qwen_model_bundle, draft_05b_model):
    target_model, tokenizer = qwen_model_bundle
    decoder = SpeculativeDecoder(target_model, draft_05b_model, tokenizer, gamma=1)

    prompt = "The capital of France is"

    # Boundary: max_new_tokens=1 (prefill-only emit)
    ids1, _, stats1 = decoder.generate(prompt, params=SamplingParams(max_new_tokens=1, do_sample=False))
    assert len(ids1) == 1
    assert stats1.target_passes == 0

    # Boundary: gamma=1, max_new_tokens=15 (tests repeated 2-token draft_pending when all accepted)
    ids15, text15, stats15 = decoder.generate(
        prompt, params=SamplingParams(max_new_tokens=15, do_sample=False), gamma=1
    )
    assert len(ids15) == 15
    assert "Paris" in text15
    assert stats15.drafted_tokens > 0
