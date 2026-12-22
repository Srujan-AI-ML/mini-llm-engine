# Cell 4: Numerical and end-to-end parity tests for Triton RMSNorm, SwiGLU, and Paged Decode Attention
import math

import pytest
import torch
import torch.nn.functional as F

from mini_engine.config import ModelConfig
from mini_engine.engine import EngineConfig, LLMEngine
from mini_engine.model import Qwen2RMSNorm, repeat_kv
from mini_engine.paged_cache import PagedKVCache
from mini_engine.sampler import SamplingParams
from mini_engine.triton_kernels import (
    TRITON_AVAILABLE,
    triton_paged_decode_attention,
    triton_rmsnorm,
    triton_swiglu,
)

pytestmark = pytest.mark.skipif(
    not (TRITON_AVAILABLE and torch.cuda.is_available()),
    reason="Triton and CUDA are required",
)


def test_triton_rmsnorm_matches_pytorch():
    torch.manual_seed(0)
    hidden = 2048
    x = torch.randn((4, 37, hidden), device="cuda:0", dtype=torch.float16)
    norm = Qwen2RMSNorm(hidden, eps=1e-6).to(device="cuda:0", dtype=torch.float16)
    norm.weight.data.uniform_(0.5, 1.5)

    norm.use_triton = False
    ref = norm(x)
    out = triton_rmsnorm(x, norm.weight, eps=1e-6)

    max_diff = (out - ref).abs().max().item()
    assert max_diff < 5e-3, f"Triton RMSNorm max_diff too large: {max_diff}"


def test_triton_swiglu_matches_pytorch():
    torch.manual_seed(1)
    gate = torch.randn((3, 29, 11008), device="cuda:0", dtype=torch.float16)
    up = torch.randn((3, 29, 11008), device="cuda:0", dtype=torch.float16)

    ref_fp32 = (F.silu(gate.float()) * up.float()).to(torch.float16)
    ref_fp16 = F.silu(gate) * up
    out = triton_swiglu(gate, up)

    # Fused FP32 Triton kernel should closely match true FP32 math and stay within 1 FP16 ULP of PyTorch FP16
    torch.testing.assert_close(out, ref_fp32, rtol=1e-3, atol=2e-3)
    torch.testing.assert_close(out, ref_fp16, rtol=1e-2, atol=1e-2)


def test_triton_paged_decode_attention_matches_pytorch():
    torch.manual_seed(2)
    num_seqs = 4
    num_q_heads = 16
    num_kv_heads = 2
    head_dim = 128
    block_size = 16
    num_kv_groups = num_q_heads // num_kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    tiny_cfg = ModelConfig(
        vocab_size=100,
        hidden_size=num_q_heads * head_dim,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
    )
    cache = PagedKVCache(tiny_cfg, num_blocks=64, block_size=block_size, device="cuda:0", dtype=torch.float16)

    # Varying lengths crossing multiple non-contiguous blocks
    seq_lens = [1, 17, 45, 73]
    q = torch.randn((num_seqs, num_q_heads, head_dim), device="cuda:0", dtype=torch.float16)
    ref_outputs = []

    max_blocks = max((sl + block_size - 1) // block_size for sl in seq_lens)
    bt_rows = []

    for i, sl in enumerate(seq_lens):
        sid = f"seq_{i}"
        cache.ensure_capacity(sid, sl)
        k_seq = torch.randn((1, num_kv_heads, sl, head_dim), device="cuda:0", dtype=torch.float16)
        v_seq = torch.randn((1, num_kv_heads, sl, head_dim), device="cuda:0", dtype=torch.float16)
        k_full, v_full = cache.append_and_gather(sid, 0, k_seq, v_seq, start_pos=0)
        cache.set_seq_len(sid, sl)

        # PyTorch reference attention
        k_rep = repeat_kv(k_full, num_kv_groups)
        v_rep = repeat_kv(v_full, num_kv_groups)
        q_i = q[i : i + 1].unsqueeze(2)  # (1, num_q_heads, 1, head_dim)
        scores = torch.matmul(q_i, k_rep.transpose(2, 3)) * scale
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(torch.float16)
        ref_outputs.append(torch.matmul(probs, v_rep).squeeze(2))  # (1, num_q_heads, head_dim)

        table = cache.block_tables[sid]
        used = (sl + block_size - 1) // block_size
        bt_rows.append(table[:used] + [0] * (max_blocks - used))

    ref = torch.cat(ref_outputs, dim=0)
    block_tables = torch.tensor(bt_rows, dtype=torch.int32, device="cuda:0")
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device="cuda:0")

    out = triton_paged_decode_attention(
        q=q,
        k_cache=cache.k_blocks[0],
        v_cache=cache.v_blocks[0],
        block_tables=block_tables,
        seq_lens=seq_lens_t,
        scale=scale,
    )

    max_diff = (out - ref).abs().max().item()
    assert max_diff < 5e-3, f"Triton Paged Decode Attention max_diff too large: {max_diff}"


@torch.no_grad()
def test_qwen3b_triton_matches_pytorch_end_to_end(qwen_model_bundle):
    model, tokenizer = qwen_model_bundle
    prompts = [
        "Explain why Triton GPU kernels speed up paged attention in one sentence:",
        "Write a Python function to reverse a linked list:\n```python\n",
    ]
    prompt_ids_list = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    params = SamplingParams(max_new_tokens=20, do_sample=False)

    def run_engine(use_triton: bool):
        eng = LLMEngine(
            model,
            tokenizer,
            config=EngineConfig(
                max_active_requests=4,
                block_size=16,
                num_kv_blocks=128,
                enable_prefix_caching=True,
                chunked_prefill_size=64,
                use_triton=use_triton,
            ),
            device="cuda:0",
        )
        rids = [eng.add_request(ids, params=params) for ids in prompt_ids_list]
        while eng.has_unfinished_requests():
            eng.step()
        assert eng.kv_cache.num_used_blocks == 0
        return [eng.requests[r].generated_ids for r in rids]

    pt_outs = run_engine(use_triton=False)
    tr_outs = run_engine(use_triton=True)

    # Restore default Triton enabled
    model.set_use_triton(True)
    assert tr_outs == pt_outs, f"Triton 3B output diverged!\nTriton:  {tr_outs}\nPyTorch: {pt_outs}"
