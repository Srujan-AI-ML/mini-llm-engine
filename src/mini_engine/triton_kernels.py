# Cell 1: Custom Triton GPU kernels with multi-GPU CUDA device context guards
import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


if TRITON_AVAILABLE:

    @triton.jit
    def _rmsnorm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_x,
        stride_y,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N

        x_raw = tl.load(x_ptr + row_idx * stride_x + cols, mask=mask, other=0.0)
        w_raw = tl.load(w_ptr + cols, mask=mask, other=0.0)

        x_fp32 = x_raw.to(tl.float32)
        mean_sq = tl.sum(x_fp32 * x_fp32, axis=0) / N
        rstd = 1.0 / tl.sqrt(mean_sq + eps)

        y_row = (x_fp32 * rstd).to(x_raw.dtype) * w_raw
        tl.store(y_ptr + row_idx * stride_y + cols, y_row, mask=mask)

    @triton.jit
    def _swiglu_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        g_raw = tl.load(gate_ptr + offs, mask=mask, other=0.0)
        u_raw = tl.load(up_ptr + offs, mask=mask, other=0.0)

        g = g_raw.to(tl.float32)
        u = u_raw.to(tl.float32)
        out = (g * tl.sigmoid(g) * u).to(g_raw.dtype)

        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _paged_decode_attn_kernel(
        q_ptr,
        k_cache_ptr,
        v_cache_ptr,
        block_tables_ptr,
        seq_lens_ptr,
        out_ptr,
        stride_q_seq,
        stride_q_head,
        stride_q_dim,
        stride_kv_blk,
        stride_kv_head,
        stride_kv_tok,
        stride_kv_dim,
        stride_bt_seq,
        stride_bt_blk,
        stride_o_seq,
        stride_o_head,
        stride_o_dim,
        scale,
        num_kv_groups,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        seq_idx = tl.program_id(0)
        q_head_idx = tl.program_id(1)
        kv_head_idx = q_head_idx // num_kv_groups

        seq_len = tl.load(seq_lens_ptr + seq_idx)
        num_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE

        offs_d = tl.arange(0, HEAD_DIM)
        offs_t = tl.arange(0, BLOCK_SIZE)

        q_offs = seq_idx * stride_q_seq + q_head_idx * stride_q_head + offs_d * stride_q_dim
        q_raw = tl.load(q_ptr + q_offs)
        q = q_raw.to(tl.float32)

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        for blk_idx in range(0, num_blocks):
            phys_block = tl.load(
                block_tables_ptr + seq_idx * stride_bt_seq + blk_idx * stride_bt_blk
            ).to(tl.int64)

            kv_base = phys_block * stride_kv_blk + kv_head_idx * stride_kv_head
            kv_offs = offs_t[:, None] * stride_kv_tok + offs_d[None, :] * stride_kv_dim

            tok_pos = blk_idx * BLOCK_SIZE + offs_t
            tok_mask = tok_pos < seq_len

            k_tile = tl.load(
                k_cache_ptr + kv_base + kv_offs, mask=tok_mask[:, None], other=0.0
            ).to(tl.float32)
            v_tile = tl.load(
                v_cache_ptr + kv_base + kv_offs, mask=tok_mask[:, None], other=0.0
            ).to(tl.float32)

            qk = tl.sum(q[None, :] * k_tile, axis=1) * scale
            qk = tl.where(tok_mask, qk, -float("inf"))

            m_blk = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)

            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new

        out = (acc / l_i).to(q_raw.dtype)
        out_offs = seq_idx * stride_o_seq + q_head_idx * stride_o_head + offs_d * stride_o_dim
        tl.store(out_ptr + out_offs, out)


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused Triton RMSNorm over the last dimension of a CUDA tensor."""
    if not TRITON_AVAILABLE or not x.is_cuda:
        raise RuntimeError("triton_rmsnorm requires CUDA and Triton.")

    orig_shape = x.shape
    hidden = orig_shape[-1]
    block_size = triton.next_power_of_2(hidden)
    if block_size > 8192:
        raise ValueError(f"Hidden size {hidden} exceeds single-pass Triton RMSNorm limit (8192).")

    x_2d = x.contiguous().view(-1, hidden)
    y_2d = torch.empty_like(x_2d)
    w_contig = weight.contiguous()
    num_rows = x_2d.shape[0]
    num_warps = 4 if block_size <= 1024 else 8

    with torch.cuda.device(x.device):
        _rmsnorm_kernel[(num_rows,)](
            x_2d,
            w_contig,
            y_2d,
            x_2d.stride(0),
            y_2d.stride(0),
            hidden,
            eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    return y_2d.view(orig_shape)


def triton_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused Triton SiLU(gate) * up."""
    if not TRITON_AVAILABLE or not gate.is_cuda:
        raise RuntimeError("triton_swiglu requires CUDA and Triton.")

    g_flat = gate.contiguous().view(-1)
    u_flat = up.contiguous().view(-1)
    out = torch.empty_like(g_flat)
    n_elements = g_flat.numel()
    block_size = 1024
    grid = (triton.cdiv(n_elements, block_size),)

    with torch.cuda.device(gate.device):
        _swiglu_kernel[grid](
            g_flat,
            u_flat,
            out,
            n_elements,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )
    return out.view(gate.shape)


def triton_paged_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Fused Triton Paged Decode Attention (q_len == 1 per sequence)."""
    if not TRITON_AVAILABLE or not q.is_cuda:
        raise RuntimeError("triton_paged_decode_attention requires CUDA and Triton.")

    q_c = q.contiguous()
    bt_c = block_tables.contiguous()
    sl_c = seq_lens.contiguous()

    num_seqs, num_q_heads, head_dim = q_c.shape
    _, num_kv_heads, block_size, _ = k_cache.shape
    num_kv_groups = num_q_heads // num_kv_heads

    if not is_power_of_two(block_size) or not is_power_of_two(head_dim):
        raise ValueError(
            f"Triton paged decode attention requires power-of-2 block_size ({block_size}) "
            f"and head_dim ({head_dim})."
        )

    out = torch.empty_like(q_c)
    grid = (num_seqs, num_q_heads)

    with torch.cuda.device(q.device):
        _paged_decode_attn_kernel[grid](
            q_c,
            k_cache,
            v_cache,
            bt_c,
            sl_c,
            out,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            bt_c.stride(0),
            bt_c.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            scale,
            num_kv_groups,
            BLOCK_SIZE=block_size,
            HEAD_DIM=head_dim,
            num_warps=4,
        )
    return out
