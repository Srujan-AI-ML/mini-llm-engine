# Cell 2: Qwen2 architecture with optional custom Triton RMSNorm, SwiGLU, and Paged Decode Attention
from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_engine.cache import SimpleKVCache
from mini_engine.config import ModelConfig
from mini_engine.paged_cache import PagedBatchMetadata, PagedKVCache
from mini_engine.triton_kernels import (
    TRITON_AVAILABLE,
    is_power_of_two,
    triton_paged_decode_attention,
    triton_rmsnorm,
    triton_swiglu,
)


@dataclass
class PagedDecodeContext:
    """Precomputed GPU index tensors shared across all 36 layers during a pure decode step."""

    write_blocks: torch.Tensor
    write_offsets: torch.Tensor
    block_tables: torch.Tensor
    seq_lens: torch.Tensor


def _build_causal_mask(
    seq_len: int, past_len: int, dtype: torch.dtype, device: torch.device
) -> Optional[torch.Tensor]:
    if seq_len <= 1:
        return None
    total_len = past_len + seq_len
    mask = torch.zeros((seq_len, total_len), dtype=dtype, device=device)
    future_mask = torch.triu(
        torch.full(
            (seq_len, seq_len),
            fill_value=torch.finfo(dtype).min,
            dtype=dtype,
            device=device,
        ),
        diagonal=1,
    )
    mask[:, past_len:] = future_mask
    return mask[None, None, :, :]


class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        self.use_triton = TRITON_AVAILABLE

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_triton and TRITON_AVAILABLE and x.is_cuda and x.shape[-1] <= 8192:
            return triton_rmsnorm(x, self.weight, self.eps)
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        x_normed = x_fp32 * torch.rsqrt(variance + self.eps)
        return self.weight * x_normed.to(input_dtype)


class Qwen2RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float = 1000000.0):
        super().__init__()
        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_freq_expanded = (
            self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        )
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded @ position_ids_expanded).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=x.dtype)
        sin = emb.sin().to(dtype=x.dtype)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, seq_len, head_dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


class Qwen2Attention(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        self.use_triton = TRITON_AVAILABLE

        self.q_proj = nn.Linear(
            self.hidden_size, self.num_heads * self.head_dim, bias=True
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=True
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=True
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[SimpleKVCache] = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape

        q = (
            self.q_proj(hidden_states)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(hidden_states)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(hidden_states)
            .view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        attn_weights = torch.matmul(q, k.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_output = torch.matmul(attn_weights, v)

        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .reshape(batch_size, seq_len, self.num_heads * self.head_dim)
        )
        return self.o_proj(attn_output)

    def forward_paged(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        paged_cache: PagedKVCache,
        batch_meta: PagedBatchMetadata,
        decode_ctx: Optional[PagedDecodeContext] = None,
    ) -> torch.Tensor:
        """
        Packed ragged attention over a mixed prefill/decode batch.
        When `decode_ctx` is provided (pure decode + Triton enabled), bypasses
        Python loops, block-gather copies, and repeat_kv using the fused Triton kernel.
        """
        total_tokens = hidden_states.shape[1]

        q = (
            self.q_proj(hidden_states)
            .view(1, total_tokens, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(hidden_states)
            .view(1, total_tokens, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(hidden_states)
            .view(1, total_tokens, self.num_kv_heads, self.head_dim)
            .transpose(1, 2)
        )

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Fast path: fused Triton Paged Decode Attention (zero gather copy, zero repeat_kv)
        if decode_ctx is not None and self.use_triton and TRITON_AVAILABLE and q.is_cuda:
            k_layer = paged_cache.k_blocks[self.layer_idx]
            v_layer = paged_cache.v_blocks[self.layer_idx]
            k_layer[decode_ctx.write_blocks, :, decode_ctx.write_offsets, :] = k[0].transpose(0, 1)
            v_layer[decode_ctx.write_blocks, :, decode_ctx.write_offsets, :] = v[0].transpose(0, 1)

            q_decode = q[0].transpose(0, 1).contiguous()  # (num_seqs, num_heads, head_dim)
            attn_out = triton_paged_decode_attention(
                q=q_decode,
                k_cache=k_layer,
                v_cache=v_layer,
                block_tables=decode_ctx.block_tables,
                seq_lens=decode_ctx.seq_lens,
                scale=self.scaling,
            )
            attn_output = attn_out.reshape(1, total_tokens, self.num_heads * self.head_dim)
            return self.o_proj(attn_output)

        # General path: handles prefill, mixed prefill+decode, CPU, or Triton-off baseline
        outputs: List[torch.Tensor] = []
        offset = 0
        for seq_id, q_len, past_len in zip(
            batch_meta.seq_ids, batch_meta.query_lens, batch_meta.past_lens
        ):
            q_i = q[:, :, offset : offset + q_len, :]
            k_i = k[:, :, offset : offset + q_len, :]
            v_i = v[:, :, offset : offset + q_len, :]
            offset += q_len

            k_full, v_full = paged_cache.append_and_gather(
                seq_id=seq_id,
                layer_idx=self.layer_idx,
                k=k_i,
                v=v_i,
                start_pos=past_len,
            )
            k_full = repeat_kv(k_full, self.num_kv_groups)
            v_full = repeat_kv(v_full, self.num_kv_groups)

            attn_weights = torch.matmul(q_i, k_full.transpose(2, 3)) * self.scaling
            if q_len > 1:
                mask = _build_causal_mask(
                    seq_len=q_len,
                    past_len=past_len,
                    dtype=q_i.dtype,
                    device=q_i.device,
                )
                if mask is not None:
                    attn_weights = attn_weights + mask

            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q_i.dtype)
            outputs.append(torch.matmul(attn_weights, v_full))

        attn_output = torch.cat(outputs, dim=2)
        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .reshape(1, total_tokens, self.num_heads * self.head_dim)
        )
        return self.o_proj(attn_output)


class Qwen2MLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )
        self.use_triton = TRITON_AVAILABLE

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if self.use_triton and TRITON_AVAILABLE and x.is_cuda:
            return self.down_proj(triton_swiglu(gate, up))
        return self.down_proj(F.silu(gate) * up)


class Qwen2DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__()
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Qwen2Attention(config, layer_idx=layer_idx)
        self.post_attention_layernorm = Qwen2RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = Qwen2MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[SimpleKVCache] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

    def forward_paged(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        paged_cache: PagedKVCache,
        batch_meta: PagedBatchMetadata,
        decode_ctx: Optional[PagedDecodeContext] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn.forward_paged(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            paged_cache=paged_cache,
            batch_meta=batch_meta,
            decode_ctx=decode_ctx,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class Qwen2Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.use_triton = TRITON_AVAILABLE
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen2DecoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(
            head_dim=config.head_dim, rope_theta=config.rope_theta
        )

    def _build_decode_context(
        self,
        paged_cache: PagedKVCache,
        batch_meta: PagedBatchMetadata,
        device: torch.device,
    ) -> Optional[PagedDecodeContext]:
        if (
            not self.use_triton
            or not TRITON_AVAILABLE
            or device.type != "cuda"
            or not is_power_of_two(paged_cache.block_size)
            or not is_power_of_two(self.config.head_dim)
            or not all(q == 1 for q in batch_meta.query_lens)
        ):
            return None

        bs = paged_cache.block_size
        seq_lens_list = [p + 1 for p in batch_meta.past_lens]
        max_blocks = max((sl + bs - 1) // bs for sl in seq_lens_list)

        bt_rows: List[List[int]] = []
        write_blocks: List[int] = []
        write_offsets: List[int] = []

        for seq_id, past_len, sl in zip(
            batch_meta.seq_ids, batch_meta.past_lens, seq_lens_list
        ):
            table = paged_cache.block_tables[seq_id]
            used = (sl + bs - 1) // bs
            bt_rows.append(table[:used] + [0] * (max_blocks - used))
            write_blocks.append(table[past_len // bs])
            write_offsets.append(past_len % bs)

        return PagedDecodeContext(
            write_blocks=torch.tensor(write_blocks, dtype=torch.long, device=device),
            write_offsets=torch.tensor(write_offsets, dtype=torch.long, device=device),
            block_tables=torch.tensor(bt_rows, dtype=torch.int32, device=device),
            seq_lens=torch.tensor(seq_lens_list, dtype=torch.int32, device=device),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        kv_cache: Optional[SimpleKVCache] = None,
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        past_len = kv_cache.seq_len if kv_cache is not None else 0

        if position_ids is None:
            position_ids = (
                torch.arange(
                    past_len, past_len + seq_len, device=input_ids.device, dtype=torch.long
                )
                .unsqueeze(0)
                .expand(batch_size, -1)
            )

        hidden_states = self.embed_tokens(input_ids)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        causal_mask = _build_causal_mask(
            seq_len=seq_len,
            past_len=past_len,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask,
                kv_cache=kv_cache,
            )

        return self.norm(hidden_states)

    def forward_paged(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        paged_cache: PagedKVCache,
        batch_meta: PagedBatchMetadata,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        decode_ctx = self._build_decode_context(paged_cache, batch_meta, input_ids.device)

        for layer in self.layers:
            hidden_states = layer.forward_paged(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                paged_cache=paged_cache,
                batch_meta=batch_meta,
                decode_ctx=decode_ctx,
            )

        return self.norm(hidden_states)


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model = Qwen2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def set_use_triton(self, enabled: bool) -> None:
        flag = bool(enabled and TRITON_AVAILABLE)
        self.model.use_triton = flag
        self.model.norm.use_triton = flag
        for layer in self.model.layers:
            layer.input_layernorm.use_triton = flag
            layer.post_attention_layernorm.use_triton = flag
            layer.self_attn.use_triton = flag
            layer.mlp.use_triton = flag

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        kv_cache: Optional[SimpleKVCache] = None,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        hidden_states = self.model(
            input_ids=input_ids, position_ids=position_ids, kv_cache=kv_cache
        )
        if last_token_only:
            hidden_states = hidden_states[:, -1:, :]
        return self.lm_head(hidden_states)

    def forward_paged(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        paged_cache: PagedKVCache,
        batch_meta: PagedBatchMetadata,
    ) -> torch.Tensor:
        """Returns logits of shape (num_sequences, vocab_size) for the last token of each sequence."""
        hidden_states = self.model.forward_paged(
            input_ids=input_ids,
            position_ids=position_ids,
            paged_cache=paged_cache,
            batch_meta=batch_meta,
        )
        last_indices: List[int] = []
        cursor = 0
        for q_len in batch_meta.query_lens:
            cursor += q_len
            last_indices.append(cursor - 1)
        last_hidden = hidden_states[0, last_indices, :]
        return self.lm_head(last_hidden)
