# Cell 1: Pre-allocated Simple KV Cache for v0.1
from typing import Tuple

import torch

from mini_engine.config import ModelConfig


class SimpleKVCache:
    """Pre-allocated per-layer KV cache storing compact pre-repeat_kv tensors."""

    def __init__(
        self,
        config: ModelConfig,
        max_seq_len: int = 2048,
        batch_size: int = 1,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.float16,
    ):
        self.num_layers = config.num_hidden_layers
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.max_seq_len = max_seq_len
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.dtype = dtype

        shape = (batch_size, self.num_kv_heads, max_seq_len, self.head_dim)
        self.k_cache = [
            torch.empty(shape, dtype=dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.v_cache = [
            torch.empty(shape, dtype=dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self._seq_lens = [0] * self.num_layers

    @property
    def seq_len(self) -> int:
        return self._seq_lens[0]

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append new K/V tensors for one layer and return the full cached prefix slice."""
        batch_size, _, new_tokens, _ = k.shape
        if batch_size > self.batch_size:
            raise ValueError(
                f"Batch size {batch_size} exceeds KV cache batch capacity {self.batch_size}"
            )

        start = self._seq_lens[layer_idx]
        end = start + new_tokens
        if end > self.max_seq_len:
            raise RuntimeError(
                f"KV cache capacity exceeded: tried to store {end} tokens "
                f"(max_seq_len={self.max_seq_len})."
            )

        self.k_cache[layer_idx][:batch_size, :, start:end, :] = k
        self.v_cache[layer_idx][:batch_size, :, start:end, :] = v
        self._seq_lens[layer_idx] = end

        return (
            self.k_cache[layer_idx][:batch_size, :, :end, :],
            self.v_cache[layer_idx][:batch_size, :, :end, :],
        )

    def truncate(self, new_len: int) -> None:
        """Roll back cached length to keep a valid prefix."""
        if new_len < 0 or new_len > self.seq_len:
            raise ValueError(f"Invalid truncate length {new_len} (current={self.seq_len})")
        self._seq_lens = [new_len] * self.num_layers

    def reset(self) -> None:
        """Clear all cached positions without reallocating GPU memory."""
        self._seq_lens = [0] * self.num_layers

    def memory_bytes(self) -> int:
        """Total GPU bytes reserved by this KV cache."""
        per_tensor = self.k_cache[0].numel() * self.k_cache[0].element_size()
        return per_tensor * 2 * self.num_layers
