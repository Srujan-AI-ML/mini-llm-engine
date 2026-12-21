# Cell 1: Paged KV Cache with fixed-size GPU blocks and block table allocator
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from mini_engine.config import ModelConfig


class OutOfKVCacheMemoryError(RuntimeError):
    """Raised when the paged KV cache does not have enough free blocks."""


@dataclass
class PagedBatchMetadata:
    """Describes a packed continuous-batching step across multiple sequences."""

    seq_ids: List[str]
    query_lens: List[int]
    past_lens: List[int]


class PagedKVCache:
    """
    GPU KV cache divided into fixed-size blocks shared dynamically across sequences.
    Tensor layout: (num_layers, num_blocks, num_kv_heads, block_size, head_dim)
    """

    def __init__(
        self,
        config: ModelConfig,
        num_blocks: int = 256,
        block_size: int = 16,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.float16,
    ):
        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")
        if block_size < 1:
            raise ValueError("block_size must be >= 1")

        self.num_layers = config.num_hidden_layers
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.device = torch.device(device)
        self.dtype = dtype

        pool_shape = (
            self.num_layers,
            self.num_blocks,
            self.num_kv_heads,
            self.block_size,
            self.head_dim,
        )
        self.k_blocks = torch.empty(pool_shape, dtype=dtype, device=self.device)
        self.v_blocks = torch.empty(pool_shape, dtype=dtype, device=self.device)

        # Stack of free physical block IDs (pop allocates 0, 1, 2, ... in order)
        self.free_blocks: List[int] = list(range(num_blocks - 1, -1, -1))
        self.block_tables: Dict[str, List[int]] = {}
        self.seq_lens: Dict[str, int] = {}

    @classmethod
    def from_memory_budget(
        cls,
        config: ModelConfig,
        memory_budget_bytes: int,
        block_size: int = 16,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.float16,
    ) -> "PagedKVCache":
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        bytes_per_block = (
            2
            * config.num_hidden_layers
            * config.num_key_value_heads
            * block_size
            * config.head_dim
            * elem_bytes
        )
        num_blocks = max(1, memory_budget_bytes // bytes_per_block)
        return cls(
            config=config,
            num_blocks=num_blocks,
            block_size=block_size,
            device=device,
            dtype=dtype,
        )

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - len(self.free_blocks)

    def memory_bytes(self) -> int:
        return (
            self.k_blocks.numel() * self.k_blocks.element_size()
            + self.v_blocks.numel() * self.v_blocks.element_size()
        )

    def blocks_needed(self, num_tokens: int) -> int:
        if num_tokens <= 0:
            return 0
        return (num_tokens + self.block_size - 1) // self.block_size

    def can_allocate(self, seq_id: str, total_tokens: int) -> bool:
        needed = self.blocks_needed(total_tokens)
        current = len(self.block_tables.get(seq_id, []))
        additional = max(0, needed - current)
        return additional <= len(self.free_blocks)

    def ensure_capacity(self, seq_id: str, total_tokens: int) -> None:
        """Reserve enough physical blocks for `seq_id` to hold `total_tokens`."""
        needed = self.blocks_needed(total_tokens)
        current_table = self.block_tables.get(seq_id)
        current_count = len(current_table) if current_table is not None else 0
        additional = max(0, needed - current_count)

        if additional > len(self.free_blocks):
            raise OutOfKVCacheMemoryError(
                f"KV cache out of memory: sequence '{seq_id}' requires {additional} "
                f"additional block(s) ({additional * self.block_size} tokens), "
                f"but only {len(self.free_blocks)}/{self.num_blocks} blocks are free."
            )

        if current_table is None:
            current_table = []
            self.block_tables[seq_id] = current_table
            self.seq_lens[seq_id] = 0

        for _ in range(additional):
            current_table.append(self.free_blocks.pop())

    def append_and_gather(
        self,
        seq_id: str,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Write new K/V tokens of shape (1, num_kv_heads, q_len, head_dim) at
        [start_pos : start_pos + q_len], then gather the full sequence K/V.
        """
        q_len = k.shape[2]
        total_len = start_pos + q_len
        table = self.block_tables[seq_id]

        # Write in contiguous block-aligned chunks
        pos = start_pos
        written = 0
        while written < q_len:
            logical_block = pos // self.block_size
            offset = pos % self.block_size
            take = min(q_len - written, self.block_size - offset)
            phys_block = table[logical_block]

            self.k_blocks[layer_idx, phys_block, :, offset : offset + take, :] = k[
                0, :, written : written + take, :
            ]
            self.v_blocks[layer_idx, phys_block, :, offset : offset + take, :] = v[
                0, :, written : written + take, :
            ]
            pos += take
            written += take

        # Gather active blocks in logical order -> (1, num_kv_heads, total_len, head_dim)
        num_used = self.blocks_needed(total_len)
        used_blocks = table[:num_used]
        k_gathered = self.k_blocks[layer_idx, used_blocks]
        v_gathered = self.v_blocks[layer_idx, used_blocks]

        k_full = (
            k_gathered.permute(1, 0, 2, 3)
            .reshape(1, self.num_kv_heads, -1, self.head_dim)[:, :, :total_len, :]
        )
        v_full = (
            v_gathered.permute(1, 0, 2, 3)
            .reshape(1, self.num_kv_heads, -1, self.head_dim)[:, :, :total_len, :]
        )
        return k_full, v_full

    def set_seq_len(self, seq_id: str, new_len: int) -> None:
        self.seq_lens[seq_id] = new_len

    def free(self, seq_id: str) -> None:
        """Release all physical blocks held by `seq_id` back to the free pool."""
        table = self.block_tables.pop(seq_id, None)
        self.seq_lens.pop(seq_id, None)
        if table:
            self.free_blocks.extend(reversed(table))
