# Cell 1: Paged KV Cache with block-level prefix caching and switchable LRU/LFU eviction
from dataclasses import dataclass
from typing import Dict, List, Literal, Sequence, Set, Tuple

import torch

from mini_engine.config import ModelConfig

EvictionPolicy = Literal["lru", "lfu"]


class OutOfKVCacheMemoryError(RuntimeError):
    """Raised when the paged KV cache has neither free nor evictable blocks."""


@dataclass
class PagedBatchMetadata:
    """Describes a packed continuous-batching step across multiple sequences."""

    seq_ids: List[str]
    query_lens: List[int]
    past_lens: List[int]


class PagedKVCache:
    """
    GPU KV cache divided into fixed-size blocks shared across sequences.
    Supports block-level prefix caching with reference counting and switchable
    eviction policies ("lru" or "lfu") for unreferenced cached blocks.
    """

    def __init__(
        self,
        config: ModelConfig,
        num_blocks: int = 256,
        block_size: int = 16,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.float16,
        enable_prefix_caching: bool = True,
        eviction_policy: EvictionPolicy = "lru",
    ):
        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")
        if block_size < 1:
            raise ValueError("block_size must be >= 1")
        if eviction_policy not in ("lru", "lfu"):
            raise ValueError(f"Unsupported eviction_policy: {eviction_policy!r}. Use 'lru' or 'lfu'.")

        self.num_layers = config.num_hidden_layers
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.device = torch.device(device)
        self.dtype = dtype
        self.enable_prefix_caching = enable_prefix_caching
        self.eviction_policy: EvictionPolicy = eviction_policy

        pool_shape = (
            self.num_layers,
            self.num_blocks,
            self.num_kv_heads,
            self.block_size,
            self.head_dim,
        )
        self.k_blocks = torch.empty(pool_shape, dtype=dtype, device=self.device)
        self.v_blocks = torch.empty(pool_shape, dtype=dtype, device=self.device)

        # Every block is in exactly one state:
        #   1) Active/pinned: ref_counts[bid] > 0
        #   2) Evictable cached: ref_counts[bid] == 0 and bid in self.evictable
        #   3) Unallocated free: ref_counts[bid] == 0 and bid in self.free_blocks
        self.free_blocks: List[int] = list(range(num_blocks - 1, -1, -1))
        self.evictable: Set[int] = set()
        self.ref_counts: List[int] = [0] * num_blocks

        self.block_tables: Dict[str, List[int]] = {}
        self.seq_lens: Dict[str, int] = {}

        # Prefix cache index & eviction metadata
        self.hash_to_block: Dict[int, int] = {}
        self.block_to_hash: Dict[int, int] = {}
        self.block_last_access: List[int] = [0] * num_blocks
        self.block_access_count: List[int] = [0] * num_blocks
        self._clock: int = 0

        # Telemetry counters
        self.prefix_cache_hit_tokens: int = 0
        self.prefix_cache_total_prompt_tokens: int = 0
        self.total_evictions: int = 0

    @classmethod
    def from_memory_budget(
        cls,
        config: ModelConfig,
        memory_budget_bytes: int,
        block_size: int = 16,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.float16,
        enable_prefix_caching: bool = True,
        eviction_policy: EvictionPolicy = "lru",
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
            enable_prefix_caching=enable_prefix_caching,
            eviction_policy=eviction_policy,
        )

    @property
    def num_cached_blocks(self) -> int:
        """Unreferenced blocks currently holding reusable prefix KV data."""
        return len(self.evictable)

    @property
    def num_unallocated_blocks(self) -> int:
        """Strictly empty blocks on the free list."""
        return len(self.free_blocks)

    @property
    def num_free_blocks(self) -> int:
        """Total blocks immediately allocatable (empty + evictable)."""
        return len(self.free_blocks) + len(self.evictable)

    @property
    def num_used_blocks(self) -> int:
        """Blocks currently pinned by active sequences."""
        return self.num_blocks - self.num_free_blocks

    @property
    def prefix_cache_hit_rate_pct(self) -> float:
        if self.prefix_cache_total_prompt_tokens == 0:
            return 0.0
        return round(
            100.0 * self.prefix_cache_hit_tokens / self.prefix_cache_total_prompt_tokens,
            1,
        )

    def memory_bytes(self) -> int:
        return (
            self.k_blocks.numel() * self.k_blocks.element_size()
            + self.v_blocks.numel() * self.v_blocks.element_size()
        )

    def blocks_needed(self, num_tokens: int) -> int:
        if num_tokens <= 0:
            return 0
        return (num_tokens + self.block_size - 1) // self.block_size

    def _compute_prefix_hashes(self, token_ids: Sequence[int], num_full_blocks: int) -> List[int]:
        hashes: List[int] = []
        parent_hash = 0
        bs = self.block_size
        for b in range(num_full_blocks):
            chunk = tuple(token_ids[b * bs : (b + 1) * bs])
            block_hash = hash((parent_hash, chunk))
            hashes.append(block_hash)
            parent_hash = block_hash
        return hashes

    def _preview_prefix_match(self, prompt_ids: Sequence[int]) -> List[int]:
        """Return physical block IDs matching the longest cached prefix (leaving >=1 token to prefill)."""
        if not self.enable_prefix_caching or len(prompt_ids) <= self.block_size:
            return []
        max_match_blocks = (len(prompt_ids) - 1) // self.block_size
        if max_match_blocks <= 0:
            return []

        hashes = self._compute_prefix_hashes(prompt_ids, max_match_blocks)
        matched: List[int] = []
        for h in hashes:
            phys_id = self.hash_to_block.get(h)
            if phys_id is None:
                break
            matched.append(phys_id)
        return matched

    def _select_eviction_victim(self) -> int:
        if self.eviction_policy == "lru":
            return min(self.evictable, key=lambda bid: self.block_last_access[bid])
        # LFU: lowest access count first, tie-break by oldest last_access
        return min(
            self.evictable,
            key=lambda bid: (self.block_access_count[bid], self.block_last_access[bid]),
        )

    def _allocate_one_block(self) -> int:
        if self.free_blocks:
            phys_id = self.free_blocks.pop()
        elif self.evictable:
            phys_id = self._select_eviction_victim()
            self.evictable.remove(phys_id)
            old_hash = self.block_to_hash.pop(phys_id, None)
            if old_hash is not None:
                self.hash_to_block.pop(old_hash, None)
            self.total_evictions += 1
        else:
            raise OutOfKVCacheMemoryError(
                f"KV cache out of memory: all {self.num_blocks} blocks are actively pinned."
            )

        self.ref_counts[phys_id] = 1
        self._clock += 1
        self.block_last_access[phys_id] = self._clock
        self.block_access_count[phys_id] = 1
        return phys_id

    def can_allocate(
        self,
        seq_id: str,
        total_tokens: int,
        prompt_ids: Sequence[int] | None = None,
    ) -> bool:
        needed = self.blocks_needed(total_tokens)
        if seq_id in self.block_tables:
            additional = max(0, needed - len(self.block_tables[seq_id]))
            return additional <= self.num_free_blocks

        matched = self._preview_prefix_match(prompt_ids) if prompt_ids is not None else []
        matched_evictable = sum(1 for bid in matched if bid in self.evictable)
        available_after_pin = self.num_free_blocks - matched_evictable
        additional = max(0, needed - len(matched))
        return additional <= available_after_pin

    def allocate_sequence_with_prefix(
        self,
        seq_id: str,
        prompt_ids: Sequence[int],
        initial_tokens: int,
    ) -> int:
        """
        Atomically attach any cached prefix blocks for `seq_id` and reserve enough
        blocks to hold `initial_tokens`. Returns the number of matched prefix tokens.
        """
        if seq_id in self.block_tables:
            raise ValueError(f"Sequence '{seq_id}' is already allocated.")

        matched = self._preview_prefix_match(prompt_ids)
        matched_tokens = len(matched) * self.block_size
        target_tokens = max(initial_tokens, matched_tokens + 1)
        needed_total = self.blocks_needed(target_tokens)

        matched_evictable = sum(1 for bid in matched if bid in self.evictable)
        available_after_pin = self.num_free_blocks - matched_evictable
        additional = max(0, needed_total - len(matched))

        if additional > available_after_pin:
            raise OutOfKVCacheMemoryError(
                f"KV cache out of memory: sequence '{seq_id}' requires {additional} "
                f"new block(s) after {len(matched)} prefix hit(s), but only "
                f"{available_after_pin}/{self.num_blocks} allocatable blocks remain."
            )

        # Pin matched blocks first so they cannot be evicted while allocating `additional`
        for phys_id in matched:
            if phys_id in self.evictable:
                self.evictable.remove(phys_id)
            self.ref_counts[phys_id] += 1
            self._clock += 1
            self.block_last_access[phys_id] = self._clock
            self.block_access_count[phys_id] += 1

        table = list(matched)
        for _ in range(additional):
            table.append(self._allocate_one_block())

        self.block_tables[seq_id] = table
        self.seq_lens[seq_id] = matched_tokens

        self.prefix_cache_total_prompt_tokens += len(prompt_ids)
        self.prefix_cache_hit_tokens += matched_tokens
        return matched_tokens

    def ensure_capacity(self, seq_id: str, total_tokens: int) -> None:
        """Reserve enough physical blocks for `seq_id` to hold `total_tokens`."""
        needed = self.blocks_needed(total_tokens)
        current_table = self.block_tables.get(seq_id)
        current_count = len(current_table) if current_table is not None else 0
        additional = max(0, needed - current_count)

        if additional > self.num_free_blocks:
            raise OutOfKVCacheMemoryError(
                f"KV cache out of memory: sequence '{seq_id}' requires {additional} "
                f"additional block(s) ({additional * self.block_size} tokens), "
                f"but only {self.num_free_blocks}/{self.num_blocks} blocks are available."
            )

        if current_table is None:
            current_table = []
            self.block_tables[seq_id] = current_table
            self.seq_lens[seq_id] = 0

        for _ in range(additional):
            current_table.append(self._allocate_one_block())

    def register_prefix_blocks(self, seq_id: str, token_ids: Sequence[int]) -> int:
        """Index any newly filled full blocks of `seq_id` into the prefix cache."""
        if not self.enable_prefix_caching:
            return 0
        table = self.block_tables.get(seq_id)
        if not table:
            return 0

        filled_len = min(len(token_ids), self.seq_lens.get(seq_id, 0))
        num_full = filled_len // self.block_size
        if num_full <= 0:
            return 0

        hashes = self._compute_prefix_hashes(token_ids, num_full)
        newly_registered = 0
        for b, h in enumerate(hashes):
            phys_id = table[b]
            if phys_id in self.block_to_hash:
                continue
            if h in self.hash_to_block:
                # Another identical block is already indexed; leave this duplicate unindexed
                continue
            self.hash_to_block[h] = phys_id
            self.block_to_hash[phys_id] = h
            newly_registered += 1
        return newly_registered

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
        """Decrement refcounts for `seq_id`. Indexed blocks stay evictable; others return to free list."""
        table = self.block_tables.pop(seq_id, None)
        self.seq_lens.pop(seq_id, None)
        if not table:
            return

        for phys_id in reversed(table):
            self.ref_counts[phys_id] -= 1
            if self.ref_counts[phys_id] == 0:
                if self.enable_prefix_caching and phys_id in self.block_to_hash:
                    self.evictable.add(phys_id)
                else:
                    self.free_blocks.append(phys_id)
