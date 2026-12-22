# Cell 2: LLMEngine with prefix caching, switchable LRU/LFU eviction, and chunked prefill
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Deque, Dict, List, Optional, Set
import uuid

import torch

from mini_engine.model import Qwen2ForCausalLM
from mini_engine.paged_cache import (
    EvictionPolicy,
    OutOfKVCacheMemoryError,
    PagedBatchMetadata,
    PagedKVCache,
)
from mini_engine.sampler import SamplingParams, sample_next_token


class RequestLimitError(ValueError):
    """Raised when a request violates prompt, generation, or queue limits."""


class RequestStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass
class EngineConfig:
    max_active_requests: int = 8
    max_waiting_requests: int = 32
    max_prompt_tokens: int = 2048
    max_new_tokens_limit: int = 1024
    block_size: int = 16
    num_kv_blocks: int = 256
    enable_prefix_caching: bool = True
    eviction_policy: EvictionPolicy = "lru"
    chunked_prefill_size: Optional[int] = 128
    use_triton: bool = True


@dataclass
class SequenceRequest:
    request_id: str
    prompt_ids: List[int]
    params: SamplingParams
    status: RequestStatus = RequestStatus.WAITING
    generated_ids: List[int] = field(default_factory=list)
    emitted_text: str = ""
    finish_reason: Optional[str] = None
    error: Optional[str] = None
    prefill_pos: int = 0
    cached_prefix_tokens: int = 0
    prefill_done: bool = False
    created_at: float = field(default_factory=time.perf_counter)
    rng: Optional[torch.Generator] = None


@dataclass
class StepOutput:
    request_id: str
    token_id: Optional[int]
    text_delta: str
    finished: bool
    finish_reason: Optional[str]
    error: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prefix_tokens: int = 0


class LLMEngine:
    """Multi-user continuous batching engine with PagedKVCache, prefix caching, and chunked prefill."""

    def __init__(
        self,
        model: Qwen2ForCausalLM,
        tokenizer,
        config: Optional[EngineConfig] = None,
        device: str | torch.device = "cuda:0",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or EngineConfig()
        self.device = torch.device(device)
        if hasattr(self.model, 'set_use_triton'):
            self.model.set_use_triton(self.config.use_triton)

        if (
            self.config.chunked_prefill_size is not None
            and self.config.chunked_prefill_size < 1
        ):
            raise ValueError("chunked_prefill_size must be >= 1 or None")

        dtype = next(model.parameters()).dtype
        self.kv_cache = PagedKVCache(
            config=model.config,
            num_blocks=self.config.num_kv_blocks,
            block_size=self.config.block_size,
            device=self.device,
            dtype=dtype,
            enable_prefix_caching=self.config.enable_prefix_caching,
            eviction_policy=self.config.eviction_policy,
        )
        self.stop_token_ids: Set[int] = self._resolve_stop_tokens()

        self.waiting: Deque[SequenceRequest] = deque()
        self.running: List[SequenceRequest] = []
        self.requests: Dict[str, SequenceRequest] = {}

        # Live runtime telemetry for dashboard & benchmarks
        self.total_steps: int = 0
        self.total_prefill_tokens: int = 0
        self.total_generated_tokens: int = 0
        self.total_completed_requests: int = 0
        self._recent_steps: Deque[tuple[float, int, int]] = deque(maxlen=50)

    def _resolve_stop_tokens(self) -> Set[int]:
        stops: Set[int] = {self.model.config.eos_token_id}
        if self.tokenizer.eos_token_id is not None:
            stops.add(int(self.tokenizer.eos_token_id))
        for tok in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0:
                stops.add(tid)
        return stops

    def add_request(
        self,
        prompt_ids: List[int],
        params: Optional[SamplingParams] = None,
        request_id: Optional[str] = None,
    ) -> str:
        params = params or SamplingParams()
        if not prompt_ids:
            raise RequestLimitError("Prompt cannot be empty.")
        if len(prompt_ids) > self.config.max_prompt_tokens:
            raise RequestLimitError(
                f"Prompt length {len(prompt_ids)} exceeds max_prompt_tokens "
                f"({self.config.max_prompt_tokens})."
            )
        if params.max_new_tokens > self.config.max_new_tokens_limit:
            raise RequestLimitError(
                f"max_new_tokens {params.max_new_tokens} exceeds limit "
                f"({self.config.max_new_tokens_limit})."
            )
        if len(self.waiting) >= self.config.max_waiting_requests:
            raise RequestLimitError(
                f"Server queue is full ({self.config.max_waiting_requests} waiting requests)."
            )
        if self.kv_cache.blocks_needed(len(prompt_ids)) > self.kv_cache.num_blocks:
            raise OutOfKVCacheMemoryError(
                f"Prompt ({len(prompt_ids)} tokens) requires "
                f"{self.kv_cache.blocks_needed(len(prompt_ids))} KV blocks, exceeding "
                f"total pool capacity ({self.kv_cache.num_blocks} blocks)."
            )

        req_id = request_id or f"req-{uuid.uuid4().hex[:12]}"
        if req_id in self.requests:
            raise ValueError(f"Duplicate request_id: {req_id}")

        rng = None
        if params.seed is not None:
            rng = torch.Generator(device=self.device)
            rng.manual_seed(params.seed)

        req = SequenceRequest(
            request_id=req_id,
            prompt_ids=list(prompt_ids),
            params=params,
            rng=rng,
        )
        self.waiting.append(req)
        self.requests[req_id] = req
        return req_id

    def cancel_request(self, request_id: str) -> bool:
        req = self.requests.get(request_id)
        if req is None:
            return False

        if req.status == RequestStatus.WAITING:
            self.waiting = deque(r for r in self.waiting if r.request_id != request_id)
            req.status = RequestStatus.CANCELLED
            req.finish_reason = "cancelled"
            return True

        if req.status == RequestStatus.RUNNING:
            self.running = [r for r in self.running if r.request_id != request_id]
            self.kv_cache.free(request_id)
            req.status = RequestStatus.CANCELLED
            req.finish_reason = "cancelled"
            return True

        return False

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def stats(self) -> dict:
        used = self.kv_cache.num_used_blocks
        cached = self.kv_cache.num_cached_blocks
        total = self.kv_cache.num_blocks

        recent_time = sum(dt for dt, _, _ in self._recent_steps)
        recent_gen = sum(g for _, _, g in self._recent_steps)
        recent_prefill = sum(p for _, p, _ in self._recent_steps)
        decode_tps = round(recent_gen / recent_time, 1) if recent_time > 0 else 0.0
        total_tps = round((recent_gen + recent_prefill) / recent_time, 1) if recent_time > 0 else 0.0

        return {
            "active_requests": len(self.running),
            "waiting_requests": len(self.waiting),
            "completed_requests": self.total_completed_requests,
            "kv_blocks_used": used,
            "kv_blocks_cached": cached,
            "kv_blocks_free": self.kv_cache.num_free_blocks,
            "kv_blocks_total": total,
            "kv_utilization_pct": round(100.0 * used / total, 1),
            "kv_cache_occupancy_pct": round(100.0 * (used + cached) / total, 1),
            "prefix_cache_enabled": self.config.enable_prefix_caching,
            "eviction_policy": self.config.eviction_policy,
            "chunked_prefill_size": self.config.chunked_prefill_size,
            "triton_enabled": bool(getattr(self.model.model, "use_triton", False)),
            "prefix_cache_hit_tokens": self.kv_cache.prefix_cache_hit_tokens,
            "prefix_cache_total_prompt_tokens": self.kv_cache.prefix_cache_total_prompt_tokens,
            "prefix_cache_hit_rate_pct": self.kv_cache.prefix_cache_hit_rate_pct,
            "kv_evictions": self.kv_cache.total_evictions,
            "total_prefill_tokens": self.total_prefill_tokens,
            "total_generated_tokens": self.total_generated_tokens,
            "decode_tok_per_s": decode_tps,
            "total_tok_per_s": total_tps,
        }

    def _admit_waiting(self) -> None:
        while self.waiting and len(self.running) < self.config.max_active_requests:
            req = self.waiting[0]
            if not self.kv_cache.can_allocate(
                req.request_id, len(req.prompt_ids), prompt_ids=req.prompt_ids
            ):
                break
            self.waiting.popleft()
            matched_tokens = self.kv_cache.allocate_sequence_with_prefix(
                seq_id=req.request_id,
                prompt_ids=req.prompt_ids,
                initial_tokens=len(req.prompt_ids),
            )
            req.cached_prefix_tokens = matched_tokens
            req.prefill_pos = matched_tokens
            req.status = RequestStatus.RUNNING
            self.running.append(req)

    @torch.no_grad()
    def step(self) -> List[StepOutput]:
        """Run one continuous-batching step (mixing chunked prefill + decode)."""
        self._admit_waiting()
        if not self.running:
            return []

        t_step_start = time.perf_counter()
        outputs: List[StepOutput] = []
        batch_reqs: List[SequenceRequest] = []
        batch_is_final_prefill: List[bool] = []
        packed_tokens: List[int] = []
        packed_positions: List[int] = []
        seq_ids: List[str] = []
        query_lens: List[int] = []
        past_lens: List[int] = []

        step_prefill_tokens = 0
        step_gen_tokens = 0

        for req in list(self.running):
            if not req.prefill_done:
                remaining = len(req.prompt_ids) - req.prefill_pos
                if self.config.chunked_prefill_size is not None:
                    chunk_len = min(remaining, self.config.chunked_prefill_size)
                else:
                    chunk_len = remaining
                past_len = req.prefill_pos
                tokens = req.prompt_ids[past_len : past_len + chunk_len]
                needed_total = past_len + chunk_len
                is_final_prefill = (past_len + chunk_len) >= len(req.prompt_ids)
                step_prefill_tokens += chunk_len
            else:
                tokens = [req.generated_ids[-1]]
                past_len = self.kv_cache.seq_lens[req.request_id]
                needed_total = past_len + 1
                is_final_prefill = True

            try:
                self.kv_cache.ensure_capacity(req.request_id, needed_total)
            except OutOfKVCacheMemoryError as exc:
                req.status = RequestStatus.FAILED
                req.finish_reason = "oom"
                req.error = str(exc)
                self.kv_cache.free(req.request_id)
                self.running.remove(req)
                outputs.append(
                    StepOutput(
                        request_id=req.request_id,
                        token_id=None,
                        text_delta="",
                        finished=True,
                        finish_reason="oom",
                        error=str(exc),
                        prompt_tokens=len(req.prompt_ids),
                        completion_tokens=len(req.generated_ids),
                        cached_prefix_tokens=req.cached_prefix_tokens,
                    )
                )
                continue

            batch_reqs.append(req)
            batch_is_final_prefill.append(is_final_prefill)
            packed_tokens.extend(tokens)
            packed_positions.extend(range(past_len, past_len + len(tokens)))
            seq_ids.append(req.request_id)
            query_lens.append(len(tokens))
            past_lens.append(past_len)

        if not batch_reqs:
            return outputs

        input_tensor = torch.tensor([packed_tokens], dtype=torch.long, device=self.device)
        pos_tensor = torch.tensor([packed_positions], dtype=torch.long, device=self.device)
        batch_meta = PagedBatchMetadata(
            seq_ids=seq_ids, query_lens=query_lens, past_lens=past_lens
        )

        logits = self.model.forward_paged(
            input_ids=input_tensor,
            position_ids=pos_tensor,
            paged_cache=self.kv_cache,
            batch_meta=batch_meta,
        )

        for idx, (req, q_len, past_len, is_final) in enumerate(
            zip(batch_reqs, query_lens, past_lens, batch_is_final_prefill)
        ):
            new_len = past_len + q_len
            self.kv_cache.set_seq_len(req.request_id, new_len)

            if not req.prefill_done:
                req.prefill_pos = new_len
                self.kv_cache.register_prefix_blocks(req.request_id, req.prompt_ids)
                if not is_final:
                    # Intermediate prefill chunk complete; do not sample yet
                    continue
                req.prefill_done = True
            else:
                # Register any newly completed full blocks during decode as well
                all_tokens = req.prompt_ids + req.generated_ids
                self.kv_cache.register_prefix_blocks(req.request_id, all_tokens)

            next_token = sample_next_token(logits[idx], req.params, generator=req.rng)
            next_id = int(next_token.item())

            if next_id in self.stop_token_ids:
                req.status = RequestStatus.FINISHED
                req.finish_reason = "stop"
                self.kv_cache.free(req.request_id)
                self.running.remove(req)
                self.total_completed_requests += 1
                outputs.append(
                    StepOutput(
                        request_id=req.request_id,
                        token_id=None,
                        text_delta="",
                        finished=True,
                        finish_reason="stop",
                        prompt_tokens=len(req.prompt_ids),
                        completion_tokens=len(req.generated_ids),
                        cached_prefix_tokens=req.cached_prefix_tokens,
                    )
                )
                continue

            req.generated_ids.append(next_id)
            step_gen_tokens += 1

            full_text = self.tokenizer.decode(req.generated_ids, skip_special_tokens=True)
            if full_text.endswith("\ufffd"):
                delta = ""
            else:
                delta = full_text[len(req.emitted_text) :]
                req.emitted_text = full_text

            reached_limit = len(req.generated_ids) >= req.params.max_new_tokens
            if reached_limit:
                req.status = RequestStatus.FINISHED
                req.finish_reason = "length"
                self.kv_cache.free(req.request_id)
                self.running.remove(req)
                self.total_completed_requests += 1

            outputs.append(
                StepOutput(
                    request_id=req.request_id,
                    token_id=next_id,
                    text_delta=delta,
                    finished=reached_limit,
                    finish_reason="length" if reached_limit else None,
                    prompt_tokens=len(req.prompt_ids),
                    completion_tokens=len(req.generated_ids),
                    cached_prefix_tokens=req.cached_prefix_tokens,
                )
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t_step_start

        self.total_steps += 1
        self.total_prefill_tokens += step_prefill_tokens
        self.total_generated_tokens += step_gen_tokens
        self._recent_steps.append((dt, step_prefill_tokens, step_gen_tokens))
        return outputs
