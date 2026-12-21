# Cell 3: Continuous Batching LLMEngine with PagedKVCache, limits, cancellation, and OOM handling
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Deque, Dict, List, Optional, Set
import uuid

import torch

from mini_engine.model import Qwen2ForCausalLM
from mini_engine.paged_cache import (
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


class LLMEngine:
    """Multi-user continuous batching engine backed by PagedKVCache."""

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

        dtype = next(model.parameters()).dtype
        self.kv_cache = PagedKVCache(
            config=model.config,
            num_blocks=self.config.num_kv_blocks,
            block_size=self.config.block_size,
            device=self.device,
            dtype=dtype,
        )
        self.stop_token_ids: Set[int] = self._resolve_stop_tokens()

        self.waiting: Deque[SequenceRequest] = deque()
        self.running: List[SequenceRequest] = []
        self.requests: Dict[str, SequenceRequest] = {}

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
        total = self.kv_cache.num_blocks
        return {
            "active_requests": len(self.running),
            "waiting_requests": len(self.waiting),
            "kv_blocks_used": used,
            "kv_blocks_free": self.kv_cache.num_free_blocks,
            "kv_blocks_total": total,
            "kv_utilization_pct": round(100.0 * used / total, 1),
        }

    def _admit_waiting(self) -> None:
        while self.waiting and len(self.running) < self.config.max_active_requests:
            req = self.waiting[0]
            if not self.kv_cache.can_allocate(req.request_id, len(req.prompt_ids)):
                break
            self.waiting.popleft()
            self.kv_cache.ensure_capacity(req.request_id, len(req.prompt_ids))
            req.status = RequestStatus.RUNNING
            self.running.append(req)

    @torch.no_grad()
    def step(self) -> List[StepOutput]:
        """Run one continuous-batching iteration across all active requests."""
        self._admit_waiting()
        if not self.running:
            return []

        outputs: List[StepOutput] = []
        batch_reqs: List[SequenceRequest] = []
        packed_tokens: List[int] = []
        packed_positions: List[int] = []
        seq_ids: List[str] = []
        query_lens: List[int] = []
        past_lens: List[int] = []

        # Prepare batch and reserve any new KV blocks needed for decode steps
        for req in list(self.running):
            if not req.prefill_done:
                tokens = req.prompt_ids
                past_len = 0
                needed_total = len(tokens)
            else:
                tokens = [req.generated_ids[-1]]
                past_len = self.kv_cache.seq_lens[req.request_id]
                needed_total = past_len + 1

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
                    )
                )
                continue

            batch_reqs.append(req)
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

        # Single fused forward pass for all prefill + decode requests in this step
        logits = self.model.forward_paged(
            input_ids=input_tensor,
            position_ids=pos_tensor,
            paged_cache=self.kv_cache,
            batch_meta=batch_meta,
        )

        # Commit KV lengths and sample one token per active request
        for idx, (req, q_len, past_len) in enumerate(
            zip(batch_reqs, query_lens, past_lens)
        ):
            self.kv_cache.set_seq_len(req.request_id, past_len + q_len)
            req.prefill_done = True

            next_token = sample_next_token(logits[idx], req.params, generator=req.rng)
            next_id = int(next_token.item())

            if next_id in self.stop_token_ids:
                req.status = RequestStatus.FINISHED
                req.finish_reason = "stop"
                self.kv_cache.free(req.request_id)
                self.running.remove(req)
                outputs.append(
                    StepOutput(
                        request_id=req.request_id,
                        token_id=None,
                        text_delta="",
                        finished=True,
                        finish_reason="stop",
                        prompt_tokens=len(req.prompt_ids),
                        completion_tokens=len(req.generated_ids),
                    )
                )
                continue

            req.generated_ids.append(next_id)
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

            outputs.append(
                StepOutput(
                    request_id=req.request_id,
                    token_id=next_id,
                    text_delta=delta,
                    finished=reached_limit,
                    finish_reason="length" if reached_limit else None,
                    prompt_tokens=len(req.prompt_ids),
                    completion_tokens=len(req.generated_ids),
                )
            )

        return outputs
