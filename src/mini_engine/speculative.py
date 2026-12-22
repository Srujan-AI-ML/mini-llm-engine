# Cell 2: Exact Speculative Decoding (draft + parallel target verify + KV cache rollback)
from dataclasses import dataclass
import time
from typing import Iterator, List, Optional, Set, Tuple

import torch

from mini_engine.cache import SimpleKVCache
from mini_engine.model import Qwen2ForCausalLM
from mini_engine.sampler import SamplingParams, logits_to_probs


@dataclass
class SpeculativeStats:
    prompt_tokens: int
    generated_tokens: int
    drafted_tokens: int
    accepted_tokens: int
    target_passes: int
    draft_passes: int
    prefill_time_s: float
    decode_time_s: float
    gamma: int

    @property
    def acceptance_rate(self) -> float:
        return self.accepted_tokens / self.drafted_tokens if self.drafted_tokens > 0 else 0.0

    @property
    def tokens_per_target_pass(self) -> float:
        # Target decode passes exclude prefill; tokens generated after prefill = generated_tokens - 1
        decode_toks = max(0, self.generated_tokens - 1)
        return decode_toks / self.target_passes if self.target_passes > 0 else 0.0

    @property
    def decode_tok_per_s(self) -> float:
        return self.generated_tokens / self.decode_time_s if self.decode_time_s > 0 else 0.0

    @property
    def overall_tok_per_s(self) -> float:
        total_t = self.prefill_time_s + self.decode_time_s
        return self.generated_tokens / total_t if total_t > 0 else 0.0


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def speculative_verify_step(
    draft_token_ids: List[int],
    draft_probs: List[torch.Tensor],
    target_logits: torch.Tensor,
    params: SamplingParams,
    generator: Optional[torch.Generator] = None,
) -> Tuple[List[int], int, bool]:
    """
    Verify `k` drafted tokens against target logits of shape (k + 1, vocab_size).

    Returns:
      - emitted_tokens: accepted prefix + either correction token (on reject) or bonus token (all accepted)
      - num_accepted: count of accepted draft tokens in [0, k]
      - all_accepted: True if every drafted token was accepted
    """
    k = len(draft_token_ids)
    is_greedy = (not params.do_sample) or (params.temperature == 0.0)
    accepted: List[int] = []

    for i in range(k):
        d_tok = draft_token_ids[i]
        t_logits_i = target_logits[i]

        if is_greedy:
            t_tok = int(torch.argmax(t_logits_i).item())
            if d_tok == t_tok:
                accepted.append(d_tok)
            else:
                return accepted + [t_tok], len(accepted), False
        else:
            p_i = logits_to_probs(t_logits_i, params)
            q_i = draft_probs[i].to(device=p_i.device, dtype=torch.float32)

            p_val = float(p_i[d_tok].item())
            q_val = float(q_i[d_tok].item())
            accept_prob = 1.0 if q_val <= 0.0 else min(1.0, p_val / q_val)

            u = float(torch.rand((), device=p_i.device, generator=generator).item())
            if u <= accept_prob:
                accepted.append(d_tok)
            else:
                residual = torch.clamp(p_i - q_i, min=0.0)
                res_sum = float(residual.sum().item())
                if res_sum > 1e-12:
                    residual = residual / res_sum
                    corr_tok = int(
                        torch.multinomial(residual, num_samples=1, generator=generator).item()
                    )
                else:
                    corr_tok = int(
                        torch.multinomial(p_i, num_samples=1, generator=generator).item()
                    )
                return accepted + [corr_tok], len(accepted), False

    # All k draft tokens were accepted -> emit bonus token from position k
    bonus_logits = target_logits[k]
    if is_greedy:
        bonus_tok = int(torch.argmax(bonus_logits).item())
    else:
        p_bonus = logits_to_probs(bonus_logits, params)
        bonus_tok = int(torch.multinomial(p_bonus, num_samples=1, generator=generator).item())

    return accepted + [bonus_tok], k, True


class SpeculativeDecoder:
    """
    Accelerates single-sequence decoding by drafting `gamma` tokens with a small
    draft model (e.g., Qwen2.5-0.5B) and verifying them in one parallel forward pass
    of the target model (e.g., Qwen2.5-3B).
    """

    def __init__(
        self,
        target_model: Qwen2ForCausalLM,
        draft_model: Qwen2ForCausalLM,
        tokenizer,
        gamma: int = 4,
    ):
        if gamma < 1:
            raise ValueError("gamma must be >= 1")
        if target_model.config.vocab_size != draft_model.config.vocab_size:
            raise ValueError(
                f"Vocabulary mismatch: target={target_model.config.vocab_size} "
                f"vs draft={draft_model.config.vocab_size}"
            )

        self.target_model = target_model
        self.draft_model = draft_model
        self.tokenizer = tokenizer
        self.gamma = gamma

        self.target_device = next(target_model.parameters()).device
        self.target_dtype = next(target_model.parameters()).dtype
        self.draft_device = next(draft_model.parameters()).device
        self.draft_dtype = next(draft_model.parameters()).dtype
        self.stop_token_ids: Set[int] = self._resolve_stop_tokens()
        self.last_stats: Optional[SpeculativeStats] = None

    def _resolve_stop_tokens(self) -> Set[int]:
        stops: Set[int] = {self.target_model.config.eos_token_id}
        if self.tokenizer.eos_token_id is not None:
            stops.add(int(self.tokenizer.eos_token_id))
        for tok in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0:
                stops.add(tid)
        return stops

    @torch.no_grad()
    def stream_tokens(
        self,
        input_ids: List[int],
        params: Optional[SamplingParams] = None,
        gamma: Optional[int] = None,
    ) -> Iterator[Tuple[int, str]]:
        if not input_ids:
            raise ValueError("input_ids cannot be empty")

        params = params or SamplingParams()
        g = gamma if gamma is not None else self.gamma
        is_greedy = (not params.do_sample) or (params.temperature == 0.0)

        # Extra +g+4 slots guarantee verify passes never overflow capacity before rollback
        cache_capacity = len(input_ids) + params.max_new_tokens + g + 4
        target_cache = SimpleKVCache(
            config=self.target_model.config,
            max_seq_len=cache_capacity,
            batch_size=1,
            device=self.target_device,
            dtype=self.target_dtype,
        )
        draft_cache = SimpleKVCache(
            config=self.draft_model.config,
            max_seq_len=cache_capacity,
            batch_size=1,
            device=self.draft_device,
            dtype=self.draft_dtype,
        )

        target_rng = None
        draft_rng = None
        if params.seed is not None:
            target_rng = torch.Generator(device=self.target_device).manual_seed(params.seed)
            draft_rng = torch.Generator(device=self.draft_device).manual_seed(params.seed + 1)

        # --- 1. Prefill both models on the prompt ---
        _sync_device(self.target_device)
        t0 = time.perf_counter()

        t_prompt = torch.tensor([input_ids], dtype=torch.long, device=self.target_device)
        t_logits0 = self.target_model(t_prompt, kv_cache=target_cache, last_token_only=True)[0, -1]

        d_prompt = torch.tensor([input_ids], dtype=torch.long, device=self.draft_device)
        _ = self.draft_model(d_prompt, kv_cache=draft_cache, last_token_only=True)

        _sync_device(self.target_device)
        if self.draft_device != self.target_device:
            _sync_device(self.draft_device)
        prefill_time = time.perf_counter() - t0

        if is_greedy:
            first_tok = int(torch.argmax(t_logits0).item())
        else:
            p0 = logits_to_probs(t_logits0, params)
            first_tok = int(torch.multinomial(p0, num_samples=1, generator=target_rng).item())

        generated_ids: List[int] = []
        emitted_text = ""
        drafted_total = 0
        accepted_total = 0
        target_passes = 0
        draft_passes = 0

        if first_tok in self.stop_token_ids:
            self.last_stats = SpeculativeStats(
                prompt_tokens=len(input_ids),
                generated_tokens=0,
                drafted_tokens=0,
                accepted_tokens=0,
                target_passes=0,
                draft_passes=0,
                prefill_time_s=prefill_time,
                decode_time_s=0.0,
                gamma=g,
            )
            return

        generated_ids.append(first_tok)
        full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        if not full_text.endswith("\ufffd"):
            delta = full_text[len(emitted_text) :]
            emitted_text = full_text
        else:
            delta = ""
        yield first_tok, delta

        # Invariant entering each round:
        #   target_cache.seq_len == prefix_len (all tokens BEFORE `last_committed`)
        #   draft_cache + draft_pending == all tokens UP TO AND INCLUDING `last_committed`
        last_committed = first_tok
        draft_pending: List[int] = [first_tok]

        _sync_device(self.target_device)
        t_decode_start = time.perf_counter()

        while len(generated_ids) < params.max_new_tokens:
            remaining = params.max_new_tokens - len(generated_ids)
            k_step = min(g, max(0, remaining - 1))
            prefix_len = target_cache.seq_len

            # Special case: only 1 token left to reach max_new_tokens -> single target step
            if k_step == 0:
                t_in = torch.tensor([[last_committed]], dtype=torch.long, device=self.target_device)
                t_out = self.target_model(t_in, kv_cache=target_cache, last_token_only=True)[0, -1]
                target_passes += 1
                if is_greedy:
                    final_tok = int(torch.argmax(t_out).item())
                else:
                    p_last = logits_to_probs(t_out, params)
                    final_tok = int(
                        torch.multinomial(p_last, num_samples=1, generator=target_rng).item()
                    )
                if final_tok not in self.stop_token_ids:
                    generated_ids.append(final_tok)
                    full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                    if not full_text.endswith("\ufffd"):
                        delta = full_text[len(emitted_text) :]
                        emitted_text = full_text
                    else:
                        delta = ""
                    yield final_tok, delta
                break

            # --- 2. Draft phase: propose up to k_step tokens ---
            draft_tokens: List[int] = []
            draft_probs: List[torch.Tensor] = []

            for i in range(k_step):
                step_ids = draft_pending if i == 0 else [draft_tokens[-1]]
                d_in = torch.tensor([step_ids], dtype=torch.long, device=self.draft_device)
                d_logits = self.draft_model(d_in, kv_cache=draft_cache, last_token_only=True)[0, -1]
                draft_passes += 1

                if is_greedy:
                    d_tok = int(torch.argmax(d_logits).item())
                else:
                    q_i = logits_to_probs(d_logits, params)
                    d_tok = int(torch.multinomial(q_i, num_samples=1, generator=draft_rng).item())
                    draft_probs.append(q_i)

                draft_tokens.append(d_tok)
                if d_tok in self.stop_token_ids:
                    break

            k_actual = len(draft_tokens)
            drafted_total += k_actual

            # --- 3. Parallel Target Verify phase: 1 forward pass over k_actual + 1 tokens ---
            verify_ids = [last_committed] + draft_tokens
            t_verify = torch.tensor([verify_ids], dtype=torch.long, device=self.target_device)
            t_logits = self.target_model(
                t_verify, kv_cache=target_cache, last_token_only=False
            )[0]  # shape: (k_actual + 1, vocab_size)
            target_passes += 1

            emitted_round, n_acc, all_accepted = speculative_verify_step(
                draft_token_ids=draft_tokens,
                draft_probs=draft_probs,
                target_logits=t_logits,
                params=params,
                generator=target_rng,
            )
            accepted_total += n_acc

            # If all accepted and the final accepted draft token was EOS, drop the bonus token
            if all_accepted and draft_tokens[-1] in self.stop_token_ids:
                emitted_round = emitted_round[:-1]

            stopped = False
            for tok in emitted_round:
                if tok in self.stop_token_ids:
                    stopped = True
                    break
                generated_ids.append(tok)
                full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                if not full_text.endswith("\ufffd"):
                    delta = full_text[len(emitted_text) :]
                    emitted_text = full_text
                else:
                    delta = ""
                yield tok, delta
                if len(generated_ids) >= params.max_new_tokens:
                    stopped = True
                    break

            if stopped:
                break

            # --- 4. Exact KV Cache Rollback ---
            # Keep prefix + last_committed + n_acc accepted draft tokens; hold final token pending
            new_cache_len = prefix_len + 1 + n_acc
            target_cache.truncate(new_cache_len)

            last_committed = emitted_round[-1]
            if all_accepted:
                # draft_cache holds up to draft_tokens[-2]; next round feeds [draft_tokens[-1], bonus]
                draft_pending = [draft_tokens[-1], last_committed]
            else:
                draft_cache.truncate(new_cache_len)
                draft_pending = [last_committed]

        _sync_device(self.target_device)
        if self.draft_device != self.target_device:
            _sync_device(self.draft_device)
        decode_time = time.perf_counter() - t_decode_start

        self.last_stats = SpeculativeStats(
            prompt_tokens=len(input_ids),
            generated_tokens=len(generated_ids),
            drafted_tokens=drafted_total,
            accepted_tokens=accepted_total,
            target_passes=target_passes,
            draft_passes=draft_passes,
            prefill_time_s=prefill_time,
            decode_time_s=decode_time,
            gamma=g,
        )

    def generate(
        self,
        prompt: str,
        params: Optional[SamplingParams] = None,
        gamma: Optional[int] = None,
    ) -> Tuple[List[int], str, SpeculativeStats]:
        params = params or SamplingParams()
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        out_ids: List[int] = []
        for tid, _ in self.stream_tokens(input_ids, params=params, gamma=gamma):
            out_ids.append(tid)
        text = self.tokenizer.decode(out_ids, skip_special_tokens=True)
        assert self.last_stats is not None
        return out_ids, text, self.last_stats
