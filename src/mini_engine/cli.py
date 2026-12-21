# Cell 4: Streaming text generator, multi-turn cached chat session, and CLI
import argparse
from dataclasses import dataclass
import time
from typing import Iterator, List, Optional, Set

import torch
from transformers import AutoTokenizer

from mini_engine.cache import SimpleKVCache
from mini_engine.config import DEFAULT_MODEL_DIR
from mini_engine.model import Qwen2ForCausalLM
from mini_engine.sampler import SamplingParams, sample_next_token
from mini_engine.weights import load_qwen2_model


@dataclass
class GenerationStats:
    prompt_tokens: int
    cached_prefix_tokens: int
    prefill_tokens: int
    generated_tokens: int
    prefill_time_s: float
    decode_time_s: float

    @property
    def prefill_tok_per_s(self) -> float:
        return self.prefill_tokens / self.prefill_time_s if self.prefill_time_s > 0 else 0.0

    @property
    def decode_tok_per_s(self) -> float:
        return self.generated_tokens / self.decode_time_s if self.decode_time_s > 0 else 0.0


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class TextGenerator:
    """Runs prefill + incremental KV-cached token generation."""

    def __init__(
        self,
        model: Qwen2ForCausalLM,
        tokenizer,
        device: str | torch.device = "cuda:0",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.stop_token_ids: Set[int] = self._resolve_stop_tokens()
        self.last_stats: Optional[GenerationStats] = None

    def _resolve_stop_tokens(self) -> Set[int]:
        stops: Set[int] = {self.model.config.eos_token_id}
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
        params: SamplingParams,
        kv_cache: Optional[SimpleKVCache] = None,
        cached_prefix_tokens: int = 0,
        total_prompt_tokens: Optional[int] = None,
    ) -> Iterator[tuple[int, str]]:
        """Yield (token_id, new_text_chunk) incrementally using KV caching."""
        if not input_ids:
            raise ValueError("input_ids cannot be empty")

        dtype = next(self.model.parameters()).dtype
        if kv_cache is None:
            needed = len(input_ids) + params.max_new_tokens + 1
            kv_cache = SimpleKVCache(
                config=self.model.config,
                max_seq_len=needed,
                batch_size=1,
                device=self.device,
                dtype=dtype,
            )

        rng = None
        if params.seed is not None:
            rng = torch.Generator(device=self.device)
            rng.manual_seed(params.seed)

        # --- Prefill phase ---
        prompt_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        _sync_if_cuda(self.device)
        t0 = time.perf_counter()
        logits = self.model(prompt_tensor, kv_cache=kv_cache, last_token_only=True)
        _sync_if_cuda(self.device)
        prefill_time = time.perf_counter() - t0

        next_token = sample_next_token(logits[:, -1, :], params, generator=rng)
        next_id = int(next_token.item())

        generated_ids: List[int] = []
        emitted_text = ""

        # --- Decode phase ---
        _sync_if_cuda(self.device)
        t_decode_start = time.perf_counter()

        for _ in range(params.max_new_tokens):
            if next_id in self.stop_token_ids:
                break

            generated_ids.append(next_id)
            full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            # Avoid yielding incomplete trailing UTF-8 replacement chars mid-stream
            if full_text.endswith("\ufffd"):
                delta = ""
            else:
                delta = full_text[len(emitted_text) :]
                emitted_text = full_text
            yield next_id, delta

            if len(generated_ids) >= params.max_new_tokens:
                break

            step_input = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
            logits = self.model(step_input, kv_cache=kv_cache, last_token_only=True)
            next_token = sample_next_token(logits[:, -1, :], params, generator=rng)
            next_id = int(next_token.item())

        _sync_if_cuda(self.device)
        decode_time = time.perf_counter() - t_decode_start

        self.last_stats = GenerationStats(
            prompt_tokens=total_prompt_tokens if total_prompt_tokens is not None else len(input_ids),
            cached_prefix_tokens=cached_prefix_tokens,
            prefill_tokens=len(input_ids),
            generated_tokens=len(generated_ids),
            prefill_time_s=prefill_time,
            decode_time_s=decode_time,
        )

    def generate(
        self,
        prompt: str,
        params: Optional[SamplingParams] = None,
        kv_cache: Optional[SimpleKVCache] = None,
    ) -> tuple[List[int], str, GenerationStats]:
        """Generate completion for a raw text prompt."""
        params = params or SamplingParams()
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        out_ids: List[int] = []
        for tid, _ in self.stream_tokens(input_ids, params=params, kv_cache=kv_cache):
            out_ids.append(tid)
        text = self.tokenizer.decode(out_ids, skip_special_tokens=True)
        assert self.last_stats is not None
        return out_ids, text, self.last_stats


class ChatSession:
    """Multi-turn chat session that reuses KV cache across turns."""

    def __init__(
        self,
        generator: TextGenerator,
        system_prompt: str = "You are a helpful, concise assistant.",
        max_seq_len: int = 2048,
    ):
        self.generator = generator
        self.system_prompt = system_prompt
        self.max_seq_len = max_seq_len
        dtype = next(generator.model.parameters()).dtype
        self.kv_cache = SimpleKVCache(
            config=generator.model.config,
            max_seq_len=max_seq_len,
            batch_size=1,
            device=generator.device,
            dtype=dtype,
        )
        self.messages: List[dict[str, str]] = []
        self.cached_ids: List[int] = []
        self.reset()

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.cached_ids = []
        self.kv_cache.reset()

    def _common_prefix_len(self, a: List[int], b: List[int]) -> int:
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def stream_reply(
        self, user_message: str, params: Optional[SamplingParams] = None
    ) -> Iterator[str]:
        params = params or SamplingParams()
        self.messages.append({"role": "user", "content": user_message})

        prompt_text = self.generator.tokenizer.apply_chat_template(
            self.messages, tokenize=False, add_generation_prompt=True
        )
        full_ids = self.generator.tokenizer.encode(prompt_text, add_special_tokens=False)

        # Reuse as much of the KV cache from previous turns as matches exactly
        prefix_len = self._common_prefix_len(self.cached_ids, full_ids)
        # Ensure at least 1 token is fed into prefill to get logits for the next token
        if prefix_len == len(full_ids):
            prefix_len = max(0, prefix_len - 1)

        if prefix_len < len(self.cached_ids):
            self.kv_cache.truncate(prefix_len)
            self.cached_ids = self.cached_ids[:prefix_len]

        delta_ids = full_ids[prefix_len:]
        self.cached_ids.extend(delta_ids)

        generated_ids: List[int] = []
        for tid, chunk in self.generator.stream_tokens(
            input_ids=delta_ids,
            params=params,
            kv_cache=self.kv_cache,
            cached_prefix_tokens=prefix_len,
            total_prompt_tokens=len(full_ids),
        ):
            generated_ids.append(tid)
            if chunk:
                yield chunk

        # All generated tokens except the final one (if stopped by max_new_tokens without feeding it)
        # Sync cached_ids cleanly to actual kv_cache.seq_len
        fed_generated = self.kv_cache.seq_len - len(self.cached_ids)
        if fed_generated > 0:
            self.cached_ids.extend(generated_ids[:fed_generated])

        reply_text = self.generator.tokenizer.decode(generated_ids, skip_special_tokens=True)
        self.messages.append({"role": "assistant", "content": reply_text})

    def reply(self, user_message: str, params: Optional[SamplingParams] = None) -> str:
        return "".join(self.stream_reply(user_message, params=params))


def main() -> None:
    parser = argparse.ArgumentParser(description="mini-engine v0.1 CLI Chat")
    parser.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument(
        "--system", type=str, default="You are a helpful, concise assistant."
    )
    args = parser.parse_args()

    print(f"Loading model from {args.model_dir} on {args.device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = load_qwen2_model(args.model_dir, device=args.device, dtype=torch.float16)
    generator = TextGenerator(model, tokenizer, device=args.device)
    session = ChatSession(generator, system_prompt=args.system, max_seq_len=args.max_seq_len)

    params = SamplingParams(
        max_new_tokens=args.max_new_tokens,
        temperature=0.0 if args.greedy else args.temperature,
        top_p=args.top_p,
        do_sample=not args.greedy,
    )

    print("Ready! Commands: /reset, /stats, /quit\n")
    while True:
        try:
            user_text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_text:
            continue
        if user_text == "/quit":
            break
        if user_text == "/reset":
            session.reset()
            print("[Chat & KV cache cleared]\n")
            continue
        if user_text == "/stats":
            s = generator.last_stats
            if s is None:
                print("[No generations yet]\n")
            else:
                print(
                    f"[prompt={s.prompt_tokens}, cached_prefix={s.cached_prefix_tokens}, "
                    f"prefill={s.prefill_tokens} ({s.prefill_tok_per_s:.1f} tok/s), "
                    f"gen={s.generated_tokens} ({s.decode_tok_per_s:.1f} tok/s), "
                    f"cache_used={session.kv_cache.seq_len}/{session.max_seq_len}]\n"
                )
            continue

        print("Assistant> ", end="", flush=True)
        for chunk in session.stream_reply(user_text, params=params):
            print(chunk, end="", flush=True)
        print("\n")


if __name__ == "__main__":
    main()
