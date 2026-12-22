# Cell 1: Sampling module with shared logits_to_probs helper for standard & speculative decoding
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class SamplingParams:
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0.0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0.0, 1.0]")


def logits_to_probs(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """
    Convert raw logits of shape (..., vocab_size) into a normalized FP32 probability
    distribution after applying temperature scaling and top-p (nucleus) filtering.
    """
    if not params.do_sample or params.temperature == 0.0:
        probs = torch.zeros_like(logits, dtype=torch.float32)
        argmax_idx = torch.argmax(logits, dim=-1, keepdim=True)
        probs.scatter_(-1, argmax_idx, 1.0)
        return probs

    scaled_logits = logits.float() / params.temperature
    probs = torch.softmax(scaled_logits, dim=-1)

    if params.top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        remove_mask = (cumulative_probs - sorted_probs) > params.top_p
        remove_mask[..., 0] = False

        filtered_sorted = sorted_probs.masked_fill(remove_mask, 0.0)
        filtered_sorted = filtered_sorted / filtered_sorted.sum(dim=-1, keepdim=True)

        filtered = torch.zeros_like(probs)
        filtered.scatter_(-1, sorted_indices, filtered_sorted)
        return filtered

    return probs


def sample_next_token(
    logits: torch.Tensor,
    params: SamplingParams,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Select next token IDs from logits of shape (batch_size, vocab_size) or (vocab_size,).
    Returns tensor of shape (batch_size,) or scalar matching input rank minus 1.
    """
    squeeze_1d = logits.ndim == 1
    if squeeze_1d:
        logits = logits.unsqueeze(0)

    if not params.do_sample or params.temperature == 0.0:
        next_tokens = torch.argmax(logits, dim=-1)
        return next_tokens.squeeze(0) if squeeze_1d else next_tokens

    scaled_logits = logits.float() / params.temperature
    probs = torch.softmax(scaled_logits, dim=-1)

    if params.top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        remove_mask = (cumulative_probs - sorted_probs) > params.top_p
        remove_mask[..., 0] = False

        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

        sampled_sorted_idx = torch.multinomial(
            sorted_probs, num_samples=1, generator=generator
        )
        next_tokens = torch.gather(
            sorted_indices, dim=-1, index=sampled_sorted_idx
        ).squeeze(-1)
    else:
        next_tokens = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)

    return next_tokens.squeeze(0) if squeeze_1d else next_tokens
