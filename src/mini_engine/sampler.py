# Cell 3: Greedy, temperature, and top-p (nucleus) sampling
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

        # Keep the smallest set of tokens whose cumulative probability reaches top_p
        remove_mask = (cumulative_probs - sorted_probs) > params.top_p
        remove_mask[..., 0] = False  # Always retain at least the highest-probability token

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
