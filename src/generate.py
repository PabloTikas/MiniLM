"""Sample text from a language model, one token at a time."""

import torch
from torch import nn


@torch.no_grad()
def generate(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    block_size: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Extend a sequence by sampling each new token from the model's prediction.

    Args:
        model: Maps (batch, time) token IDs to (batch, time, vocab_size) logits.
        idx: Starting token IDs of shape (batch, time).
        max_new_tokens: Number of tokens to add.
        block_size: Longest context the model is given.
        generator: Random number generator on the same device as the model.

    Returns:
        Token IDs of shape (batch, time + max_new_tokens).
    """
    for _ in range(max_new_tokens):
        logits = model(idx[:, -block_size:])[:, -1]
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1, generator=generator)
        idx = torch.cat([idx, next_id], dim=1)
    return idx
