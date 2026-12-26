"""Bigram language model: the next token depends only on the current one."""

import torch
from torch import nn


class BigramModel(nn.Module):
    """A vocab_size x vocab_size table of logits, one row per current token."""

    def __init__(self, vocab_size: int) -> None:
        """Start with an all-zero table, which predicts every token with equal probability.

        Args:
            vocab_size: Number of distinct tokens.
        """
        super().__init__()
        self.logits_table = nn.Parameter(torch.zeros(vocab_size, vocab_size))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Look up the next-token logits for every position.

        Args:
            idx: Token IDs of shape (batch, time).

        Returns:
            Logits of shape (batch, time, vocab_size).
        """
        return self.logits_table[idx]


def count_logits(data: torch.Tensor, vocab_size: int, smoothing: float) -> torch.Tensor:
    """Build the bigram table by counting pairs, the reference the trained model is checked against.

    Args:
        data: One-dimensional tensor of token IDs.
        vocab_size: Number of distinct tokens.
        smoothing: Count added to every pair, so unseen pairs keep a non-zero probability.

    Returns:
        Log-probabilities of shape (vocab_size, vocab_size).
    """
    pairs = data[:-1] * vocab_size + data[1:]
    counts = torch.bincount(pairs, minlength=vocab_size**2).reshape(vocab_size, vocab_size)
    counts = counts.double() + smoothing
    # A token never seen has an all-zero row without smoothing; avoid dividing by zero
    totals = counts.sum(dim=1, keepdim=True).clamp(min=1e-12)
    return (counts / totals).log().float()
