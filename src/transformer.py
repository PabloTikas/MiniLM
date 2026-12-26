"""Decoder-only transformer, built up one piece at a time.

So far it only has the token embeddings and the output layer. Each token is still predicted from
the current one alone, so this is a bigram whose table is factored into two thin matrices.
"""

import torch
from torch import nn

# Standard deviation of the initial weights, as in GPT-2. Small values keep the first logits near
# zero, so training starts from an almost uniform prediction.
INIT_STD = 0.02


class Transformer(nn.Module):
    """Token embeddings followed by an output layer with its own weights."""

    def __init__(self, vocab_size: int, n_embd: int) -> None:
        """Create both matrices with small random values.

        Args:
            vocab_size: Number of distinct tokens.
            n_embd: Length of each token's vector.
        """
        super().__init__()
        # Row i describes token i as the current token
        self.token_embedding = nn.Parameter(torch.randn(vocab_size, n_embd) * INIT_STD)
        # Row i describes token i as the next token. Not shared with token_embedding: with no layers
        # in between, sharing would force "A then B" and "B then A" to have the same logit.
        self.output_weights = nn.Parameter(torch.randn(vocab_size, n_embd) * INIT_STD)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Compute the next-token logits for every position.

        Args:
            idx: Token IDs of shape (batch, time).

        Returns:
            Logits of shape (batch, time, vocab_size).
        """
        x = self.token_embedding[idx]  # (batch, time, n_embd)
        return x @ self.output_weights.T
