"""Decoder-only transformer, built up one piece at a time.

So far it has the token and position embeddings and the output layer. Each token is still predicted
from the current one and its position alone: no token sees the ones before it.
"""

import torch
from torch import nn

# Standard deviation of the initial weights, as in GPT-2. Small values keep the first logits near
# zero, so training starts from an almost uniform prediction.
INIT_STD = 0.02


class Transformer(nn.Module):
    """Token plus position embeddings, followed by an output layer with its own weights."""

    def __init__(self, vocab_size: int, n_embd: int, block_size: int) -> None:
        """Create the weight matrices with small random values.

        Args:
            vocab_size: Number of distinct tokens.
            n_embd: Length of each token's vector.
            block_size: Longest sequence the model accepts, one position vector each.
        """
        super().__init__()
        # Row i describes token i as the current token
        self.token_embedding = nn.Parameter(torch.randn(vocab_size, n_embd) * INIT_STD)
        # Row i describes token i as the next token. Not shared with token_embedding: with no layers
        # in between, sharing would force "A then B" and "B then A" to have the same logit.
        self.output_weights = nn.Parameter(torch.randn(vocab_size, n_embd) * INIT_STD)
        # Row t describes the t-th place in the sequence, whatever token is there
        self.position_embedding = nn.Parameter(torch.randn(block_size, n_embd) * INIT_STD)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Compute the next-token logits for every position.

        Args:
            idx: Token IDs of shape (batch, time).

        Returns:
            Logits of shape (batch, time, vocab_size).

        Raises:
            ValueError: If the sequence is longer than block_size.
        """
        time, block_size = idx.shape[1], self.position_embedding.shape[0]
        if time > block_size:
            raise ValueError(f"Expected at most {block_size} tokens, got {time}.")
        # (batch, time, n_embd) + (time, n_embd): every sequence gets the same position vectors
        x = self.token_embedding[idx] + self.position_embedding[:time]
        return x @ self.output_weights.T
