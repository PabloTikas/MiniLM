"""Decoder-only transformer, built up one piece at a time.

So far it has the token and position embeddings and the output layer. Each token is still predicted
from the current one and its position alone: no token sees the ones before it.
"""

import torch
from torch import nn

# Standard deviation of the initial weights, as in GPT-2. Small values keep the first logits near
# zero, so training starts from an almost uniform prediction.
INIT_STD = 0.02


class Head(nn.Module):
    """One head of causal self-attention: each token averages the values of itself and its past."""

    def __init__(self, n_embd: int, head_size: int) -> None:
        """Create the query, key and value matrices with small random values.

        Args:
            n_embd: Length of each input vector.
            head_size: Length of the query, key and value vectors, and of each output vector.
        """
        super().__init__()
        self.query = nn.Parameter(torch.randn(n_embd, head_size) * INIT_STD)
        self.key = nn.Parameter(torch.randn(n_embd, head_size) * INIT_STD)
        self.value = nn.Parameter(torch.randn(n_embd, head_size) * INIT_STD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix every token with the ones before it.

        Args:
            x: Token vectors of shape (batch, time, n_embd).

        Returns:
            Mixed values of shape (batch, time, head_size).
        """
        time = x.shape[1]
        q = x @ self.query
        k = x @ self.key
        v = x @ self.value
        # Row t scores every token s for token t. Without the division the spread of the scores
        # grows with head_size, and softmax ends up picking a single token.
        scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5
        mask = torch.ones(time, time, dtype=torch.bool, device=x.device).triu(diagonal=1)
        # Before softmax, not after: future scores must not count in the denominator either
        scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        return weights @ v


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
