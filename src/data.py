"""Load the encoded splits and cut them into training batches."""

from pathlib import Path

import numpy as np
import torch


def load_ids(path: Path) -> torch.Tensor:
    """Load a .npy file of token IDs.

    Args:
        path: File written by `src.encode_corpus`.

    Returns:
        One-dimensional int64 tensor, the type PyTorch needs for indexing.
    """
    return torch.from_numpy(np.load(path).astype(np.int64))


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random windows of the data and the next token at every position.

    Args:
        data: One-dimensional tensor of token IDs.
        batch_size: Number of windows.
        block_size: Tokens per window.
        generator: Random number generator, for reproducible batches.

    Returns:
        Inputs and targets, both of shape (batch_size, block_size). The targets are the inputs
        shifted one token to the right.

    Raises:
        ValueError: If the data is too short to hold one window and its targets.
    """
    if len(data) <= block_size:
        raise ValueError(f"Expected more than {block_size} tokens, got {len(data)}.")
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    positions = starts[:, None] + torch.arange(block_size)
    return data[positions], data[positions + 1]
