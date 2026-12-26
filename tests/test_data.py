from pathlib import Path

import numpy as np
import pytest
import torch

from src.data import get_batch, load_ids


def test_load_ids_returns_int64_tensor(tmp_path: Path) -> None:
    path = tmp_path / "ids.npy"
    np.save(path, np.array([1, 65535], dtype=np.uint16))
    ids = load_ids(path)
    assert ids.dtype == torch.int64
    assert ids.tolist() == [1, 65535]


def test_get_batch_targets_are_inputs_shifted_by_one() -> None:
    x, y = get_batch(torch.arange(100), batch_size=4, block_size=8)
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y, x + 1)


def test_get_batch_rejects_data_shorter_than_a_window() -> None:
    with pytest.raises(ValueError, match="more than 8 tokens"):
        get_batch(torch.arange(8), batch_size=1, block_size=8)
