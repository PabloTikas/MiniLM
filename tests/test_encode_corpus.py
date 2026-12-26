from pathlib import Path

import numpy as np
import pytest

from src.encode_corpus import save_ids, split_episodes


def test_split_episodes_sends_every_nth_whole_episode_to_validation() -> None:
    text = "\n\n".join(f"Ross: {i}\nJoey: {i}" for i in range(1, 8)) + "\n"
    train, val = split_episodes(text, val_every=3)
    assert val == "Ross: 3\nJoey: 3\n\nRoss: 6\nJoey: 6\n"
    assert train == "\n\n".join(f"Ross: {i}\nJoey: {i}" for i in (1, 2, 4, 5, 7)) + "\n"


def test_split_episodes_rejects_too_few_episodes() -> None:
    with pytest.raises(ValueError, match="at least 3 episodes"):
        split_episodes("Ross: Hi.\n\nJoey: Hey.\n", val_every=3)


def test_split_episodes_rejects_val_every_below_two() -> None:
    with pytest.raises(ValueError, match="val_every"):
        split_episodes("Ross: Hi.\n", val_every=1)


def test_save_ids_round_trips_as_uint16(tmp_path: Path) -> None:
    path = tmp_path / "ids.npy"
    save_ids([0, 256, 65535], path)
    loaded = np.load(path)
    assert loaded.dtype == np.uint16
    assert loaded.tolist() == [0, 256, 65535]


def test_save_ids_rejects_ids_over_16_bits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="uint16"):
        save_ids([65536], tmp_path / "ids.npy")
