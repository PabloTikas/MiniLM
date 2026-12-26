"""Encode the clean corpus into token IDs, split into train and validation by whole episodes.

Run from the project root with `python -m src.encode_corpus`, after `python -m src.clean_corpus`.
"""

import logging
from pathlib import Path

import numpy as np

from src.clean_corpus import CLEAN_PATH, PROJECT_ROOT
from src.tokenizer import Tokenizer

MERGE_DICT_PATH = PROJECT_ROOT / "artifacts" / "merge_dict.json"
TRAIN_PATH = PROJECT_ROOT / "artifacts" / "train.npy"
VAL_PATH = PROJECT_ROOT / "artifacts" / "val.npy"

EPISODE_SEPARATOR = "\n\n"
VAL_EVERY = 10

logger = logging.getLogger(__name__)


def split_episodes(text: str, val_every: int = VAL_EVERY) -> tuple[str, str]:
    """Split the corpus into train and validation text, sending every n-th episode to validation.

    Whole episodes are kept together so no scene is shared between the two splits, and taking
    them at regular intervals makes validation cover every season.

    Args:
        text: Clean corpus, with a blank line between episodes.
        val_every: One episode out of this many goes to validation.

    Returns:
        The train text and the validation text, in the same format as the input.

    Raises:
        ValueError: If val_every is below 2 or there are too few episodes to fill both splits.
    """
    if val_every < 2:
        raise ValueError(f"val_every must be at least 2, got {val_every}.")
    episodes = text.strip().split(EPISODE_SEPARATOR)
    if len(episodes) < val_every:
        raise ValueError(f"Expected at least {val_every} episodes, got {len(episodes)}.")

    val = episodes[val_every - 1 :: val_every]
    train = [episode for i, episode in enumerate(episodes) if (i + 1) % val_every]
    return EPISODE_SEPARATOR.join(train) + "\n", EPISODE_SEPARATOR.join(val) + "\n"


def save_ids(ids: list[int], path: Path) -> None:
    """Save token IDs as a one-dimensional uint16 .npy file.

    Args:
        ids: Token IDs.
        path: Output file.

    Raises:
        ValueError: If an ID does not fit in 16 bits.
    """
    max_id = np.iinfo(np.uint16).max
    if ids and max(ids) > max_id:
        raise ValueError(f"Token IDs must be at most {max_id} to fit in uint16, got {max(ids)}.")
    np.save(path, np.array(ids, dtype=np.uint16))


def main() -> None:
    """Split and encode the clean corpus, and write both splits to artifacts/."""
    logging.basicConfig(level=logging.INFO, format="[SYS] %(message)s")
    if not CLEAN_PATH.exists():
        raise FileNotFoundError(f"{CLEAN_PATH} not found. Run `python -m src.clean_corpus` first.")
    tokenizer = Tokenizer(merge_dict_path=MERGE_DICT_PATH)
    train_text, val_text = split_episodes(CLEAN_PATH.read_text(encoding="utf-8"))
    for text, path in ((train_text, TRAIN_PATH), (val_text, VAL_PATH)):
        ids = tokenizer.encode(text)
        save_ids(ids, path)
        logger.info(f"Wrote {path.name}: {len(ids)} tokens")


if __name__ == "__main__":
    main()
