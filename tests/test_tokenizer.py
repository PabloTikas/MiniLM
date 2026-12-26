import json
from pathlib import Path

import pytest

from src.tokenizer import (
    PATTERN,
    Tokenizer,
    count_pairs_freq,
    get_tokens_mapping,
    merge_chunk,
    merge_pair,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CORPUS_PATH = PROJECT_ROOT / "data" / "full_scripts.txt"
ARTIFACT_MERGE_DICT_PATH = PROJECT_ROOT / "artifacts" / "merge_dict.json"

# Small, repetitive text so a few merges are learned in milliseconds.
TRAIN_TEXT = "Joey doesn't share food. Ross and Rachel were on a break. " * 20
TRAIN_N_VOCAB = 280
FRIENDS_LINES = [
    "Ross and Rachel were on a break.",
    "Joey doesn't share food!",
    "Phoebe's smelly cat. Chandler and Monica got married.",
    "Unicode survives too: café, ¿qué tal?, 東京, 🙂",
]


@pytest.fixture
def trained_tokenizer() -> Tokenizer:
    """Tokenizer trained on TRAIN_TEXT."""
    tokenizer = Tokenizer(n_vocab=TRAIN_N_VOCAB)
    tokenizer.train(TRAIN_TEXT)
    return tokenizer


# Helper functions


def test_count_pairs_freq_counts_adjacent_pairs() -> None:
    assert count_pairs_freq([1, 2, 1, 2, 3]) == {(1, 2): 2, (2, 1): 1, (2, 3): 1}


def test_count_pairs_freq_accumulates_into_existing_counter() -> None:
    pairs = count_pairs_freq([1, 2])
    count_pairs_freq([1, 2], pairs)
    assert pairs == {(1, 2): 2}


def test_count_pairs_freq_short_sequence_has_no_pairs() -> None:
    assert count_pairs_freq([7]) == {}


def test_merge_pair_replaces_every_occurrence() -> None:
    assert merge_pair([1, 2, 3, 1, 2], (1, 2), 99) == [99, 3, 99]


def test_merge_pair_handles_overlapping_pairs_left_to_right() -> None:
    assert merge_pair([1, 1, 1], (1, 1), 99) == [99, 1]


def test_merge_pair_without_match_returns_same_ids() -> None:
    assert merge_pair([1, 2, 3], (3, 1), 99) == [1, 2, 3]


def test_merge_chunk_applies_merges_in_learned_order() -> None:
    # (2, 3) was learned first, so it wins over (1, 2) even though (1, 2) comes first in the chunk
    merge_dict = {(2, 3): 256, (1, 2): 257, (1, 256): 258}
    assert merge_chunk([1, 2, 3, 1, 2], merge_dict) == [258, 257]


def test_encode_matches_applying_every_merge_in_order(trained_tokenizer: Tokenizer) -> None:
    for line in FRIENDS_LINES:
        expected = []
        for chunk in PATTERN.findall(line):
            ids = list(chunk.encode("utf-8"))
            for pair, new_id in trained_tokenizer.merge_dict.items():
                ids = merge_pair(ids, pair, new_id)
            expected.extend(ids)
        assert trained_tokenizer.encode(line) == expected


# Tokenizer


def test_init_rejects_vocab_below_256() -> None:
    with pytest.raises(ValueError, match="at least 256"):
        Tokenizer(n_vocab=255)


def test_untrained_encode_returns_utf8_bytes() -> None:
    text = "café"
    assert Tokenizer(n_vocab=256).encode(text) == list(text.encode("utf-8"))


def test_train_learns_requested_number_of_merges(trained_tokenizer: Tokenizer) -> None:
    assert len(trained_tokenizer.merge_dict) == TRAIN_N_VOCAB - 256


def test_train_assigns_consecutive_ids_from_256(trained_tokenizer: Tokenizer) -> None:
    new_ids = list(trained_tokenizer.merge_dict.values())
    assert new_ids == list(range(256, 256 + len(new_ids)))


def test_merges_never_cross_chunk_boundaries(trained_tokenizer: Tokenizer) -> None:
    tokens_mapping = get_tokens_mapping(trained_tokenizer.merge_dict)
    for new_id in trained_tokenizer.merge_dict.values():
        token = tokens_mapping[new_id]
        assert len(PATTERN.findall(token)) == 1, f"Token {token!r} spans several chunks"


def test_encode_compresses_text_seen_in_training(trained_tokenizer: Tokenizer) -> None:
    text = "Ross and Rachel were on a break."
    assert len(trained_tokenizer.encode(text)) < len(text.encode("utf-8"))


@pytest.mark.parametrize("text", FRIENDS_LINES)
def test_decode_inverts_encode(trained_tokenizer: Tokenizer, text: str) -> None:
    assert trained_tokenizer.decode(trained_tokenizer.encode(text)) == text


def test_show_text_tokenization_joins_back_to_text(trained_tokenizer: Tokenizer) -> None:
    text = "Joey doesn't share food."
    assert "".join(trained_tokenizer.show_text_tokenization(text)) == text


def test_train_skips_when_merges_already_loaded(trained_tokenizer: Tokenizer) -> None:
    merges_before = dict(trained_tokenizer.merge_dict)
    trained_tokenizer.train("completely different text " * 50)
    assert trained_tokenizer.merge_dict == merges_before


def test_save_and_load_roundtrip(trained_tokenizer: Tokenizer, tmp_path: Path) -> None:
    path = tmp_path / "merge_dict.json"
    trained_tokenizer.save_tokenizer(path)
    loaded = Tokenizer(n_vocab=TRAIN_N_VOCAB, merge_dict_path=path)

    assert loaded.merge_dict == trained_tokenizer.merge_dict
    # Merge order matters for encoding, and dict equality ignores it
    assert list(loaded.merge_dict) == list(trained_tokenizer.merge_dict)
    text = FRIENDS_LINES[0]
    assert loaded.encode(text) == trained_tokenizer.encode(text)


def test_load_with_larger_n_vocab_shrinks_to_merges(
    trained_tokenizer: Tokenizer, tmp_path: Path
) -> None:
    path = tmp_path / "merge_dict.json"
    trained_tokenizer.save_tokenizer(path)
    loaded = Tokenizer(n_vocab=TRAIN_N_VOCAB + 1, merge_dict_path=path)
    assert loaded.n_vocab == 256 + len(trained_tokenizer.merge_dict)


def test_committed_merge_dict_roundtrips_friends_lines() -> None:
    with open(ARTIFACT_MERGE_DICT_PATH, encoding="utf-8") as f:
        n_vocab = 256 + len(json.load(f))
    tokenizer = Tokenizer(n_vocab=n_vocab, merge_dict_path=ARTIFACT_MERGE_DICT_PATH)
    for text in FRIENDS_LINES:
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_encode_empty_text_returns_empty_list() -> None:
    assert Tokenizer(n_vocab=256).encode("") == []


def test_train_on_empty_text_learns_no_merges() -> None:
    tokenizer = Tokenizer(n_vocab=TRAIN_N_VOCAB)
    tokenizer.train("")
    assert tokenizer.merge_dict == {}


# Early-stopped training


def test_train_returns_merge_dict() -> None:
    tokenizer = Tokenizer(n_vocab=TRAIN_N_VOCAB)
    assert tokenizer.train(TRAIN_TEXT) == tokenizer.merge_dict


def test_load_merge_dict_from_early_stopped_training(tmp_path: Path) -> None:
    # "ab" has a single pair that occurs once, so training stops before any merge
    tokenizer = Tokenizer(n_vocab=300)
    tokenizer.train("ab")
    path = tmp_path / "merge_dict.json"
    tokenizer.save_tokenizer(path)
    loaded = Tokenizer(n_vocab=300, merge_dict_path=path)
    assert loaded.merge_dict == tokenizer.merge_dict


def test_early_stopped_training_shrinks_n_vocab_to_real_size() -> None:
    tokenizer = Tokenizer(n_vocab=300)
    tokenizer.train("ab")
    assert tokenizer.n_vocab == 256


def test_loading_more_merges_than_n_vocab_allows_raises(tmp_path: Path) -> None:
    tokenizer = Tokenizer(n_vocab=TRAIN_N_VOCAB)
    tokenizer.train(TRAIN_TEXT)
    path = tmp_path / "merge_dict.json"
    tokenizer.save_tokenizer(path)
    with pytest.raises(ValueError, match="at most"):
        Tokenizer(n_vocab=256, merge_dict_path=path)


# Slow


@pytest.mark.slow
def test_train_on_corpus_slice_roundtrips_friends_lines() -> None:
    # errors="replace" as the original script did, in case the corpus has invalid bytes
    corpus_text = CORPUS_PATH.read_text(encoding="utf-8", errors="replace")[:200_000]
    tokenizer = Tokenizer(n_vocab=500)
    tokenizer.train(corpus_text)
    for text in FRIENDS_LINES:
        assert tokenizer.decode(tokenizer.encode(text)) == text
