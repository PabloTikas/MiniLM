import math

import torch

from src.bigram import BigramModel, count_logits


def test_bigram_model_returns_one_row_of_logits_per_token() -> None:
    model = BigramModel(vocab_size=5)
    assert model(torch.tensor([[0, 4, 2]])).shape == (1, 3, 5)


def test_count_logits_matches_pair_frequencies() -> None:
    # After 0 comes 1 twice and 2 once
    table = count_logits(torch.tensor([0, 1, 0, 1, 0, 2]), vocab_size=3, smoothing=0.0)
    assert torch.allclose(table[0].exp(), torch.tensor([0.0, 2 / 3, 1 / 3]))


def test_count_logits_smoothing_gives_unseen_tokens_a_uniform_row() -> None:
    table = count_logits(torch.tensor([0, 1, 0]), vocab_size=3, smoothing=1.0)
    assert torch.allclose(table[2], torch.full((3,), -math.log(3)))
