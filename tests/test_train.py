import math

import pytest
import torch

from src.bigram import BigramModel
from src.generate import generate
from src.train import evaluate, train


def test_evaluate_untrained_model_gives_uniform_loss() -> None:
    # 300 tokens cover one full window and a shorter leftover one
    data = torch.arange(300) % 7
    assert evaluate(BigramModel(7), data, "cpu") == pytest.approx(math.log(7))


def test_train_learns_a_repeating_sequence() -> None:
    data = torch.arange(600) % 5
    model = BigramModel(5)
    loss = train(model, data, data, "cpu", max_steps=50)
    assert loss < 0.1
    assert evaluate(model, data, "cpu") == pytest.approx(loss)


def test_generate_appends_the_requested_number_of_tokens() -> None:
    start = torch.tensor([[1]])
    out = generate(BigramModel(5), start, max_new_tokens=6, block_size=3)
    assert out.shape == (1, 7)
    assert out[0, 0] == 1
