import math

import pytest
import torch

from src.train import evaluate, train
from src.transformer import Transformer


def test_transformer_returns_one_row_of_logits_per_token() -> None:
    model = Transformer(vocab_size=5, n_embd=4)
    assert model(torch.tensor([[0, 4, 2]])).shape == (1, 3, 5)


def test_transformer_starts_near_the_uniform_loss() -> None:
    torch.manual_seed(0)
    model = Transformer(vocab_size=7, n_embd=4)
    assert evaluate(model, torch.arange(300) % 7, "cpu") == pytest.approx(math.log(7), abs=0.01)


def test_transformer_learns_that_order_matters() -> None:
    # 1 always follows 0 and never the other way round, which shared weights could not express
    torch.manual_seed(0)
    data = torch.arange(600) % 5
    model = Transformer(vocab_size=5, n_embd=4)
    assert train(model, data, data, "cpu", max_steps=100) < 0.1
    logits = model(torch.tensor([[0, 1]]))[0]
    assert logits[0, 1] > logits[1, 0] + 1
