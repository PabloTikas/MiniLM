"""Train the bigram baseline and compare it with the table obtained by counting.

Run from the project root with `python -m src.train`, after `python -m src.encode_corpus`.
"""

import logging

import torch
import torch.nn.functional as F
from torch import nn

from src.bigram import BigramModel, count_logits
from src.clean_corpus import PROJECT_ROOT
from src.data import get_batch, load_ids
from src.encode_corpus import MERGE_DICT_PATH, TRAIN_PATH, VAL_PATH
from src.generate import generate
from src.tokenizer import Tokenizer

CHECKPOINT_PATH = PROJECT_ROOT / "artifacts" / "bigram.pt"

BATCH_SIZE = 32
BLOCK_SIZE = 128
LEARNING_RATE = 0.1
MAX_STEPS = 800
EVAL_EVERY = 100
SEED = 0
SAMPLE_TOKENS = 200

logger = logging.getLogger(__name__)


@torch.no_grad()
def evaluate(model: nn.Module, data: torch.Tensor, device: str) -> float:
    """Compute the mean next-token loss over a whole split, with no random sampling.

    Args:
        model: Maps (batch, time) token IDs to (batch, time, vocab_size) logits.
        data: One-dimensional tensor of token IDs.
        device: Device the model is on.

    Returns:
        Cross-entropy in nats per token.
    """
    inputs, targets = data[:-1], data[1:]
    # Non-overlapping windows, batched; the tokens left over form one shorter window
    n_full = len(targets) // BLOCK_SIZE * BLOCK_SIZE
    batches = []
    if n_full:
        x_windows = inputs[:n_full].reshape(-1, BLOCK_SIZE).split(BATCH_SIZE)
        y_windows = targets[:n_full].reshape(-1, BLOCK_SIZE).split(BATCH_SIZE)
        batches = list(zip(x_windows, y_windows))
    if n_full < len(targets):
        batches.append((inputs[n_full:][None], targets[n_full:][None]))
    total = 0.0
    for x, y in batches:
        logits = model(x.to(device))
        total += F.cross_entropy(
            logits.flatten(0, 1), y.to(device).flatten(), reduction="sum"
        ).item()
    return total / len(targets)


def train(
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    device: str,
    max_steps: int = MAX_STEPS,
    learning_rate: float = LEARNING_RATE,
) -> float:
    """Train with AdamW and leave the model with the weights of its best validation loss.

    Args:
        model: Model to train, already on the device.
        train_data: Training token IDs.
        val_data: Validation token IDs.
        device: Device the model is on.
        max_steps: Number of batches.
        learning_rate: Step size of the optimizer.

    Returns:
        The best validation loss.
    """
    generator = torch.Generator().manual_seed(SEED)
    # No weight decay: it would pull the table away from the counting solution it is checked with
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    best_loss = float("inf")
    best_state = {}
    for step in range(1, max_steps + 1):
        x, y = get_batch(train_data, BATCH_SIZE, BLOCK_SIZE, generator)
        logits = model(x.to(device))
        loss = F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % EVAL_EVERY == 0 or step == max_steps:
            val_loss = evaluate(model, val_data, device)
            logger.info(f"step {step}: batch loss {loss.item():.4f}, val loss {val_loss:.4f}")
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {name: value.clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_loss


def main() -> None:
    """Train the bigram, report its losses, save it and print a sample."""
    logging.basicConfig(level=logging.INFO, format="[SYS] %(message)s")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)

    tokenizer = Tokenizer(merge_dict_path=MERGE_DICT_PATH)
    train_data, val_data = load_ids(TRAIN_PATH), load_ids(VAL_PATH)

    model = BigramModel(tokenizer.n_vocab).to(device)
    val_loss = train(model, train_data, val_data, device)
    logger.info(f"Trained: train {evaluate(model, train_data, device):.4f}, val {val_loss:.4f}")

    # Reference: the same table filled by counting. Without smoothing it gives the lowest train
    # loss any bigram can reach; smoothed, it is the bigram to beat on validation.
    reference = BigramModel(tokenizer.n_vocab).to(device)
    reference.logits_table.data.copy_(count_logits(train_data, tokenizer.n_vocab, 0.0))
    logger.info(f"Counts (no smoothing): train {evaluate(reference, train_data, device):.4f}")
    for smoothing in (0.01, 0.02, 0.05):
        table = count_logits(train_data, tokenizer.n_vocab, smoothing)
        reference.logits_table.data.copy_(table)
        losses = [evaluate(reference, data, device) for data in (train_data, val_data)]
        logger.info(f"Counts (smoothing {smoothing}): train {losses[0]:.4f}, val {losses[1]:.4f}")

    torch.save(model.state_dict(), CHECKPOINT_PATH)

    start = torch.tensor([tokenizer.encode("\n")], device=device)
    generator = torch.Generator(device).manual_seed(SEED)
    sample = generate(model, start, SAMPLE_TOKENS, BLOCK_SIZE, generator)
    logger.info(f"Sample:\n{tokenizer.decode(sample[0].tolist())}")


if __name__ == "__main__":
    main()
