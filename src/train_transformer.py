"""Train the transformer in its current state and report its losses.

Run from the project root with `python -m src.train_transformer`, after
`python -m src.encode_corpus`.
"""

import logging

import torch

from src.clean_corpus import PROJECT_ROOT
from src.data import load_ids
from src.encode_corpus import MERGE_DICT_PATH, TRAIN_PATH, VAL_PATH
from src.generate import generate
from src.tokenizer import Tokenizer
from src.train import BLOCK_SIZE, SAMPLE_TOKENS, SEED, evaluate, train
from src.transformer import Transformer

CHECKPOINT_PATH = PROJECT_ROOT / "artifacts" / "transformer.pt"

N_EMBD = 128
# Best of 0.003, 0.01 and 0.03 on validation after 300 steps
LEARNING_RATE = 0.01
MAX_STEPS = 1000

logger = logging.getLogger(__name__)


def main() -> None:
    """Train the transformer, report its losses, save it and print a sample."""
    logging.basicConfig(level=logging.INFO, format="[SYS] %(message)s")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)

    tokenizer = Tokenizer(merge_dict_path=MERGE_DICT_PATH)
    train_data, val_data = load_ids(TRAIN_PATH), load_ids(VAL_PATH)

    model = Transformer(tokenizer.n_vocab, N_EMBD, BLOCK_SIZE).to(device)
    logger.info(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    val_loss = train(model, train_data, val_data, device, MAX_STEPS, LEARNING_RATE)
    logger.info(f"Trained: train {evaluate(model, train_data, device):.4f}, val {val_loss:.4f}")

    torch.save(model.state_dict(), CHECKPOINT_PATH)

    start = torch.tensor([tokenizer.encode("\n")], device=device)
    generator = torch.Generator(device).manual_seed(SEED)
    sample = generate(model, start, SAMPLE_TOKENS, BLOCK_SIZE, generator)
    logger.info(f"Sample:\n{tokenizer.decode(sample[0].tolist())}")


if __name__ == "__main__":
    main()
