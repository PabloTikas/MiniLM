# TASK_MANAGER.md

Log of finished tasks with their commits, and the list of what's next. Updated at the end of
every session (see the session protocol in `CLAUDE.md`).

## Rules

- One task, one commit. Each row in "Done" points to exactly one commit.
- A task's commit hash is filled in by the end-of-session `docs: update session log` commit,
  since a commit can't contain its own hash. Until then it reads `pending`.
- When a task is finished, move it from "Next" to "Done".
- "Next" is ordered by priority. Top item is the next thing to do.
- "Next" is grouped into milestones. Each milestone goes into `master` in one PR, or
  in one per part (see "Pull requests" in `CLAUDE.md`). Record the PR number next to the
  milestone when it opens.

## Done

Newest first.

| Date       | Task                                                              | Commit    |
|------------|-------------------------------------------------------------------|-----------|
| 2026-12-27 | Allow one PR per part of a milestone | `2f1733c` |
| 2026-12-26 | Task 14, part 2: learned position embeddings | `84d8859` |
| 2026-12-26 | Task 14, part 1: token embeddings (`python -m src.train_transformer`) | `0f2278f` |
| 2026-12-26 | Task 12: bigram baseline (`python -m src.train`) | `cc246e9` |
| 2026-12-26 | Record that optimizers come from `torch.optim` | `66c1515` |
| 2026-12-26 | Task 11: the bigram trains on the cloud VM CPU | `375dc51` |
| 2026-12-26 | Task 10: encode the corpus with a train/val split (`src/encode_corpus.py`) | `3981b14` |
| 2026-12-26 | Task 8: encode by lowest-rank merge, each distinct chunk once (same output) | `695a343` |
| 2026-12-26 | Retrain tokenizer on the fixed corpus | `7a1d7a0` |
| 2026-12-26 | Drop episode headers left in the cleaned corpus, recognize missed titles | `a0f33e5` |
| 2026-12-26 | Retrain tokenizer on the cleaned corpus | `977086f` |
| 2026-12-26 | Count each distinct chunk once when training the tokenizer (same merges) | `87cebcf` |
| 2026-12-26 | Clean the corpus before encoding (`src/clean_corpus.py`) | `ce4c8ae` |
| 2026-12-19 | Task 7: `train` returns the merge dict, `n_vocab` shrinks to the real size after early stop | `4557688` |
| 2026-12-19 | Task 5: handle empty text in `encode` and `train` | `8d9bbb1` |
| 2026-12-19 | Add code walkthroughs and Pablo-written parts to way of working | `807ee5f` |
| 2026-12-19 | Replace way of working: Pablo leads decisions, Claude writes the code | `486c88f` |
| 2026-12-19 | Record learning-first way of working in CLAUDE.md (Decisions) | `da6fc55` |
| 2026-12-12 | Clear notebook outputs | `7471a87` |
| 2026-12-12 | Add CI workflow running ruff and pytest on Python 3.11 and 3.13 | `a1e2239` |
| 2026-12-12 | Replace tokenizer print script with pytest tests (incl. strict xfails for tasks 5, 7) | `ba65518` |
| 2026-12-12 | Apply ruff format and fix long lines in existing code (was part of task 9) | `4c34169` |
| 2026-12-12 | Add `pyproject.toml` with dependencies and ruff + pytest config | `594ed35` |
| 2026-12-12 | Add `.gitignore` and untrack compiled Python files | `8d93d59` |
| 2026-12-12 | Add pull request policy and group Next into milestones | `95d11cd` |
| 2026-12-12 | Record architecture, framework and done criteria in CLAUDE.md | `006599b` |
| 2026-12-12 | Add context files (CLAUDE.md, CODING_STYLE.md, TASK_MANAGER.md, INDEX.md) | `620bb89` |
| 2026-06-13 | Finish tokenization module: BPE tokenizer in `src/`, smoke test, trained merges | `1c97e23` |
| 2026-06-12 | Add training corpus and empty tokenization notebook               | `d653029` |
| 2026-06-09 | First commit (README)                                             | `155a0a8` |

## Next

Ordered by priority, grouped by milestone. Each numbered item is meant to be one commit.

### Milestone 2: tokenizer bug fixes (PR #3, merged)

Tasks 5 and 7 are done, see "Done". Pablo chose to fix the bugs first and move the cleanup
(tasks 6, 8, 9) after the bigram baseline. Task numbers are kept stable.

### Milestone 3: encoded dataset (PRs #4 and #5, merged)

Done, see "Done". To regenerate the data (not committed), run `python -m src.clean_corpus` and
then `python -m src.encode_corpus`, which writes `artifacts/train.npy` and `artifacts/val.npy`.
Pablo's choices:

- Cleaning: keep scene and action directions, one `Name: text` line per turn, ASCII punctuation,
  tokenizer retrained on the clean text.
- Split: whole episodes, every 10th one goes to validation (206 train, 22 validation).
- Format: NumPy `.npy`, `uint16`.

### Milestone 4: bigram baseline (PR #6, merged)

The bigram trains on the CPU of the cloud VM (no GPU). The hardware for the transformer is
still open (`CLAUDE.md`, "To fill together").

Baseline results (validation loss, nats per token; uniform guessing is 8.006):

| Bigram                                  | Train loss | Val loss |
|-----------------------------------------|------------|----------|
| Counts, add-0.02 smoothing              | 3.615      | 3.970    |
| Gradient (AdamW, best step, 500 of 800) | 3.735      | 4.123    |

The counting table is the better bigram. The smoothing value was picked on validation.

### Milestone 5: transformer (part 1, task 14: PR #8, merged)

Built one piece per commit, in this order, measuring validation loss at each step against the
bigram (3.970). The CPU of the cloud VM may not be enough for the later steps, so time each one
and decide the training hardware from that.

Pablo's choices so far: 128-dimensional embeddings, an output layer with its own weights (try
sharing them at task 18), learned positions, and a head size of 128 for task 15.

Validation loss so far (seed 0, best step of 1,000):

| Model                              | Train loss | Val loss |
|------------------------------------|------------|----------|
| Token embeddings                   | 3.781      | 3.936    |
| Token + learned position embeddings | 3.796     | 3.949    |

Positions cost about 0.012 on all three seeds tried, since nothing uses order yet. Fixed
sinusoids scaled down to the size of the initial token vectors tied with no positions (600 steps,
two seeds); raw ones were worse.

15. `feat`: one head of causal self-attention, size 128. Pablo has had the walkthrough of queries,
    keys and values, so go straight to the code. Train it both ways: the head's output replacing
    `x`, and added to it (`x + head(x)`, the residual connection planned for task 18). Then rerun
    no positions, learned and scaled-down sinusoids, to settle the position embeddings.
16. `feat`: multi-head attention.
17. `feat`: feed-forward layer.
18. `feat`: stacked blocks with residual connections and normalization.
13. `docs`: set a numeric target for "beats the bigram baseline by a clear margin" in
    `CLAUDE.md`. Pablo's call: decide after seeing the first transformer.

### Later: tokenizer cleanup (moved after the bigram, nothing here blocks training)

6. `refactor`: replace `[SYS]` prints in `src/tokenizer.py` with `logging`.
9. `style`: add type hints and Google-style docstrings to `src/tokenizer.py`. Also move the
   trailing comment off the wrapped `num_merges = (...)` line in `train`, and turn the comment
   above `__init__` into its docstring.
