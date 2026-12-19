# CLAUDE.md

Stable context for working on this repository. Only definitive facts and rules live here.
Anything that changes over time (progress, next steps, numbers, file inventories) lives in the
files listed under "Where dynamic information lives", and this file only points to them.

## Session protocol

1. **Start of session:** read `INDEX.md` first. It lists every context file, when it was last
   updated and what it is for. Then read `TASK_MANAGER.md` ("Next" section) to know where the
   work stands.
2. **Before writing code:** read `CODING_STYLE.md`. All code follows it.
3. **During the session:** one task, one commit. Never bundle unrelated changes.
4. **End of session:** update `TASK_MANAGER.md` (done tasks with their commit hashes, and the
   refreshed "Next" list), then `INDEX.md` (last-updated dates, session summary). Commit both
   together as `docs: update session log`.

## Project

- **Goal:** build a small language model from scratch, as a learning project. Every component
  (tokenizer, model, training loop) is implemented by hand to understand it, not imported
  from a library that already does the job.
- **Owner:** Pablo. Code and docs are written in English.

## Repository layout

| Folder       | Holds                                                               |
|--------------|---------------------------------------------------------------------|
| `src/`       | Library code. Finished, reusable logic lives here.                  |
| `tests/`     | pytest tests for `src/`.                                            |
| `notebooks/` | Exploration and learning. Notebooks import from `src/`.             |
| `data/`      | Raw training corpora.                                               |
| `artifacts/` | Generated outputs (trained tokenizers, checkpoints). Never hand-edited. |

## Where dynamic information lives

| Information                                  | File              |
|----------------------------------------------|-------------------|
| Index of context files, dates, last session  | `INDEX.md`        |
| Done tasks + commits, what's next            | `TASK_MANAGER.md` |
| How code is written                          | `CODING_STYLE.md` |

### Keeping this file clean

- Before adding a line here, ask: will this still be true in a month without anyone touching
  it? If not, it belongs in one of the files above.
- Hyperparameters, vocab sizes, dataset stats, current status and file lists are dynamic.
  Never write them here.
- When a decision is made that is permanent (e.g. a design choice for the whole project),
  add it under "Decisions" below and note the change in `TASK_MANAGER.md`.
- If a new context file is created, add it to the table above and to `INDEX.md`.

## Decisions

Permanent choices. Change only with explicit agreement from Pablo.

- Tooling: `pyproject.toml` for dependencies and tool config, `ruff` for formatting and
  linting, `pytest` for tests.
- Git: Conventional Commits, one task per commit.
- Pull requests: one PR per milestone (a group of related one-task commits that leaves
  `master` working), from the working branch into `master`. Merged with a merge commit, never
  squash or rebase, so the commit hashes in `TASK_MANAGER.md` stay valid on `master`.
  Milestones are defined in `TASK_MANAGER.md`.
- Architecture: decoder-only transformer (GPT-style, causal self-attention, next-token
  prediction). Built up in steps, starting from a bigram baseline.
- Framework: PyTorch, using tensors and autograd only. Attention, layers and the training loop
  are written by hand: no `nn.Transformer`, no `nn.MultiheadAttention`, no Hugging Face.
- Definition of done: a trained model generates coherent, recognizable Friends-style scenes,
  and its validation loss beats the bigram baseline by a clear margin.
- Way of working: this is a learning project, so Pablo is the thinking head. For anything
  with learning value (tokenizer, model, attention, training loop, the maths behind them, and
  design decisions):
  - Claude does not hand over the solution. It frames the problem, asks questions and gives
    hints that get more specific only when Pablo asks for them. Decisions are made together,
    and Pablo makes the final call.
  - Pablo writes that code. Claude reviews it, points to bugs by asking where to look before
    saying what is wrong, and explains concepts when asked.
  - When Pablo's intuition is wrong or a decision is questionable, Claude says so directly and
    explains why, and does not change its position without a real argument.
  - Pablo can always say "show me" to get the full answer.
  - Chores with no learning value (session logs, config, CI, formatting) Claude may just do,
    after saying what it is about to do.

## To fill together

Open questions to settle with Pablo, then move the answers to "Decisions" and delete them here.

- Hardware the model is trained on (CPU, local GPU, cloud). Until decided, code stays
  device-agnostic (the device is a parameter, never hardcoded).
