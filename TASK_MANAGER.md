# TASK_MANAGER.md

Log of finished tasks with their commits, and the list of what's next. Updated at the end of
every session (see the session protocol in `CLAUDE.md`).

## Rules

- One task, one commit. Each row in "Done" points to exactly one commit.
- A task's commit hash is filled in by the end-of-session `docs: update session log` commit,
  since a commit can't contain its own hash. Until then it reads `pending`.
- When a task is finished, move it from "Next" to "Done".
- "Next" is ordered by priority. Top item is the next thing to do.

## Done

Newest first.

| Date       | Task                                                              | Commit    |
|------------|-------------------------------------------------------------------|-----------|
| 2026-12-12 | Record architecture, framework and done criteria in CLAUDE.md | `006599b` |
| 2026-12-12 | Add context files (CLAUDE.md, CODING_STYLE.md, TASK_MANAGER.md, INDEX.md) | `620bb89` |
| 2026-06-13 | Finish tokenization module: BPE tokenizer in `src/`, smoke test, trained merges | `1c97e23` |
| 2026-06-12 | Add training corpus and empty tokenization notebook               | `d653029` |
| 2026-06-09 | First commit (README)                                             | `155a0a8` |

## Next

Ordered by priority. Each item is meant to be one commit.

1. `chore`: add `.gitignore` (`__pycache__/`, `.ipynb_checkpoints/`, venvs) and untrack the
   committed `.pyc` files.
2. `chore`: add `pyproject.toml` with dependencies (`regex`, `tqdm`) and ruff + pytest config.
3. `test`: replace the print script with pytest tests that assert, use `tmp_path`, and never
   overwrite `artifacts/merge_dict.json`.
4. `fix`: handle empty text in `Tokenizer.encode` (currently raises `ZeroDivisionError`).
5. `refactor`: replace `[SYS]` prints in `src/tokenizer.py` with `logging`.
6. `fix`: make `train` return the merge dict on every path, and allow loading a merge dict
   with fewer merges than `n_vocab - 256` (training can stop early).
7. `perf`: encode by merging the lowest-rank pair instead of looping over every merge.
8. `style`: run `ruff format` on existing code and add type hints.
9. `feat`: encode the corpus once into token IDs with a train/val split, saved to `artifacts/`.
10. Decide training hardware (last open question in `CLAUDE.md`, "To fill together").
11. `feat`: bigram baseline model in PyTorch.
