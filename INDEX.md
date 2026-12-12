# INDEX.md

Read this first at the start of every session. It lists every context file for Claude, what
each is for and when it changed. Updated at the end of every session.

## Context files

| File              | Purpose                                                    | Read when                | Created    | Last updated |
|-------------------|------------------------------------------------------------|--------------------------|------------|--------------|
| `INDEX.md`        | Entry point: this table and the last session summary       | Start of every session   | 2026-12-12 | 2026-12-12   |
| `CLAUDE.md`       | Stable project context, session protocol, permanent decisions | Start of every session (auto-loaded) | 2026-12-12 | 2026-12-12 |
| `TASK_MANAGER.md` | Done tasks with commits, and what's next                   | Start of every session   | 2026-12-12 | 2026-12-12   |
| `CODING_STYLE.md` | How code is written here                                   | Before writing any code  | 2026-12-12 | 2026-12-12   |

## Last session

**2026-12-12:** Reviewed the project state (tokenizer done, no model yet). Agreed on coding
style (type hints, `logging`, pytest, ruff, Conventional Commits, `pyproject.toml`). Created
the four context files. Settled project decisions in `CLAUDE.md`: decoder-only transformer,
hand-written in PyTorch, done = Friends-like scenes beating the bigram baseline. Training
hardware is still open. Agreed on one PR per milestone, merged with a merge commit; opened
PR #1 to put the context files on `master`. Next step: top of "Next" in `TASK_MANAGER.md`.

## Maintaining this file

- At the end of each session: update "Last updated" for every file that changed, and replace
  "Last session" with a 2-4 line summary of the session.
- When a context file is added or removed, add or remove its row here and in `CLAUDE.md`.
