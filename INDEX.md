# INDEX.md

Read this first at the start of every session. It lists every context file for Claude, what
each is for and when it changed. Updated at the end of every session.

## Context files

| File              | Purpose                                                    | Read when                | Created    | Last updated |
|-------------------|------------------------------------------------------------|--------------------------|------------|--------------|
| `INDEX.md`        | Entry point: this table and the last session summary       | Start of every session   | 2026-12-12 | 2026-12-19   |
| `CLAUDE.md`       | Stable project context, session protocol, permanent decisions | Start of every session (auto-loaded) | 2026-12-12 | 2026-12-19 |
| `TASK_MANAGER.md` | Done tasks with commits, and what's next                   | Start of every session   | 2026-12-12 | 2026-12-19   |
| `CODING_STYLE.md` | How code is written here                                   | Before writing any code  | 2026-12-12 | 2026-12-12   |

## Last session

**2026-12-19 (session 3):** PRs #2 and #3 merged. Settled the way of working in `CLAUDE.md`: Pablo
leads and decides, Claude writes most code and walks through its decisions. Fixed tasks 5
(empty text) and 7 (`n_vocab` shrinks to the real size after early stop). Tokenizer cleanup
moved after the bigram. Next: Milestone 3 (encoded dataset).

## Maintaining this file

- At the end of each session: update "Last updated" for every file that changed, and replace
  "Last session" with a 2-4 line summary of the session.
- When a context file is added or removed, add or remove its row here and in `CLAUDE.md`.
