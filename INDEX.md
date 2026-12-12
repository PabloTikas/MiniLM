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

**2026-12-12 (session 2):** PR #1 merged. Finished Milestone 1 (repo setup): `.gitignore`,
`pyproject.toml`, ruff formatting of existing code (moved here from task 9 so CI starts
green), 21 pytest tests plus strict xfails for the bugs in tasks 5 and 7, a CI workflow and
cleared notebook outputs. Opened PR #2. Next: Milestone 2, starting at the top of "Next".

## Maintaining this file

- At the end of each session: update "Last updated" for every file that changed, and replace
  "Last session" with a 2-4 line summary of the session.
- When a context file is added or removed, add or remove its row here and in `CLAUDE.md`.
