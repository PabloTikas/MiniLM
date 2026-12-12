# CODING_STYLE.md

How code is written in this repository. Built from Pablo's existing code (`src/tokenizer.py`,
`tests/test_tokenizer.py`) plus best practices he agreed to add. Sections marked
**(added)** are new rules on top of his original style.

## Naming and layout

- `snake_case` for functions, methods, variables and modules. `PascalCase` for classes.
  `UPPER_CASE` for module-level constants (e.g. `PATTERN`).
- Module order: imports, constants, helper functions, then classes.
- Helpers that don't need instance state are module-level functions, not methods.
- Names say what the thing is: `merge_dict`, `pairs_freq`, `num_merges`. No single letters
  outside short loops and comprehensions.

## Imports

- Standard library first, then third-party, then local (`from src.tokenizer import ...`),
  one blank line between groups. ruff sorts them.
- **(added)** No unused imports.

## Type hints (added)

- Every function and method signature has type hints, including the return type.
- Use built-in generics: `list[int]`, `dict[tuple[int, int], int]`, `str | None`.

```python
def merge_pair(ids: list[int], pair_to_merge: tuple[int, int], new_id: int) -> list[int]:
```

## Docstrings

- Google style with `Args:` and `Returns:` (and `Raises:` when a function raises), as in the
  existing code.
- One-line summary first, in the imperative or descriptive form.
- **(added)** Types live in the signature, so docstrings describe meaning, not type.
- **(added)** Every public function, method and class has a docstring.

```python
def count_pairs_freq(ids: Sequence[int], pairs: Counter | None = None) -> Counter:
    """Count the frequency of adjacent ID pairs in a sequence.

    Args:
        ids: Integer token IDs.
        pairs: Existing counter to accumulate into. If None, a new one is created.

    Returns:
        Mapping of (id1, id2) pairs to their frequency.
    """
```

## Comments

- Comment the **why** and the non-obvious, as the existing code does
  (`# Merges never cross chunk boundaries`).
- A short example of a data shape is welcome when it helps (`-> [[72, 101, ...], [32], ...]`).
- **(added)** Don't comment what the code already says. `i += 2  # Skip pair` stays,
  `return ids  # Return ids` doesn't.

## Errors

- Validate inputs early and raise specific exceptions (`ValueError`, `TypeError`) with an
  f-string message that says what was expected and what was received, as in `Tokenizer.__init__`.
- **(added)** Handle edge cases explicitly (empty input, empty collections) instead of
  letting them surface as unrelated errors such as `ZeroDivisionError`.
- **(added)** Functions return a consistent type on every path.

## Logging (added)

- Use the `logging` module, not `print`, in `src/`.
- Each module gets `logger = logging.getLogger(__name__)`.
- The `[SYS]` prefix is kept through the log format, not written in each message.
- Library code logs at `DEBUG` for per-call details (e.g. compression stats in `encode`) and
  `INFO` for milestones (e.g. training finished). Scripts and notebooks choose the level.
- `tqdm` stays for long loops (training).

## Strings and formatting

- f-strings for interpolation.
- **(added)** Formatting is done by `ruff format` (double quotes, 100-char lines). Formatting
  changes to existing files go in their own commit, never mixed with logic changes.

## Files and paths

- Open text files with an explicit `encoding="utf-8"`.
- **(added)** Use `pathlib.Path` for paths. Build paths relative to the project root, not to
  the current working directory.
- **(added)** Generated files go in `artifacts/`. Tests write only to temporary folders
  (pytest's `tmp_path`), never to `artifacts/` or `data/`.

## Tests (added)

- `pytest`, one test file per module: `tests/test_<module>.py`.
- Each test checks one behavior and uses `assert`. No print-only tests.
- Test names describe the behavior: `test_decode_inverts_encode`, `test_encode_empty_text`.
- Fast by default: use small inputs. Slow tests (e.g. training on the full corpus) are marked
  `@pytest.mark.slow` and skipped unless asked for.

## Notebooks

- Notebooks are for exploration and learning. Finished logic moves to `src/` and the notebook
  imports it.
- **(added)** Clear outputs before committing.

## Dependencies (added)

- Declared in `pyproject.toml`. Any new import from a third-party package is added there in
  the same commit.

## Git

- **(added)** Conventional Commits: `type: summary` in lowercase imperative, no trailing period.
  Types: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `style`, `perf`, `ci`.
  - `feat: add bigram baseline model`
  - `fix: handle empty text in encode`
- One task, one commit. A commit that needs "and" in its summary is probably two commits.
- **(added)** Never commit generated caches (`__pycache__/`, `.ipynb_checkpoints/`).
