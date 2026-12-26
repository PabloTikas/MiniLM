"""Clean the raw Friends transcripts into one "Name: text" line per turn.

Run from the project root with `python -m src.clean_corpus`.
"""

import html
import logging
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "full_scripts.txt"
CLEAN_PATH = PROJECT_ROOT / "artifacts" / "corpus_clean.txt"

ASCII_PUNCTUATION = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "…": "...",
        "—": "-",
        "–": "-",
        "ˇ": "",
        "\xa0": " ",
        "\xad": "",
        "»": "",
    }
)
# cp1252 punctuation that was decoded as latin-1 shows up as C1 control characters
MOJIBAKE = str.maketrans({chr(c): bytes([c]).decode("cp1252", "ignore") for c in range(128, 160)})
SPEAKER_ALIASES = {"RACH": "Rachel", "MNCA": "Monica", "CHAN": "Chandler", "PHOE": "Phoebe"}

SPEAKER = re.compile(
    r"^([A-Z][A-Za-z0-9.'&#/-]*(?:,? [A-Za-z0-9.'&#/-]+){0,4}) *(\([^)]*\))? *:(.*)$"
)
# Names that wrap onto two lines, e.g. "Monica and" / "Chandler:"
SPLIT_SPEAKER = re.compile(
    r"\b((?:[A-Z][a-z]+, )*(?:[A-Z][a-z]+,? and|The|Male))[ \t]*\n(?=[A-Z][\w ]{0,20}:)"
)
# Titles may carry a prefix, e.g. "Friends - 10.11 - The One ..." or "908 - The One ...". With a
# prefix any casing is a title; without one, "the one ..." in lowercase is ordinary speech.
TITLE = re.compile(
    r"^(?:(?i:(?:friends\b[^a-z]{0,20}|\d{3,4}(?:-\d{3,4})?\s*-?\s*)(?:the (?:last )?one|TOW))\b"
    r"|(?:The (?:Last )?One|THE (?:LAST )?ONE)\b"
    r"|Friends: The Stuff You've Never Seen$)"
)
# Header fields that look like a speaker label, e.g. "Aired: 3/13/2003" or "With Help From: X"
HEADER_FIELD = re.compile(
    r"^(?:[\w ]*\b(?:by|from|alphabet)|aired|teleplay|story|note)\s*:", re.IGNORECASE
)
CREDIT = re.compile(
    r"^[\W_]*(?:[\w&,' ]{0,30}"
    r"\b(?:written|transcribed|trascribed|transcribing|adjustments?|teleplay|story|directed|"
    r"transcript|final check)\b[\w&' ]{0,20}\bby\b)",
    re.IGNORECASE,
)
MARKER = re.compile(
    r"^\W*(?:(?:opening|closing|ending|end) (?:credits|titles)|commercial break|to be continued|"
    r"(?:the )?end|end tag|untitled document|credits|(?-i:FRIENDS))\W*$",
    re.IGNORECASE,
)
# The same markers glued to the end of a spoken line
INLINE_MARKER = re.compile(
    r"\b(?:Opening|Closing|Ending|End|OPENING|CLOSING|ENDING|END) (?:Credits|CREDITS)\b\.?"
)
# Editorial paragraphs written by the transcribers
EDITORIAL = re.compile(r"^(?:Transcriber's Note|With Scenes Taken).*?(?:\n\s*\n|\Z)", re.M | re.S)
NOTE = re.compile(r"\{[^{}]*\bnote\b[^{}]*\}|\([^()]*\bnote:[^()]*\)", re.IGNORECASE)

logger = logging.getLogger(__name__)


def normalize_chars(text: str) -> str:
    """Decode HTML entities, repair mojibake and replace typographic punctuation with ASCII.

    Args:
        text: Raw text.

    Returns:
        The same text with accented letters kept and punctuation in ASCII.
    """
    return html.unescape(text).translate(MOJIBAKE).translate(ASCII_PUNCTUATION)


def normalize_speaker(name: str) -> str:
    """Unify the spellings of a speaker name (e.g. "RACH" and "RACHEL" become "Rachel").

    Args:
        name: Speaker label as written in the transcript.

    Returns:
        The unified name.
    """
    name = SPEAKER_ALIASES.get(name.upper(), name)
    if name.isupper():
        return " ".join(word.capitalize() for word in name.split())
    return name


def _is_direction(turn: str) -> bool:
    """Tell whether a turn is a standalone direction with its brackets closed."""
    return (
        turn.startswith(("[", "("))
        and turn.count("[") <= turn.count("]")
        and turn.count("(") <= turn.count(")")
    )


def clean(text: str) -> str:
    """Remove transcript metadata and reflow the scripts into one line per turn.

    Args:
        text: Raw transcripts.

    Returns:
        One speaker turn or standalone direction per line, with a blank line between episodes.
    """
    text = NOTE.sub("", normalize_chars(text))
    text = INLINE_MARKER.sub("", EDITORIAL.sub("", text))
    # A few episodes mark actions with <angle brackets>
    text = re.sub(r"<([^<>]*)>", r"(\1)", text)
    # Some transcripts put the colon on the line after the speaker name
    text = re.sub(r"\n[ \t]*:", ":", text)
    text = SPLIT_SPEAKER.sub(r"\1 ", text)

    episodes: list[list[str]] = [[]]
    turn = ""
    after_blank = True
    in_credit = False
    in_header = False

    def flush() -> None:
        nonlocal turn
        # A speaker label with nothing said is dropped
        label = SPEAKER.match(turn)
        if turn and not (label and not label.group(2) and not label.group(3).strip()):
            episodes[-1].append(turn)
            turn = ""

    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        if not line:
            after_blank = True
            in_credit = False
            continue
        if TITLE.match(line) and after_blank:
            flush()
            in_header = True
            if episodes[-1]:
                episodes.append([])
            continue
        if CREDIT.match(line):
            flush()
            in_credit = True
            continue
        if MARKER.match(line):
            flush()
            continue

        speaker = SPEAKER.match(line)
        if in_header:
            # Everything between the title and the first scene or speaker is metadata
            is_direction = line.startswith(("[", "(")) and "@" not in line
            if HEADER_FIELD.match(line) or not (speaker or is_direction):
                continue
            in_header = False
        if in_credit:
            # The lines right after a credit are the author names
            if not speaker and not line.startswith(("[", "(")):
                continue
            in_credit = False

        if speaker:
            flush()
            name, action, speech = speaker.groups()
            parts = [f"{normalize_speaker(name)}:", action or "", speech.strip()]
            turn = " ".join(part for part in parts if part)
        elif turn.endswith(":"):
            turn = f"{turn} {line}"
        elif line.startswith("[") or (
            after_blank and (line.startswith("(") or _is_direction(turn))
        ):
            flush()
            turn = line
        else:
            turn = f"{turn} {line}".strip()
        after_blank = False

    flush()
    return "\n\n".join("\n".join(turns) for turns in episodes if turns) + "\n"


def main() -> None:
    """Clean the raw corpus and write it to artifacts/."""
    logging.basicConfig(level=logging.INFO, format="[SYS] %(message)s")
    raw = RAW_PATH.read_text(encoding="utf-8")
    cleaned = clean(raw)
    CLEAN_PATH.write_text(cleaned, encoding="utf-8")
    logger.info(f"Wrote {CLEAN_PATH.name}: {len(raw)} -> {len(cleaned)} characters")


if __name__ == "__main__":
    main()
