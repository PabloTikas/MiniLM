from src.clean_corpus import clean, normalize_chars, normalize_speaker


def test_normalize_chars_converts_punctuation_to_ascii_and_keeps_accents() -> None:
    assert normalize_chars("it’s\x92 café… &ndash;") == "it's' café... -"


def test_normalize_speaker_unifies_spellings() -> None:
    assert [normalize_speaker(n) for n in ("RACH", "ROSS", "MR. GELLER", "Joey")] == [
        "Rachel",
        "Ross",
        "Mr. Geller",
        "Joey",
    ]


def test_clean_drops_titles_credits_and_markers() -> None:
    raw = (
        "The One With the Thumb\n\nThe One With The Thumb\n\n"
        "Written by: A & B\n\nTranscribed by:\nSomeone\n\n"
        "Opening Credits\n\nRoss: Hi.\n\nCommercial Break\n\nEnd\n"
    )
    assert clean(raw) == "Ross: Hi.\n"


def test_clean_joins_wrapped_lines_into_one_turn() -> None:
    raw = "Monica:\nHe's just some guy\nI work with!\n\nJoey:\n(to Ross) C'mon!\n"
    assert clean(raw) == "Monica: He's just some guy I work with!\nJoey: (to Ross) C'mon!\n"


def test_clean_keeps_directions_on_their_own_line() -> None:
    raw = "[Scene: Central Perk,\nall are there.]\n\nPhoebe\n: Hey!\n\n(They stare.)\n"
    assert clean(raw) == "[Scene: Central Perk, all are there.]\nPhoebe: Hey!\n(They stare.)\n"


def test_clean_separates_episodes_with_a_blank_line() -> None:
    raw = "Ross: Bye.\n\nThe One With the Jam\n\nJoey: Hey.\n"
    assert clean(raw) == "Ross: Bye.\n\nJoey: Hey.\n"


def test_clean_joins_speaker_names_split_over_two_lines() -> None:
    assert clean("Monica and\nChandler: Hey!\n") == "Monica and Chandler: Hey!\n"
