"""services/chord_symbol.py: one reading of a chord name for the whole backend."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.chord_symbol import ChordSymbol, parse_chord_symbol  # noqa: E402


@pytest.mark.parametrize("symbol, root, suffix, bass", [
    ("G/B", 7, "", 11),
    ("D/F#", 2, "", 6),
    ("Aadd9", 9, "add9", 9),
    ("Daug", 2, "aug", 2),
    ("Bdim7", 11, "dim7", 11),
    ("Bb", 10, "", 10),
    ("F#m7b5", 6, "m7b5", 6),
    ("Dbmaj7/Ab", 1, "maj7", 8),
    ("Cb", 11, "", 11),
    ("E#m", 5, "m", 5),
    ("B♭m7", 10, "m7", 10),
    ("F♯", 6, "", 6),
    (" Am ", 9, "m", 9),
])
def test_root_suffix_and_bass(symbol, root, suffix, bass):
    assert parse_chord_symbol(symbol) == ChordSymbol(root, suffix, bass)


@pytest.mark.parametrize("symbol", ["N.C.", "NC", "N", "", "H7", "G/", "G/X", None])
def test_anything_that_is_not_a_chord_gives_none_never_c(symbol):
    assert parse_chord_symbol(symbol) is None


def test_the_website_reads_every_engine_chord_the_same_way():
    """chordLevels.test.ts checks the website against the same table, so the two readings can't drift apart."""
    import json

    from services.analysis_engine import CHORD_QUALITIES
    from services.wavo.decode import QUALITY_SUFFIX

    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(os.path.join(repo, "frontend", "src", "lib", "__fixtures__", "chordNames.json"), encoding="utf-8") as f:
        table = json.load(f)
    notes, types = table["notes"], table["types"]
    assert {*CHORD_QUALITIES, *QUALITY_SUFFIX} <= set(types)  # a new engine chord type must be added to the table
    for root, root_pc in notes.items():
        for quality in types:
            assert parse_chord_symbol(root + quality) == ChordSymbol(root_pc, quality, root_pc)
            for bass, bass_pc in notes.items():
                assert parse_chord_symbol(f"{root}{quality}/{bass}") == ChordSymbol(root_pc, quality, bass_pc)
    assert all(parse_chord_symbol(name) is None for name in table["notChords"])
