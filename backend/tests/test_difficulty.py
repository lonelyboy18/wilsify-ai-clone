"""The song difficulty score must read every chord's real root, whatever follows it."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.difficulty import rate_difficulty  # noqa: E402


def factors(*chords):
    return rate_difficulty(list(chords), bpm=90, duration_seconds=60, key="C Major")["factors"]


# Four roots score 0 for modulation and a fifth scores 25. C is one of the four, so a chord
# that is wrongly read as root C adds nothing and the test fails.
@pytest.mark.parametrize("symbol", ["G/B", "D/F#", "Aadd9", "Daug", "Bdim7", "Bb", "F#m7b5"])
def test_a_chord_adds_its_own_root(symbol):
    assert factors("C", "C#", "D#", "F", symbol)["modulation"] == 25


@pytest.mark.parametrize("symbol", ["N.C.", "N"])
def test_no_chord_is_not_a_root(symbol):
    assert factors("C#", "D#", "F", "G", symbol)["modulation"] == 0


@pytest.mark.parametrize("symbol", ["N.C.", "N"])
def test_no_chord_does_not_make_a_song_harder(symbol):
    assert factors("G", symbol, "G") == factors("G", "G")


def test_a_slash_chord_shares_its_root_with_the_plain_chord():
    assert factors("C", "D", "E", "G", "G/B")["modulation"] == 0
