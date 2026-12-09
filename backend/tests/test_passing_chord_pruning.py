"""
The 3-gate passing-chord filter (chord_engine.filter_passing):

  * 150 ms single-note ornaments and vocal noise over a held G add no chord at all;
  * the four passing functions are all kept, marked is_passing, with the right
    passing_function: C -> C/B -> Am (bass walk), C -> E7 -> Am (secondary dominant),
    C -> C#dim7 -> Dm (chromatic approach), D -> Dsus4 -> D (suspension).
"""
import pytest

from passing_synth import (AM, BEATS, C, CS_DIM7, D, DM, DSUS4, E7, SR, held_g, normalized, progression,
                           with_ornaments, with_vocal_noise)
from services.pipeline.chord_engine import decode
from services.pipeline.dsp_pipeline import analyze_signal


def chords(y):
    return decode(analyze_signal(normalized(y), SR), beats=BEATS).to_dicts()


def symbols(y):
    return [(c["symbol"], c["passing_function"]) for c in chords(y)]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("level", [0.4, 0.6, 0.8])
def test_ornaments_over_a_held_chord_add_no_chords(seed, level):
    y = with_ornaments(held_g(), seed, level, first=0.3 + 0.1 * seed, step=0.45 + 0.05 * seed)
    assert [c["symbol"] for c in chords(y)] == ["G"]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_vocal_noise_over_a_held_chord_adds_no_chords(seed):
    assert [c["symbol"] for c in chords(with_vocal_noise(held_g(), seed))] == ["G"]


CASES = {
    "bass_walk": ([(C, 36, 1.0), (C, 35, None), (AM, 33, 1.0)], ["C", "C/B", "Am"]),
    "secondary_dominant": ([(C, 36, 1.0), (E7, 40, None), (AM, 33, 1.0)], ["C", "E7", "Am"]),
    "chromatic_approach": ([(C, 36, 1.0), (CS_DIM7, 37, None), (DM, 38, 1.0)], ["C", "C#dim7", "Dm"]),
    "suspension": ([(D, 38, 1.0), (DSUS4, 38, None), (D, 38, 1.0)], ["D", "Dsus4", "D"]),
}


@pytest.mark.parametrize("function", list(CASES))
@pytest.mark.parametrize("seconds", [0.15, 0.25, 0.4])
def test_passing_functions_are_captured(function, seconds):
    items, expected = CASES[function]
    out = chords(progression([(p, b, d if d is not None else seconds) for p, b, d in items]))
    assert [c["symbol"] for c in out] == expected
    middle = out[1]
    assert middle["is_passing"] is True and middle["passing_function"] == function
    assert middle["end"] - middle["start"] == pytest.approx(seconds, abs=0.06)
    assert not out[0]["is_passing"] and not out[2]["is_passing"]


def test_a_long_chord_is_never_called_passing():
    out = chords(progression([(C, 36, 1.0), (E7, 40, 1.0), (AM, 33, 1.0)]))
    assert [c["symbol"] for c in out] == ["C", "E7", "Am"] and not any(c["is_passing"] for c in out)
