"""Every sheet says where its beats are, so a chord corrected later can be put in its place."""
import pytest

from services import instrument_engines, sheet_generation

ANALYSIS = {
    "bpm": 120, "beatsPerBar": 4, "key": "C major", "beats": [0.5 + 0.5 * i for i in range(12)], "downbeats": [1.5, 3.5, 5.5],
    "chordTimeline": [{"chord": "C", "start": 0.5, "end": 1.5}, {"chord": "G", "start": 1.5, "end": 3.5}, {"chord": "Am", "start": 3.5, "end": 5.5}],
}


def _lead():
    return sheet_generation.sheet_model([(1.5, 2.0, 64)], ANALYSIS)


def _score():
    parts, chords, beats = instrument_engines.quantize([("piano", "Piano", [{"start": 1.5, "end": 2.0, "midi": 64}])], ANALYSIS)
    return {"chords": chords, "beatTimes": beats}


@pytest.mark.parametrize("make", [_lead, _score])
def test_chords_start_on_the_beat_their_time_says(make):
    model = make()
    at = {seconds: quarter for quarter, seconds in model["beatTimes"]}
    assert len(at) == 12
    assert [(c["name"], c["start"]) for c in model["chords"]] == [(c["chord"], at[c["start"]]) for c in ANALYSIS["chordTimeline"]]


def test_the_page_may_send_the_beats_back_when_it_redraws():
    from main import SheetRenderRequest
    assert SheetRenderRequest(model=_lead()).model.chords
