"""
beat_capo_tracker: meter (4/4, 3/4, 6/8), bar 1 with pickups, grid quantization, capo solver,
and the timeline orchestrator carrying all of it (synthetic grooves from rhythm_synth).
"""
import numpy as np
import pytest

from rhythm_synth import SR, groove
from services.pipeline.beat_capo_tracker import (RhythmGrid, quantize_chords, solve_capo, track_rhythm,
                                                 transpose_symbol)
from services.pipeline.chord_engine import decode
from services.pipeline.dsp_pipeline import analyze_signal
from services.pipeline.timeline import TimelineOrchestrator, match_pulse

GROOVES = [("4/4", 120, False), ("4/4", 96, True), ("3/4", 120, False),
           ("3/4", 100, True), ("6/8", 180, False), ("6/8", 210, True)]


def grid_of(y):
    f = analyze_signal(y, SR)
    starts = [c["start"] for c in decode(f).to_dicts() if c["type"] != "no_chord"]
    return track_rhythm(f, chord_starts=starts)


@pytest.mark.parametrize("meter,bpm,pickup", GROOVES)
def test_meter_tempo_and_bar_one(meter, bpm, pickup):
    y, bar1, beat = groove(meter, bpm, pickup=pickup)
    g = grid_of(y)
    assert g.meter == meter
    assert g.bpm == pytest.approx(bpm, rel=0.04)
    assert g.bar1_time == pytest.approx(bar1, abs=0.035)
    assert (g.pickup_beats > 0) == pickup
    assert g.position(bar1) == "1.1" and g.position(bar1 + beat) == "1.2"
    if pickup:
        assert g.position(bar1 - beat).startswith("0.")  # pickup notes are bar 0


def grid(beats, per_bar=4, bar1=None):
    return RhythmGrid(bpm=120.0, meter="4/4", beats_per_bar=per_bar, beats=beats,
                      downbeats=beats[0::per_bar], bar1_time=beats[0] if bar1 is None else bar1,
                      pickup_beats=0, beat_unit_seconds=0.5)


def test_positions_carry_sixteenths():
    g = grid([0.5 * i for i in range(16)])
    assert g.position(0.0) == "1.1" and g.position(0.125) == "1.1.25"
    assert g.position(0.25) == "1.1.5" and g.position(0.375) == "1.1.75" and g.position(2.0) == "2.1"


def test_main_chords_snap_to_beats_and_passing_chords_to_sixteenths_within_35_ms():
    g = grid([0.5 * i for i in range(16)])
    chords = [{"start": 0.0, "end": 1.27, "symbol": "C", "is_passing": False},
              {"start": 1.27, "end": 1.52, "symbol": "C/B", "is_passing": True},  # the 16th at 1.25
              {"start": 1.52, "end": 2.2, "symbol": "Am", "is_passing": False},  # the beat at 1.5
              {"start": 2.2, "end": 2.97, "symbol": "Dm", "is_passing": False},  # 200 ms off a beat: stays
              {"start": 2.97, "end": 4.0, "symbol": "F", "is_passing": False}]  # the beat at 3.0
    out = quantize_chords(chords, g)
    assert [c["start"] for c in out] == [0.0, 1.25, 1.5, 2.2, 3.0]
    assert out[0]["end"] == 1.25 and out[1]["end"] == 1.5 and out[3]["end"] == 3.0
    assert out[1]["beat_position"] == "1.3.5" and out[2]["beat_position"] == "1.4"


def test_tracker_halving_or_doubling_on_a_later_chunk_is_undone():
    eighths = [0.25 * i for i in range(12)]
    assert match_pulse(eighths[::2], 0.25) == pytest.approx(eighths[:11])
    assert match_pulse([0.125 * i for i in range(12)], 0.25) == pytest.approx([0.25 * i for i in range(6)])
    assert match_pulse(eighths, 0.25) == eighths


def test_capo_three_turns_flat_chords_into_open_g_shapes():
    chords = [{"start": i, "end": i + 1, "symbol": s} for i, s in enumerate(["Bb", "F/A", "Gm", "Eb"])]
    advice = solve_capo(chords, "Bb Major")
    assert advice.recommended_capo == 3 and advice.shapes_key == "G Major"
    assert advice.capo_chords == {"Bb": "G", "F/A": "D/F#", "Gm": "Em", "Eb": "C"}
    assert advice.open_share == 1.0


def test_open_keys_need_no_capo_and_low_notes_rule_capos_out():
    chords = [{"start": i, "end": i + 1, "symbol": s} for i, s in enumerate(["G", "D", "Em", "C"])]
    assert solve_capo(chords, "G Major").recommended_capo == 0
    flat = [{"start": i, "end": i + 1, "symbol": s} for i, s in enumerate(["Bb", "F", "Gm", "Eb"])]
    assert solve_capo(flat, "Bb Major", lowest_guitar_midi=41).recommended_capo <= 1  # F2: capo 2+ is too high


def test_transpose_moves_slash_bass_and_keeps_quality():
    assert transpose_symbol("F#m7/C#", -2) == "Em7/B" and transpose_symbol("N", 3) == "N"


def test_orchestrator_reports_meter_bar_one_pickup_and_capo():
    y, bar1, beat = groove("3/4", 100, pickup=True, repeats=4)
    result = TimelineOrchestrator(instruments=("guitar",), first_chunk_seconds=15.0).analyze(y, SR)
    meta = result.metadata
    assert meta.time_signature == "3/4" and meta.beats_per_bar == 3
    assert meta.bar1_time == pytest.approx(bar1, abs=0.035) and meta.pickup_beats > 0
    assert meta.capo is not None and meta.capo.capo_chords
    assert result.downbeats[0] == pytest.approx(bar1, abs=0.035)
    early = [s for s in result.timeline_slices if s.time < bar1 - 0.05 and s.beat_position]
    assert early and all(s.beat_position.startswith("0.") for s in early)
    chords = [s.chord for s in result.timeline_slices if s.chord and s.chord.changed]
    assert all(c.capo_chord_symbol == meta.capo.capo_chords.get(c.symbol) for c in chords)
