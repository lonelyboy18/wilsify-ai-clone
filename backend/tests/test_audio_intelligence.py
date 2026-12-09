"""
audio_intelligence: diagnostics (clipping, SNR, tuning, solo vs full mix, strictness), the
faster-whisper lyrics path (with a stand-in model: no download in tests) and lyrics on the timeline.
"""
import sys
import types

import numpy as np
import pytest

from rhythm_synth import SR, groove
from services.pipeline import audio_intelligence as ai
from services.pipeline.timeline import ChordInfo, TimelineSlice, attach_lyrics


def pad_chord(seconds=8.0, tune_hz=440.0):
    t = np.arange(int(seconds * SR)) / SR
    y = np.zeros_like(t)
    for m in (55, 59, 62, 67):  # G B D G, no drums, nothing under 80 Hz
        f = tune_hz * 2 ** ((m - 69) / 12)
        for k, a in enumerate((1, .5, .3, .2), 1):
            y += a * np.sin(2 * np.pi * f * k * t) * (0.6 + 0.4 * np.exp(-(t % 2.0) * 1.5))
    return (0.3 * y / np.abs(y).max()).astype(np.float32)


def test_a_clean_solo_recording():
    d = ai.diagnose(pad_chord(), SR)
    assert d.quality == "clean" and d.strictness == 1.0 and d.clipping_ratio == 0.0
    assert d.is_acoustic_solo and d.mix_type == "acoustic_solo"
    assert d.tuning_hz == pytest.approx(440.0, abs=2.0)


def test_strummed_guitar_alone_is_still_solo():
    from instrument_synth import GUITAR_G, place, strum

    ev = [(0.5 * i, strum(GUITAR_G, direction="down" if i % 2 == 0 else "up", seconds=0.5)) for i in range(16)]
    d = ai.diagnose(place(ev, 8.5).astype(np.float32), SR)
    assert d.is_acoustic_solo and d.quality == "clean"


def test_a_band_with_drums_and_bass_is_a_full_mix():
    y, _, _ = groove("4/4", 120, repeats=3)
    d = ai.diagnose(y, SR)
    assert not d.is_acoustic_solo and d.kick_share > ai.SOLO_KICK_MAX


def test_detuned_recording_reports_its_reference():
    assert ai.diagnose(pad_chord(tune_hz=432.0), SR).tuning_hz == pytest.approx(432.0, abs=2.5)


def test_noise_and_clipping_raise_strictness():
    rng = np.random.default_rng(0)
    clean = pad_chord()
    noisy = clean + 0.05 * rng.standard_normal(clean.size).astype(np.float32)
    d = ai.diagnose(noisy, SR)
    assert d.estimated_snr_db < ai.CLEAN_SNR_DB and d.strictness > 1.0 and "noisy" in d.quality
    hot = np.clip(clean * 6.0, -1.0, 1.0)
    c = ai.diagnose(hot, SR)
    assert c.clipping_ratio >= ai.CLIP_WARN and "clipped" in c.quality and c.strictness > 1.0


def test_strictness_is_bounded():
    assert ai.strictness_for(40.0, 0.0) == 1.0
    assert ai.strictness_for(0.0, 0.5) == ai.MAX_STRICTNESS
    assert 1.0 < ai.strictness_for(21.0, 0.0) < ai.MAX_STRICTNESS


def test_strictness_needs_longer_evidence_from_a_short_chord():
    """A 150 ms passing chord: kept on a clean recording, too short to trust on a noisy one."""
    from passing_synth import AM, BEATS, C, normalized, progression
    from services.pipeline.chord_engine import decode
    from services.pipeline.dsp_pipeline import analyze_signal

    y = progression([(C, 36, 1.0), (C, 35, 0.15), (AM, 33, 1.0)])
    f = analyze_signal(normalized(y), SR)
    assert [c["symbol"] for c in decode(f, beats=BEATS).to_dicts()] == ["C", "C/B", "Am"]
    assert [c["symbol"] for c in decode(f, beats=BEATS, strictness=1.4).to_dicts()] == ["C", "Am"]


# ── lyrics ───────────────────────────────────────────────────────────────

class _Word:
    def __init__(self, word, start, end, p=0.9):
        self.word, self.start, self.end, self.probability = word, start, end, p


class _Seg:
    def __init__(self, text, words):
        self.text, self.words = text, words


def fake_faster_whisper(monkeypatch, segments, calls):
    class WhisperModel:
        def __init__(self, size, device, compute_type):
            calls["init"] = (size, device, compute_type)

        def transcribe(self, audio, **kw):
            calls["kw"], calls["rate_len"] = kw, audio.size
            return iter(segments), types.SimpleNamespace(language="en")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=WhisperModel))
    monkeypatch.setattr(ai, "_model", None)


def vocal_line(seconds=4.0, sung=((0.5, 1.4), (2.0, 2.9))):
    y = np.zeros(int(seconds * SR), np.float32)
    for a, b in sung:
        t = np.arange(int((b - a) * SR)) / SR
        y[int(a * SR):int(a * SR) + t.size] = 0.4 * np.sin(2 * np.pi * 220 * t)
    return y


def test_transcribe_vocals_uses_word_timestamps_and_vad_and_drops_junk(monkeypatch):
    calls = {}
    segs = [_Seg(" Hello there", [_Word(" Hello", 0.55, 0.9), _Word(" there", 0.95, 1.35)]),
            _Seg(" Thanks for watching!", [_Word(" Thanks", 3.3, 3.5), _Word(" for", 3.5, 3.6)]),
            _Seg(" ghost", [_Word(" ghost", 3.6, 3.9)]),  # vocal stem is silent there
            _Seg(" friend", [_Word(" friend", 2.05, 2.8)])]
    fake_faster_whisper(monkeypatch, segs, calls)
    monkeypatch.setenv("LYRICS_FW_MODEL", "tiny")
    words, lang = ai.transcribe_vocals(vocal_line(), SR)
    assert [w["word"] for w in words] == ["Hello", "there", "friend"] and lang == "en"
    assert calls["kw"]["word_timestamps"] is True and calls["kw"]["vad_filter"] is True
    assert calls["init"] == ("tiny", "cpu", "int8")
    assert calls["rate_len"] == int(4.0 * 16000)  # resampled to 16 kHz


def test_without_faster_whisper_lyrics_are_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    monkeypatch.setattr(ai, "_model", None)
    with pytest.raises(ai.LyricsUnavailable):
        ai.transcribe_vocals(vocal_line(), SR)


def test_lyrics_join_slices_or_get_their_own():
    g = ChordInfo(symbol="G", changed=True)
    slices = [TimelineSlice(time=1.0, duration=1.0, chord=g), TimelineSlice(time=2.0, duration=1.0,
                                                                         chord=ChordInfo(symbol="C", changed=True))]
    words = [{"word": "Hel", "start": 1.012, "end": 1.3}, {"word": "lo", "start": 1.5, "end": 1.8},
             {"word": "you", "start": 2.01, "end": 2.6}]
    out = attach_lyrics(slices, words)
    assert [s.time for s in out] == [1.0, 1.5, 2.0]
    assert [w.word for w in out[0].lyrics] == ["Hel"] and [w.word for w in out[2].lyrics] == ["you"]
    assert out[1].chord.symbol == "G" and not out[1].chord.changed and out[1].lyrics[0].word == "lo"
    assert out[0].duration == 0.5 and out[1].duration == 0.5
