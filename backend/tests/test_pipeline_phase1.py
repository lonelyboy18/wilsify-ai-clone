"""
Phase 1 of the timeline engine: ingestion (audio_ingest), the DSP front end (dsp_pipeline)
and the key tracker (key_tracker). Offline, synthetic audio, no models.
"""

import os
import shutil

import numpy as np
import pytest
import soundfile as sf

from audio_synth import music
from services.pipeline import audio_ingest, errors
from services.pipeline.audio_ingest import LiveAudioBuffer, decode_pcm_block, ingest_file, ingest_url, resample
from services.pipeline.dsp_pipeline import analyze_signal, analyze_stems
from services.pipeline.errors import PipelineError
from services.pipeline.key_tracker import (LiveKeySession, _merge_short, key_name, mode_hint, out_of_key_fraction,
                                           score_keys, track_keys)

SR = 22050
NAMES = "C C# D D# E F F# G G# A A# B".split()
CHORDS = {"C": [48, 52, 55, 60, 64], "F": [41, 53, 57, 60, 65], "G": [43, 55, 59, 62, 67],
          "Am": [45, 57, 60, 64, 69], "Dm": [38, 50, 57, 62, 65], "D": [38, 50, 54, 57, 62],
          "Em": [40, 52, 55, 59, 64], "E": [40, 52, 56, 59, 64]}
MODULATING = ["C", "F", "G", "C"] * 3 + ["G", "C", "D", "G", "Em", "C", "D", "G"] * 2  # C major, then G major at 24 s

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None and not os.environ.get("FFMPEG_PATH"),
                                  reason="ffmpeg not installed")


def progression(names, seconds=2.0, sr=SR, a4=440.0):
    """Plucked-pad chords (3 harmonics, decaying), `seconds` each."""
    out = []
    t = np.arange(int(seconds * sr)) / sr
    for name in names:
        out.append(sum(sum(np.sin(2 * np.pi * a4 * 2 ** ((m - 69) / 12) * k * t) / k for k in range(1, 4))
                       for m in CHORDS[name]) * np.exp(-t * 0.8))
    y = np.concatenate(out)
    return (0.4 * y / np.abs(y).max()).astype(np.float32)


def top(chroma, n=3):
    return {NAMES[k] for k in np.argsort(chroma)[::-1][:n]}


# ── audio_ingest ─────────────────────────────────────────────────────────

def test_pcm_blocks_decode_to_float_mono():
    x = np.array([0.5, -0.25, 1.0], dtype="<f4")
    assert np.allclose(decode_pcm_block(x.tobytes()), x)
    s16 = np.array([16384, -32768], dtype="<i2")
    assert np.allclose(decode_pcm_block(s16.tobytes(), sample_format="s16"), [0.5, -1.0])
    stereo = np.array([[0.2, 0.4], [-1.0, 1.0]], dtype="<f4")
    assert np.allclose(decode_pcm_block(stereo.tobytes(), channels=2), [0.3, 0.0])
    broken = np.array([np.nan, np.inf, 3.0], dtype="<f4")
    assert np.allclose(decode_pcm_block(broken.tobytes()), [0.0, 0.0, 1.0])


@pytest.mark.parametrize("data,kw", [(b"\x00\x00\x00", {}), (b"\x00" * 8, {"sample_format": "u8"}),
                                     (b"\x00" * 8, {"channels": 0})])
def test_bad_pcm_blocks_are_refused(data, kw):
    with pytest.raises(PipelineError) as e:
        decode_pcm_block(data, **kw)
    assert e.value.code == errors.LIVE_FORMAT_INVALID


def test_live_buffer_keeps_the_newest_audio_in_order_across_wraparound():
    buf = LiveAudioBuffer(8000, capacity_seconds=1.0)
    ramp = (np.arange(20000) % 7919 / 7919.0).astype(np.float32)  # distinct values, in [-1, 1]
    for i in range(0, 20000, 2400):  # blocks that straddle the ring's end
        buf.push(ramp[i:i + 2400])
    assert buf.time == 2.5
    window, start = buf.latest(0.4)
    assert start == pytest.approx(2.1) and np.allclose(window, ramp[16800:20000])
    window, start = buf.latest(5.0)  # more than the capacity: the whole ring
    assert start == pytest.approx(1.5) and np.allclose(window, ramp[12000:20000])
    resampled, _ = buf.latest(0.4, sr=4000)
    assert resampled.size == 1600


def test_live_buffer_validation():
    with pytest.raises(PipelineError):
        LiveAudioBuffer(4000)
    with pytest.raises(ValueError):
        LiveAudioBuffer(48000, source_type="local_file")
    buf = LiveAudioBuffer(8000)
    with pytest.raises(PipelineError):
        buf.push(np.zeros(9000, dtype=np.float32))
    assert buf.push(np.zeros(0)) == 0 and buf.latest(1.0)[0].size == 0


def test_resample_48k_to_44_1k_keeps_duration_and_pitch():
    t = np.arange(48000) / 48000
    y = resample(np.sin(2 * np.pi * 440 * t), 48000, 44100)
    assert y.size == 44100
    spectrum = np.abs(np.fft.rfft(y))
    assert np.argmax(spectrum) == pytest.approx(440, abs=1)


@needs_ffmpeg
def test_ingest_file_gives_both_rates(tmp_path):
    path = tmp_path / "song.wav"
    sf.write(str(path), np.stack([music(3.0), music(3.0)], axis=1), 44100)
    a = ingest_file(str(path), str(tmp_path / "work"))
    assert a.source_type == "local_file" and a.sample_rate == 44100 and a.audio.shape[1] == 2
    assert a.duration == pytest.approx(3.0, abs=0.01)
    assert a.analysis_sr == 22050 and a.analysis_audio.size == pytest.approx(3.0 * 22050, abs=2)
    assert a.audio.dtype == np.float32 and os.path.exists(a.wav_path)


@needs_ffmpeg
def test_ingest_url_uses_media_fetch_and_removes_the_download(tmp_path, monkeypatch):
    from services import media_fetch
    download = tmp_path / "dl.wav"
    sf.write(str(download), music(2.0), 44100)
    monkeypatch.setattr(media_fetch, "fetch_media", lambda url, client_key: (str(download), "My Song"))
    a = ingest_url("https://youtu.be/dQw4w9WgXcQ", str(tmp_path / "work"))
    assert a.source_type == "youtube_url" and a.file_name == "My Song" and not download.exists()


def test_ingest_url_failure_is_a_pipeline_error(monkeypatch, tmp_path):
    from services import media_fetch

    def refuse(url, client_key):
        raise media_fetch.MediaFetchError("That link points to a private or local address, which isn't allowed.")
    monkeypatch.setattr(media_fetch, "fetch_media", refuse)
    with pytest.raises(PipelineError) as e:
        ingest_url("http://127.0.0.1/x.mp3", str(tmp_path))
    assert e.value.code == errors.MEDIA_FETCH_FAILED and "private" in e.value.message


# ── dsp_pipeline ─────────────────────────────────────────────────────────

def test_band_chromas_find_chord_tones_and_bass_note():
    f = analyze_signal(music(8.0), 44100)  # C G Am F, 2 s each, over drums
    assert f.times.size > 600 and 1000 / f.frame_rate == pytest.approx(11.6, abs=0.1)
    for centre, tones, bass in ((1.0, {"C", "E", "G"}, "C"), (3.0, {"G", "B", "D"}, "G"),
                                (5.0, {"A", "C", "E"}, "A"), (7.0, {"F", "A", "C"}, "F")):
        m = (f.times > centre - 0.25) & (f.times < centre + 0.25)
        assert top(f.chroma_core[:, m].mean(axis=1)) == tones, centre
        assert NAMES[int(np.argmax(f.chroma_bass[:, m].mean(axis=1)))] == bass, centre


def test_a432_recording_is_read_in_tune():
    f = analyze_signal(progression(["C", "C"], a4=432.0), SR)
    assert f.tuning_hz == pytest.approx(432.0, abs=1.5)
    assert top(f.chroma_core.mean(axis=1)) == {"C", "E", "G"}
    assert any("tuned to A=43" in w for w in f.warnings)


def test_kick_gate_removes_thumps_but_keeps_a_held_bass_note():
    n = 4 * SR
    t = np.arange(n) / SR
    bass = 0.3 * np.sin(2 * np.pi * 55.0 * t)  # held A1
    kicks = np.zeros(n)
    hit_times = np.arange(0.25, 4.0, 0.5)
    for start in hit_times:
        i = int(start * SR)
        k = np.arange(int(0.15 * SR))
        kicks[i:i + k.size] += 0.9 * np.sin(2 * np.pi * 70 * k / SR) * np.exp(-k / (0.04 * SR))
    pad = sum(0.1 * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) for m in (60, 64, 67))  # above the bass band
    y = pad + bass + kicks
    gated = analyze_signal(y, SR, drums=kicks)
    ungated = analyze_signal(y, SR, drums=np.zeros(n))
    assert np.all(ungated.kick_activity == 0) and gated.kick_activity.max() == pytest.approx(1.0)
    on = np.zeros(gated.times.size, bool)
    for start in hit_times:
        on |= (gated.times >= start) & (gated.times < start + 0.08)
    off = (gated.kick_activity == 0) & (gated.times > 0.2)
    # Only the kick's share of each bin is removed, so the held A keeps most of its energy.
    assert gated.band_energy["bass"][on].mean() < 0.9 * ungated.band_energy["bass"][on].mean()
    assert gated.band_energy["bass"][off].mean() > 0.6 * ungated.band_energy["bass"][off].mean()
    late = gated.times > 0.5
    g, u = gated.chroma_bass[:, late].mean(axis=1), ungated.chroma_bass[:, late].mean(axis=1)
    assert NAMES[int(np.argmax(g))] == "A"
    assert g[1] < u[1]  # the 70 Hz kick reads as C#: less of it once removed


def test_silence_and_tiny_inputs_do_not_crash():
    f = analyze_signal(np.zeros(SR * 2, dtype=np.float32), SR)
    assert not f.voiced.any() and f.chroma.max() == 0 and f.tuning_hz == 440.0
    tiny = analyze_signal(np.zeros(100, dtype=np.float32), SR)
    assert tiny.times.size == 0 and tiny.warnings


def test_analyze_stems_uses_the_chosen_stem_and_drums(tmp_path):
    sf.write(str(tmp_path / "no_vocals.wav"), progression(["G", "G"]), SR)
    sf.write(str(tmp_path / "drums.wav"), np.zeros(4 * SR, dtype=np.float32), SR)
    paths = {"no_vocals": str(tmp_path / "no_vocals.wav"), "drums": str(tmp_path / "drums.wav")}
    f = analyze_stems(paths)
    assert f.source == "no_vocals" and top(f.chroma_core.mean(axis=1)) == {"G", "B", "D"}
    with pytest.raises(ValueError):
        analyze_stems(paths, source="piano")
    with pytest.raises(ValueError):
        analyze_stems(paths, source="vocals")


# ── key_tracker ──────────────────────────────────────────────────────────

def test_key_names_use_conventional_spelling():
    assert [key_name(i) for i in (0, 5, 10, 6, 15, 12 + 9)] == [
        "C Major", "F Major", "Bb Major", "F# Major", "Eb Minor", "A Minor"]


def test_scoring_and_out_of_key_energy():
    c_major_scale = np.zeros(12)
    c_major_scale[[0, 2, 4, 5, 7, 9, 11]] = [1.0, 0.5, 0.8, 0.5, 0.9, 0.5, 0.4]
    assert key_name(int(np.argmax(score_keys(c_major_scale)))) == "C Major"
    assert out_of_key_fraction(c_major_scale, 0) == 0.0
    assert out_of_key_fraction(c_major_scale, 7) > 0  # F is outside G major
    assert np.all(score_keys(np.zeros(12)) == -1.0)


def test_mode_hints():
    dorian = np.zeros(12)
    dorian[[2, 4, 5, 7, 9, 11, 0]] = [1.0, 0.5, 0.8, 0.5, 0.9, 0.7, 0.6]  # D E F G A B C: raised 6th (B)
    assert mode_hint(dorian, 12 + 2) == "D Dorian"
    mixolydian = np.zeros(12)
    mixolydian[[7, 9, 11, 0, 2, 4, 5]] = [1.0, 0.5, 0.8, 0.6, 0.9, 0.5, 0.7]  # G with F natural
    assert mode_hint(mixolydian, 7) == "G Mixolydian"
    assert mode_hint(np.zeros(12), 0) is None


def test_short_segments_merge_into_neighbours():
    segs = [{"start": 0, "end": 20, "key": "C Major", "confidence": 0.9},
            {"start": 20, "end": 22, "key": "G Major", "confidence": 0.85, "is_modulation": True},
            {"start": 22, "end": 40, "key": "C Major", "confidence": 0.8, "is_modulation": True}]
    assert _merge_short(segs, 4.0) == [{"start": 0, "end": 40, "key": "C Major", "confidence": 0.9}]


@pytest.mark.parametrize("names,key", [
    (["C", "F", "G", "C"] * 4, "C Major"),
    (["Am", "Dm", "E", "Am"] * 4, "A Minor"),  # the V chord (E major, with G#) must not modulate
    (["C", "F", "G", "G", "G", "C"] * 3, "C Major"),  # six seconds on V must not modulate to G
])
def test_steady_songs_keep_one_key_and_lock_fast(names, key):
    r = track_keys(analyze_signal(progression(names), SR))
    assert r.key == key and r.initial_key == key
    assert [s["key"] for s in r.key_segments] == [key]
    assert r.lock_time is not None and r.lock_time <= 1.2


def test_a_modulation_is_found_where_the_new_notes_start():
    r = track_keys(analyze_signal(progression(MODULATING), SR))
    keys = [(s["key"], s.get("is_modulation", False)) for s in r.key_segments]
    assert keys == [("C Major", False), ("G Major", True)]
    change = r.key_segments[1]["start"]
    assert 24.0 <= change <= 30.0  # G starts at 24 s; the first F# (D chord) is at 28 s
    assert r.key_segments[0]["start"] == 0.0 and r.key_segments[-1]["end"] == pytest.approx(56.0, abs=0.1)


def test_a432_song_gets_the_same_key():
    r = track_keys(analyze_signal(progression(["C", "F", "G", "C"] * 3, a4=432.0), SR))
    assert r.key == "C Major"


def test_live_session_matches_the_offline_answer():
    y = resample(progression(MODULATING), SR, 48000)
    buf = LiveAudioBuffer(48000, source_type="browser_tab")
    session = LiveKeySession(buf)
    events = []
    block = int(0.2 * 48000)
    for i in range(0, y.size, block):
        buf.push((y[i:i + block] * 32767).astype("<i2").tobytes(), sample_format="s16")
        events += session.step()
    kinds = [(e["type"], e["key"]) for e in events if e["type"] != "key_revised"]
    assert kinds == [("key_lock", "C Major"), ("key_change", "G Major")]
    assert events[0]["time"] <= 1.2
    assert session.state()["current_key"] == "G Major"
