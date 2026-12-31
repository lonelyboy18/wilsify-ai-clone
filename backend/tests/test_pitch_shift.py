"""The re-pitched recording really moves by the asked number of semitones: every step from -12 to +12, a voice-like sound, both methods."""
import subprocess

import numpy as np
import pytest

from services import pitch_shift
from services.audio_extract import find_ffmpeg

SR = 44100
STEPS = range(-12, 13)
METHODS = ("rubberband", "fallback")
WITHIN_CENTS = 15  # far under a semitone (100); an octave would be 1200

pytestmark = pytest.mark.skipif(not find_ffmpeg(), reason="ffmpeg not installed")


def voice(f0: float, seconds: float = 3.0) -> np.ndarray:
    """An "ah": the harmonics of f0 under a voice's formants, with a little vibrato, starting after 0.5 s of silence."""
    t = np.arange(int(seconds * SR)) / SR
    phase = 2 * np.pi * np.cumsum(f0 * 2 ** (0.2 * np.sin(2 * np.pi * 5.5 * t) / 12)) / SR
    y = np.zeros_like(t)
    for k in range(1, int(8000 / f0)):
        gain = sum(a / (1 + ((k * f0 - f) / w) ** 2) for f, w, a in ((700, 90, 1), (1150, 110, .6), (2600, 160, .25), (3300, 220, .12)))
        y += (gain + .02) / k ** .5 * np.sin(k * phase)
    y *= np.minimum(1, np.minimum(t, t[::-1]) / 0.03)
    return np.concatenate([np.zeros(SR // 2), 0.5 * y / np.abs(y).max(), np.zeros(SR // 2)])


def pitch_of(y: np.ndarray, sr: int, low: float = 40, high: float = 1500) -> float:
    """The middle pitch in Hz, from how often the wave repeats (YIN), so a strong overtone can't be taken for the note."""
    import librosa
    y = y[int(1.0 * sr): int(3.0 * sr)]
    return float(np.median(librosa.yin(y, fmin=low, fmax=high, sr=sr, frame_length=4096)))


def shifted(tmp_path, monkeypatch, y: np.ndarray, semitones: int, method: str) -> tuple[np.ndarray, int]:
    """The sound after the app's own filter, kept as WAV so that only the shift is measured, not the .m4a encoder after it."""
    import soundfile as sf
    ffmpeg = find_ffmpeg()
    if method == "rubberband" and not pitch_shift._has_rubberband(ffmpeg):
        pytest.skip("this ffmpeg has no Rubber Band")
    monkeypatch.setattr(pitch_shift, "_has_rubberband", lambda _: method == "rubberband")
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    sf.write(a, y, SR)
    subprocess.run([ffmpeg, "-loglevel", "error", "-nostdin", "-y", "-i", a, "-af", pitch_shift._filter_chain(ffmpeg, semitones), "-ar", str(SR), b],
                   check=True, timeout=60)
    return sf.read(b)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("semitones", STEPS)
def test_the_recording_moves_by_exactly_the_asked_steps(tmp_path, monkeypatch, semitones, method):
    f0 = 155.56  # Eb3
    z, sr = shifted(tmp_path, monkeypatch, voice(f0), semitones, method)
    cents = 1200 * np.log2(pitch_of(z, sr) / f0)
    assert abs(cents - 100 * semitones) < WITHIN_CENTS, f"asked {100 * semitones} cents, got {cents:.0f}"


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("semitones", (-10, 2, 10))
def test_the_song_keeps_its_length_and_timing(tmp_path, monkeypatch, semitones, method):
    y = voice(155.56)
    z, sr = shifted(tmp_path, monkeypatch, y, semitones, method)
    start = lambda x: np.argmax(np.abs(x) > 0.1 * np.abs(x).max()) / SR
    assert abs(len(z) - len(y)) / SR < 0.1 and abs(start(z) - start(y)) < 0.06


# ── saving the shifted song ────────────────────────────────────────────────


def decoded(path: str, tmp_path) -> np.ndarray:
    import soundfile as sf
    wav = str(tmp_path / "decoded.wav")
    subprocess.run([find_ffmpeg(), "-loglevel", "error", "-nostdin", "-y", "-i", path, wav], check=True, timeout=60)
    return sf.read(wav)[0]


def loudness(y: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.mean(y ** 2)))


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """The app's own scratch folder, empty, so that anything left behind shows."""
    folder = tmp_path / "out"
    folder.mkdir()
    monkeypatch.setattr(pitch_shift, "TMP_DIR", str(folder))
    return folder


@pytest.fixture
def song(tmp_path):
    import soundfile as sf
    path = str(tmp_path / "song.wav")
    sf.write(path, voice(155.56), SR)
    return path


@pytest.mark.parametrize("semitones", (-10, -7, -5, 2, 10))
def test_the_saved_song_has_the_pitch_length_and_loudness_of_the_shifted_sound(tmp_path, monkeypatch, workdir, song, semitones):
    y = decoded(pitch_shift.pitch_shift_to_m4a(song, semitones), tmp_path)
    exact, sr = shifted(tmp_path, monkeypatch, voice(155.56), semitones, "rubberband" if pitch_shift._has_rubberband(find_ffmpeg()) else "fallback")
    assert abs(1200 * np.log2(pitch_of(y, SR) / pitch_of(exact, sr))) < 5
    assert abs(len(y) - len(exact)) / SR < 0.1
    assert abs(loudness(y) - loudness(exact)) < 0.3


def test_the_time_limit_follows_the_length_of_the_song():
    limits = [pitch_shift._time_limit(s) for s in (4, 60, 240, 3600)]
    assert limits == sorted(limits) and limits[0] <= 60
    assert all(limit >= 5 * 0.15 * s for limit, s in zip(limits, (4, 60, 240, 3600)))  # five times what Wilbur's laptop needed
    assert limits[2] < 300  # shorter than the old limit for a normal song
    assert pitch_shift._time_limit(None) == 300  # length unknown: the old limit


def test_the_length_is_read_from_the_file(song, tmp_path):
    assert pitch_shift._song_seconds(find_ffmpeg(), song) == pytest.approx(4.0, abs=0.1)
    (tmp_path / "x.wav").write_bytes(b"not a song")
    assert pitch_shift._song_seconds(find_ffmpeg(), str(tmp_path / "x.wav")) is None


class Stuck:
    """Stands in for ffmpeg: writes half a file, then sticks or fails the first `times` times it saves."""

    def __init__(self, monkeypatch, times, how):
        self.commands, self.times, self.how, real = [], times, how, subprocess.run

        def run(cmd, *args, **kwargs):
            if not str(cmd[-1]).endswith(".m4a"):
                return real(cmd, *args, **kwargs)
            self.commands.append((cmd, kwargs.get("timeout")))
            with open(cmd[-1], "wb") as f:
                f.write(b"half")
            if len(self.commands) <= self.times:
                if self.how == "sticks":
                    raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
                return subprocess.CompletedProcess(cmd, 1, "", "broken")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        monkeypatch.setattr(pitch_shift.subprocess, "run", run)


@pytest.mark.parametrize("how", ("sticks", "fails"))
def test_one_bad_try_is_tried_again_and_leaves_nothing_behind(monkeypatch, workdir, song, how):
    ffmpeg = Stuck(monkeypatch, 1, how)
    out = pitch_shift.pitch_shift_to_m4a(song, 2)
    assert len(ffmpeg.commands) == 2 and [str(p) for p in workdir.iterdir()] == [out]
    assert "fast" in ffmpeg.commands[0][0][ffmpeg.commands[0][0].index("-aac_coder"):][1]
    assert ffmpeg.commands[0][1] == pitch_shift._time_limit(4.0)


@pytest.mark.parametrize("how,says", (("sticks", "took too long"), ("fails", "Couldn't")))
def test_two_bad_tries_give_a_clear_message_and_leave_nothing_behind(monkeypatch, workdir, song, how, says):
    ffmpeg = Stuck(monkeypatch, 2, how)
    with pytest.raises(pitch_shift.AudioExtractionError, match=says) as e:
        pitch_shift.pitch_shift_to_m4a(song, 2)
    assert "recording" in str(e.value) and len(ffmpeg.commands) == 2 and not list(workdir.iterdir())
