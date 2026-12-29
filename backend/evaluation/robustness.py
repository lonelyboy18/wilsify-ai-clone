"""
How much do v2 and Wavo lose on old and rough recordings? Measured as the DROP from the same clip when it is clean.

    python -m evaluation.robustness --part 0/4      (0/4 .. 3/4 in four windows; picks up where it stopped)
    python -m evaluation.robustness --score-only

Clips: GuitarSet players 00-02 (Wavo learned from them, so only the drop means something, not the score) and the 20 tinyAAM songs.
Players 03-05 are kept for final checks and are refused here.

A shift in cents is made the way a record at the wrong speed makes it: the sound is played a little faster or slower, and the
chord times move with it, so nothing else about the sound changes.
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
import zlib

import numpy as np

from evaluation import compare_engines as X
from evaluation import open_music

CENTS = (-50, -40, -30, -20, -10, 10, 20, 30, 40, 50)
ROUGH = ("mp3_64", "mp3_32", "vinyl", "echo", "phone", "old_record")
CONDITIONS = ("clean", *(f"{c:+d} cents" for c in CENTS), *ROUGH)
ENGINES = ("v2", "wavo")
PLAYERS = ("00", "01", "02")
CLEAR_DROP = 3.0  # points of major/minor, with a 95% range that stays below zero; fixed before the first run


# ── making it rough ────────────────────────────────────────────────────────


def _rms(y):
    return float(np.sqrt(np.mean(y ** 2)) + 1e-12)


def _band(y, sr, low, high, order=2):
    from scipy import signal
    return signal.sosfilt(signal.butter(order, [low, min(high, 0.45 * sr)], "band", fs=sr, output="sos"), y)


def speed(y: np.ndarray, sr: int, cents: float) -> tuple[np.ndarray, float]:
    """-> (the sound `cents` higher, what to multiply every time by)"""
    import soxr
    ratio = 2 ** (cents / 1200)
    return soxr.resample(y, sr * ratio, sr, quality="VHQ"), 1 / ratio


def mp3(y, sr, kbps):
    from services.audio_extract import find_ffmpeg
    import soundfile as sf
    with tempfile.TemporaryDirectory() as d:
        a, b, c = (os.path.join(d, n) for n in ("a.wav", "b.mp3", "c.wav"))
        sf.write(a, y / max(1.0, np.abs(y).max()), sr)
        for args in (["-i", a, "-ac", "1", "-c:a", "libmp3lame", "-b:a", f"{kbps}k", b], ["-i", b, "-ar", str(sr), c]):
            subprocess.run([find_ffmpeg(), "-nostdin", "-loglevel", "error", "-y", *args], check=True)
        z, _ = sf.read(c, dtype="float32")
    return np.pad(z, (0, max(0, len(y) - len(z))))[: len(y)]


def vinyl(y, sr, rng):
    """A worn record: slow wow at 33 turns a minute, dull highs, hiss, rumble, and crackle."""
    from scipy import signal
    t = np.arange(len(y)) / sr
    wow = 0.0035 / (2 * np.pi * 0.555) * np.sin(2 * np.pi * 0.555 * t + rng.uniform(0, 6.28))  # +-6 cents
    y = np.interp(t + wow, t, y)
    y = _band(y, sr, 40, 7500)
    level, n = _rms(y), len(y)
    hiss = _band(rng.normal(0, 1, n), sr, 500, 9000)
    rumble = signal.sosfilt(signal.butter(2, 60, "low", fs=sr, output="sos"), rng.normal(0, 1, n))
    crackle = np.zeros(n)
    hits = rng.integers(0, n, int(25 * n / sr))
    crackle[hits] = rng.choice([-1, 1], len(hits)) * rng.pareto(2.0, len(hits)).clip(0, 12)
    crackle = _band(crackle, sr, 800, 9000)
    return y + level * (0.056 * hiss / _rms(hiss) + 0.05 * rumble / _rms(rumble) + 0.10 * crackle / _rms(crackle))


def echo(y, sr, rng):
    """A big hard room, the mic far away: 1.4 s until the echo is gone, as loud as the sound itself."""
    from scipy import signal
    n = int(1.4 * sr)
    room = rng.normal(0, 1, n) * 10 ** (-3 * np.arange(n) / n)
    room[: int(0.012 * sr)] = 0
    wet = signal.fftconvolve(y, _band(room, sr, 100, 5000))[: len(y)]
    return y + wet * _rms(y) / _rms(wet)


def phone(y, sr, rng):
    """Heard through a phone line: 300-3400 Hz, squeezed loudness, noise, a little clipping."""
    y = _band(y, sr, 300, 3400, 4)
    y = y / _rms(y)
    y = np.tanh(1.5 * y) + 0.1 * rng.normal(0, 1, len(y))
    return np.clip(y, -0.85, 0.85)


def make(name: str, y: np.ndarray, sr: int, clip: str) -> tuple[np.ndarray, float]:
    """-> (the rough version, what to multiply the label times by). The same clip always gets the same noise."""
    rng = np.random.default_rng(zlib.crc32(f"{clip}|{name}".encode()))
    if name == "clean":
        return y, 1.0
    if name.endswith(" cents"):
        return speed(y, sr, float(name.split()[0]))
    if name == "old_record":  # a worn record on a slow player, in a small room, over a small speaker
        y, stretch = speed(y, sr, -35)
        y = _band(vinyl(y, sr, rng), sr, 150, 5000)
        return y, stretch
    if name.startswith("mp3_"):
        return mp3(y, sr, int(name[4:])), 1.0
    return {"vinyl": vinyl, "echo": echo, "phone": phone}[name](y, sr, rng), 1.0


# ── running ────────────────────────────────────────────────────────────────


def hear(engine: str, y: np.ndarray, sr: int) -> dict:
    """The chords as the app gets them, with how sure the engine is."""
    from services import analysis_engine
    from services.wavo import engine as wavo
    import soundfile as sf
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "clip.wav")
        sf.write(path, 0.9 * y / (np.abs(y).max() + 1e-9), sr, subtype="PCM_16")
        found = (analysis_engine if engine == "v2" else wavo).analyze(path)
    return {"key": found["key"], "limit": found["lowConfidenceThreshold"],
            "chords": [{k: c[k] for k in ("start", "end", "chord", "confidence")} for c in found["chordTimeline"]]}


def clips(music: str) -> list[dict]:
    """[{id, audio, set, labels}]: checked labels on the clear parts for GuitarSet, tinyAAM's own plain major and minor chords."""
    labels, out = X.read_labels(), []
    for c in open_music.guitarset(music):
        if c["id"][:2] in PLAYERS and labels[c["id"]]["clear"]:
            out.append({"id": c["id"], "audio": c["audio"], "set": "guitar", "labels": labels[c["id"]]["clear"]})
    for c in open_music.aam(music):
        out.append({"id": c["id"], "audio": c["audio"], "set": "band", "labels": [(t["start"], t["end"], X.harte(t["chord"])) for t in c["truth"]["chords"]]})
    return out


def check_players(ids) -> None:
    if bad := sorted({i[:2] for i in ids if i[:2] in ("03", "04", "05")}):
        raise ValueError(f"players {bad} are for final checks only")


def run(some: list[dict], folder: str, conditions=CONDITIONS, engines=ENGINES) -> None:
    import librosa
    check_players(c["id"] for c in some)
    for n, clip in enumerate(some):
        path = os.path.join(folder, clip["id"] + ".json")
        done = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
        todo = [(c, e) for c in conditions for e in engines if f"{c}|{e}" not in done]
        if not todo:
            continue
        started = time.time()
        y, sr = librosa.load(clip["audio"], sr=None, mono=True)
        for condition in dict.fromkeys(c for c, _ in todo):
            rough, stretch = make(condition, y, sr, clip["id"])
            for engine in [e for c, e in todo if c == condition]:
                done[f"{condition}|{engine}"] = {**hear(engine, rough, sr), "stretch": stretch}
        os.makedirs(folder, exist_ok=True)
        with open(path + ".part", "w", encoding="utf-8") as f:
            json.dump(done, f)
        os.replace(path + ".part", path)
        print(f"{n + 1}/{len(some)} {clip['id']} {time.time() - started:.0f} s", flush=True)


# ── scoring ────────────────────────────────────────────────────────────────

NOTES = "C C# D D# E F F# G G# A A# B".split()
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#", "Cb": "B", "Fb": "E"}


def moved(name: str, by: int) -> str:
    """'A#:min7' two up -> 'C:min7'"""
    if name == "N" or not by:
        return name
    root, kind = name.split(":")
    return f"{NOTES[(NOTES.index(FLATS.get(root, root)) + by) % 12]}:{kind}"


def marks(found: dict, labels: list[tuple], by: int = 0):
    k = found["stretch"]
    return X.compare(found["chords"], [(a * k, b * k, moved(c, by)) for a, b, c in labels])


def shares(found: dict, labels: list[tuple]) -> tuple[float, float]:
    """Seconds inside the labels with a chord the app shows as sure, and with a "?"."""
    k, sure, unsure = found["stretch"], 0.0, 0.0
    for c in found["chords"]:
        inside = sum(max(0.0, min(c["end"], b * k) - max(c["start"], a * k)) for a, b, _ in labels)
        if c["confidence"] >= found["limit"]:
            sure += inside
        else:
            unsure += inside
    return sure, unsure


def report(some: list[dict], folder: str, conditions=CONDITIONS, engines=ENGINES) -> str:
    check_players(c["id"] for c in some)
    data = {}
    for clip in some:
        path = os.path.join(folder, clip["id"] + ".json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data[clip["id"]] = json.load(f)
    lines = []
    for group, title, names in (("guitar", "Guitar, players 00-02, clear parts", X.MEASURES), ("band", "Full band, tinyAAM (its labels are plain major and minor only)", ("root", "majmin"))):
        ids = [c for c in some if c["set"] == group and all(f"{k}|{e}" in data.get(c["id"], {}) for k in conditions for e in engines)]
        if not ids:
            continue
        for engine in engines:
            base = {c["id"]: marks(data[c["id"]][f"clean|{engine}"], c["labels"]) for c in ids}
            start = X.percent(list(base.values()))
            lines += ["", f"### {title}: {engine} ({len(ids)} recordings). Points lost or won against the clean clip", "",
                      "| | " + " | ".join(names) + " | major/minor, 95% range | \"?\" share | clips named a semitone away | clear drop |", "|" + " --- |" * (len(names) + 5)]
            for condition in conditions:
                here = {c["id"]: marks(data[c["id"]][f"{condition}|{engine}"], c["labels"]) for c in ids}
                now, both = X.percent(list(here.values())), [shares(data[c["id"]][f"{condition}|{engine}"], c["labels"]) for c in ids]
                unsure = 100 * sum(u for _, u in both) / max(1e-9, sum(s + u for s, u in both))
                away = 0
                for c in ids:  # right chords under the wrong name: the whole clip fits better one semitone up or down
                    right = [X.percent([marks(data[c["id"]][f"{condition}|{engine}"], c["labels"], by)])["majmin"][0] or 0 for by in (0, -1, 1)]
                    away += max(right[1:]) > right[0] + 30
                if condition == "clean":
                    lines.append("| clean (score, not a drop) | " + " | ".join(f"{now[m][0]:.1f}" for m in names) + f" | | {unsure:.0f}% | {away} | |")
                    continue
                low, high = X.spread(here, base, sorted(here))["majmin"]
                drop = now["majmin"][0] - start["majmin"][0]
                lines.append(f"| {condition} | " + " | ".join(f"{now[m][0] - start[m][0]:+.1f}" for m in names) + f" | {low:+.1f} to {high:+.1f} | {unsure:.0f}% | {away} | "
                             + ("**yes**" if drop <= -CLEAR_DROP and high < 0 else "no") + " |")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--music", default=open_music.FOLDER)
    p.add_argument("--out", default=os.path.join(open_music.FOLDER, "robustness"))
    p.add_argument("--part", default="0/1", help="i/n: every n-th clip, to share the work between processes")
    p.add_argument("--score-only", action="store_true")
    a = p.parse_args()
    some, (i, n) = clips(a.music), map(int, a.part.split("/"))
    if not a.score_only:
        run(some[i::n], a.out)
        if n > 1:
            return
    text = report(some, a.out)
    with open(os.path.join(a.out, "robustness.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
