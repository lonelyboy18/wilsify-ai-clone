"""
Scores the analysis engines on openly licensed music that other people labelled, so nobody here has to label by ear.

    python -m evaluation.open_music --download                    # once, about 900 MB, checksums verified
    python -m evaluation.open_music --engines v2,wavo          # run (picks up where it stopped) and score

GuitarSet (CC BY 4.0, https://zenodo.org/records/3371780): 180 recordings of six guitarists playing chords, with the lead
sheet's chords, the key and the beats. tinyAAM (CC BY 4.0, https://zenodo.org/records/6771120): 20 generated full-band songs.
Both are for measuring only. Players 03-05 are the TEST set: never tune an engine on them (or on TEST_001..020).

The files live outside the repository, in %USERPROFILE%\\wilsify-test-music (or --folder).
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from evaluation import metrics  # noqa: E402

FOLDER = os.path.join(os.path.expanduser("~"), "wilsify-test-music")
FILES = (
    ("guitarset", "annotation.zip", 3371780, "b39b78e63d3446f2e54ddb7a54df9b10"),
    ("guitarset", "audio_mono-mic.zip", 3371780, "275966d6610ac34999b58426beb119c3"),
    ("aam", "tinyAAM.zip", 6771120, "9121d5ae106747e67721bde0d55f9e00"),
)
TUNE_PLAYERS = ("00", "01", "02")
SUFFIX = {"maj": "", "min": "m", "7": "7", "hdim7": "m7b5", "maj7": "maj7", "min7": "m7", "dim": "dim", "aug": "aug", "sus4": "sus4"}


# ── files ──────────────────────────────────────────────────────────────────


def download(folder: str) -> None:
    for sub, name, record, md5 in FILES:
        target = os.path.join(folder, sub, name[:-4])
        if os.path.isdir(target):
            print(f"{name}: already here")
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        archive = target + ".zip"
        request = urllib.request.Request(f"https://zenodo.org/api/records/{record}/files/{name}/content",
                                         headers={"User-Agent": "wilsify-evaluation/1.0 (python-urllib)"})
        digest = hashlib.md5()
        with urllib.request.urlopen(request, timeout=60) as r, open(archive, "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
                digest.update(block)
        if digest.hexdigest() != md5:
            os.remove(archive)
            raise SystemExit(f"{name}: the download is damaged, run this again")
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)  # zipfile drops absolute paths and ".."
        os.remove(archive)
        print(f"{name}: ok")


# ── labels ─────────────────────────────────────────────────────────────────


def app_chord(label: str) -> str:
    """'D#:min7/b3' -> 'D#m7' (the lead sheets have no slash chords)."""
    if label in ("N", "X", ""):
        return "N"
    root, _, quality = label.split("/")[0].partition(":")
    quality = re.sub(r"\(.*\)", "", quality)
    return root + SUFFIX.get(quality, quality)


def read_jams(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        notes = json.load(f)["annotations"]
    by_kind: dict = {}
    for a in notes:
        by_kind.setdefault(a["namespace"], []).append(a["data"])
    beats = by_kind["beat_position"][0]
    chords = []
    for c in by_kind["chord"][0]:  # the first one is the lead sheet, the second what the fingers played
        name = app_chord(c["value"])
        if chords and chords[-1]["chord"] == name:
            chords[-1]["end"] = c["time"] + c["duration"]
        else:
            chords.append({"start": c["time"], "end": c["time"] + c["duration"], "chord": name})
    return {"bpm": by_kind["tempo"][0][0]["value"], "key": by_kind["key_mode"][0][0]["value"].replace(":", " "),
            "time_signature": f"{beats[0]['value']['num_beats']}/{beats[0]['value']['beat_units']}",
            "beats": [b["time"] for b in beats], "downbeats": [b["time"] for b in beats if b["value"]["position"] == 1], "chords": chords}


def guitarset(folder: str, players: tuple | None = None) -> list[dict]:
    """players: open only these players' files, for example ("00", "01", "02")."""
    out = []
    for path in sorted(glob.glob(os.path.join(folder, "guitarset", "annotation", "**", "*_comp.jams"), recursive=True)):
        name = os.path.basename(path)[:-5]
        if players is not None and name[:2] not in players:
            continue
        audio = glob.glob(os.path.join(folder, "guitarset", "audio_mono-mic", "**", glob.escape(name) + "_mic.wav"), recursive=True)
        if audio:
            out.append({"id": name, "audio": audio[0], "truth": read_jams(path), "style": re.match(r"\d+_([A-Za-z]+)", name)[1],
                        "set": "guitar, tuning players" if name[:2] in TUNE_PLAYERS else "guitar, TEST players"})
    return out


def _arff(path: str) -> list[list[str]]:
    with open(path, encoding="utf-8") as f:
        return [next(csv.reader([line], quotechar="'")) for line in f if line[:1].isdigit()]


def _named(name: str) -> tuple[str, str]:
    m = re.match(r"([A-G]#?)(maj|min)$", name)
    return (m[1], m[2]) if m else ("N", "")


def aam(folder: str) -> list[dict]:
    out = []
    for path in sorted(glob.glob(os.path.join(folder, "aam", "tinyAAM", "**", "*_beatinfo.arff"), recursive=True)):
        name = os.path.basename(path)[:4]
        audio = glob.glob(os.path.join(folder, "aam", "tinyAAM", "**", name + "_mix.mp3"), recursive=True)
        beats, parts = _arff(path), _arff(path.replace("_beatinfo", "_segments"))
        if not audio:
            continue
        lasting: dict = {}  # songs can change key or tempo: the one that lasts longest counts
        for part, nxt in zip(parts, parts[1:]):
            for value in (("tempo", float(part[2])), ("key", part[3])):
                lasting[value] = lasting.get(value, 0) + float(nxt[0]) - float(part[0])
        longest = {kind: max((t, v) for (k, v), t in lasting.items() if k == kind)[1] for kind in ("tempo", "key")}
        root, mode = _named(longest["key"])
        starts, chords = [float(b[0]) for b in beats], []
        for b, end in zip(beats, starts[1:] + [float(parts[-1][0])]):
            r, m = _named(b[3])
            chord = r + ("m" if m == "min" else "")
            if chords and chords[-1]["chord"] == chord:
                chords[-1]["end"] = end
            else:
                chords.append({"start": float(b[0]), "end": end, "chord": chord})
        out.append({"id": "aam_" + name, "audio": audio[0], "style": "full band", "set": "full band (generated)",
                    "truth": {"bpm": longest["tempo"], "key": f"{root} {'minor' if mode == 'min' else 'major'}", "beats": starts,
                              "time_signature": f"{max(int(b[2]) for b in beats)}/4", "downbeats": [], "chords": chords}})
    return out


# ── running and scoring ────────────────────────────────────────────────────


def run(clips: list[dict], engine: str, folder: str) -> None:
    from evaluation import run_evaluation as harness
    runner = {"v2": harness.run_v2, "wavo": harness.run_wavo, "pipeline": harness.make_pipeline_runner()}[engine]
    where = os.path.join(folder, "predictions", engine)
    os.makedirs(where, exist_ok=True)
    for i, clip in enumerate(clips):
        path = os.path.join(where, clip["id"] + ".json")
        if os.path.exists(path):
            continue
        scratch, started = tempfile.mkdtemp(prefix="wilsify_open_"), time.time()
        try:
            found = runner(clip["audio"], scratch)
        except Exception as e:  # one failed clip counts as wrong, it doesn't stop the run
            found = {"error": f"{type(e).__name__}: {e}"}
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(found, f)
        print(f"{engine} {i + 1}/{len(clips)} {clip['id']} {time.time() - started:.0f} s", flush=True)


def _majmin(label: str) -> str:
    """What a beginner's chord chart shows: major or minor."""
    parsed = metrics.parse_chord(label)
    if parsed is None or parsed[0] is None:
        return "N"
    minor = re.match(r"m(?!aj)|dim", parsed[1]) is not None
    return "C C# D D# E F F# G G# A A# B".split()[parsed[0]] + ("m" if minor else "")


def score(found: dict, truth: dict) -> dict:
    if "error" in found:
        return dict.fromkeys(("tempo", "tempo_or_double", "key", "key_or_relative", "time_signature", "beats", "chord_root", "chord_majmin"), 0.0)
    bpm, ref = found.get("bpm") or 0, truth["bpm"]
    key = metrics.key_scores(found.get("key"), truth["key"]) or {"key_correct": 0.0, "key_related": 0.0}
    simple = [[{**c, "chord": _majmin(c["chord"])} for c in some] for some in (found.get("chords") or [], truth["chords"])]
    chords = metrics.chord_scores(*simple) or {"chord_root_acc": 0.0, "chord_symbol_acc": 0.0}
    beat = metrics.point_scores(found.get("beats") or [], truth["beats"], metrics.BEAT_TOLERANCE) if truth["beats"] else None
    return {"tempo": float(abs(bpm - ref) <= 0.04 * ref), "tempo_or_double": float(any(abs(bpm - ref * r) <= 0.04 * ref * r for r in (1, 2, 0.5))),
            "key": key["key_correct"], "key_or_relative": key["key_related"],
            "time_signature": metrics.time_signature_correct(found.get("time_signature") or "", truth["time_signature"]),
            "beats": beat["f"] if beat else None, "chord_root": chords["chord_root_acc"], "chord_majmin": chords["chord_symbol_acc"]}


def report(clips: list[dict], engines: list[str], folder: str) -> str:
    rows, detail = [], []
    for engine in engines:
        for clip in clips:
            path = os.path.join(folder, "predictions", engine, clip["id"] + ".json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    found = json.load(f)
                detail.append({"engine": engine, "set": clip["set"], "style": clip["style"], "clip": clip["id"], "true_bpm": clip["truth"]["bpm"],
                               "bpm": found.get("bpm"), "true_key": clip["truth"]["key"], "found_key": found.get("key"), **score(found, clip["truth"])})
    if not detail:
        return "Nothing to score yet."
    names = list(detail[0])[8:]
    for by in ("set", "style"):
        rows += ["", f"| engine | {by} | clips | " + " | ".join(names) + " |", "|" + " --- |" * (len(names) + 3)]
        for engine in engines:
            for value in sorted({d[by] for d in detail if d["engine"] == engine}):
                some = [d for d in detail if d["engine"] == engine and d[by] == value]
                rows.append(f"| {engine} | {value} | {len(some)} | " + " | ".join(
                    "-" if (m := metrics.mean(d[n] for d in some)) is None else f"{100 * m:.1f}" for n in names) + " |")
    with open(os.path.join(folder, "results.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, detail[0])
        w.writeheader()
        w.writerows(detail)
    text = "\n".join(rows).strip() + "\n"
    with open(os.path.join(folder, "results.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", default=FOLDER)
    p.add_argument("--download", action="store_true")
    p.add_argument("--engines", default="v2")
    p.add_argument("--players", default="", help="for example 00,01,02")
    p.add_argument("--part", default="0/1", help="i/n: run every n-th clip, to share the work between processes")
    p.add_argument("--score-only", action="store_true")
    a = p.parse_args()
    if a.download:
        download(a.folder)
    clips = aam(a.folder) + [c for c in guitarset(a.folder) if not a.players or c["id"][:2] in a.players.split(",")]
    engines = a.engines.split(",")
    i, n = map(int, a.part.split("/"))
    if not a.score_only:
        for engine in engines:
            run(clips[i::n], engine, a.folder)
    print(report(clips, engines, a.folder))


if __name__ == "__main__":
    main()
