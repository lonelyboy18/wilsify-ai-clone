"""
Scores v2, Wavo and lv-chordia on the same GuitarSet recordings with the same mir_eval measures.

    python -m evaluation.compare_engines --engines v2,wavo,lv_chordia      # run what is missing, then score
    python -m evaluation.compare_engines --score-only

lv-chordia is measured here and nowhere else: its weights were trained on research-only music, so it stays blocked in the
product (services/license_guard.py).

Two sets of labels, never mixed:
    all    every second, with GuitarSet's own chords ("old_label"), unclear ones included
    clear  only the seconds where the notes agree with one chord ("new_label"; "unsure" is left out)
from ml_training/data/guitarset_labels_v2.csv. Every engine's chords are first put into the ten types those labels use, by one
and the same rule (Cmaj6 counts as C, Bm7b5 as Bdim), so no engine loses points for knowing more names.
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import defaultdict

import numpy as np

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from evaluation import open_music  # noqa: E402

LABELS = os.path.join(BACKEND_DIR, "..", "ml_training", "data", "guitarset_labels_v2.csv")
ENGINES = ("v2", "wavo", "lv_chordia")
MEASURES = ("root", "majmin", "sevenths", "full")
# Which GuitarSet players each engine learned from. Sources: ml_training/LICENSES.md and data/guitarset.py (Wavo), services/analysis_engine.py
# (v2: written rules, key weights fitted on made songs), the package's own list of its 1,217 training songs, all from other collections (lv-chordia).
TRAINED_ON = {"v2": (), "wavo": ("00", "01", "02"), "lv_chordia": ()}

# any quality -> one of the ten types in the labels
TYPES = {"": "", "maj": "", "maj6": "", "6": "", "5": "", "1": "", "m": "m", "min": "m", "min6": "m", "m6": "m", "minmaj7": "m",
         "7": "7", "9": "7", "11": "7", "13": "7", "maj7": "maj7", "maj9": "maj7", "maj11": "maj7", "maj13": "maj7",
         "m7": "m7", "min7": "m7", "min9": "m7", "min11": "m7", "min13": "m7", "sus2": "sus2", "sus4": "sus4", "add9": "add9",
         "dim": "dim", "dim7": "dim", "hdim7": "dim", "m7b5": "dim", "aug": "aug"}
HARTE = {"": "maj", "m": "min", "7": "7", "maj7": "maj7", "m7": "min7", "sus2": "sus2", "sus4": "sus4", "add9": "maj(9)", "dim": "dim", "aug": "aug"}


def harte(label: str) -> str:
    """'F#m7/E', 'F#:min7/b7' or 'F#:min9' -> 'F#:min7'. An unknown name is an error, never a silent plain chord."""
    if label in ("N", "X", ""):
        return "N"
    m = re.fullmatch(r"([A-G][#b]?):?([^/]*)(?:/.+)?", label.strip())
    quality = m[2] if m else None
    if quality in ("maj(9)", "maj(2)"):
        quality = "add9"
    elif quality is not None:
        quality = re.sub(r"\(.*\)", "", quality)
    if quality not in TYPES:
        raise ValueError(f"unknown chord name {label!r}")
    return f"{m[1]}:{HARTE[TYPES[quality]]}"


# ── running ────────────────────────────────────────────────────────────────


def _lv_chordia(audio_path: str, workdir: str) -> dict:
    from lv_chordia import chord_recognition
    from services.pipeline.chords import lv_chordia_adapter
    if reason := lv_chordia_adapter.unavailable_reason():
        raise SystemExit(reason)  # without its weights it would guess at random
    return {"chords": [{"start": r["start_time"], "end": r["end_time"], "chord": r["chord"]} for r in chord_recognition(audio_path, lv_chordia_adapter.CHORD_DICT)]}


def run(clips: list[dict], engine: str, folder: str) -> None:
    from evaluation import run_evaluation as harness
    runner = {"v2": harness.run_v2, "wavo": harness.run_wavo, "lv_chordia": _lv_chordia}[engine]
    os.makedirs(where := os.path.join(folder, engine), exist_ok=True)
    for i, clip in enumerate(clips):
        path = os.path.join(where, clip["id"] + ".json")
        if os.path.exists(path):
            continue
        scratch, started = tempfile.mkdtemp(prefix="wilsify_compare_"), time.time()
        try:
            found = runner(clip["audio"], scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chords": found["chords"]}, f)
        print(f"{engine} {i + 1}/{len(clips)} {clip['id']} {time.time() - started:.0f} s", flush=True)


# ── scoring ────────────────────────────────────────────────────────────────


def read_labels(path: str = LABELS, players: tuple | None = None) -> dict:
    """recording -> {"all": [(start, end, chord)], "clear": [...]}"""
    out: dict = defaultdict(lambda: {"all": [], "clear": []})
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if players is not None and row["recording"][:2] not in players:
                continue
            start, end = float(row["start"]), float(row["end"])
            out[row["recording"]]["all"].append((start, end, harte(row["old_label"])))
            if row["new_label"] != "unsure":
                out[row["recording"]]["clear"].append((start, end, harte(row["new_label"])))
    return dict(out)


def compare(found: list[dict], labels: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """-> seconds of each piece, and (pieces, measures): 1 right, 0 wrong, -1 not counted by that measure"""
    from mir_eval import chord as C
    import mir_eval
    pieces = []
    for start, end, truth in labels:  # label by label, so that what lies between them (left out as unclear) can't count
        inside = [(max(start, c["start"]), min(end, c["end"]), harte(c["chord"])) for c in found if min(end, c["end"]) - max(start, c["start"]) > 1e-6]
        at = start
        for a, b, name in sorted(inside) + [(end, end, "N")]:
            if a - at > 1e-6:
                pieces.append((a - at, truth, "N"))
            if b > max(a, at):
                pieces.append((b - max(a, at), truth, name))
                at = b
    seconds, ref, est = np.array([p[0] for p in pieces]), [p[1] for p in pieces], [p[2] for p in pieces]
    # mir_eval drops the 9 of an add9 chord; written as a 2 it stays, so that C and Cadd9 are two chords in "full"
    two = lambda names: [n.replace("maj(9)", "maj(2)") for n in names]
    return seconds, np.stack([C.root(ref, est), C.majmin(ref, est), C.sevenths(ref, est), C.tetrads(two(ref), two(est))], axis=1)


def percent(some: list[tuple]) -> dict:
    """Share right, and seconds counted, over all pieces together."""
    seconds, marks = np.concatenate([s for s, _ in some]), np.concatenate([m for _, m in some])
    out = {}
    for i, name in enumerate(MEASURES):
        counted = marks[:, i] >= 0
        total = float(seconds[counted].sum())
        out[name] = (100 * float((seconds * marks[:, i])[counted].sum()) / total if total else None, total)
    return out


def spread(a: dict, b: dict | None, ids: list[str], rounds: int = 2000) -> dict:
    """95% range of a's score (or of a minus b) when recordings are drawn again at random."""
    rng = np.random.default_rng(0)

    def sums(some):
        return np.array([[[(s * m[:, i])[m[:, i] >= 0].sum(), s[m[:, i] >= 0].sum()] for i in range(len(MEASURES))] for s, m in (some[k] for k in ids)])
    A, B = sums(a), sums(b) if b else None
    draws = rng.integers(0, len(ids), (rounds, len(ids)))
    share = lambda X: 100 * X[draws, :, 0].sum(axis=1) / np.maximum(X[draws, :, 1].sum(axis=1), 1e-9)
    d = share(A) - (share(B) if b else 0)
    return {name: tuple(np.percentile(d[:, i], [2.5, 97.5])) for i, name in enumerate(MEASURES)}


def report(folder: str, engines=ENGINES, labels: dict | None = None) -> str:
    labels = labels or read_labels()
    found = {}
    for engine in engines:
        found[engine] = {}
        for clip in labels:
            path = os.path.join(folder, engine, clip + ".json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    found[engine][clip] = json.load(f)["chords"]
    every = sorted(c for c in labels if all(c in found[e] for e in engines))  # only recordings that every engine has
    groups = (("Players 03-05 (no engine learned from them)", lambda c: c[:2] in ("03", "04", "05")),
              ("Players 03-05, only the pieces on the chord progression Wavo never learned", lambda c: c[:2] in ("03", "04", "05") and c.split("-")[0][-1] == "3"),
              ("Players 00-02 (OVERLAP: Wavo learned from them)", lambda c: c[:2] in ("00", "01", "02")))
    lines = []
    for title, wanted in groups:
        ids = [c for c in every if wanted(c)]
        if not ids:
            continue
        for part, how in (("clear", "clear parts, checked labels"), ("all", "ALL parts, old labels")):
            marks = {e: {c: compare(found[e][c], labels[c][part]) for c in ids if labels[c][part]} for e in engines}
            some = sorted(marks[engines[0]])
            lines += ["", f"### {title}: {how} ({len(some)} recordings)", "", "| engine | " + " | ".join(MEASURES) + " |", "|" + " --- |" * (len(MEASURES) + 1)]
            for e in engines:
                p, r = percent(list(marks[e].values())), spread(marks[e], None, some)
                lines.append(f"| {e} | " + " | ".join(f"{p[m][0]:.1f} ({r[m][0]:.0f}-{r[m][1]:.0f})" for m in MEASURES) + " |")
            lines.append("| seconds counted | " + " | ".join(f"{p[m][1]:.0f}" for m in MEASURES) + " |")
            for e in engines:
                if e != "wavo" and "wavo" in engines:
                    r = spread(marks["wavo"], marks[e], some)
                    lines.append(f"| wavo minus {e}, 95% range | " + " | ".join(f"{r[m][0]:+.1f} to {r[m][1]:+.1f}" for m in MEASURES) + " |")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--music", default=open_music.FOLDER, help="where GuitarSet is")
    p.add_argument("--out", default=os.path.join(open_music.FOLDER, "compare"))
    p.add_argument("--engines", default=",".join(ENGINES))
    p.add_argument("--score-only", action="store_true")
    a = p.parse_args()
    engines = tuple(a.engines.split(","))
    if not a.score_only:
        clips = open_music.guitarset(a.music)
        for engine in engines:
            run(clips, engine, a.out)
    text = report(a.out, engines)
    with open(os.path.join(a.out, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
