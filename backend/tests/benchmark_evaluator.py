"""
Layered accuracy benchmark for the timeline engine against public, commercial-safe datasets.

    L1 rhythm   bpm_error, meter_accuracy, beat_f_measure (+-70 ms), downbeat_f_measure (+-50 ms)
    L2 key      concert_key (exact), relative_key (exact or relative major/minor), capo_exact_match
    L3 chords   root, maj_min, full_chord_CSR (time-weighted), passing_chord_precision,
                false_chord_insertion_rate (estimated changes with no reference change within 250 ms)
    L4 notes    note_onset_f1 (+-50 ms, same pitch), string_fret_exact_match (of matched notes)

Datasets (NEVER bundled with the app or this repo; download them yourself):
    GuitarSet  (CC BY 4.0, https://guitarset.weebly.com, Zenodo 3371780): solo guitar audio +
               JAMS annotations (beats, tempo, key, chords, per-string notes). Commercial use is
               allowed with attribution.
    McGill Billboard (annotations CC0, https://ddmal.music.mcgill.ca/research/The_McGill_Billboard_Project_(Chord_Analysis_Dataset)/):
               chord .lab files only. The audio is NOT part of the dataset: use recordings you own,
               matched to the annotation's track, and check alignment before trusting a score.

Usage
    python tests/benchmark_evaluator.py guitarset --root ~/data/GuitarSet --limit 20 --out gs.json
    python tests/benchmark_evaluator.py billboard --pairs pairs.csv --out bb.json
        pairs.csv: audio_path,lab_path per line

Metrics reuse evaluation/metrics.py where one exists (point_scores, bpm_scores, key_scores,
chord_scores, time_signature_correct) so numbers line up with the existing harness.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from evaluation.metrics import (BEAT_TOLERANCE, bpm_scores, chord_scores, key_scores, mean, parse_chord,  # noqa: E402
                                point_scores, time_signature_correct)

DOWNBEAT_TOLERANCE = 0.05
ONSET_TOLERANCE = 0.05
BOUNDARY_TOLERANCE = 0.25
OPEN_STRINGS = [40, 45, 50, 55, 59, 64]  # GuitarSet string 0 = low E ... 5 = high E (standard tuning)

SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
HARTE_QUALITY = {"maj": "", "min": "m", "7": "7", "maj7": "maj7", "min7": "m7", "dim": "dim", "dim7": "dim7",
                 "hdim7": "m7b5", "aug": "aug", "sus4": "sus4", "sus2": "sus2", "maj6": "6", "min6": "m6",
                 "9": "9", "maj9": "maj9", "min9": "m9", "11": "11", "13": "13", "minmaj7": "mMaj7",
                 "7sus4": "7sus4", "add9": "add9", "5": "5", "1": "5"}
DEGREE = {"1": 0, "b2": 1, "2": 2, "b3": 3, "3": 4, "4": 5, "#4": 6, "b5": 6, "5": 7, "#5": 8, "b6": 8, "6": 9,
          "bb7": 9, "b7": 10, "7": 11, "9": 2, "b9": 1, "#9": 3, "11": 5, "#11": 6, "13": 9, "b13": 8}
MINOR_QUALITIES = ("m", "dim", "m7b5", "dim7")


# ── labels ───────────────────────────────────────────────────────────────

def _pc(note: str) -> int:
    return (NOTE_PC[note[0].upper()] + note[1:].count("#") - note[1:].count("b")) % 12


def harte_to_symbol(label: str) -> str:
    """Harte ("A:min7", "G:maj/3", "C:(3,5)", "N", "X") -> app symbol ("Am7", "G/B", "C", "N")."""
    label = (label or "").strip()
    if label in ("N", "X", ""):
        return "N"
    root_txt, _, rest = label.partition(":")
    quality_txt, _, bass_txt = (rest or "maj").partition("/")
    root = _pc(root_txt)
    quality_txt = re.sub(r"\(.*\)", "", quality_txt) or "maj"
    quality = HARTE_QUALITY.get(quality_txt, "")
    symbol = SHARP[root] + quality
    if bass_txt:
        bass = (root + DEGREE[bass_txt]) % 12 if bass_txt in DEGREE else _pc(bass_txt)
        if bass != root:
            symbol += "/" + SHARP[bass]
    return symbol


def maj_min(symbol: str):
    """Root + major/minor triad class ("Am7" -> (9, 'min')); None for no-chord."""
    p = parse_chord(symbol)
    if p is None or p[0] is None:
        return ("N",)
    root, quality, _ = p
    return (root, "min" if quality.startswith(MINOR_QUALITIES) and not quality.startswith("maj") else "maj")


def harte_key(value: str) -> Optional[str]:
    """JAMS key_mode "C:major" / "A:minor" -> "C Major" / "A Minor"."""
    if not value or ":" not in value:
        return None
    note, mode = value.split(":", 1)
    return f"{SHARP[_pc(note)]} {mode.strip().capitalize()}"


# ── ground truth ─────────────────────────────────────────────────────────

def _annotations(jam: dict, namespace: str) -> list[dict]:
    return [a for a in jam.get("annotations", []) if a.get("namespace") == namespace]


def _data(ann: dict) -> list[dict]:
    data = ann.get("data", [])
    if isinstance(data, dict):  # JAMS "dense" form: {"time": [...], "duration": [...], "value": [...]}
        keys = list(data)
        return [dict(zip(keys, row)) for row in zip(*(data[k] for k in keys))]
    return data


def load_guitarset_jams(path: str | os.PathLike) -> dict:
    """GuitarSet .jams -> truth dict (beats, downbeats, bpm, meter, key, chords, notes)."""
    jam = json.loads(Path(path).read_text())
    truth: dict = {"id": Path(path).stem}
    beats, downbeats, num_beats = [], [], None
    for ann in _annotations(jam, "beat_position")[:1]:
        for d in _data(ann):
            v = d["value"]
            beats.append(round(float(d["time"]), 3))
            num_beats = v.get("num_beats", num_beats)
            if int(v.get("position", 0)) == 1:
                downbeats.append(round(float(d["time"]), 3))
    if beats:
        truth["beats"], truth["downbeats"] = beats, downbeats
        if num_beats:
            unit = next((d["value"].get("beat_units") for d in _data(_annotations(jam, "beat_position")[0])), 4)
            truth["time_signature"] = f"{int(num_beats)}/{int(unit or 4)}"
    for ann in _annotations(jam, "tempo")[:1]:
        vals = [float(d["value"]) for d in _data(ann)]
        if vals:
            truth["bpm"] = vals[0]
    for ann in _annotations(jam, "key_mode")[:1]:
        vals = [d["value"] for d in _data(ann)]
        if vals:
            truth["key"] = harte_key(vals[0])
    chord_anns = _annotations(jam, "chord")
    if chord_anns:
        # GuitarSet has the lead sheet's (instructed) chords and the performed ones; score against
        # what was played when it is marked, else the last chord annotation.
        def performed(a):
            meta = json.dumps(a.get("annotation_metadata", {})).lower() + json.dumps(a.get("sandbox", {})).lower()
            return "perform" in meta or "infer" in meta
        chosen = next((a for a in chord_anns if performed(a)), chord_anns[-1])
        truth["chords"] = [{"start": float(d["time"]), "end": float(d["time"]) + float(d["duration"]),
                            "chord": harte_to_symbol(d["value"])} for d in _data(chosen)]
    notes = []
    for i, ann in enumerate(_annotations(jam, "note_midi")):
        src = str(ann.get("annotation_metadata", {}).get("data_source", i))
        string = int(src) if src.isdigit() else i
        for d in _data(ann):
            midi = int(round(float(d["value"])))
            notes.append({"start": float(d["time"]), "midi": midi, "string": string,
                          "fret": midi - OPEN_STRINGS[string] if 0 <= string < 6 else None})
    if notes:
        truth["notes"] = sorted(notes, key=lambda n: n["start"])
    return truth


def load_lab(path: str | os.PathLike) -> list[dict]:
    """A chord .lab file ("start end label" per line, Harte labels) -> [{start, end, chord}]."""
    spans = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3:
            spans.append({"start": float(parts[0]), "end": float(parts[1]), "chord": harte_to_symbol(parts[2])})
    return spans


# ── scores ───────────────────────────────────────────────────────────────

def _majmin_acc(est: Sequence[dict], ref: Sequence[dict]) -> Optional[float]:
    if not est or not ref:
        return None
    def relabel(spans):
        return [{**s, "chord": "N" if maj_min(s["chord"]) == ("N",) else
                 SHARP[maj_min(s["chord"])[0]] + ("m" if maj_min(s["chord"])[1] == "min" else "")} for s in spans]
    scored = chord_scores(relabel(est), relabel(ref))
    return scored["chord_symbol_acc"] if scored else None


def _chord_at(spans: Sequence[dict], t: float) -> Optional[str]:
    for s in spans:
        if s["start"] <= t < s["end"]:
            return s["chord"]
    return None


def passing_precision(est: Sequence[dict], ref: Sequence[dict]) -> Optional[float]:
    """Of the chords the engine marks passing, the share the reference has (same symbol) at their middle."""
    passing = [c for c in est if c.get("is_passing")]
    if not passing or not ref:
        return None
    from evaluation.metrics import _chord_key  # same comparison as chord_scores
    hits = sum(1 for c in passing
               if (r := _chord_at(ref, (c["start"] + c["end"]) / 2)) is not None
               and _chord_key(r, False) == _chord_key(c["chord"], False))
    return hits / len(passing)


def _changes(spans: Sequence[dict]) -> list[float]:
    out, prev = [], None
    for s in sorted(spans, key=lambda s: s["start"]):
        if prev is not None and s["chord"] != prev:
            out.append(s["start"])
        prev = s["chord"]
    return out


def insertion_rate(est: Sequence[dict], ref: Sequence[dict]) -> Optional[float]:
    """Estimated chord changes with no reference change within BOUNDARY_TOLERANCE, as a share."""
    if not est or not ref:
        return None
    pts = point_scores(_changes(est), _changes(ref), BOUNDARY_TOLERANCE)
    if pts is None or pts["n_est"] == 0:
        return 0.0
    return 1.0 - pts["precision"]


def note_scores(est: Sequence[dict], ref: Sequence[dict]) -> dict:
    """Onset F1 (same MIDI pitch, +-50 ms, one-to-one) and string/fret agreement of the matched notes."""
    if not ref:
        return {"note_onset_f1": None, "string_fret_exact_match": None}
    used, matched = set(), []
    for e in sorted(est, key=lambda n: n["start"]):
        best = None
        for j, r in enumerate(ref):
            if j in used or r["midi"] != e["midi"]:
                continue
            gap = abs(r["start"] - e["start"])
            if gap <= ONSET_TOLERANCE and (best is None or gap < best[0]):
                best = (gap, j)
        if best:
            used.add(best[1])
            matched.append((e, ref[best[1]]))
    p = len(matched) / len(est) if est else 0.0
    r = len(matched) / len(ref)
    f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    placed = [(e, g) for e, g in matched if e.get("string") is not None and e.get("fret") is not None]
    sf = (sum(1 for e, g in placed if (e["string"], e["fret"]) == (g["string"], g["fret"])) / len(placed)
          if placed else None)
    return {"note_onset_f1": f1, "string_fret_exact_match": sf}


def score(pred: dict, truth: dict) -> dict:
    """One clip: {L1: {...}, L2: {...}, L3: {...}, L4: {...}}; None = not scorable."""
    bpm = bpm_scores(pred.get("bpm"), truth.get("bpm"))
    beat = point_scores(pred.get("beats"), truth.get("beats"), BEAT_TOLERANCE)
    down = point_scores(pred.get("downbeats"), truth.get("downbeats"), DOWNBEAT_TOLERANCE)
    keys = key_scores(pred.get("key"), truth.get("key"))
    chords = chord_scores(pred.get("chords"), truth.get("chords"))
    capo = (float(pred.get("capo") == truth["capo"]) if truth.get("capo") is not None and pred.get("capo") is not None
            else None)
    notes = note_scores(pred.get("notes") or [], truth.get("notes") or [])
    return {
        "L1": {"bpm_error": bpm["bpm_abs_error"] if bpm else None,
               "meter_accuracy": time_signature_correct(pred.get("time_signature"), truth.get("time_signature")),
               "beat_f_measure": beat["f"] if beat else None,
               "downbeat_f_measure": down["f"] if down else None},
        "L2": {"concert_key": keys["key_correct"] if keys else None,
               "relative_key": keys["key_related"] if keys else None,
               "capo_exact_match": capo},
        "L3": {"root": chords["chord_root_acc"] if chords else None,
               "maj_min": _majmin_acc(pred.get("chords") or [], truth.get("chords") or []),
               "full_chord_CSR": chords["chord_symbol_acc"] if chords else None,
               "passing_chord_precision": passing_precision(pred.get("chords") or [], truth.get("chords") or []),
               "false_chord_insertion_rate": insertion_rate(pred.get("chords") or [], truth.get("chords") or [])},
        "L4": notes,
    }


def aggregate(per_clip: Iterable[dict]) -> dict:
    """Mean of every metric over the clips that could score it, with the count."""
    clips = list(per_clip)
    out: dict = {}
    for layer in ("L1", "L2", "L3", "L4"):
        names = sorted({k for c in clips for k in c["scores"][layer]})
        out[layer] = {}
        for name in names:
            vals = [c["scores"][layer][name] for c in clips if c["scores"][layer].get(name) is not None]
            out[layer][name] = {"mean": round(mean(vals), 4) if vals else None, "n": len(vals)}
    return out


# ── predictions ──────────────────────────────────────────────────────────

def predict(audio_path: str) -> dict:
    """Runs the timeline engine on one file -> the fields score() reads."""
    import soundfile as sf

    from services.pipeline.timeline import TimelineOrchestrator

    audio, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    orch = TimelineOrchestrator(instruments=("guitar",))
    notes = []
    for chunk in orch.stream(audio, sr):
        for sl in chunk.timeline_slices:
            for n in sl.instruments.get("guitar", []):
                # The engine numbers strings 1 (high E) .. 6 (low E); GuitarSet 0 (low E) .. 5 (high E).
                string = 6 - n.string if n.string is not None else None
                notes.append({"start": sl.time, "midi": n.midi, "string": string, "fret": n.fret})
    final = orch.finish()
    chords = [{"start": c["start"], "end": c["end"], "chord": c["symbol"] if c.get("type") != "no_chord" else "N",
               "is_passing": bool(c.get("is_passing"))} for c in final["chords"]]
    return {"bpm": final.get("bpm"), "time_signature": final.get("meter"), "beats": final.get("beats"),
            "downbeats": final.get("downbeats"), "key": final.get("key"),
            "capo": (final.get("capo") or {}).get("recommended_capo"), "chords": chords, "notes": notes}


def guitarset_pairs(root: Path) -> list[tuple[Path, Path]]:
    """(audio, jams) pairs: annotation/<id>.jams with audio_mono-mic/<id>_mic.wav (or any <id>*.wav)."""
    jams = sorted((root / "annotation").glob("*.jams")) if (root / "annotation").exists() else sorted(root.rglob("*.jams"))
    wavs = {p.name: p for p in root.rglob("*.wav")}
    pairs = []
    for j in jams:
        audio = wavs.get(f"{j.stem}_mic.wav") or next((p for n, p in wavs.items() if n.startswith(j.stem)), None)
        if audio:
            pairs.append((audio, j))
    return pairs


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="dataset", required=True)
    g = sub.add_parser("guitarset")
    g.add_argument("--root", required=True, type=Path)
    b = sub.add_parser("billboard")
    b.add_argument("--pairs", required=True, type=Path, help="CSV: audio_path,lab_path")
    for p in (g, b):
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    if args.dataset == "guitarset":
        items = [(a, load_guitarset_jams(j)) for a, j in guitarset_pairs(args.root)]
    else:
        with open(args.pairs, newline="") as fh:
            items = [(Path(r[0]), {"id": Path(r[1]).stem, "chords": load_lab(r[1])}) for r in csv.reader(fh) if r]
    if args.limit:
        items = items[: args.limit]
    if not items:
        print("No audio/annotation pairs found.", file=sys.stderr)
        return 1
    per_clip = []
    for i, (audio, truth) in enumerate(items, 1):
        print(f"[{i}/{len(items)}] {truth['id']}", file=sys.stderr)
        per_clip.append({"id": truth["id"], "scores": score(predict(str(audio)), truth)})
    report = {"dataset": args.dataset, "clips": len(per_clip), "summary": aggregate(per_clip), "per_clip": per_clip}
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text)
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
