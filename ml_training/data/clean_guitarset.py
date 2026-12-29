"""
Checks GuitarSet's chord labels against the notes that were really played, and writes the result as a new file.

    python -m ml_training.data.clean_guitarset --source <folder>/guitarset --out ml_training/data/guitarset_labels_v2.csv

GuitarSet (CC-BY-4.0) comes with every note of every string. That note list and the chord sheet are the only evidence here.
No model's answer is read, and the original files are not touched. One row per chord: old label, new label or "unsure", reason.

The limits were set on 28 Dec 2026, before any score with these labels, on the notes of players 00-02 only: in 526 plain chords
where both of GuitarSet's own chord labels agree, a third sounds at least PLAYED of the time in 97%, and a note from outside
the chord in 0.7%. Between SILENT and PLAYED a note counts as unclear.
"""
import argparse
import csv
import glob
import json
import os
from collections import Counter

import numpy as np

from ml_training.data import guitarset as G
from ml_training.data import synth_dataset as S
from ml_training.data import theory as T

PLAYED = 0.20  # share of the time that anything sounds in which this note sounds
SILENT = 0.15
SHORTEST = 0.5  # seconds
RINGS_ON = 0.3  # a note from the chord before that stops within this time only rings on
EARLY = 0.1  # a note struck this close to the end belongs to the next chord
FIFTH_NAMES_IT = (5, 6, 8, 9)  # sus2, sus4, dim, aug: the fifth is part of what gives the chord its name
# Notes that may sound without changing the name, because the list of names has no 6th, 9th or half-diminished chords.
MAY_SOUND = {0: {9}, 1: {9}, 2: {2, 9}, 3: {2, 9}, 4: {2}, 5: set(), 6: set(), 7: set(), 8: {9, 10}, 9: set()}
NAMED_BY = {q: {0, *S.NEEDED[q], *(T.Q_INTERVALS[q] if q in FIFTH_NAMES_IT else ())} for q in range(10)}
COLUMNS = ["recording", "start", "end", "sheet_label", "played_label", "old_label", "new_label", "decision", "reason"]


def name(chord) -> str:
    root, quality, bass = chord
    return S.NAMES[root] + S.SUFFIX[quality] + (f"/{S.NAMES[bass]}" if bass != root else "")


def _covered(spans) -> float:
    total, end = 0.0, -1.0
    for a, b in sorted(spans):
        if b > end:
            total, end = total + b - max(a, end), b
    return total


def heard(notes, start: float, end: float):
    """notes: [(start, end, midi)] -> (seconds with sound, share of them for each of the 12 notes, the lowest note that is PLAYED)"""
    spans = [(max(start, a), min(end, b), int(round(m))) for a, b, m in notes
             if min(end, b) - max(start, a) > 0.02 and not (a < start - 0.05 and b < start + RINGS_ON) and a < end - EARLY]
    sounding = _covered([s[:2] for s in spans])
    share = np.array([_covered([s[:2] for s in spans if s[2] % 12 == p]) for p in range(12)]) / max(sounding, 1e-9)
    clear = [m for _, _, m in spans if share[m % 12] >= PLAYED]
    return sounding, share, min(clear) % 12 if clear else None


def fitting(on: set) -> set:
    """Every (root, quality) whose naming notes are all in `on` and that explains every note in it."""
    out = set()
    for root in on:
        rel = {(p - root) % 12 for p in on}
        for q in range(10):
            extra = MAY_SOUND[q] if 7 in rel or q == 8 else MAY_SOUND[q] - {9}  # C E A is Am, not a C6 without its fifth
            if NAMED_BY[q] <= rel <= {x % 12 for x in T.Q_INTERVALS[q]} | extra:
                out.add((root, q))
    return out


def decide(old, sheet_root: int, notes, start: float, end: float):
    """-> (new chord or None for unsure, "kept" | "changed" | "unsure", reason). The order of the rules matters."""
    if end - start < SHORTEST:
        return None, "unsure", "too short to judge"
    sounding, share, lowest = heard(notes, start, end)
    if sounding < 0.3:
        return None, "unsure", "almost nothing is played"
    on = {p for p in range(12) if share[p] >= PLAYED}
    maybe = {p for p in range(12) if SILENT <= share[p] < PLAYED}
    fits = fitting(on)
    rel = {(p - old[0]) % 12 for p in on}
    if 0 not in rel and rel <= {x % 12 for x in T.Q_INTERVALS[old[1]]} | {2, 10, 11}:
        return None, "unsure", "the root is not played"  # E G Bb on a C chord: C7 without its C, or Edim
    if not fits:
        missing = NAMED_BY[old[1]] - rel
        if missing:
            return None, "unsure", "no chord fits: a note that names it is missing"
        return None, "unsure", "no chord fits: other notes are played as well"
    # The unclear notes: if counting them gives the chord another name, nobody can say which one it is.
    if maybe and any(f - fits for f in [fitting(on | {p}) for p in maybe] + [fitting(on | maybe)]):
        return None, "unsure", "a note that would change the name sounds only a little"
    if len(fits) > 1:  # Asus2 = Esus4, C6 = Am7: the same notes with two names
        agreed = {f for f in fits if f[0] == sheet_root == lowest}
        if len(agreed) != 1:
            return None, "unsure", "two names fit the same notes"
        fits = agreed
    root, quality = next(iter(fits))
    if (root, quality) == tuple(old[:2]):
        return tuple(old), "kept", "the notes fit"
    if root != sheet_root and root != lowest:
        return None, "unsure", "the notes fit another root that is not the lowest note"
    bass = lowest if (lowest - root) % 12 in T.Q_INTERVALS[quality] else root
    return (root, quality, bass), "changed", "the notes fit another chord"


def parts(sheet, played):
    """GuitarSet's two chord tracks [(start, end, label)] -> [[start, end, chord as used until now, sheet label, played label]]"""
    def at(track, t):
        return next((c[2] for c in track if c[0] <= t < c[1]), None)

    cuts = sorted({round(t, 4) for c in [*sheet, *played] for t in c[:2]})
    out: list = []
    for a, b in zip(cuts, cuts[1:]):
        lead, own = at(sheet, (a + b) / 2), at(played, (a + b) / 2)
        chord = G._agreed(lead, own) if lead and b - a >= 0.03 else None
        if chord is None:
            continue
        if out and out[-1][2] == chord and out[-1][3] == lead and abs(out[-1][1] - a) < 0.01:
            out[-1][1] = b
        else:
            out.append([a, b, chord, lead, own])
    return out


def rows_of(recording: str, sheet, played, notes) -> list[dict]:
    rows = []
    for a, b, old, lead, own in parts(sheet, played):
        new, decision, reason = decide(old, G.parse_harte(lead)[0], notes, a, b)
        rows.append(dict(zip(COLUMNS, [recording, round(a, 3), round(b, 3), lead, own or "", name(old), name(new) if new else "unsure", decision, reason])))
    return rows


def read(path: str):
    """A JAMS file -> (chord sheet, chords as played, notes), all as (start, end, value)."""
    with open(path, encoding="utf-8") as f:
        tracks = json.load(f)["annotations"]

    def spans(space):
        return [[(c["time"], c["time"] + c["duration"], c["value"]) for c in t["data"]] for t in tracks if t["namespace"] == space]
    chords = spans("chord")
    return chords[0], chords[1] if len(chords) > 1 else [], sorted(n for t in spans("note_midi") for n in t)


def quality_of(label: str) -> str:
    return S.SUFFIX[T.parse(label)[1]] or "major" if label != "unsure" else "unsure"


def summary(rows) -> str:
    lines = []
    for q in ["", *S.SUFFIX[1:]]:
        mine = [r for r in rows if quality_of(r["old_label"]) == (q or "major")]
        if mine:
            n, sec = Counter(), Counter()
            for r in mine:
                n[r["decision"]] += 1
                sec[r["decision"]] += r["end"] - r["start"]
            lines.append(f"{q or 'major':6} " + "  ".join(f"{d} {n[d]:4} ({sec[d]:5.0f} s)" for d in ("kept", "changed", "unsure")))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(a.source, "**", "*_comp.jams"), recursive=True)):
        rows += rows_of(os.path.basename(path)[:-5], *read(path))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} chords -> {a.out}\n" + summary(rows))


if __name__ == "__main__":
    main()
