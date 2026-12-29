"""
Would safer chord names be better names? A DEVELOPMENT result: nothing here is used by the app.

    python -m evaluation.safer_names --net            # once: Wavo's own numbers for players 03-05 (needs the recordings)
    python -m evaluation.safer_names

The rule that is tried, with one limit L:
    sure of the whole name (at least L)                       show it            C, Cmaj7, Am7
    else sure of the root and of major or minor (at least L)  show the plain one C instead of Cmaj7, Am instead of Am7: "simplified"
    else                                                      show "?"
A second rule keeps today's limit for whole names (0.50) and uses L only for the step to the plain chord.
Sus, dim and aug chords have no plain version, so they are shown or get "?".
A simplified name is counted on its own and never as a right maj7 or m7.

L is the lowest limit at which 95% of the shown major and minor names are right (mir_eval majmin, by seconds). Wavo learned from
players 00-02, so only 03-05 may set it: it is set on two of them and tested on the third, for all three pairs.
"""
import argparse
import itertools
import os
import pickle

import numpy as np

from evaluation import compare_engines as X
from evaluation import open_music

PLAYERS = ("03", "04", "05")
GOAL = 0.95
GRID = np.round(np.arange(0.30, 0.991, 0.01), 2)
NOW = 0.50  # today: "?" when the whole name is below this (services/analysis_engine.LOW_CONFIDENCE)
MAJOR, MINOR = (0, 2, 3, 7), (1, 4)  # C, C7, Cmaj7, Cadd9 / Cm, Cm7 in decode.QUALITY_SUFFIX
EXTRA = (2, 3, 4, 7)  # types with a note more than the plain chord


def parts(net: dict, duration: float) -> list[dict]:
    """The chords the app shows for these network outputs, with how sure Wavo is of the name and of its plain version."""
    from services.wavo import decode as D
    from services.wavo.features import FPS
    emit = D.chord_logp(net["root"], net["quality"])
    tonic, mode, _, _ = D.pick_key(net["key"], emit, D.DEFAULTS["key_head"])
    chance = np.exp(emit - np.logaddexp.reduce(emit, axis=1, keepdims=True))
    out = []
    for s in D.decode_chords(net["root"], net["quality"], net["bass"], net["change"][:, 0], tonic, mode, FPS, beats=D.track_beats(net["beat"][:, 0], FPS)):
        if s["state"] == D.NO_CHORD:
            continue
        root, kind = divmod(s["state"], 10)
        mean = chance[s["start"]:s["end"]].mean(axis=0)
        family = MAJOR if kind in MAJOR else MINOR if kind in MINOR else ()
        out.append({"start": s["start"] / FPS, "end": min(duration, s["end"] / FPS), "root": root, "kind": kind, "name": float(mean[s["state"]]),
                    "plain": float(sum(mean[root * 10 + k] for k in family)) if family else None})
    return out


def shown(part: dict, limit: float | None, names: float | None = None) -> tuple[str, str]:
    """-> ("full" | "simplified" | "?", chord name). limit None: the app's rule today. names: another limit for the whole name."""
    from services.wavo.decode import QUALITY_SUFFIX
    root = "C C# D D# E F F# G G# A A# B".split()[part["root"]]
    name = root + QUALITY_SUFFIX[part["kind"]]
    if part["name"] >= (names or limit or NOW):
        return "full", name
    if limit is not None and part["plain"] is not None and part["plain"] >= limit:
        return ("simplified", root + ("m" if part["kind"] in MINOR else "")) if part["kind"] in EXTRA else ("full", name)
    return "?", "?"


def tally(rows: list[dict], labels: dict, which: str, limit: float | None, names: float | None = None) -> dict:
    """Seconds of everything the table needs."""
    t = dict.fromkeys(("total", "full", "simplified", "?", "none", "mm", "mm_right", "extra", "extra_right", "hidden_right", "sevenths", "sevenths_named", "sevenths_plain", "sevenths_?"), 0.0)
    for row in rows:
        truth = labels[row["id"]][which]
        covered = 0.0
        t["total"] += sum(b - a for a, b, _ in truth)
        for p in row["parts"]:
            inside = [(max(a, p["start"]), min(b, p["end"]), c) for a, b, c in truth if min(b, p["end"]) - max(a, p["start"]) > 1e-6]
            if not inside:
                continue
            how, name = shown(p, limit, names)
            seconds, marks = X.compare([{**p, "chord": "N" if how == "?" else name}], inside)
            covered += seconds.sum()
            t[how] += seconds.sum()
            deep = np.array([c.endswith((":maj7", ":min7")) for _, _, c in inside])  # one piece per label: the part covers each whole
            t["sevenths"] += seconds[deep].sum()
            if how == "?":
                t["sevenths_?"] += seconds[deep].sum()
                continue
            root, majmin, sevenths, full = marks.T
            if p["kind"] in MAJOR + MINOR:
                t["mm"] += seconds[majmin >= 0].sum()
                t["mm_right"] += (seconds * majmin)[majmin >= 0].sum()
            if how == "full" and p["kind"] in EXTRA:
                t["extra"] += seconds.sum()
                t["extra_right"] += (seconds * full)[full >= 0].sum()
            if how == "simplified":  # the whole name that was held back: was it right?
                whole = X.compare([{**p, "chord": shown(p, 0.0, 1e-9)[1]}], inside)
                t["hidden_right"] += (whole[0] * (whole[1][:, 3] > 0)).sum()
            if how == "full":
                t["sevenths_named"] += (seconds * full)[deep].sum()
            if name.endswith("m") or len(name.replace("#", "")) == 1:  # a plain name, simplified or not
                t["sevenths_plain"] += (seconds * (majmin > 0))[deep].sum()
        t["none"] += max(0.0, sum(b - a for a, b, _ in truth) - covered)
    return t


def find_limit(rows: list[dict], labels: dict, which: str, names: float | None = None) -> float | None:
    """The lowest limit from which on 95% of the shown major and minor names are right."""
    best = None
    for limit in GRID[::-1]:
        t = tally(rows, labels, which, float(limit), names)
        if t["mm"] < 1:
            continue
        if t["mm_right"] / t["mm"] < GOAL:
            break
        best = float(limit)
    return best


def add(some: list[dict]) -> dict:
    return {k: sum(t[k] for t in some) for k in some[0]}


def line(name: str, t: dict) -> str:
    share = lambda a, b: "-" if t[b] < 1e-9 else f"{100 * t[a] / t[b]:.1f}"
    return "| " + " | ".join([name, share("full", "total"), share("simplified", "total"), share("?", "total"), share("none", "total"), share("mm_right", "mm"), share("extra_right", "extra"), share("hidden_right", "simplified"),
                              share("sevenths_named", "sevenths"), share("sevenths_plain", "sevenths"), share("sevenths_?", "sevenths")]) + " |"


HEAD = ("| | full name shown | simplified | \"?\" | no chord | shown major/minor names right | shown 7, maj7, m7, add9 names right | simplified: the whole name was right | real maj7/m7: named right | real maj7/m7: only the plain chord | real maj7/m7: \"?\" |\n"
        + "|" + " --- |" * 11)


def report(rows: list[dict], labels: dict) -> str:
    bad = {r["id"][:2] for r in rows} - set(PLAYERS)
    if bad:
        raise ValueError(f"Wavo learned from players {sorted(bad)}: they can't set or test a limit")
    pairs = [(pair, next(p for p in PLAYERS if p not in pair)) for pair in itertools.combinations(PLAYERS, 2)]
    lines = ["Development result, not a final test: these players have been looked at before."]
    for which, how in (("clear", "clear parts, checked labels"), ("all", "ALL parts, old labels")):
        lines += ["", f"### {how}", "", HEAD, line("**before: the app today**", tally(rows, labels, which, None))]
        for rule, names in (("rule 1", None), ("rule 2, whole names as today", NOW)):
            tests = []
            for pair, test in pairs:
                limit = find_limit([r for r in rows if r["id"][:2] in pair], labels, which, names)
                if limit is None:
                    lines.append(f"| {rule}: no limit reaches 95% on {' and '.join(pair)} |" + " |" * 10)
                    continue
                tests.append(tally([r for r in rows if r["id"][:2] == test], labels, which, limit, names))
                lines.append(line(f"{rule}: limit {limit:.2f} set on {' and '.join(pair)}, tested on {test}", tests[-1]))
            if len(tests) == len(PLAYERS):
                lines.append(line(f"**after, {rule}: the three tests together**", add(tests)))
    crossed = []
    for pair, test in pairs:
        limit = find_limit([r for r in rows if r["id"][:2] in pair], labels, "clear")
        if limit is not None:
            crossed.append(tally([r for r in rows if r["id"][:2] == test], labels, "all", limit))
    if len(crossed) == len(PLAYERS):  # the limits of the clear parts, met by everything a real song has
        lines.append(line("**rule 1 with the limits from the clear parts, tested on ALL parts**", add(crossed)))
    return "\n".join(lines) + "\n"


def networks(music: str, path: str) -> None:
    import librosa
    from services.wavo import engine, features
    out = []
    for clip in open_music.guitarset(music):
        if clip["id"][:2] in PLAYERS:
            y, _ = librosa.load(clip["audio"], sr=features.SR, mono=True, res_type="soxr_mq")
            out.append({"id": clip["id"], "duration": len(y) / features.SR, "net": engine.run_network(features.log_vqt(y)[1])})
            print(clip["id"], flush=True)
    with open(path, "wb") as f:
        pickle.dump(out, f)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--music", default=open_music.FOLDER)
    p.add_argument("--out", default=os.path.join(open_music.FOLDER, "compare"))
    p.add_argument("--net", action="store_true")
    a = p.parse_args()
    path = os.path.join(a.out, "wavo_net.pkl")
    if a.net:
        os.makedirs(a.out, exist_ok=True)
        networks(a.music, path)
    with open(path, "rb") as f:  # made by the line above on this machine
        rows = [{"id": r["id"], "parts": parts(r["net"], r["duration"])} for r in pickle.load(f)]
    text = report(rows, X.read_labels())
    with open(os.path.join(a.out, "safer_names.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
