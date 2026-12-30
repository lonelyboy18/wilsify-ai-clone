"""
v2 and Wavo on the locked genre songs. MADE SONGS, NOT REAL SONGS: they compare genres and engines, they don't say how well the app
does on records. Test-only: never choose a setting by these numbers.

    python -m evaluation.score_genres                (about 15 minutes; picks up where it stopped)
    python -m evaluation.score_genres --score-only
"""
import argparse
import json
import os
import sys
import time

from evaluation import compare_engines as X
from evaluation import open_music
from evaluation import robustness as R

ROOT = os.path.abspath(os.path.join(X.BACKEND_DIR, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
MADE = "made songs, not real songs"
EXTRA = ("maj7", "min7", "sus2", "sus4", "maj(9)")


def run(songs: list[dict], music: str, out: str) -> None:
    import soundfile as sf
    os.makedirs(out, exist_ok=True)
    for n, s in enumerate(songs):
        path = os.path.join(out, s["song"] + ".json")
        if os.path.exists(path):
            continue
        started = time.time()
        y, sr = sf.read(os.path.join(music, s["song"] + ".flac"), dtype="float32")
        found = {e: {**R.hear(e, y, sr), "stretch": 1.0} for e in R.ENGINES}
        with open(path + ".part", "w", encoding="utf-8") as f:
            json.dump(found, f)
        os.replace(path + ".part", path)
        print(f"{n + 1}/{len(songs)} {s['song']} {time.time() - started:.0f} s", flush=True)


def read(songs: list[dict], music: str, out: str) -> list[dict]:
    rows = []
    for s in songs:
        with open(os.path.join(music, s["song"] + ".json"), encoding="utf-8") as f:
            labels = [(a, b, X.harte(c)) for a, b, c in json.load(f)["chords"]]
        with open(os.path.join(out, s["song"] + ".json"), encoding="utf-8") as f:
            rows.append({**s, "labels": labels, "found": json.load(f)})
    return rows


def line(name: str, some: list[dict], engine: str) -> str:
    marks = {r["song"]: R.marks(r["found"][engine], r["labels"]) for r in some}
    p, low_high = X.percent(list(marks.values())), X.spread(marks, None, sorted(marks))["majmin"]
    sure = unsure = total = 0.0
    shown = []
    for r in some:
        found = r["found"][engine]
        a, b = R.shares(found, r["labels"])
        sure, unsure, total = sure + a, unsure + b, total + sum(e - s for s, e, _ in r["labels"])
        for c in found["chords"]:  # only what the app shows as sure
            inside = [(max(s, c["start"]), min(e, c["end"]), n) for s, e, n in r["labels"] if min(e, c["end"]) - max(s, c["start"]) > 1e-6]
            if c["confidence"] >= found["limit"] and inside:
                shown.append(X.compare([c], inside))
    right = X.percent(shown)["majmin"][0] if shown else None
    return (f"| {name} | {engine} | " + " | ".join(f"{p[m][0]:.1f}" for m in X.MEASURES) + f" | {low_high[0]:.0f}-{low_high[1]:.0f} | {100 * sure / total:.0f}% | {100 * unsure / total:.0f}% | "
            + (f"{right:.0f}" if right is not None else "-") + " |")


HEAD = ("| genre | engine | root | major/minor | 7ths | full chord | major/minor, 95% range | shown | \"?\" | shown major/minor right |\n|" + " --- |" * 10)


def strict(rows: list[dict]) -> str:
    """The same songs with every "?" counted as wrong, for both engines."""
    lines = ["| genre | engine | root | major/minor | 7ths | full chord | \"?\" |", "|" + " --- |" * 7]
    for name, some in [*((g, [r for r in rows if r["genre"] == g]) for g in dict.fromkeys(r["genre"] for r in rows)), ("**all**", rows)]:
        for e in R.ENGINES:
            p = X.percent([R.marks(r["found"][e], r["labels"], unsure_is_wrong=True) for r in some])
            both = [R.shares(r["found"][e], r["labels"]) for r in some]
            unsure = 100 * sum(u for _, u in both) / sum(b - a for r in some for a, b, _ in r["labels"])
            lines.append(f"| {name} | {e} | " + " | ".join(f"{p[m][0]:.1f}" for m in X.MEASURES) + f" | {unsure:.0f}% |")
    return "\n".join(lines)


NOTE = ("Root and full count every second of a song. Major/minor and 7ths leave out the chords they have no name for (sus and dim), so a full score can be "
        "higher than a 7ths score. Seconds where the app shows \"?\" are scored by the chord the engine had in mind, for both engines; the second table counts them as wrong.")


def by_type(rows: list[dict], engine: str) -> str:
    """How often each kind of chord gets its full name."""
    out = []
    for kind, title in (("maj", "major"), ("min", "minor"), ("7", "7"), ("maj7", "maj7"), ("min7", "m7"), ("sus2", "sus2"), ("sus4", "sus4"), ("maj(9)", "add9"), ("dim", "dim")):
        some = [R.marks(r["found"][engine], part) for r in rows if (part := [x for x in r["labels"] if x[2].split(":")[1] == kind])]
        p = X.percent(some)
        out.append(f"{title} {p['full'][0]:.0f}% ({p['full'][1]:.0f} s)")
    return f"{engine}: " + ", ".join(out)


def report(rows: list[dict]) -> str:
    lines = [f"**All numbers: {MADE}.** {len(rows)} songs. {NOTE}", "", HEAD]
    genres = list(dict.fromkeys(r["genre"] for r in rows))
    for g in genres:
        lines += [line(g, [r for r in rows if r["genre"] == g], e) for e in R.ENGINES]
    lines += [line("**all**", rows, e) for e in R.ENGINES]
    lines += ["", f"Every \"?\" counted as wrong ({MADE}):", "", strict(rows)]
    lines += ["", f"By soundfont ({MADE}):", "", HEAD]
    for font in dict.fromkeys(r["font"] for r in rows):
        lines += [line(font, [r for r in rows if r["font"] == font], e) for e in R.ENGINES]
    lines += ["", f"Full name right, by kind of chord ({MADE}):", ""] + [f"- {by_type(rows, e)}" for e in R.ENGINES]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--music", default=os.path.join(open_music.FOLDER, "genre"))
    p.add_argument("--out", default=os.path.join(open_music.FOLDER, "genre-results"))
    p.add_argument("--score-only", action="store_true")
    a = p.parse_args()
    from ml_training.data import genre_test
    songs = genre_test.verify(a.music)  # the locked songs or nothing
    if not a.score_only:
        run(songs, a.music, a.out)
    text = report(read(songs, a.music, a.out))
    with open(os.path.join(a.out, "genres.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
