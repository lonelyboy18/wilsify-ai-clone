"""What to play next: chord patterns made here (no real songs), so that the recordings end up with the mix that was asked for.

Every take looks at the seconds already recorded of each chord type and asks for what is furthest behind, so a chord that is
skipped or marked as played wrong is made up for later. Chords come in close pairs on the same root and in the same part of
the neck (C, Cmaj7, C7), because those are the ones Wavo mixes up.
"""
import random
import zlib

from . import shapes as S

SHARE = {"maj7": .225, "m7": .225, "7": .07, "sus2": .07, "sus4": .07, "add9": .07, "slash": .07, "maj": .10, "m": .10}
TEMPOS = [62, 68, 74, 80, 86, 92, 98, 104, 110]
STYLES = {"pick": "Strum with a pick", "fingers": "Strum with your fingers", "fingerstyle": "Fingerstyle, one string at a time"}
# Beats of the bar that are played. Nothing falls just before the next chord, so the strum that starts a chord can't be mistaken
# for the end of the last one. The test player gets rhythms that are never used for training.
RHYTHMS = {
    "train": {"strum": [[0], [0, 2], [0, 1, 2, 3], [0, 1, 2, 2.5, 3], [0, 1.5, 2, 3]], "fingerstyle": [[0, .5, 1, 1.5, 2, 2.5, 3], [0, 1, 1.5, 2, 2.5, 3]]},
    "test": {"strum": [[0, 1, 3], [0, 2, 3], [0, 1, 1.5, 2, 3]], "fingerstyle": [[0, .5, 1, 2, 2.5, 3], [0, .5, 1, 1.5, 2, 3]]},
}
MAJOR_SIDE, MINOR_SIDE = [0, 5, 7], [9, 2, 4]  # steps above the key's home note that carry major and minor chords
MINOR = {"m", "m7"}


def bars_in(bpm: int) -> int:
    """Bars in a pattern that is played twice in about 45 seconds."""
    return max(4, round(45 * bpm / 240 / 2))


def signature(key: int, chords: list[dict]) -> str:
    """The pattern without its key, neck position or rhythm."""
    return " ".join(f"{(c['root'] - key) % 12}{c['kind']}{(c['bass'] - key) % 12}" for c in chords)


def side(sig: str) -> str:
    """Every pattern belongs to training or to testing, never to both."""
    return "test" if zlib.crc32(sig.encode()) % 2 else "train"


def least(options, used: dict, rng):
    """One of the least used options."""
    low = min(used.get(o, 0) for o in options)
    return rng.choice([o for o in options if used.get(o, 0) == low])


def kinds_for(n: int, seconds: dict, bar: float, allowed: set) -> list[str]:
    """The n chord types that bring the recorded seconds closest to the mix."""
    have, out = {k: seconds.get(k, 0) for k in SHARE}, []
    for _ in range(n):
        total = sum(have.values()) + bar
        k = max((k for k in SHARE if k in allowed), key=lambda k: SHARE[k] * total - have[k])
        have[k] += bar
        out.append(k)
    return out


def next_take(role: str, seconds: dict, used: dict, skipped: set, seed: int) -> dict:
    """role: 'train' or 'test'. seconds: recorded so far for each chord type. used: how often each key, tempo, style and
    position was played. skipped: ids of shapes the player can't play."""
    rng = random.Random(f"{role}-{seed}")
    get = lambda name: used.get(name, {})
    for attempt in range(400):
        key, bpm = least(range(12), get("key") if attempt < 200 else {}, rng), least(TEMPOS, get("bpm"), rng)
        style, position = least(list(STYLES), get("style"), rng), least(list(S.POSITIONS), get("position") if attempt < 100 else {}, rng)
        rhythm = rng.choice(RHYTHMS[role]["fingerstyle" if style == "fingerstyle" else "strum"])
        homes = {"major": [(key + s) % 12 for s in rng.sample(MAJOR_SIDE, 2)], "minor": [(key + s) % 12 for s in rng.sample(MINOR_SIDE, 2)]}
        choices = {}
        for kind in SHARE:
            for root in homes["minor" if kind in MINOR else "major"]:
                for third in ((True, False) if kind == "slash" else (True,)):
                    ok = [s for s in S.find(root, kind, position, third) if s["id"] not in skipped]
                    if ok:
                        choices.setdefault(kind, []).append(rng.choice(ok))
        if len(choices) < (6 if attempt < 200 else 2):
            continue
        n, bar = bars_in(bpm), 240 / bpm
        if attempt < 200 and kinds_for(1, seconds, bar, set(SHARE))[0] not in choices:
            continue  # the type that is furthest behind can't be played here: another key or part of the neck
        kinds = kinds_for(n, seconds, 2 * bar, set(choices))
        picked = []
        for kind in sorted(kinds, key=lambda k: -len(choices[k])):
            # a root that is already in the pattern with another type makes a close pair
            same = {(c["root"], c["kind"]) for c in picked}
            pair = [c for c in choices[kind] if (c["root"], kind) not in same and any(r == c["root"] for r, _ in same)]
            new = [c for c in choices[kind] if (c["root"], kind) not in same]
            picked.append(rng.choice(pair or new or choices[kind]))
        pairs = len({(c["root"], c["kind"]) for c in picked}) - len({c["root"] for c in picked})
        for _ in range(60):
            rng.shuffle(picked)
            if all(a["id"] != b["id"] for a, b in zip(picked, picked[1:] + picked[:1])):
                break
        else:
            continue
        sig = signature(key, picked)
        if pairs < 1 or side(sig) != role:
            continue
        flats = key in S.FLAT_KEYS
        chords = [{**c, "label": S.name(c["root"], c["kind"], flats, c["bass"])} for c in picked]
        return {"role": role, "seed": seed, "key": (S.FLAT if flats else S.SHARP)[key], "key_number": key, "bpm": bpm, "beats": 4, "style": style,
                "style_text": STYLES[style], "position": position, "rhythm": rhythm, "pattern": sig, "chords": chords * 2}
    raise ValueError("Too many shapes are skipped to make a pattern. Bring a few back.")
