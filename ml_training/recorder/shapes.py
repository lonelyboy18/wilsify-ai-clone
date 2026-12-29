"""Where the fingers go: guitar shapes for every chord the recording page asks for, in all twelve keys.

A shape is six frets from the lowest string to the highest, None for a string that isn't played. Nothing here is trusted by
eye: `notes()` works out what a shape sounds, and the tests check it against the chord's own notes and its lowest note.
"""
from ml_training.data import theory as T

TUNING = (40, 45, 50, 55, 59, 64)  # E A D G B E
SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
FLAT_KEYS = {1, 3, 5, 8, 10}  # Db Eb F Ab Bb
SUFFIX = {q: s or "maj" for s, q in T.SUFFIX_TO_Q.items()}
KINDS = ["maj", "m", "7", "maj7", "m7", "sus2", "sus4", "add9", "slash"]
# The notes (above the root) that tell this chord from its neighbours. The page marks them, so they are really played.
NAMED_BY = {"maj": {4}, "m": {3}, "7": {4, 10}, "maj7": {4, 11}, "m7": {3, 10}, "sus2": {2}, "sus4": {5}, "add9": {2, 4}, "slash": {4}}

OPEN = {
    "C": "x32010", "D": "xx0232", "E": "022100", "G": "320003", "A": "x02220",
    "Dm": "xx0231", "Em": "022000", "Am": "x02210",
    "C7": "x32313", "D7": "xx0212", "E7": "020100", "G7": "320001", "A7": "x02020", "B7": "x21202",
    "Cmaj7": "x32000", "Dmaj7": "xx0222", "Emaj7": "021100", "Fmaj7": "xx3210", "Gmaj7": "320002", "Amaj7": "x02120",
    "Dm7": "xx0211", "Em7": "022030", "Am7": "x02010",
    "Csus2": "x30013", "Dsus2": "xx0230", "Fsus2": "xx3011", "Asus2": "x02200",
    "Csus4": "x33011", "Dsus4": "xx0233", "Esus4": "022200", "Gsus4": "3x0013", "Asus4": "x02230",
    "Cadd9": "x32030", "Eadd9": "024100", "Fadd9": "xx3213", "Gadd9": "3x0203", "Aadd9": "x02420",
    "C/E": "032010", "C/G": "332010", "D/F#": "2x0232", "D/A": "x00232", "G/B": "x20033", "A/C#": "x42220", "A/E": "002220",
}
# Shapes that move along the neck: (string that holds the lowest note, frets counted from that note).
E_SHAPE = {"maj": (0, 2, 2, 1, 0, 0), "m": (0, 2, 2, 0, 0, 0), "7": (0, 2, 0, 1, 0, 0), "maj7": (0, None, 1, 1, 0, None),
           "m7": (0, None, 0, 0, 0, None), "sus4": (0, 2, 2, 2, 0, 0)}
A_SHAPE = {"maj": (None, 0, 2, 2, 2, 0), "m": (None, 0, 2, 2, 1, 0), "7": (None, 0, 2, 0, 2, 0), "maj7": (None, 0, 2, 1, 2, 0),
           "m7": (None, 0, 2, 0, 1, 0), "sus2": (None, 0, 2, 2, 0, 0), "sus4": (None, 0, 2, 2, 3, 0), "add9": (None, 0, -1, -3, 0, None)}
LOW_ONLY = {10: (None, 1, 0, 3, 1, 1), 11: (None, 2, 1, 4, 2, 2)}  # Bbadd9 and Badd9: too high up the neck in the moved shape
THIRD_LOW = {0: (0, None, -2, 0, 1, None), 1: (None, 0, -2, -2, -2, None)}  # D/F# and A/C#, moved along the neck
FIFTH_LOW = {0: (0, 0, 2, 2, 2, None)}  # C/G, moved
POSITIONS = {"open": (0, 4), "low": (1, 6), "high": (5, 11)}  # the frets the lowest note of a moved shape may sit on


def name(root: int, kind: str, flats: bool, bass: int | None = None) -> str:
    names = FLAT if flats else SHARP
    return names[root] + ("" if kind in ("maj", "slash") else kind) + (f"/{names[bass]}" if kind == "slash" else "")


def notes(frets) -> list[int]:
    return [t + f for t, f in zip(TUNING, frets) if f is not None]


def read(text: str) -> tuple:
    return tuple(None if c == "x" else int(c) for c in text)


def moved(form, low: int, fret: int) -> tuple | None:
    out = tuple(None if f is None else f + fret for f in form)
    return out if form[low] == 0 and all(f is None or f >= 1 for f in out) else None


def find(root: int, kind: str, position: str, third: bool = True) -> list[dict]:
    """The shapes for a chord in one part of the neck. `third`: a slash chord with its third at the bottom, else its fifth."""
    bass = (root + (4 if third else 7)) % 12 if kind == "slash" else root
    out = []
    if position == "open":
        for label, text in OPEN.items():
            r, q, b = T.parse(label)
            if (r, b) == (root, bass) and (kind == "slash" if b != r else kind == SUFFIX[q]):
                out.append(read(text))
    else:
        first, last = POSITIONS[position]
        forms = [(0, E_SHAPE.get(kind)), (1, A_SHAPE.get(kind))]
        if kind == "slash":
            forms = list((THIRD_LOW if third else FIFTH_LOW).items())
        for low, form in forms:
            for fret in range(first, last + 1) if form else ():
                frets = moved(form, low, fret)
                if frets and (TUNING[low] + fret) % 12 == bass:
                    out.append(frets)
        if kind == "add9" and position == "low" and root in LOW_ONLY:
            out.append(LOW_ONLY[root])
    return [{"root": root, "kind": kind, "bass": bass, "frets": list(f), "id": f"{SHARP[root]}-{kind}-" + ".".join("x" if v is None else str(v) for v in f),
             "names_it": [i for i, v in enumerate(f) if v is not None and (TUNING[i] + v - root) % 12 in NAMED_BY[kind] | ({(bass - root) % 12} if kind == "slash" else set())]}
            for f in out]
