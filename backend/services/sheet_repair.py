"""
Correcting what the sheet reader misreads on real photos, by looking at the page again and by the rules of written music.

    fix(xml, page, image) -> (MusicXML, page)

1. Key: sharps and flats at the start of every staff are matched against drawn ones, and the staves vote.
2. Rhythm: a bar whose notes don't fill it gets the note lengths that best fit its beams, its spacing and its length.
3. Bar lines and staves: a row the reader split wrongly is rebuilt from the lines that really run through it.

`page` is one page of Score Reader's JSON; the returned one describes the bars as they are now. Lengths are in quarters.
"""
import copy
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import cv2
import numpy as np

STEPS = "CDEFGAB"
SHARPS, FLATS = "FCGDAEB", "BEADGCF"
TREBLE, BASS, TREBLE_8 = 30, 18, 23  # the bottom line, counted in white keys from C0


# ── finding the staves ─────────────────────────────────────────────────────


def _comb(profile: np.ndarray, gap: float, rows: int) -> np.ndarray:
    """For each height: how much five lines `gap` apart stand out from the white between them."""
    base = int(gap)
    lines = np.round(np.arange(5) * gap).astype(int)
    between = np.round((np.arange(-1, 5) + 0.5) * gap).astype(int)
    n = rows - int(6 * gap) - 2
    if n < 1:
        return np.zeros(0)
    on = np.stack([profile[base + d: base + d + n] for d in lines])
    off = np.stack([profile[base + d: base + d + n] for d in between])
    return np.minimum(on.min(0) * 1.5, on.mean(0)) - off.mean(0)


def find_staves(page: np.ndarray) -> list[tuple[int, float, int, int]]:
    """[(top line, space between lines, left, right)] in pixels, top to bottom, on a page with level lines."""
    h, w = page.shape
    level = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 60), 1))
    ink = cv2.morphologyEx(255.0 - page.astype(np.float32), cv2.MORPH_OPEN, level)
    profile = cv2.GaussianBlur(ink[:, int(0.04 * w): int(0.40 * w)].mean(1).reshape(-1, 1), (1, 3), 0).ravel()

    def fit(gap):
        s = _comb(profile, gap, h)
        return float(np.sort(s)[::-1][:40].mean()) if s.size else -1.0

    size = max(np.arange(8, 26, 0.25), key=fit)
    found = []
    for gap in np.arange(size * 0.9, size * 1.1, 0.2):
        s = _comb(profile, gap, h)
        found += [(float(s[y]), int(y) + int(gap), float(gap)) for y in np.where(s > 0)[0]]
    found.sort(reverse=True)
    kept: list = []
    for score, y, gap in found:
        if score < 0.3 * found[0][0]:
            break
        if all(abs(y - other) > 5.5 * gap for other, _ in kept):
            kept.append((y, gap))
    out = []
    for y, gap in sorted(kept):
        rows = [int(y + i * gap) for i in range(5)]
        band = np.stack([ink[max(0, r - 2): r + 3].max(0) for r in rows])
        xs = np.where((band > 40).sum(0) >= 3)[0]
        if len(xs) > 0.2 * w:
            out.append((y, gap, int(xs[0]), int(xs[-1])))
    return out


# ── the key signature ──────────────────────────────────────────────────────

UNIT = 12  # pixels per staff space in the strip the signs are looked for in
SHARP_AT = (0, 1.5, -0.5, 1, 2.5, 0.5, 2)  # spaces below the top line, treble clef; the bass clef's are one lower
FLAT_AT = (2, 0.5, 2.5, 1, 3, 1.5, 3.5)
SIGN_LINE = {1: 1.5, -1: 2.0}  # how far down each drawn sign its own line is
NO_SIGNS = 0.23  # what an empty key scores: weaker evidence than this is dirt
ENOUGH_STAVES = 3


def _draw_signs() -> dict[int, np.ndarray]:
    big = 8 * UNIT

    def at(x, y):
        return int(x * big), int(y * big)

    sharp = np.zeros((int(3.0 * big), int(1.15 * big)), np.uint8)
    cv2.line(sharp, at(0.38, 0.25), at(0.38, 2.88), 255, int(0.12 * big))
    cv2.line(sharp, at(0.77, 0.12), at(0.77, 2.75), 255, int(0.12 * big))
    for y in (1.0, 2.0):
        cv2.line(sharp, at(0.1, y + 0.13), at(1.05, y - 0.13), 255, int(0.3 * big))
    flat = np.zeros((int(3.0 * big), int(1.05 * big)), np.uint8)
    cv2.line(flat, at(0.16, 0.12), at(0.16, 2.55), 255, int(0.13 * big))
    cv2.ellipse(flat, at(0.42, 1.98), (int(0.36 * big), int(0.42 * big)), -30, 0, 360, 255, int(0.2 * big))

    def small(sign):
        return cv2.GaussianBlur(cv2.resize(sign, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA), (0, 0), 1.0).astype(np.float32)

    return {1: small(sharp), -1: small(flat)}


def _staff_key(page: np.ndarray, top: float, gap: float, left: float, signs: dict) -> int:
    """The key (sharps positive, flats negative) at the start of one staff."""
    k = UNIT / gap
    move = np.float32([[k, 0, -(left - gap) * k], [0, k, -(top - 3.5 * gap) * k]])
    strip = 255 - cv2.warpAffine(page, move, (18 * UNIT, 12 * UNIT), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR, borderValue=255)
    strip = cv2.subtract(strip, cv2.morphologyEx(strip, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(2.6 * UNIT), 1))))
    strip = cv2.GaussianBlur(cv2.morphologyEx(strip, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8)), (0, 0), 0.8).astype(np.float32)
    score = {0: NO_SIGNS}
    for sign, heights in ((1, SHARP_AT), (-1, FLAT_AT)):
        match = cv2.matchTemplate(strip, signs[sign], cv2.TM_CCOEFF_NORMED)
        for clef in (0, 1):

            def look(n, a, b):
                y = (3.5 + heights[n] + clef - SIGN_LINE[sign]) * UNIT
                area = match[max(0, int(y - 0.3 * UNIT)): int(y + 0.3 * UNIT) + 1, int(a): int(b)]
                if not area.size:
                    return 0.0, 0
                _r, c = np.unravel_index(int(np.argmax(area)), area.shape)
                return float(area.max()), int(a) + int(c)

            for start in np.arange(3.4, 6.2, 0.5):  # the first sign comes right after the clef
                value, x = look(0, start * UNIT, (start + 0.7) * UNIT)
                total = value - 0.45
                for n in range(1, 8):
                    value, nx = look(n, x + 0.65 * UNIT, x + 1.45 * UNIT) if n < 7 else (0.0, 0)
                    here = total - max(0.0, value - 0.45)  # one more sign standing there speaks against this key
                    score[sign * n] = max(score.get(sign * n, -9.0), here)
                    total, x = total + value - 0.45, nx
    return max(score, key=score.get)


def page_key(page: np.ndarray, staves: list) -> int | None:
    """The key most staves show, or None when they don't agree well enough (or the key changes on the page)."""
    if len(staves) < ENOUGH_STAVES:
        return None
    signs = _draw_signs()
    votes = Counter(_staff_key(page, top, gap, left, signs) for top, gap, left, _ in staves).most_common(2)
    if votes[0][1] < 0.6 * len(staves) or (len(votes) > 1 and votes[1][1] >= 0.25 * len(staves) and votes[1][1] > 1):
        return None
    return votes[0][0]


def _altered(fifths: int) -> dict[str, int]:
    return {**{s: 1 for s in SHARPS[:max(0, fifths)]}, **{s: -1 for s in FLATS[:max(0, -fifths)]}}


def set_key(root: ET.Element, fifths: int) -> None:
    """Gives the whole page this key. Notes without a printed sign of their own follow it."""
    new = _altered(fifths)
    for part in root.findall("part"):
        old: dict = {}
        for b, bar in enumerate(part.findall("measure")):
            for attributes in bar.findall("attributes"):
                for key in attributes.findall("key"):
                    old = _altered(int(key.findtext("fifths") or 0))
                    if b:
                        attributes.remove(key)
                    else:
                        key.find("fifths").text = str(fifths)
            printed = set()
            for note in bar.iter("note"):
                pitch = note.find("pitch")
                if pitch is None:
                    continue
                step, alter = pitch.findtext("step"), pitch.find("alter")
                line, now = (step, pitch.findtext("octave")), int(float(alter.text)) if alter is not None else 0
                if note.find("accidental") is not None:
                    printed.add(line)
                    continue
                if line in printed or now != old.get(step, 0) or now == new.get(step, 0):
                    continue
                if alter is not None:
                    pitch.remove(alter)
                if new.get(step, 0):
                    alter = ET.Element("alter")
                    alter.text = str(new[step])
                    pitch.insert(1, alter)


# ── note lengths ───────────────────────────────────────────────────────────

LENGTHS = (0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
RESTS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
PIECES = (4.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.375, 0.25, 0.125)
TYPES = {0.125: "32nd", 0.25: "16th", 0.5: "eighth", 1.0: "quarter", 2.0: "half", 4.0: "whole"}
# What disagreeing with the page costs, chosen on photographed and generated pages
BEAMS, NO_BEAMS = 0.8, 0.6   # per halving or doubling of the length the reader saw
SPACING = 2.0
UNSEEN_REST, SEEN_REST = 1.0, 0.15
UNSEEN_START, SEEN_START = 0.3, 0.1  # a rest before the first note
DOTTED_REST = 1.2                    # a dotted eighth rest is hardly ever printed
BETTER, MUCH_BETTER = 0.05, 0.25     # by how much a new reading must win, with and without made-up rests in the old
ONE_VOICE = 0.6                      # two voices are joined only when one explains the bar this well
NO_FIT = 3.0                         # a bar no lengths can fill
REBUILD = 0.005                      # per note: by how much new bar lines must win
ALL_MISREAD = 0.5                    # every beam in the bar read one too many or too few


def _room(length: float) -> float:
    """The width engravers give a length."""
    return length ** 0.55 if length else 0.0


def _costs(cols: list[dict], i: int, scale: float, length: float, rest: float) -> float:
    c, nx = cols[i], cols[i + 1]["x"] if i + 1 < len(cols) else 1.0
    cost = abs(math.log2(length / c["length"])) * c["sure"]
    cost += SPACING * abs(math.log(max(nx - c["x"], 0.01) / (scale * (_room(length) + 0.9 * _room(rest)))))
    return cost + (0.0 if not rest else SEEN_REST if c["rest"] else UNSEEN_REST) + (DOTTED_REST if rest == 0.75 else 0.0)


def _start_cost(first: dict, scale: float, rest: float) -> float:
    return (SEEN_START if first["before"] else UNSEEN_START) + (DOTTED_REST if rest == 0.75 else 0.0) + abs(math.log(max(first["x"], 0.02) / (0.1 + scale * _room(rest))))


def solve(cols: list[dict], bar: float) -> tuple[float, list, float] | None:
    """(rest first, [(length, rest after)], cost per note) that fills the bar and fits the page best."""
    eighths = round(bar * 8)
    width = 1.0 - cols[0]["x"]
    scale = width / max(1e-6, sum(_room(c["length"]) for c in cols))
    best = None
    for _ in range(3):  # the spacing depends on the answer, so settle it in rounds
        states = {0: (0.0, 0.0, [])}  # time used -> (cost, first rest, choices)
        if cols[0]["x"] > 0.2 or cols[0]["before"]:
            for r in RESTS:
                states[int(r * 8)] = (_start_cost(cols[0], scale, r), r, [])
        for i in range(len(cols)):
            after: dict = {}
            for length in LENGTHS:
                for rest in (0.0, *RESTS):
                    cost = None
                    for used, (so_far, first, chosen) in states.items():
                        t = used + round((length + rest) * 8)
                        if t > eighths:
                            continue
                        cost = _costs(cols, i, scale, length, rest) if cost is None else cost
                        if t not in after or so_far + cost < after[t][0]:
                            after[t] = (so_far + cost, first, chosen + [(length, rest)])
            states = after
        if eighths not in states:
            return None
        if best is None or states[eighths][0] < best[0]:
            best = states[eighths]
        scale = width / sum(_room(d) + 0.9 * _room(r) for d, r in states[eighths][2])
    return best[1], best[2], best[0] / len(cols)


def cost_of(cols: list[dict], first: float, chosen: list) -> float:
    """What `solve` would say about an arrangement."""
    if not chosen or any(d <= 0 for d, _ in chosen):
        return 99.0
    scale = (1.0 - cols[0]["x"]) / max(1e-6, sum(_room(d) + 0.9 * _room(r) for d, r in chosen))
    total = _start_cost(cols[0], scale, first) if first else 0.0
    return (total + sum(_costs(cols, i, scale, d, r) for i, (d, r) in enumerate(chosen))) / len(cols)


def _described(cols: list[dict], rests: list[float]) -> list[dict]:
    out = []
    for i, c in enumerate(cols):
        note = min(c["notes"], key=lambda n: n["beamCount"] or 9)
        length = 2.0 ** -note["beamCount"] if note["beamCount"] else note["unbeamedDurationBeats"] or 1.0
        nx = cols[i + 1]["x"] if i + 1 < len(cols) else 1.0
        out.append({**c, "length": min(4.0, max(0.25, length * (1.5 if note["augmentationDots"] else 1))),
                    "sure": BEAMS if note["beamCount"] else NO_BEAMS, "rest": any(c["x"] < r < nx for r in rests),
                    "before": i == 0 and any(r < c["x"] for r in rests)})
    return out


def _best(cols: list[dict], rests: list[float], bar: float) -> tuple[list[dict], tuple | None]:
    """(the notes used, their lengths). Ink touching the bar line or another note is also tried as not being a note."""
    tries = [(0.0, cols)]
    if len(cols) > 1 and cols[0]["x"] < 0.062 and cols[1]["x"] - cols[0]["x"] < 0.24:
        tries = [(0.35, cols), (0.0, cols[1:])]
    for a, b in zip(cols, cols[1:]):
        if b["x"] - a["x"] < 0.07 and len(cols) > 2:
            tries += [(p + 0.1, [c for c in t if c is not d]) for p, t in tries[:4] for d in (a, b) if any(c is d for c in t)]
    best = None
    for extra, some in tries:
        some = _described(some, rests) if some else []
        for times in (1, 2, 0.5) if len(some) > 1 else (1,):
            scaled = [{**c, "length": c["length"] * times} for c in some]
            if not scaled or any(c["length"] not in LENGTHS for c in scaled):
                continue
            found = solve(scaled, bar)
            cost = found[2] + extra + (ALL_MISREAD if times != 1 else 0.0) if found else 0.0
            if found and (best is None or cost < best[0]):
                best = (cost, scaled, found)
    return (best[1], best[2]) if best else (_described(cols, rests), None)


def _columns(notes: list[dict], where: str, near: float) -> list[dict]:
    """Notes struck together share a column."""
    cols: list = []
    for n in sorted(notes, key=lambda n: n[where]):
        if cols and n[where] - cols[-1]["x"] < near:
            cols[-1]["notes"].append(n)
        else:
            cols.append({"x": n[where], "notes": [n]})
    return cols


# ── writing MusicXML ───────────────────────────────────────────────────────


def _put_length(note: ET.Element, length: float, divisions: int) -> None:
    for tag in ("duration", "type", "dot", "beam", "time-modification"):
        for e in note.findall(tag):
            note.remove(e)
    plain = length if length in TYPES else length / 1.5
    i = next(k for k, e in enumerate(note) if e.tag in ("pitch", "rest", "unpitched")) + 1
    duration = ET.Element("duration")
    duration.text = str(int(round(length * divisions)))
    note.insert(i, duration)
    i += 1
    while i < len(note) and note[i].tag in ("tie", "instrument", "voice"):
        i += 1
    kind = ET.Element("type")
    kind.text = TYPES[plain]
    note.insert(i, kind)
    if plain != length:
        note.insert(i + 1, ET.Element("dot"))


def _rests(length: float, divisions: int) -> list[ET.Element]:
    out = []
    while length > 1e-6:
        piece = next((p for p in PIECES if p <= length + 1e-6), None)
        if piece is None:
            break
        note = ET.Element("note")
        ET.SubElement(note, "rest")
        ET.SubElement(note, "voice").text = "1"
        _put_length(note, piece, divisions)
        out.append(note)
        length -= piece
    return out


def _beam(timed: list[tuple], beats: int, beat_type: int) -> None:
    """timed: [(start, length, note)]. Joins short notes within each beat."""
    unit = 1.5 if beat_type == 8 and beats % 3 == 0 else 1.0
    runs: list = []
    end = beat = None
    for start, length, note in timed:
        if length > 0.75:
            end = None
            continue
        if end is None or abs(start - end) > 1e-6 or int(start / unit + 1e-6) != beat:
            runs.append([])
        runs[-1].append((length, note))
        end, beat = start + length, int(start / unit + 1e-6)
    for run in runs:
        for level, longest in ((1, 0.75), (2, 0.375)):
            short = [length <= longest for length, _ in run]
            for i, (_, note) in enumerate(run):
                if len(run) < 2 or not short[i]:
                    continue
                before, after = i > 0 and short[i - 1], i + 1 < len(run) and short[i + 1]
                e = ET.Element("beam", {"number": str(level)})
                e.text = "continue" if before and after else "begin" if after else "end" if before else "backward hook" if i else "forward hook"
                note.insert(next((k for k, x in enumerate(note) if x.tag in ("notations", "lyric")), len(note)), e)


def _time(bar: ET.Element, now: tuple) -> tuple[int, int, int]:
    """(divisions, beats, beat type) from this bar on."""
    return (int(bar.findtext("attributes/divisions") or now[0]), int(bar.findtext("attributes/time/beats") or now[1]),
            int(bar.findtext("attributes/time/beat-type") or now[2]))


def _as_written(notes: list[ET.Element], divisions: int) -> tuple[float, list]:
    first, chosen = 0.0, []
    for e in notes:
        if e.find("chord") is not None:
            continue
        length = int(e.findtext("duration") or 0) / divisions
        if e.find("rest") is not None:
            if chosen:
                chosen[-1][1] += length
            else:
                first += length
        elif chosen and any(t.get("type") == "stop" for t in e.findall("tie")):
            chosen[-1][0] += length
        else:
            chosen.append([length, 0.0])
    return first, chosen


def _bar_length(bar: ET.Element, divisions: int) -> float:
    t = longest = 0
    for e in bar:
        if e.tag == "note" and e.find("chord") is None:
            t += int(e.findtext("duration") or 0)
        elif e.tag in ("backup", "forward"):
            t += int(e.findtext("duration")) * (1 if e.tag == "forward" else -1)
        longest = max(longest, t)
    return longest / divisions


def _replace_notes(bar: ET.Element, built: list[ET.Element], divisions: int) -> None:
    """Swaps the bar's notes; dynamics and words keep their place in time."""
    clock, others = 0, []
    for e in list(bar):
        if e.tag == "note":
            clock += int(e.findtext("duration") or 0) if e.find("chord") is None else 0
        elif e.tag in ("backup", "forward"):
            clock += int(e.findtext("duration")) * (1 if e.tag == "forward" else -1)
        elif clock:
            others.append((clock, e))
        else:
            continue
        bar.remove(e)
    clock = 0
    for e in built:
        if e.find("chord") is None:
            while others and others[0][0] <= clock:
                bar.append(others.pop(0)[1])
            clock += int(e.findtext("duration"))
        bar.append(e)
    for _, e in others:
        bar.append(e)


def _staff_clefs(notes: list[dict]) -> dict:
    """{(staff, staves): its clef}, for the notes the reader left without one."""
    seen: dict = defaultdict(Counter)
    for n in notes:
        if n["clefBottomDiatonic"] > 0:
            seen[(n["staffIndex"], n["staffCount"])][n["clefBottomDiatonic"]] += 1
    clefs = {(c - 1, c): BASS for c in {n["staffCount"] for n in notes} if c > 1}
    clefs.update({k: v.most_common(1)[0][0] for k, v in seen.items()})
    return clefs


def fix_rhythm(root: ET.Element, page: dict) -> None:
    """Rewrites the bars whose note lengths fit the page clearly better another way."""
    score = page["score"]
    names = {p.get("id"): p.findtext("part-name") or "" for p in root.iter("score-part")}
    clefs = _staff_clefs(score["notes"])
    printed, rests, staves = defaultdict(list), defaultdict(list), {}
    for n in score["notes"]:
        printed[(n["measureIndex"], n["staffIndex"], n["staffCount"])].append(n)
        staves[n["measureIndex"]] = n["staffCount"]
    for r in score["rests"]:
        rests[(r["measureIndex"], r["staffIndex"], r["staffCount"])].append(r["positionInMeasure"])
    for part in root.findall("part"):
        name = re.match(r"Staff (\d+)(?: of (\d+))?", names.get(part.get("id"), ""))
        if not name:
            continue
        now = (1, 4, 4)
        for b, bar in enumerate(part.findall("measure")):
            now = _time(bar, now)
            place = (b, int(name[1]) - 1, int(name[2]) if name[2] else staves.get(b, 1))
            if place in printed:
                _fix_bar(bar, printed[place], rests[place], clefs.get(place[1:], TREBLE), now)


def _fix_bar(bar: ET.Element, printed: list[dict], rests: list[float], clef: int, time: tuple) -> None:
    divisions, beats, beat_type = time
    notes = bar.findall("note")
    if any(n["tupletDivisor"] > 1 or n["tiedFromPrevious"] for n in printed):
        return
    if any(e.find("grace") is not None or e.find("time-modification") is not None for e in notes):
        return
    length = beats * 4 / beat_type
    all_cols = _columns(printed, "positionInMeasure", 0.025)
    cols, found = _best(all_cols, rests, length)
    if not found:
        return
    first, chosen, cost = found
    if bar.find("backup") is not None:
        mixed = any(len({n[k] for n in c["notes"]}) > 1 for c in cols for k in ("beamCount", "stemDirection"))
        if cost > ONE_VOICE or mixed:
            return
    elif abs(_bar_length(bar, divisions) - length) <= 0.01:
        written = _as_written(notes, divisions)
        made_up = sum(e.find("rest") is not None for e in notes) > len(rests)
        if len(written[1]) == len(all_cols) and cost > cost_of(_described(all_cols, rests), *written) - (BETTER if made_up else MUCH_BETTER):
            return
    pool = [e for e in notes if e.find("pitch") is not None]
    built, timed, t = _rests(first, divisions), [], first
    for col, (d, r) in zip(cols, chosen):
        for k, n in enumerate(sorted(col["notes"], key=lambda n: n["staffStep"])):
            step = STEPS[((n["clefBottomDiatonic"] if n["clefBottomDiatonic"] > 0 else clef) + n["staffStep"]) % 7]
            old = next((e for e in pool if e.findtext("pitch/step") == step), None)
            if old is None:  # the MusicXML has other notes than the JSON: leave the bar alone
                return
            pool = [e for e in pool if e is not old]
            note = copy.deepcopy(old)
            for tag in ("chord", "tie"):
                for e in note.findall(tag):
                    note.remove(e)
            for notations in note.findall("notations"):
                for e in notations.findall("tied"):
                    notations.remove(e)
            if k:
                note.insert(0, ET.Element("chord"))
            else:
                timed.append((t, d, note))
            _put_length(note, d, divisions)
            built.append(note)
        built += _rests(r, divisions)
        t += d + r
    _replace_notes(bar, built, divisions)
    _beam(timed, beats, beat_type)


# ── bar lines and staves ───────────────────────────────────────────────────


def _systems(page: np.ndarray, staves: list) -> list[list[tuple]]:
    """Staves joined by an upright line at their left are played together."""
    out: list = []
    for staff in staves:
        y, gap, left, _ = staff
        if out:
            above, above_gap, above_left, _ = out[-1][-1]
            a, b = int(above + 4 * above_gap + 0.3 * gap), int(y - 0.3 * gap)
            between = page[a:b, max(0, int(min(left, above_left) - 1.5 * gap)): int(max(left, above_left) + 2 * gap)] < 150
            if b > a and between.shape[1] >= 3 and np.convolve(between.mean(0), np.ones(3), "valid").max() > 0.85:
                out[-1].append(staff)
                continue
        out.append([staff])
    return out


def _upright(page: np.ndarray, system: list[tuple]) -> np.ndarray:
    """For each column: how much of the way from the top staff to the bottom one is ink, allowing a small lean."""
    top, bottom = int(system[0][0]), int(system[-1][0] + 4 * system[-1][1])
    dark = cv2.dilate((page[top:bottom] < 150).astype(np.uint8), np.ones((1, 3), np.uint8))
    rows, w = np.arange(dark.shape[0]), page.shape[1]
    out = np.zeros(w)
    for lean in np.linspace(-0.03, 0.03, 13):
        shift = ((rows - (bottom - top) / 2) * lean)[:, None]
        out = np.maximum(out, dark[rows[:, None], (np.arange(w)[None, :] + shift).round().astype(int).clip(0, w - 1)].mean(0))
    return out


def _peaks(line: np.ndarray, gap: float) -> list[float]:
    out, x = [], 0
    while x < len(line):
        if line[x] >= 0.9:
            end = x
            while end + 1 < len(line) and line[end + 1] > 0.8:
                end += 1
            out.append((x + end) / 2)
            x = end + int(0.6 * gap)
        x += 1
    return out


def _layout(image: np.ndarray, page: dict, staves: list, key: int) -> list[dict] | None:
    """
    Each system's staves and bar lines, as fractions of the page, and the bars the reader saw in it. None for music on
    single staves, where a stem looks like a bar line, and when the systems don't have the same staves.
    """
    h, w = image.shape
    systems = _systems(image, staves)
    if not systems or len({len(s) for s in systems}) != 1 or len(systems[0]) < 2:
        return None
    measures, out = page["score"]["measures"], []
    for n, system in enumerate(systems):
        gap = float(np.mean([s[1] for s in system]))
        left, right = min(s[2] for s in system), max(s[3] for s in system)
        top, bottom = system[0][0], system[-1][0] + 4 * gap
        row = [i for i, m in enumerate(measures)
               if min(bottom, m["bottom"] * h) - max(top, m["top"] * h) > 0.5 * min(bottom - top, (m["bottom"] - m["top"]) * h)]
        row.sort(key=lambda i: measures[i]["left"])
        ink = _upright(image, system)
        start = left + (3.4 + abs(key) * 0.9 + (0 if n else 2)) * gap  # after the clef, the key and the first time signature
        read = [measures[i]["left"] * w for i in row if measures[i]["left"] * w < left + 9 * gap]
        if read:
            start = max(start - gap, min(read))
        ends = [x for x in (measures[i]["right"] * w for i in row)  # the reader's lines need less ink than new ones
                if x < w and ink[max(0, int(x - 0.8 * gap)): int(x + 0.8 * gap) + 1].max() >= 0.75]
        lines: list = []
        for x in sorted(x for x in ends + _peaks(ink, gap) if x > start + 1.5 * gap):
            if not lines or x - lines[-1] > 1.3 * gap:
                lines.append(x)
        if not lines:
            return None
        if right - lines[-1] > 5 * gap:  # the last line of the row is missing or cut off
            lines.append(right)
        out.append({"staves": [(s[0] / h, s[1] / h) for s in system], "lines": [start / w] + [x / w for x in lines], "row": row})
    return out


def _seen_right(system: dict, page: dict) -> bool:
    """Did the reader see the bars and staves of this system as they are?"""
    ends = [page["score"]["measures"][i]["right"] for i in system["row"]]
    counts = {n["staffCount"] for n in page["score"]["notes"] if n["measureIndex"] in system["row"]}
    return (len(ends) == len(system["lines"]) - 1 and all(abs(a - b) < 0.02 for a, b in zip(ends, system["lines"][1:]))
            and counts <= {len(system["staves"])})


def _sorted_into_bars(marks: list[dict], page: dict, layout: list[dict]) -> dict:
    """{(system, staff, bar): notes or rests}, each with "x", its place in that bar."""
    out: dict = {}
    for mark in marks:
        m = page["score"]["measures"][mark["measureIndex"]]
        x = m["left"] + mark["positionInMeasure"] * (m["right"] - m["left"])
        away, s, staff = min((abs(mark["pageY"] - (top + 2 * gap)) / gap, s, k)
                             for s, system in enumerate(layout) for k, (top, gap) in enumerate(system["staves"]))
        if mark["staffCount"] == len(layout[s]["staves"]):
            staff = mark["staffIndex"]
        lines = layout[s]["lines"]
        bar = next((j for j in range(len(lines) - 1) if x < lines[j + 1] - 0.002), None)
        if bar is not None and away <= 9:
            out.setdefault((s, staff, bar), []).append({**mark, "x": max(0.02, (x - lines[bar]) / (lines[bar + 1] - lines[bar]))})
    return out


def _misfit(bars: dict, rests: dict, length: float) -> float:
    """How badly these bars explain their notes: the solver's cost, summed over the notes."""
    total = 0.0
    for place, notes in bars.items():
        cols, found = _best(_columns(notes, "x", 0.03), rests.get(place, []), length)
        total += len(cols) * (found[2] if found else NO_FIT)
    return total


def _reader_is_right(s: int, system: dict, page: dict, notes: dict, rests: dict, length: float) -> bool:
    """Whether to keep the reader's bars of a system: also when the lines differ but its bars explain the notes as well."""
    if _seen_right(system, page):
        return True
    row, mine = set(system["row"]), defaultdict(list)
    for n in page["score"]["notes"]:
        if n["measureIndex"] in row:
            if n["staffCount"] != len(system["staves"]):
                return False
            mine[(n["measureIndex"], n["staffIndex"])].append({**n, "x": n["positionInMeasure"]})
    silent = defaultdict(list)
    for q in page["score"]["rests"]:
        silent[(q["measureIndex"], q["staffIndex"])].append(q["positionInMeasure"])
    if not mine:
        return False
    new = {k: v for k, v in notes.items() if k[0] == s}

    def shared(bars):
        return {frozenset((n["measureIndex"], n["staffIndex"], n["positionInMeasure"], n["staffStep"]) for n in some) for some in bars.values()}

    if shared(mine) == shared(new):  # the same notes in the same bars
        return True
    lost = sum(map(len, mine.values())) - sum(map(len, new.values()))
    theirs, ours = _misfit(mine, silent, length), _misfit(new, {k: [q["x"] for q in v] for k, v in rests.items()}, length)
    return theirs <= ours + REBUILD * sum(map(len, mine.values())) + NO_FIT * max(0, lost)


def _by_place(cols: list[dict], length: float) -> list[tuple[float, float]]:
    """Lengths from the distances alone, for a bar nothing else fits."""
    x0 = cols[0]["x"]
    starts = [min(length - 0.25, round((c["x"] - x0) / (1 - x0) * length * 4) / 4) for c in cols]
    for i in range(1, len(starts)):
        starts[i] = max(starts[i], starts[i - 1] + 0.125)
    ends = starts[1:] + [max(length, starts[-1] + 0.125)]
    return [(next(p for p in PIECES if p <= max(0.125, b - a) + 1e-6), 0.0) for a, b in zip(starts, ends)]


def _new_bar(notes: list[dict], rests: list[float], clef: int, key: int, time: tuple) -> ET.Element:
    divisions, beats, beat_type = time
    bar, length = ET.Element("measure"), beats * 4 / beat_type
    if not notes:
        bar.extend(_rests(length, divisions))
        return bar
    cols, found = _best(_columns(notes, "x", 0.03), rests, length)
    first, chosen = found[:2] if found else (0.0, _by_place(cols, length))
    altered, signs, timed, t = _altered(key), {}, [], first
    bar.extend(_rests(first, divisions))
    for col, (d, r) in zip(cols, chosen):
        used = set()
        for n in sorted(col["notes"], key=lambda n: n["staffStep"]):
            line, sign = clef + n["staffStep"], n["writtenAccidental"]
            if line in used or line < 0:
                continue
            if sign != 2:  # 2 = nothing printed; a printed sign holds until the bar ends
                signs[line] = sign
            alter = signs.get(line, altered.get(STEPS[line % 7], 0))
            note = ET.SubElement(bar, "note")
            if used:
                ET.SubElement(note, "chord")
            else:
                timed.append((t, d, note))
            used.add(line)
            pitch = ET.SubElement(note, "pitch")
            ET.SubElement(pitch, "step").text = STEPS[line % 7]
            if alter:
                ET.SubElement(pitch, "alter").text = str(alter)
            ET.SubElement(pitch, "octave").text = str(line // 7)
            ET.SubElement(note, "voice").text = "1"
            _put_length(note, d, divisions)
            if sign != 2:
                ET.SubElement(note, "accidental").text = {1: "sharp", -1: "flat", 0: "natural"}.get(sign, "natural")
            if n["stemDirection"]:
                ET.SubElement(note, "stem").text = "up" if n["stemDirection"] > 0 else "down"
        bar.extend(_rests(r, divisions))
        t += d + r
    _beam(timed, beats, beat_type)
    return bar


def _attributes(key: int, clef: int, time: tuple) -> ET.Element:
    e = ET.Element("attributes")
    ET.SubElement(e, "divisions").text = str(time[0])
    ET.SubElement(ET.SubElement(e, "key"), "fifths").text = str(key)
    t = ET.SubElement(e, "time")
    ET.SubElement(t, "beats").text = str(time[1])
    ET.SubElement(t, "beat-type").text = str(time[2])
    c = ET.SubElement(e, "clef")
    ET.SubElement(c, "sign").text = "F" if clef == BASS else "G"
    ET.SubElement(c, "line").text = "4" if clef == BASS else "2"
    if clef == TREBLE_8:
        ET.SubElement(c, "clef-octave-change").text = "-1"
    return e


def _one_staff(bar: ET.Element, staff: int) -> ET.Element:
    """One hand's notes of a bar that holds both."""
    out = ET.Element("measure", dict(bar.attrib))
    clock = start = written = 0

    def move_to(t):
        if t != written:
            step = ET.SubElement(out, "forward" if t > written else "backup")
            ET.SubElement(step, "duration").text = str(abs(t - written))

    for e in bar:
        if e.tag in ("backup", "forward"):
            clock += int(e.findtext("duration")) * (1 if e.tag == "forward" else -1)
            continue
        if e.tag == "note" and e.find("chord") is None:
            start, clock = clock, clock + int(e.findtext("duration") or 0)
        if e.tag not in ("attributes", "print") and int(e.findtext("staff") or 1) != staff:
            continue
        e = copy.deepcopy(e)
        for mark in e.findall("staff"):
            e.remove(mark)
        if e.tag == "attributes":
            for some in e.findall("staves") + e.findall("part-symbol") + [c for c in e.findall("clef") if int(c.get("number") or 1) != staff]:
                e.remove(some)
        elif e.tag == "note" and e.find("chord") is None:
            move_to(start)
            written = clock
        elif e.tag != "note":
            move_to(clock)
            written = clock
        out.append(e)
    return out


def _hands_apart(root: ET.Element) -> ET.Element | None:
    """A copy with each staff of a braced piano part as a part of its own, or None when there is no such part."""
    parts = root.findall("part")
    count = int(root.findtext("part/measure/attributes/staves") or 1)
    if len(parts) != 1 or count < 2:
        return None
    root = copy.deepcopy(root)
    part, part_list = root.find("part"), root.find("part-list")
    root.remove(part)
    for e in list(part_list):
        part_list.remove(e)
    for k in range(1, count + 1):
        ET.SubElement(ET.SubElement(part_list, "score-part", {"id": f"P{k}"}), "part-name").text = f"Staff {k} of {count}"
        ET.SubElement(root, "part", {"id": f"P{k}"}).extend(_one_staff(bar, k) for bar in part.findall("measure"))
    return root


def fix_bars(root: ET.Element, page: dict, image: np.ndarray, staves: list, key: int) -> dict | None:
    """Rebuilds the systems the reader split into the wrong bars or staves. Returns the page's new bars, if any changed."""
    layout = _layout(image, page, staves, key)
    if not layout:
        return None
    score, count = page["score"], len(layout[0]["staves"])
    covered = {i for s in layout for i in s["row"]}
    if any(n["measureIndex"] not in covered for n in score["notes"]):  # a staff I didn't find: rebuilding would lose it
        return None
    time = _time(root.find("part/measure"), (1, 4, 4))
    length = time[1] * 4 / time[2]
    notes, rests = _sorted_into_bars(score["notes"], page, layout), _sorted_into_bars(score["rests"], page, layout)
    right = [_reader_is_right(s, system, page, notes, rests, length) for s, system in enumerate(layout)]
    if all(right) and len(covered) == len(score["measures"]):
        return None
    parts, names = root.findall("part"), {p.get("id"): p.findtext("part-name") or "" for p in root.iter("score-part")}
    old = {}
    for k in range(count):
        for name in (f"Staff {k + 1} of {count}", f"Staff {k + 1}"):
            part = next((p for p in parts if names.get(p.get("id")) == name), None)
            if part is not None:
                old[k] = part.findall("measure")
                break
    if len(old) < count:
        right = [False] * len(layout)
    for s, system in enumerate(layout):  # [(number in the row, left, right)]
        if right[s]:
            system["bars"] = [(j, score["measures"][i]["left"], score["measures"][i]["right"]) for j, i in enumerate(system["row"])]
            continue
        bars = [(j, a, b) for j, (a, b) in enumerate(zip(system["lines"], system["lines"][1:]))]
        full = [j for j, _a, _b in bars if any((s, k, j) in marks for marks in (notes, rests) for k in range(count))]
        # nothing at all at either end of the row: the edge of the paper, not a bar
        system["bars"] = [bar for bar in bars if full and full[0] <= bar[0] <= full[-1]]
    seen: dict = defaultdict(Counter)
    for (_s, k, _bar), some in notes.items():
        seen[k].update(n["clefBottomDiatonic"] for n in some if n["clefBottomDiatonic"] > 0)
    clefs = [seen[k].most_common(1)[0][0] if seen[k] else BASS if k else TREBLE for k in range(count)]

    first_number = int(score.get("firstMeasureNumber") or 1)
    part_list = root.find("part-list")
    for e in list(part_list):
        part_list.remove(e)
    for part in parts:
        root.remove(part)
    for k in range(count):
        ET.SubElement(ET.SubElement(part_list, "score-part", {"id": f"P{k + 1}"}), "part-name").text = f"Staff {k + 1}"
        part = ET.SubElement(root, "part", {"id": f"P{k + 1}"})
        for s, system in enumerate(layout):
            for j, _left, _right in system["bars"]:
                if right[s]:
                    bar = copy.deepcopy(old[k][system["row"][j]])
                    for e in bar.findall("attributes"):
                        bar.remove(e)
                else:
                    bar = _new_bar(notes.get((s, k, j), []), [r["x"] for r in rests.get((s, k, j), [])], clefs[k], key, time)
                bar.set("number", str(first_number + len(part)))
                if not len(part):
                    bar.insert(0, _attributes(key, clefs[k], time))
                part.append(bar)
    measures = [{"left": a, "right": b, "top": s["staves"][0][0], "bottom": s["staves"][-1][0] + 4 * s["staves"][-1][1]}
                for s in layout for _j, a, b in s["bars"]]
    return {**page, "score": {**score, "measures": measures, "rests": [], "meterChanges": [],
                              "notes": [{"measureIndex": i, "staffCount": count} for i in range(len(measures))]}}


def fix(xml: str, page: dict, image: np.ndarray) -> tuple[str, dict]:
    """The corrected MusicXML, and `page` with the key and bars it has now."""
    root = ET.fromstring(xml.encode("utf-8"))
    staves = find_staves(image)
    key = page_key(image, staves)
    if key is not None:
        set_key(root, key)
        page = {**page, "score": {**page["score"], "keyChanges": [{"measureIndex": 0, "fifths": key}]}}
    apart = _hands_apart(root)  # used only if the bars turn out wrong: together, the hands are drawn with their brace
    work = root if apart is None else apart
    fix_rhythm(work, page)
    changed = fix_bars(work, page, image, staves, key) if key is not None else None
    if changed:
        root, page = work, changed
    return ET.tostring(root, encoding="utf-8", xml_declaration=True).decode("utf-8"), page
