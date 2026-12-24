"""
Getting a photo of a page ready for the sheet reader, and reading what the reader misses.

    prepare(image, out)          even light, flat staff lines, the neighbouring page cut away
    guess_meter(page)            the time signature from the beamed bars, when none could be read
    chord_symbols(...)           chord names above the staves, with the bar each belongs to
    put_chords(xml, chords)      writes them into the MusicXML

`page` is one page of Score Reader's JSON. Clean scans and screenshots pass through `prepare` unchanged.
"""
import logging
import re
import xml.etree.ElementTree as ET
from collections import Counter

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SMALL_WIDTH = 1500    # smaller pictures are enlarged
READING_WIDTH = 2080  # the reader works at about this width
MAX_WIDTH = 2600
WHITE_PAPER = 225     # darker paper than this somewhere on the page = a photo
BENT_PX = 4.0


# ── the picture ────────────────────────────────────────────────────────────


def _load(path: str) -> np.ndarray:
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):  # see-through paper is white, not black
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        return np.asarray(im.convert("L"))


def _paper(page: np.ndarray) -> np.ndarray:
    """The page's light without its ink."""
    return cv2.medianBlur(cv2.dilate(page, np.ones((25, 25), np.uint8)), 51)


def straighten(page: np.ndarray, strips: int = 48, rows: int = 16) -> tuple[np.ndarray, float]:
    """
    Bends curved or tilted staff lines back to horizontal, by following how the lines move from one upright strip to
    the next. Returns the page and the largest move in pixels.
    """
    h, w = page.shape
    ink = 255.0 - cv2.GaussianBlur(page, (0, 0), 1.0)
    long_strokes = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 80), 1))  # staff lines, not notes
    ink = cv2.morphologyEx(ink.astype(np.float32), cv2.MORPH_OPEN, long_strokes)
    edges = np.linspace(0, w, strips + 1).astype(int)
    profile = np.stack([ink[:, a:b].mean(1) for a, b in zip(edges, edges[1:])]).astype(np.float32)
    reach, half = max(4, w // 260), h // rows  # reach stays under half a staff space, so lines can't be mixed up
    step, weight = np.zeros((strips, rows)), np.zeros((strips, rows))
    for i in range(1, strips):
        for j, y in enumerate(np.linspace(0, h - 1, rows)):
            a, b = max(reach, int(y - half)), min(h - reach, int(y + half))
            u = profile[i - 1, a:b] - profile[i - 1, a:b].mean()
            fit = []
            for d in range(-reach, reach + 1):
                v = profile[i, a + d: b + d]
                v = v - v.mean()
                fit.append(float((u * v).sum() / (np.sqrt((u * u).sum() * (v * v).sum()) + 1e-6)))
            n = int(np.argmax(fit))
            if fit[n] <= 0.5 or u.std() <= 1.5:
                continue
            move = float(n - reach)
            if 0 < n < 2 * reach:
                left, mid, right = fit[n - 1: n + 2]
                move += 0.5 * (left - right) / (left - 2 * mid + right - 1e-9)
            step[i, j], weight[i, j] = move, fit[n] * u.std()

    def smooth(z):
        return cv2.GaussianBlur(z.astype(np.float32), (0, 0), sigmaX=1.6, sigmaY=2.0)

    moved = np.cumsum(smooth(step * weight) / (smooth(weight) + 1e-3), axis=0)
    moved -= moved[strips // 2]
    field = cv2.resize(moved.T.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(page, xx, yy + field, cv2.INTER_CUBIC, borderValue=255), float(np.abs(moved).max())


def staff_columns(page: np.ndarray) -> tuple[int, int]:
    """(left, right) of the page's own staves: the widest stretch of columns that many long level lines cross."""
    w = page.shape[1]
    dark = (page < 200).astype(np.uint8) * 255
    lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (w // 20, 1)))
    crossed = np.convolve((lines > 0).sum(0).astype(float), np.ones(9) / 9, "same")
    inside = crossed > max(1.0, 0.35 * np.percentile(crossed, 90))
    runs, start, last = [], None, 0
    for x in range(w + 1):
        if x < w and inside[x]:
            start = x if start is None else start
            last = x
        elif start is not None and (x == w or x - last > w * 0.012):
            runs.append((start, last))
            start = None
    return max(runs, key=lambda r: r[1] - r[0]) if runs else (0, w)


def prepare(image_path: str, out_path: str) -> bool:
    """Writes a page that is easier to read and returns True, or returns False when the picture is fine as it is."""
    page = _load(image_path)
    width = page.shape[1]
    small = width < SMALL_WIDTH
    if small or width > MAX_WIDTH:
        scale = READING_WIDTH / width
        page = cv2.resize(page, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if small else cv2.INTER_AREA)
    paper = _paper(page)
    photo = float(np.percentile(paper, 5)) < WHITE_PAPER
    if photo or small:
        page = cv2.normalize(255 - cv2.absdiff(page, paper), None, 0, 255, cv2.NORM_MINMAX)
    flat, moved = straighten(page)
    if moved > BENT_PX:
        page = flat
    if photo:
        left, right = staff_columns(page)
        w = page.shape[1]
        if 0.5 * w < right - left < 0.92 * w:
            page = page[:, max(0, left - w // 50): right + w // 50]
    if not (small or width > MAX_WIDTH or photo or moved > BENT_PX):
        return False
    return bool(cv2.imwrite(out_path, page))


# ── the time signature ─────────────────────────────────────────────────────


def guess_meter(page: dict) -> str | None:
    """
    "3/8" or "2/4" when most fully beamed bars add up to it but the reader has another time signature, or none: it easily
    misreads a small printed 3/8 as 3/4. Bars of three quarters could be 3/4 or 6/8, so those are left alone.
    """
    score = page["score"]
    bars: dict = {}
    for n in score["notes"]:
        bars.setdefault((n["measureIndex"], n["staffIndex"], n["staffCount"]), []).append(n)
    with_rests = {(r["measureIndex"], r["staffIndex"], r["staffCount"]) for r in score.get("rests", [])}
    lengths: Counter = Counter()
    for bar, notes in bars.items():
        if bar in with_rests or any(not n["beamCount"] or n["tupletDivisor"] > 1 for n in notes):
            continue
        at: dict = {}
        for n in notes:  # a chord counts once
            x, value = round(n["positionInMeasure"], 2), 2.0 ** -n["beamCount"] * (1.5 if n["augmentationDots"] else 1)
            at[x] = min(value, at.get(x, value))
        lengths[sum(at.values())] += 1
    # only whole bar lengths compete: 1.25 is a 3/8 bar with one missed note, not a time signature
    ranked = sorted(((lengths[v], v) for v in (1.5, 2.0, 3.0, 4.0)), reverse=True)
    (most, length), (second, _) = ranked[:2]
    if most < 8 or most < 3 * second or most < 0.25 * sum(lengths.values()):
        return None
    meter = {1.5: "3/8", 2.0: "2/4"}.get(length)
    read = [f"{m['numerator']}/{m['denominator']}" for m in score.get("meterChanges", [])]
    # a page that changes time signature isn't one of these
    return None if len(set(read)) > 1 or meter in read else meter


def annotations(page: dict, meter: str) -> list[dict]:
    """The reader's own text for a second pass, with the right time signature."""
    top, bottom = meter.split("/")
    words = (page["score"].get("clockContextSource") or {}).get("partWords") or []
    return [{"words": [{"text": w["text"], **{k: w["bounds"][k] for k in ("left", "top", "right", "bottom")}} for w in words],
             "meters": [{"measureIndex": 0, "numerator": int(top), "denominator": int(bottom)}]}]


# ── chord names ────────────────────────────────────────────────────────────

CHORD = re.compile(r"^([A-G])([#b♯♭]?)(maj7|M7|min7|m7b5|m7|m9|min|m6|m|7sus4|7|9|13|11|6|dim7|dim|aug|sus2|sus4|sus|add9)?(?:/([A-G])([#b♯♭]?))?$")
KINDS = {"": "major", "m": "minor", "min": "minor", "7": "dominant", "maj7": "major-seventh", "M7": "major-seventh", "m7": "minor-seventh",
         "min7": "minor-seventh", "m7b5": "half-diminished", "dim": "diminished", "dim7": "diminished-seventh", "aug": "augmented",
         "sus2": "suspended-second", "sus4": "suspended-fourth", "sus": "suspended-fourth", "6": "major-sixth", "m6": "minor-sixth",
         "9": "dominant-ninth", "m9": "minor-ninth", "11": "dominant-11th", "13": "dominant-13th", "7sus4": "suspended-fourth", "add9": "major"}
SHARPS, FLATS = "FCGDAEB", "BEADGCF"


def _join(pieces: list[dict]) -> list[dict]:
    """ "C" + "m" -> "Cm": a printed sharp or flat can split a name in two, or come out as a tall narrow box of junk."""
    out: list[dict] = []
    for p in sorted(pieces, key=lambda p: p["x0"]):
        last = out[-1] if out else None
        if last and p["x1"] - p["x0"] < 0.5 * p["h"] and len(p["text"]) > 2 and p["x0"] - last["x1"] < 0.5 * last["h"]:
            last.update(x1=p["x1"], signed=True)
        elif last and p["x0"] - last["x1"] < 1.5 * last["h"] and re.fullmatch(r"(m|min|maj)?(7|9|6|11|13)?|dim7?|sus[24]?|add9", p["text"]):
            last.update(text=last["text"] + p["text"], x1=p["x1"])
        else:
            out.append(dict(p))
    return out


def _marks(strip: np.ndarray, p: dict) -> int:
    """How many separate ink marks the printed name has."""
    a, b = int(max(0, p["x0"] - 2)), int(p["x1"] + 0.55 * p["h"])
    box = (strip[int(max(0, p["y0"] - 3)): int(p["y1"] + 3), a:b] < 140).astype(np.uint8)
    if not box.size:
        return 0
    _n, _labels, stats, _c = cv2.connectedComponentsWithStats(box, connectivity=8)
    return sum(1 for s in stats[1:] if s[cv2.CC_STAT_HEIGHT] > 0.3 * p["h"] and s[cv2.CC_STAT_AREA] > 0.02 * p["h"] ** 2)


def _accidental(letter: str, fifths: int) -> str:
    """The sharp or flat this key gives `letter`, or "": only then is an unread mark after it taken as one."""
    if letter in SHARPS[:max(0, fifths)]:
        return "#"
    if letter in FLATS[:max(0, -fifths)]:
        return "b"
    return ""


def chord_symbols(image: np.ndarray, page: dict, ocr) -> list[dict]:
    """[{"bar", "at" (0-1 within the bar), "name"}] for the chord names printed above each system."""
    h, w = image.shape
    fifths = next((k["fifths"] for k in page["score"].get("keyChanges", [])), page.get("initialKeyFifths") or 0)
    systems: dict = {}
    for i, m in enumerate(page["score"]["measures"]):
        systems.setdefault(round(m["top"], 3), []).append((i, m))
    found = []
    for top, bars in sorted(systems.items()):
        tall = (max(m["bottom"] for _, m in bars) - top) * h / max(1, _staves(page, bars[0][0]))
        strip = image[int(max(0, top * h - tall)): int(top * h + 0.25 * tall)]
        if min(strip.shape) < 8:
            continue
        pad, zoom = 40, 2.0
        strip = cv2.resize(strip, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        strip = cv2.copyMakeBorder(strip, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        read = ocr(cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR))
        pieces = []
        for text, box, sure in zip(read.txts or (), read.boxes if read.boxes is not None else (), read.scores or ()):
            if sure < 0.5:
                continue
            xs, ys = [q[0] for q in box], [q[1] for q in box]
            pieces.append({"text": text.replace(" ", ""), "x0": min(xs), "x1": max(xs), "y0": min(ys), "y1": max(ys), "h": max(ys) - min(ys)})
        names = [p for p in _join(pieces) if CHORD.match(p["text"])]
        size = float(np.median([p["h"] for p in names])) if names else 0
        for p in names:
            if p["h"] < 0.7 * size:  # part of a clef or a note, not a name
                continue
            m = CHORD.match(p["text"])
            letter, sign, kind, bass, bass_sign = (g or "" for g in m.groups())
            if not sign and not bass and (p.get("signed") or _marks(strip, p) > len(p["text"])):
                sign = _accidental(letter, fifths)
            x = (p["x0"] - pad) / zoom / w
            # a name sits at the start of its bar, but a tilted photo can push it over the bar line
            bar, box = min(bars, key=lambda b: 0 if b[1]["left"] <= x < b[1]["right"] - 0.12 * (b[1]["right"] - b[1]["left"]) else
                           min(abs(x - b[1]["left"]), abs(x - b[1]["right"]) + 1))
            at = min(1.0, max(0.0, (x - box["left"]) / max(1e-6, box["right"] - box["left"])))
            found.append({"bar": bar, "at": at, "root": letter, "sign": {"♯": "#", "♭": "b"}.get(sign, sign), "kind": kind,
                          "bass": bass, "bass_sign": {"♯": "#", "♭": "b"}.get(bass_sign, bass_sign)})
    for f in found:
        f["name"] = f["root"] + f["sign"] + f["kind"] + (f"/{f['bass']}{f['bass_sign']}" if f["bass"] else "")
    return sorted(found, key=lambda f: (f["bar"], f["at"]))


def _staves(page: dict, bar: int) -> int:
    return next((n["staffCount"] for n in page["score"]["notes"] if n["measureIndex"] == bar), 1)


def put_chords(xml: str, chords: list[dict]) -> str:
    """Replaces the chord names in the first part, unless the reader itself found more of them."""
    root = ET.fromstring(xml.encode("utf-8"))
    part = root.find("part")
    bars = part.findall("measure") if part is not None else []
    old = [(bar, h) for bar in bars for h in bar.findall("harmony")]
    # one or two letters on a page without chord names are fingerings or dynamics
    if not chords or len(chords) < max(len(old), len(bars) / 8):
        return xml
    for bar, h in old:
        bar.remove(h)
    divisions, beats, beat_type = 1, 4, 4
    for i, bar in enumerate(bars):
        divisions = int(bar.findtext("attributes/divisions") or divisions)
        beats, beat_type = int(bar.findtext("attributes/time/beats") or beats), int(bar.findtext("attributes/time/beat-type") or beat_type)
        here = [c for c in chords if c["bar"] == i]
        first = next((k for k, el in enumerate(bar) if el.tag in ("note", "backup", "forward")), len(bar))
        for n, c in enumerate(here):
            harmony = ET.Element("harmony")
            r = ET.SubElement(harmony, "root")
            ET.SubElement(r, "root-step").text = c["root"]
            if c["sign"]:
                ET.SubElement(r, "root-alter").text = "1" if c["sign"] == "#" else "-1"
            ET.SubElement(harmony, "kind", {"text": c["kind"]}).text = KINDS[c["kind"]]
            if c["bass"]:
                b = ET.SubElement(harmony, "bass")
                ET.SubElement(b, "bass-step").text = c["bass"]
                if c["bass_sign"]:
                    ET.SubElement(b, "bass-alter").text = "1" if c["bass_sign"] == "#" else "-1"
            beat = min(beats - 1, round(c["at"] * beats)) if len(here) > 1 or c["at"] > 0.4 else 0
            if beat and n:
                ET.SubElement(harmony, "offset").text = str(int(beat * divisions * 4 / beat_type))
            bar.insert(first + n, harmony)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True).decode("utf-8")
