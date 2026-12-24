"""Preparing photos for the sheet reader, and what is read beside it (services/sheet_photo.py)."""
import os
import sys
import types
import xml.etree.ElementTree as ET

import numpy as np
import pytest

os.environ["TESTING"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
cv2 = pytest.importorskip("cv2")

from services import sheet_photo as sp  # noqa: E402


def staves(w=2000, h=1400, left=150, right=1850, bend=0.0):
    page = np.full((h, w), 255, np.uint8)
    xs = np.arange(left, right)
    for top in range(200, 1200, 220):
        for line in range(5):
            ys = (top + line * 16 + bend * np.sin((xs - left) / (right - left) * np.pi)).round().astype(int)
            for t in range(2):
                page[ys + t, xs] = 0
    return page


def test_clean_pages_are_left_alone(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), staves())
    assert not sp.prepare(str(tmp_path / "a.png"), str(tmp_path / "b.png"))


def test_bent_staff_lines_become_level():
    flat, moved = sp.straighten(staves(bend=30))
    assert 20 < moved < 45
    row = [np.where(flat[180:320, x] < 128)[0].min() for x in range(300, 1700, 100)]
    assert max(row) - min(row) <= 4


def test_the_neighbouring_page_is_cut_away():
    page = staves(right=1500)
    page[:, 1650:] = np.minimum(page[:, 1650:], staves(left=100, right=1900)[:, 200:550])
    left, right = sp.staff_columns(page)
    assert abs(left - 150) < 25 and abs(right - 1500) < 25


def test_small_transparent_and_broken_pictures(tmp_path):
    from PIL import Image

    page = Image.new("RGBA", (600, 800), (0, 0, 0, 0))
    page.paste((0, 0, 0, 255), (50, 400, 550, 403))
    page.save(tmp_path / "s.png")
    assert sp.prepare(str(tmp_path / "s.png"), str(tmp_path / "o.png"))
    out = cv2.imread(str(tmp_path / "o.png"), 0)
    assert out.shape[1] == sp.READING_WIDTH and out[20, 20] > 240


def page_of(bars, beams, per_bar, meters=()):
    notes = [{"measureIndex": b, "staffIndex": 0, "staffCount": 1, "beamCount": beams, "tupletDivisor": 1, "augmentationDots": 0,
              "positionInMeasure": (n + 0.5) / per_bar} for b in range(bars) for n in range(per_bar)]
    return {"score": {"notes": notes, "rests": [], "meterChanges": [{"measureIndex": 0, "numerator": a, "denominator": b} for a, b in meters]}}


@pytest.mark.parametrize("page,meter", [
    (page_of(12, 1, 3), "3/8"), (page_of(12, 2, 6), "3/8"), (page_of(12, 1, 4), "2/4"),
    (page_of(12, 1, 3, [(3, 4)]), "3/8"),         # the notes outweigh a misread 3/4
    (page_of(12, 1, 3, [(3, 8)]), None),          # already right
    (page_of(12, 1, 4, [(2, 4), (3, 4)]), None),  # the page changes time signature
    (page_of(12, 1, 6), None), (page_of(12, 1, 8), None), (page_of(4, 1, 3), None),
])
def test_time_signature_from_the_beamed_bars(page, meter):
    assert sp.guess_meter(page) == meter


def chords_for(texts, fifths=0, marks=None, monkeypatch=None):
    page = {"score": {"keyChanges": [{"measureIndex": 0, "fifths": fifths}], "notes": [],
                      "measures": [{"left": i / 4, "right": (i + 1) / 4, "top": 0.5, "bottom": 0.7} for i in range(4)]}}
    if marks is not None:
        monkeypatch.setattr(sp, "_marks", lambda _s, _p: marks)

    def ocr(_img):
        boxes = [[(40 + x * 2000, 60), (40 + x * 2000 + 30 * len(t), 60), (40 + x * 2000 + 30 * len(t), 100), (40 + x * 2000, 100)] for t, x in texts]
        return types.SimpleNamespace(txts=[t for t, _ in texts], boxes=boxes, scores=[0.99] * len(texts))

    return [(c["bar"], c["name"]) for c in sp.chord_symbols(np.full((1000, 1000), 255, np.uint8), page, ocr)]


def test_chord_names_go_to_their_bars():
    assert chords_for([("G", 0.01), ("D/F#", 0.26), ("Em7", 0.51), ("dolce", 0.6), ("C", 0.745)]) == [(0, "G"), (1, "D/F#"), (2, "Em7"), (3, "C")]


def test_a_sharp_read_as_junk_still_counts():
    pieces = [{"text": t, "x0": a, "x1": b, "y0": 0, "y1": h, "h": h} for t, a, b, h in (("C", 0, 76, 84), ("HO79ON", 83, 140, 157), ("m", 144, 227, 63), ("A", 523, 603, 77))]
    joined = sp._join(pieces)
    assert [p["text"] for p in joined] == ["Cm", "A"] and joined[0]["signed"]


def test_unread_sharps_and_flats_follow_the_key(monkeypatch):
    assert chords_for([("C", 0.01), ("m", 0.035)], 4, 3, monkeypatch) == [(0, "C#m")]
    assert chords_for([("B", 0.01), ("F", 0.26)], -2, 2, monkeypatch) == [(0, "Bb"), (1, "F")]
    assert chords_for([("Am", 0.01)], 0, 5, monkeypatch) == [(0, "Am")]


XML = """<score-partwise><part id="P1"><measure number="1"><attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<harmony><root><root-step>B</root-step></root><kind>major</kind></harmony><note/></measure><measure number="2"><note/></measure></part></score-partwise>"""


def test_chords_are_written_once_and_on_their_beat():
    c = {"root": "B", "sign": "b", "kind": "", "bass": "", "bass_sign": ""}
    out = ET.fromstring(sp.put_chords(XML, [{**c, "bar": 0, "at": 0.0}, {**c, "bar": 0, "at": 0.5, "root": "F", "sign": "", "bass": "A"}]))
    first = out.findall("part/measure")[0].findall("harmony")
    assert [h.findtext("root/root-step") for h in first] == ["B", "F"] and first[0].findtext("root/root-alter") == "-1"
    assert first[1].findtext("bass/bass-step") == "A" and first[1].findtext("offset") == "4"
    assert sp.put_chords(XML, []) == XML  # the reader's own chords stay when nothing better was found
    few = XML.replace("</part>", "<measure number='3'/>" * 20 + "</part>")
    assert sp.put_chords(few, [{**c, "bar": 5, "at": 0.0}]) == few  # a stray letter on a page without chords
