"""Correcting the sheet reader (services/sheet_repair.py), on pages drawn here."""
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

os.environ["TESTING"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
cv2 = pytest.importorskip("cv2")

from services import sheet_repair as sr  # noqa: E402

GAP, LEFT, RIGHT = 16, 100, 1900


def draw(systems=3, staves=2, fifths=0, lines=(700, 1100, 1500, 1899)):
    """A page of empty staves with a key signature and bar lines."""
    page = np.full((200 + systems * staves * 220, 2000), 255, np.uint8)
    signs = sr._draw_signs()
    tops = []
    for s in range(systems):
        row = [150 + (s * staves + k) * 200 + s * 60 for k in range(staves)]
        tops.append(row)
        for top in row:
            for i in range(5):
                page[top + i * GAP: top + i * GAP + 2, LEFT:RIGHT] = 0
            for n in range(abs(fifths)):
                sign = 1 if fifths > 0 else -1
                stamp = cv2.resize(signs[sign], None, fx=GAP / sr.UNIT, fy=GAP / sr.UNIT)
                y = int(top + ((sr.SHARP_AT if sign > 0 else sr.FLAT_AT)[n] - sr.SIGN_LINE[sign]) * GAP)
                x = int(LEFT + (3.0 + n) * GAP)
                area = page[y: y + stamp.shape[0], x: x + stamp.shape[1]]
                area[:] = np.minimum(area, 255 - np.clip(stamp * 1.2, 0, 255)).astype(np.uint8)
        for x in (LEFT, *lines):
            page[row[0]: row[-1] + 4 * GAP + 2, x: x + 3] = 0
    return page, tops


def note(bar, x, step=2, beams=1, staff=0, of=1, clef=30, **more):
    return {"measureIndex": bar, "positionInMeasure": x, "staffIndex": staff, "staffCount": of, "staffStep": step, "beamCount": beams,
            "augmentationDots": 0, "unbeamedDurationBeats": 0.0 if beams else 1.0, "writtenAccidental": 2, "clefBottomDiatonic": clef,
            "tupletDivisor": 1, "tiedFromPrevious": False, "stemDirection": 1, "pageY": 0.0, **more}


def score(bars, name="Staff 1", beats=3, kind=8, divisions=8, fifths=0):
    """bars: [[(step, alter, octave, duration)]], step None = a rest."""
    body = ""
    for i, bar in enumerate(bars):
        body += f"<measure number='{i + 1}'>"
        if not i:
            body += (f"<attributes><divisions>{divisions}</divisions><key><fifths>{fifths}</fifths></key>"
                     f"<time><beats>{beats}</beats><beat-type>{kind}</beat-type></time></attributes>")
        for step, alter, octave, duration in bar:
            what = f"<pitch><step>{step}</step>{f'<alter>{alter}</alter>' if alter else ''}<octave>{octave}</octave></pitch>" if step else "<rest/>"
            body += f"<note>{what}<duration>{duration}</duration><voice>1</voice><type>eighth</type></note>"
        body += "</measure>"
    return ET.fromstring(f"<score-partwise><part-list><score-part id='P1'><part-name>{name}</part-name></score-part></part-list>"
                         f"<part id='P1'>{body}</part></score-partwise>")


def heard(bar, divisions=8):
    """[(start, length)] of the notes in a bar."""
    t, out = 0, []
    for e in bar.findall("note"):
        d = int(e.findtext("duration"))
        if e.find("rest") is None:
            out.append((t / divisions, d / divisions))
        t += d
    return out


def test_staves_are_found_with_their_size():
    page, tops = draw()
    found = sr.find_staves(page)
    drawn = [t for row in tops for t in row]
    assert len(found) == len(drawn) and all(abs(staff[0] - t) <= 2 for staff, t in zip(found, drawn))
    assert all(abs(gap - GAP) < 0.5 and abs(left - LEFT) < 20 and abs(right - RIGHT) < 40 for _y, gap, left, right in found)


@pytest.mark.parametrize("fifths", [-5, -2, -1, 0, 1, 3, 6])
def test_the_key_is_read_from_the_staves(fifths):
    page, _ = draw(fifths=fifths)
    assert sr.page_key(page, sr.find_staves(page)) == fifths


def test_no_key_when_staves_are_few_or_disagree(monkeypatch):
    page, _ = draw(systems=1, fifths=2)
    staves = sr.find_staves(page)
    assert sr.page_key(page, staves) is None
    keys = iter([1, 1, 1, 1, 2, 2])  # the key changes further down
    monkeypatch.setattr(sr, "_staff_key", lambda *_a: next(keys))
    assert sr.page_key(page, staves * 3) is None


def test_notes_follow_the_new_key_unless_they_have_a_sign():
    root = score([[("F", 0, 4, 4), ("C", 1, 5, 4), ("F", 0, 5, 4)]])
    sharp = root.findall(".//note")[1]
    ET.SubElement(sharp, "accidental").text = "sharp"
    sr.set_key(root, 1)
    assert [n.findtext("pitch/alter") for n in root.iter("note")] == ["1", "1", "1"]
    assert root.findtext(".//fifths") == "1"
    sr.set_key(root, 0)
    assert [n.findtext("pitch/alter") for n in root.iter("note")] == [None, "1", None]


def test_a_misread_beam_and_its_made_up_rest_are_put_right():
    # three even eighths, the middle one read as a sixteenth with a rest at the end
    root = score([[("G", 0, 4, 4), ("G", 0, 4, 2), ("G", 0, 4, 4), (None, 0, 0, 2)]])
    page = {"score": {"notes": [note(0, 0.16), note(0, 0.46, beams=2), note(0, 0.76)], "rests": []}}
    sr.fix_rhythm(root, page)
    bar = root.find("part/measure")
    assert heard(bar) == [(0, 0.5), (0.5, 0.5), (1.0, 0.5)]
    assert [n.findtext("beam") for n in bar.findall("note")] == ["begin", "continue", "end"]


def test_a_bar_that_fits_is_left_alone():
    root = score([[("G", 0, 4, 4), ("G", 0, 4, 4), ("G", 0, 4, 4)]])
    before = ET.tostring(root)
    sr.fix_rhythm(root, {"score": {"notes": [note(0, 0.16), note(0, 0.46), note(0, 0.76)], "rests": []}})
    assert ET.tostring(root) == before


def test_solve_fills_the_bar_or_says_it_cannot():
    cols = [{"x": x, "length": 0.5, "sure": 0.8, "rest": False, "before": False} for x in (0.1, 0.4, 0.7)]
    first, chosen, _cost = sr.solve(cols, 1.5)
    assert first + sum(d + r for d, r in chosen) == 1.5
    many = [{**cols[0], "x": 0.05 * i + 0.05} for i in range(12)]
    assert sr.solve(many, 1.5) is None  # twelve notes, room for six


def piano(tops, page, split_at=None):
    """The reader's JSON for a piano page of even eighths; `split_at`: it saw an extra bar line there in the first row."""
    h, w = page.shape
    measures, notes = [], []
    for s, row in enumerate(tops):
        edges = [300, 700, 1100, 1500, 1899]
        played = [a + (b - a) * f for a, b in zip(edges, edges[1:]) for f in (0.16, 0.46, 0.76)]
        if split_at and not s:
            edges = sorted(edges + [split_at])
        for a, b in zip(edges, edges[1:]):
            measures.append({"left": a / w, "right": b / w, "top": row[0] / h, "bottom": (row[-1] + 4 * GAP) / h})
            for k, top in enumerate(row):
                notes += [note(len(measures) - 1, (x - a) / (b - a), staff=k, of=2, clef=18 if k else 30, pageY=(top + 2 * GAP) / h)
                          for x in played if a <= x < b]
    return {"score": {"measures": measures, "notes": notes, "rests": []}}


def piano_score(bars):
    root = score([[("G", 0, 4, 4)] * 3] * bars, name="Staff 1 of 2")
    root.find("part-list").append(ET.fromstring("<score-part id='P2'><part-name>Staff 2 of 2</part-name></score-part>"))
    second = ET.fromstring(ET.tostring(root.find("part")))
    second.set("id", "P2")
    root.append(second)
    return root


def test_a_bar_split_in_two_is_joined_again():
    page, tops = draw()
    reading = piano(tops, page, split_at=930)
    root = piano_score(13)
    now = sr.fix_bars(root, reading, page, sr.find_staves(page), 0)
    assert now and len(now["score"]["measures"]) == 12
    for part in root.findall("part"):
        bars = part.findall("measure")
        assert [b.get("number") for b in bars] == [str(n) for n in range(1, 13)]
        assert heard(bars[1]) == [(0, 0.5), (0.5, 0.5), (1.0, 0.5)]


def test_a_page_read_right_keeps_its_bars():
    page, tops = draw()
    assert sr.fix_bars(piano_score(12), piano(tops, page), page, sr.find_staves(page), 0) is None
    extra, _ = draw(lines=(700, 900, 1100, 1500, 1899))  # a line the notes speak against
    root = piano_score(12)
    sr.fix_bars(root, piano(tops, page), extra, sr.find_staves(extra), 0)
    assert len(root.find("part").findall("measure")) == 12


def braced(bars):
    """Both hands in one part, as the reader writes a page it is sure is for piano."""
    one = "".join("<note><pitch><step>{}</step><octave>{}</octave></pitch><duration>4</duration><voice>{}</voice><type>eighth</type>"
                  "<staff>{}</staff></note>".format(*hand) * 3 + end for hand, end in ((("G", 4, 1, 1), "<backup><duration>12</duration></backup>"), (("B", 2, 2, 2), "")))
    root = score([[]] * bars, name="")
    for bar in root.iter("measure"):
        bar.extend(ET.fromstring(f"<m>{one}</m>"))
    ET.SubElement(root.find("part/measure/attributes"), "staves").text = "2"
    return ET.tostring(root, encoding="unicode")


def test_both_hands_in_one_part():
    page, tops = draw()
    same, _ = sr.fix(braced(12), piano(tops, page), page)
    assert same.count("<part ") == 1 and "<staves>2</staves>" in same  # nothing wrong with its bars: untouched
    joined, now = sr.fix(braced(13), piano(tops, page, split_at=930), page)
    parts = ET.fromstring(joined.encode()).findall("part")
    assert [len(p.findall("measure")) for p in parts] == [12, 12] and len(now["score"]["measures"]) == 12
    assert "<staff>" not in joined and "<backup>" not in joined
    assert {n.findtext("pitch/octave") for n in parts[1].findall("measure")[7].iter("note")} == {"2"}


def test_music_on_a_staff_that_was_not_found_is_never_dropped():
    page, tops = draw()
    reading = piano(tops, page, split_at=930)
    assert sr.fix_bars(piano_score(13), reading, page, sr.find_staves(page)[2:], 0) is None


def test_empty_and_odd_pages_do_not_crash():
    blank = np.full((400, 600), 255, np.uint8)
    root = score([[("G", 0, 4, 12)]])
    out, _page = sr.fix(ET.tostring(root, encoding="unicode"), {"score": {"notes": [], "rests": [], "measures": []}}, blank)
    assert "<note" in out
    sr.find_staves(np.full((60, 60), 255, np.uint8))
