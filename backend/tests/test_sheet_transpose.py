"""Transposing a sheet moves a chord's bass note by the same amount as the chord."""

import os
import sys
import xml.etree.ElementTree as ET

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services import sheet_generation as sg  # noqa: E402

CASES = [("G/B", 2, "A/C#"), ("D/F#", -2, "C/E"), ("C/Bb", 2, "D/C"), ("Eb/Bb", 1, "E/B")]
KINDS = ["piano", "guitar", "score"]
PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def sheet(kind, chord, key="C Major"):
    note = {"start": 0, "end": 4, "midi": 62}
    model = {"title": "x", "bpm": 100, "beatsPerBar": 4, "key": key, "notes": [note], "chords": [{"start": 0, "end": 4, "name": chord}]}
    if kind == "guitar":
        return {**model, "instrument": "guitar"}
    if kind == "score":
        return {**model, "instrument": "score", "notes": [], "parts": [{"engine": "piano", "name": "Piano", "notes": [note]}]}
    return model


def pc(name):
    return (PC[name[0]] + name.count("#") - name[1:].count("b")) % 12


def chord_on(xml):
    """(root, bass) pitch classes of the first chord drawn, whether the bass is a <bass> tag or in the chord's text."""
    h = ET.fromstring(xml[xml.index("<score-partwise"):]).find(".//harmony")
    text = h.find("kind").get("text") or ""
    alter = lambda part: int(float(h.findtext(f"{part}/{part}-alter") or 0))  # noqa: E731
    root = (PC[h.findtext("root/root-step")] + alter("root")) % 12
    if h.find("bass") is not None:
        return root, (PC[h.findtext("bass/bass-step")] + alter("bass")) % 12
    return root, pc(text.split("/")[1]) if "/" in text else root


@pytest.mark.parametrize("name, semitones, moved", CASES)
def test_the_bass_moves_with_the_chord(name, semitones, moved):
    assert sg._transposed(sheet("piano", name), semitones)["chords"][0]["name"] == moved


@pytest.mark.parametrize("name, moved", [("F#m7b5/A", "G#m7b5/B"), ("Cadd9/G", "Dadd9/A"), ("Am7", "Bm7"), ("N.C.", "N.C.")])
def test_chord_type_is_kept(name, moved):
    assert sg._transposed(sheet("piano", name), 2)["chords"][0]["name"] == moved


@pytest.mark.parametrize("name", ["G/B", "Eb/Bb", "C/Bb", "Bbm7", "N.C."])
def test_zero_changes_nothing(name):
    model = sheet("piano", name, "Eb Major")
    assert sg._transposed(model, 0) == model


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name, semitones, moved", CASES)
def test_every_sheet_type_draws_the_moved_bass(kind, name, semitones, moved):
    """This MusicXML is also what the sheet's MusicXML, PDF and MIDI downloads are made from."""
    root, bass = moved.split("/")
    assert chord_on(sg.render(sheet(kind, name), "block", semitones)) == (pc(root), pc(bass))


@pytest.mark.parametrize("kind", KINDS)
def test_every_sheet_type_is_unchanged_by_zero(kind):
    assert chord_on(sg.render(sheet(kind, "Eb/Bb"), "block", 0)) == (3, 10)


@pytest.mark.parametrize("name, semitones, moved", CASES)
def test_the_left_hand_plays_the_moved_bass(name, semitones, moved):
    """The notes the MIDI download plays: the lowest left-hand note is the bass."""
    xml = sg.render(sheet("piano", name), "block", semitones)
    left = [n for n in ET.fromstring(xml[xml.index("<score-partwise"):]).iter("note") if n.findtext("staff") == "2" and n.find("pitch") is not None]
    midi = [12 * (int(n.findtext("pitch/octave")) + 1) + PC[n.findtext("pitch/step")] + int(float(n.findtext("pitch/alter") or 0)) for n in left]
    assert min(midi) % 12 == pc(moved.split("/")[1])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name, semitones, moved", CASES)
def test_a_downloaded_sheet_opened_again_moves_its_bass_too(kind, name, semitones, moved):
    root, bass = moved.split("/")
    assert chord_on(sg.transpose_musicxml(sg.render(sheet(kind, name), "none"), semitones)) == (pc(root), pc(bass))


def test_the_bass_is_spelled_with_flats_in_a_flat_key():
    xml = sg.render(sheet("piano", "G/D", "G Major"), "none", 1)  # Ab major: Ab/Eb, not Ab/D#
    h = ET.fromstring(xml[xml.index("<score-partwise"):]).find(".//harmony")
    assert (h.findtext("root/root-step"), h.findtext("root/root-alter"), h.find("kind").get("text")) == ("A", "-1", "/Eb")


@pytest.mark.parametrize("name", ["C/E#", "B#m/G#", "C/A#"])
def test_unusual_spellings_still_draw_in_a_flat_key(name):
    assert chord_on(sg.render(sheet("piano", name, "F Major"), "none")) == (pc(name.split("/")[0].rstrip("m")), pc(name.split("/")[1]))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name, semitones, text", [("G/B", 2, "/C#"), ("D7/F#", -2, "7/E"), ("Am7/G", 0, "m7/G")])
def test_the_bass_is_in_the_text_the_app_shows(kind, name, semitones, text):
    """alphaTab (screen, PDF) shows only the chord's text and ignores <bass>; other apps would show both, so there is no <bass>."""
    xml = sg.render(sheet(kind, name), "none", semitones)
    h = ET.fromstring(xml[xml.index("<score-partwise"):]).find(".//harmony")
    assert h.find("kind").get("text") == text and h.find("bass") is None
