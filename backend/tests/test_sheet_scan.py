"""/api/sheet/scan: picture of printed music -> MusicXML. The recogniser itself is faked; only the endpoint's rules are tested."""

import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["GEMINI_API_KEY"] = ""

import main  # noqa: E402
from main import app  # noqa: E402
from services import sheet_scan  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


@pytest.fixture()
def client():
    main._request_times.clear()
    with TestClient(app) as c:
        yield c


def test_scan_returns_musicxml(client, monkeypatch):
    monkeypatch.setattr(sheet_scan, "scan", lambda path: "<score-partwise><note/></score-partwise>")
    r = client.post("/api/sheet/scan?sync=true", files={"file": ("My Page.png", PNG, "image/png")})
    assert r.status_code == 200
    assert r.json() == {"title": "My Page", "musicxml": "<score-partwise><note/></score-partwise>"}


def test_scan_async_job_and_progress(client, monkeypatch):
    import time
    monkeypatch.setattr(sheet_scan, "scan", lambda path: "<score-partwise><note/></score-partwise>")
    r = client.post("/api/sheet/scan", files={"file": ("My Page.png", PNG, "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert "job_id" in body and body["status"] == "processing"
    jid = body["job_id"]

    for _ in range(50):
        time.sleep(0.05)
        p = client.get(f"/api/sheet/progress/{jid}").json()
        if p.get("status") == "completed":
            break
    assert p.get("status") == "completed"
    assert p.get("result") == {"title": "My Page", "musicxml": "<score-partwise><note/></score-partwise>"}


def test_scan_rejects_non_images(client):
    assert client.post("/api/sheet/scan", files={"file": ("song.mp3", PNG, "audio/mpeg")}).status_code == 400
    assert client.post("/api/sheet/scan", files={"file": ("fake.png", b"not a picture at all", "image/png")}).status_code == 400
    assert client.post("/api/sheet/scan", files={"file": ("empty.png", b"", "image/png")}).status_code == 400


def test_scan_reports_unreadable_pages_and_missing_install(client, monkeypatch):
    def unreadable(path):
        raise sheet_scan.SheetScanError("Couldn't find any notes in that picture.")

    monkeypatch.setattr(sheet_scan, "scan", unreadable)
    r = client.post("/api/sheet/scan?sync=true", files={"file": ("p.jpg", b"\xff\xd8\xff" + b"\x00" * 32, "image/jpeg")})
    assert r.status_code == 400 and "notes" in r.json()["detail"]

    def missing(path):
        raise ImportError("score-reader is not installed")

    monkeypatch.setattr(sheet_scan, "scan", missing)
    r = client.post("/api/sheet/scan?sync=true", files={"file": ("p.png", PNG, "image/png")})
    assert r.status_code == 503 and "isn't installed" in r.json()["detail"]


def test_audio_endpoint_makes_mp3(client):
    import struct

    pcm = b"\x00\x00" * 4410
    wav = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 44100, 88200, 2, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm
    r = client.post("/api/sheet/audio", files={"file": ("sheet.wav", wav, "audio/wav")})
    if r.status_code == 503:
        pytest.skip("ffmpeg not installed")
    assert r.status_code == 200 and r.headers["content-type"] == "audio/mpeg"
    assert r.content[:3] == b"ID3" or r.content[0] == 0xFF
    assert client.post("/api/sheet/audio", files={"file": ("x.wav", b"not a wav file at all", "audio/wav")}).status_code == 400


PAGE = "<score-partwise version='4.0'><part-list><score-part id='P1'><part-name>x</part-name></score-part></part-list><part id='P1'>{}</part></score-partwise>"


@pytest.fixture()
def reader(monkeypatch, tmp_path):
    """Stands in for the score-reader program. Set `reader.xml` (None = it fails)."""
    import types

    state = types.SimpleNamespace(xml=None)
    monkeypatch.setattr(sheet_scan, "reader_command", lambda: "score-reader")
    monkeypatch.setattr(sheet_scan, "extract_sheet_text", lambda _p: {"title": "My Song", "chords": [{"name": "Am"}], "parts": []})

    def run(command, **_kw):
        if state.xml is not None:
            with open(command[command.index("--musicxml") + 1], "w", encoding="utf-8") as f:
                f.write(state.xml)
        return types.SimpleNamespace(returncode=0 if state.xml is not None else 1, stdout="", stderr="no staves")

    monkeypatch.setattr(sheet_scan.subprocess, "run", run)
    photo = tmp_path / "page.png"
    photo.write_bytes(PNG)
    state.photo = str(photo)
    return state


def test_scan_keeps_the_readers_parts_and_chords(reader):
    bars = "".join(f"<measure number='{n}'><note><rest/></note></measure>" for n in range(1, 41))  # 40 bars, one part
    reader.xml = PAGE.format(bars)
    out = sheet_scan.scan(reader.photo)
    assert out.count("<part ") == 1 and out.count("<measure") == 40  # a long solo is not cut into five parts
    assert "My Song" in out and "<harmony" not in out  # chord symbols come from the reader, on their own beats


def test_scan_explains_a_page_without_music(reader):
    with pytest.raises(sheet_scan.SheetScanError, match="Couldn't find any music"):
        sheet_scan.scan(reader.photo)
    reader.xml = PAGE.format("<measure number='1'/>")
    with pytest.raises(sheet_scan.SheetScanError, match="Couldn't find any notes"):
        sheet_scan.scan(reader.photo)


def test_scan_without_the_reader_says_not_installed(monkeypatch):
    monkeypatch.setenv("SHEET_READER_CMD", "no-such-program-here")
    with pytest.raises(ImportError):
        sheet_scan.scan("page.png")


def test_a_second_pass_uses_the_time_signature_the_notes_show(reader, monkeypatch):
    seen = []

    def read_page(_reader, _image, _work, meter="", notes=None):
        seen.append((meter, notes))
        return PAGE.format("<measure number='1'><note><rest/></note></measure>"), {"score": {}}

    monkeypatch.setattr(sheet_scan, "_read_page", read_page)
    monkeypatch.setattr(sheet_scan, "_add_chords", lambda xml, _page, _image: xml)
    monkeypatch.setattr(sheet_scan.sheet_photo, "guess_meter", lambda _page: "3/8")
    assert "<note" in sheet_scan.scan(reader.photo)
    assert [m for m, _ in seen] == ["", "3/8"]
    assert seen[1][1][0]["meters"] == [{"measureIndex": 0, "numerator": 3, "denominator": 8}]


def test_a_failed_correction_keeps_what_the_reader_found(reader, monkeypatch):
    def broken(*_a):
        raise ValueError("odd page")

    found = PAGE.format("<measure number='1'><note><rest/></note></measure>")
    monkeypatch.setattr(sheet_scan, "_read_page", lambda *_a, **_k: (found, {"score": {}}))
    monkeypatch.setattr(sheet_scan, "_add_chords", lambda xml, _page, _image: xml)
    monkeypatch.setattr(sheet_scan.sheet_photo, "guess_meter", lambda _page: None)
    monkeypatch.setattr(sheet_scan.sheet_repair, "fix", broken)
    assert "<note" in sheet_scan.scan(reader.photo)
    monkeypatch.setattr(sheet_scan.sheet_repair, "fix", lambda xml, page, _image: (xml.replace("<rest/>", "<rest/><!-- ok -->").replace("number='1'", "number='9'"), page))
    assert 'number="9"' in sheet_scan.scan(reader.photo)  # and a good one is used
