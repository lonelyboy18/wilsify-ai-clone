"""
Unit tests for the Google Translate-Style Chord Sheet Translator Engine.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["GEMINI_API_KEY"] = ""

import pytest
from fastapi.testclient import TestClient

import main
from services import lyrics_translator, offline_translate


@pytest.fixture(autouse=True)
def own_cache(monkeypatch, tmp_path):
    """No online or offline model, and never the app's own cache file."""
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setattr(lyrics_translator, "CACHE_FILE", str(tmp_path / "cache.json"))


def fake_model(monkeypatch, answers):
    calls = []

    def translate(texts, source, target):
        calls.append((list(texts), source, target))
        return [answers.get(t, t) for t in texts]

    monkeypatch.setattr(offline_translate, "translate", translate)
    return calls


def test_language_detection():
    # English
    en_code, en_name = lyrics_translator.detect_language("Amazing grace how sweet the sound that saved a wretch like me")
    assert en_code == "en"
    assert en_name == "English"

    # Hindi (Devanagari)
    hi_code, hi_name = lyrics_translator.detect_language("अद्भुत अनुग्रह कितना मधुर यह स्वर जिसने मुझ जैसे को बचाया")
    assert hi_code == "hi"
    assert hi_name == "Hindi"

    # Konkani (Devanagari)
    kok_code, kok_name = lyrics_translator.detect_language("हांव तुजो मोग करतां भोव बरो आवाज आसा")
    assert kok_code == "kok"
    assert kok_name == "Konkani"

    # Konkani (Romi)
    kok_romi_code, kok_romi_name = lyrics_translator.detect_language("Hanv tuka mog sodanch kitem bori sobit kalliz")
    assert kok_romi_code == "kok"
    assert kok_romi_name == "Konkani"

    # Spanish
    es_code, es_name = lyrics_translator.detect_language("Gracia sublime qué dulce es el son con amor y corazón")
    assert es_code == "es"
    assert es_name == "Spanish"


def test_romanization_for_non_latin():
    hindi_text = "अद्भुत अनुग्रह"
    rom = lyrics_translator.romanize_devanagari(hindi_text)
    assert "adbhut" in rom.lower() or "anugrah" in rom.lower()

    hangul_text = "사랑해"
    rom_korean = lyrics_translator.romanize_hangul(hangul_text)
    assert len(rom_korean) > 0


def test_proportional_chord_and_timing_preservation():
    # Line: [G]Amazing [C]grace how [D]sweet the [G]sound
    line = {
        "id": "line-1",
        "text": "Amazing grace how sweet the sound",
        "startTime": 10.0,
        "endTime": 15.0,
        "chords": [
            {"chord": "G", "time": 10.0, "beatOffset": 0.0},
            {"chord": "C", "time": 11.2, "beatOffset": 1.0},
            {"chord": "D", "time": 13.0, "beatOffset": 2.5},
            {"chord": "G", "time": 14.5, "beatOffset": 3.5},
        ],
        "words": [
            {"word": "Amazing", "start": 10.0, "end": 10.8},
            {"word": "grace", "start": 11.0, "end": 11.8},
            {"word": "how", "start": 12.0, "end": 12.5},
            {"word": "sweet", "start": 12.8, "end": 13.5},
            {"word": "the", "start": 13.8, "end": 14.2},
            {"word": "sound", "start": 14.4, "end": 15.0},
        ],
    }

    # Test Hindi translation (offline fallback)
    hi_res = lyrics_translator.translate_chord_sheet([line], target_lang="hi", source_lang="auto")
    assert hi_res["detected_source_lang_code"] == "en"
    assert hi_res["target_lang_code"] == "hi"

    hi_line = hi_res["translated_lines"][0]
    assert len(hi_line["chords"]) == 4
    # All 4 chords preserved in identical sequence
    assert [c["chord"] for c in hi_line["chords"]] == ["G", "C", "D", "G"]
    # Timestamps are within the line's [10.0, 15.0] range
    for c in hi_line["chords"]:
        assert 10.0 <= c["time"] <= 15.0
    for w in hi_line["words"]:
        assert 10.0 <= w["start"] <= w["end"] <= 15.0
    # Romanized words are present for Hindi
    assert hi_line["romanized_text"] is not None
    assert len(hi_line["romanized_words"]) == len(hi_line["words"])

    # Test Spanish translation
    es_res = lyrics_translator.translate_chord_sheet([line], target_lang="es", source_lang="auto")
    assert es_res["target_lang_code"] == "es"
    es_line = es_res["translated_lines"][0]
    assert len(es_line["chords"]) == 4
    assert [c["chord"] for c in es_line["chords"]] == ["G", "C", "D", "G"]

    # Test Konkani translation
    kok_res = lyrics_translator.translate_chord_sheet([line], target_lang="kok", source_lang="auto")
    assert kok_res["target_lang_code"] == "kok"
    kok_line = kok_res["translated_lines"][0]
    assert len(kok_line["chords"]) == 4
    assert [c["chord"] for c in kok_line["chords"]] == ["G", "C", "D", "G"]


def test_api_translate_endpoint():
    client = TestClient(main.app)
    payload = {
        "lines": [
            {
                "id": "l-1",
                "text": "Amazing grace how sweet the sound",
                "startTime": 5.0,
                "endTime": 9.0,
                "chords": [
                    {"chord": "G", "time": 5.0},
                    {"chord": "C", "time": 6.5},
                    {"chord": "D", "time": 8.0},
                ],
            }
        ],
        "target_lang": "hi",
        "source_lang": "auto",
    }
    resp = client.post("/api/lyrics/translate", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["detected_source_lang_code"] == "en"
    assert data["target_lang_code"] == "hi"
    assert len(data["translated_lines"]) == 1
    t_line = data["translated_lines"][0]
    assert len(t_line["chords"]) == 3
    assert [c["chord"] for c in t_line["chords"]] == ["G", "C", "D"]


RIVER = [{"id": "1", "text": "The river is quiet tonight", "chords": [{"chord": "G"}, {"chord": "C"}], "startTime": 0, "endTime": 4}]


def test_without_gemini_the_offline_model_translates(monkeypatch):
    calls = fake_model(monkeypatch, {"The river is quiet tonight": "नदी आज रात शांत है"})
    out = lyrics_translator.translate_chord_sheet(RIVER, "hi", "en")
    line = out["translated_lines"][0]
    assert line["text"] == "नदी आज रात शांत है" and line["romanized_text"].startswith("nad")
    assert [c["chord"] for c in line["chords"]] == ["G", "C"]
    lyrics_translator.translate_chord_sheet(RIVER, "hi", "en")
    assert len(calls) == 1  # the second one came from the cache


@pytest.mark.parametrize("target", ["hi", "es", "kok"])
def test_english_is_never_returned_as_a_translation(target):
    with pytest.raises(lyrics_translator.TranslationUnavailable):
        lyrics_translator.translate_chord_sheet(RIVER, target, "en")
    assert lyrics_translator._load_cache() == {}


def test_half_translated_lines_are_refused():
    assert lyrics_translator._offline_translate_line("I love the night", "es") == ""
    assert lyrics_translator._offline_translate_line("Amazing grace, how sweet the sound", "es") == "Gracia sublime Qué dulce es el son"


def test_an_old_cache_entry_that_was_never_translated_is_ignored(monkeypatch):
    key = lyrics_translator._cache_key(RIVER, "en", "hi")
    lyrics_translator._save_cache({key: {"translated_lines": [{"id": "1", "text": "The river is quiet tonight"}]}})
    fake_model(monkeypatch, {"The river is quiet tonight": "नदी आज रात शांत है"})
    assert lyrics_translator.translate_chord_sheet(RIVER, "hi", "en")["translated_lines"][0]["text"] == "नदी आज रात शांत है"


def test_sounds_and_names_may_stay_the_same(monkeypatch):
    lines = [{"id": "1", "text": "Oh oh oh"}, {"id": "2", "text": "I am walking home"}]
    fake_model(monkeypatch, {"I am walking home": "Voy caminando a casa"})
    assert [l["text"] for l in lyrics_translator.translate_chord_sheet(lines, "es", "en")["translated_lines"]] == ["Oh oh oh", "Voy caminando a casa"]


def test_api_says_why_there_is_no_translation():
    r = TestClient(main.app).post("/api/lyrics/translate", json={"lines": RIVER, "target_lang": "kok", "source_lang": "en"})
    assert r.status_code == 503 and "Konkani" in r.json()["detail"]


def test_first_use_downloads_in_the_background(monkeypatch):
    pytest.importorskip("transformers")
    pytest.importorskip("sentencepiece")
    import threading

    started = threading.Event()
    monkeypatch.delenv("TESTING")
    monkeypatch.setattr(offline_translate, "_loaded", None)
    monkeypatch.setattr(offline_translate, "_download", None)
    monkeypatch.setattr(offline_translate, "_local_folder", lambda: None)
    monkeypatch.setattr(offline_translate, "_fetch", started.set)
    with pytest.raises(offline_translate.NotReady, match="few minutes"):
        offline_translate.translate(["hello there"], "en", "hi")
    assert started.wait(5)
