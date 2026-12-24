"""
COMMERCIAL_SAFE_MODE=1 must stop every non-commercial model before it is imported or downloaded, and leave the rest
of the app working. The real libraries are replaced by traps that fail the test if anything touches them.
"""
import os
import re
import sys
import types

import numpy as np
import pytest

os.environ["TESTING"] = "1"
BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)

from services import analysis_engine, instrument_engines, license_guard, lyrics_transcribe, stem_separation  # noqa: E402
from services.guitar_tab import isolate_guitar  # noqa: E402
from services.pipeline import audio_intelligence, demucs_stage, errors, health  # noqa: E402
from services.pipeline.chords import btc_adapter, lv_chordia_adapter  # noqa: E402
from services.pipeline.config import load_config  # noqa: E402
from services.pipeline.errors import PipelineError  # noqa: E402
from services.pipeline.rhythm import allin1_adapter  # noqa: E402
from services.pipeline.timeline import default_btc_provider  # noqa: E402

SR = stem_separation.SAMPLE_RATE


@pytest.fixture
def touched(monkeypatch):
    """Names of forbidden things that were loaded. Must stay empty."""
    seen = []

    def trap(name):
        def fail(*_args, **_kwargs):
            seen.append(name)
            raise AssertionError(f"{name} was loaded in commercial safe mode")
        return fail

    demucs, api = types.ModuleType("demucs"), types.ModuleType("demucs.api")
    api.Separator = trap("demucs")
    transformers = types.ModuleType("transformers")
    transformers.AutoModel = types.SimpleNamespace(from_pretrained=trap("btc"))
    transformers.pipeline = trap("transformers whisper")
    lv = types.ModuleType("lv_chordia")
    lv.chord_recognition = trap("lv_chordia")
    for name, module in {"demucs": demucs, "demucs.api": api, "transformers": transformers, "lv_chordia": lv}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(allin1_adapter.subprocess, "Popen", trap("allin1"))
    monkeypatch.setattr(stem_separation, "_separators", {})
    monkeypatch.setattr(btc_adapter, "_models", {})
    monkeypatch.setattr(lyrics_transcribe, "_asr", None)
    return seen


@pytest.fixture
def safe(monkeypatch, touched):
    monkeypatch.setenv("COMMERCIAL_SAFE_MODE", "1")
    return touched


def tone(seconds=2.0, channels=2):
    t = np.arange(int(seconds * SR)) / SR
    return np.tile((0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), (channels, 1))


# ── the switch ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value,app_env,expected", [
    ("1", None, True), ("true", None, True), ("0", None, False), ("off", "production", False),
    (None, None, False), (None, "production", True), (None, "development", False), ("yess", None, True), (" ", "prod", True),
])
def test_when_safe_mode_is_on(monkeypatch, value, app_env, expected):
    for name, v in (("COMMERCIAL_SAFE_MODE", value), ("APP_ENV", app_env), ("ENVIRONMENT", None)):
        monkeypatch.delenv(name, raising=False) if v is None else monkeypatch.setenv(name, v)
    assert license_guard.safe_mode() is expected


def test_a_misspelled_model_is_an_error_not_a_pass(safe):
    with pytest.raises(KeyError):
        license_guard.require("htdemux")


# ── blocked loaders ────────────────────────────────────────────────────────

def test_demucs_is_blocked_everywhere(safe):
    for call in (lambda: stem_separation.load_model(), lambda: stem_separation.separate(tone()),
                 lambda: stem_separation.separate(tone(), model=stem_separation.MODEL_6),
                 lambda: stem_separation.start_job("abc", ["vocals"], "wav")):
        with pytest.raises(stem_separation.StemError, match="commercial safe mode"):
            call()
    with pytest.raises(PipelineError) as e:
        demucs_stage.separate_stems("missing.wav", "out", device="cpu")
    assert e.value.code == errors.MODEL_BLOCKED and safe == []


def test_an_already_loaded_separator_is_blocked_too(safe, monkeypatch):
    monkeypatch.setattr(stem_separation, "_separators", {("htdemucs", "cpu"): object()})
    with pytest.raises(stem_separation.StemsBlocked):
        stem_separation.separate(tone())


def test_chord_and_rhythm_models_are_blocked(safe):
    quiet = dict(timeout_seconds=5, heartbeat=lambda _pct: None)
    for call in (lambda: btc_adapter._load_model("cpu"), lambda: btc_adapter.analyze("x.wav", device="cpu", **quiet),
                 lambda: lv_chordia_adapter.analyze("x.wav", **quiet),
                 lambda: allin1_adapter.analyze("x.wav", "w", command=f"{sys.executable} -", **quiet)):
        with pytest.raises(PipelineError) as e:
            call()
        assert e.value.code == errors.MODEL_BLOCKED and "commercial safe mode" in e.value.message
    assert "blocked" in lv_chordia_adapter.unavailable_reason()
    assert default_btc_provider() is None
    assert safe == []


def test_health_says_blocked(safe):
    cfg = load_config()
    for status in (health.check_demucs(), health.check_btc(), health.check_lv_chordia(), health.check_allin1(cfg)):
        assert status["status"] == health.UNAVAILABLE and "commercial safe mode" in status["detail"]
    assert safe == []


def test_photo_scanning_works_in_safe_mode(safe, monkeypatch, tmp_path):
    """Its reader is Apache-2.0; homr (AGPL-3.0) is gone."""
    main = pytest.importorskip("main")
    monkeypatch.setattr(main.sheet_scan, "scan", lambda *_a, **_k: "<score-partwise><note/></score-partwise>")
    photo = tmp_path / "page.png"
    photo.write_bytes(b"x")
    main._run_sheet_scan_job("job-safe", str(photo), "page")
    assert main._sheet_progress["job-safe"]["status"] == "completed"


def test_stems_api_answers_clearly(safe):
    from fastapi.testclient import TestClient

    import main

    with TestClient(main.app) as client:
        r = client.post("/api/stems/separate", json={"upload_id": "abc", "stems": ["vocals"], "format": "wav"})
        assert r.status_code == 503 and "commercial safe mode" in r.json()["detail"]
        r = client.post("/api/stems/analyze", files={"file": ("a.wav", b"RIFF0000WAVE", "audio/wav")})
        assert r.status_code == 503


# ── what still works ───────────────────────────────────────────────────────

def test_analysis_goes_to_v2_or_onnx_never_the_pipeline(safe, monkeypatch):
    monkeypatch.setenv("ANALYSIS_ENGINE", "pipeline")
    assert load_config().analysis_engine == "v2"
    y = tone(4.0)[0]
    result = analysis_engine.analyze_from_array(y, SR)
    assert result["chordTimeline"] and safe == []


def test_guitar_and_instrument_parts_fall_back_to_the_mix(safe):
    mix = tone()
    assert np.allclose(isolate_guitar(mix), mix.mean(axis=0))
    assert instrument_engines.route_sources("auto", {}, mix)
    assert safe == []


class FakeWhisper:
    loaded = []

    def __init__(self, size, **_kwargs):
        self.loaded.append(size)

    def transcribe(self, _audio, **_kwargs):
        word = types.SimpleNamespace(word=" hello", start=0.2, end=0.7, probability=0.9)
        return [types.SimpleNamespace(text=" hello", words=[word])], types.SimpleNamespace(language="en")


@pytest.mark.parametrize("asked,used", [("base", "base"), ("someone/their-own-whisper", "small")])
def test_lyrics_use_faster_whisper_on_the_mix(safe, monkeypatch, asked, used):
    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = FakeWhisper
    FakeWhisper.loaded = []
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    monkeypatch.setattr(audio_intelligence, "_model", None)
    monkeypatch.setenv("LYRICS_FW_MODEL", asked)
    monkeypatch.setattr(stem_separation, "decode_stereo", lambda _path: tone())
    result = lyrics_transcribe.transcribe_file("song.wav")
    assert result["words"] == 1 and result["model"] == "faster-whisper" and result["lines"]
    assert FakeWhisper.loaded == [used] and safe == []
    with pytest.raises(lyrics_transcribe.LyricsError):
        lyrics_transcribe._load_asr()


def test_with_safe_mode_off_the_models_are_reached(touched, monkeypatch):
    """The traps work, and development keeps its features."""
    monkeypatch.setenv("COMMERCIAL_SAFE_MODE", "0")
    with pytest.raises(AssertionError):
        stem_separation.load_model()
    with pytest.raises(PipelineError):  # the adapter wraps the trap's error
        btc_adapter._load_model("cpu")
    assert touched == ["demucs", "btc"]


# ── nothing slips in around the guard ──────────────────────────────────────

LOADERS = {
    r"\bdemucs\.(api|pretrained|hf)\b|\bimport demucs\b": {"services/stem_separation.py"},
    r"^\s*(from|import) lv_chordia\b": {"services/pipeline/chords/lv_chordia_adapter.py"},
    r"puar-playground": {"services/pipeline/chords/btc_adapter.py", "services/license_guard.py"},
    r"^\s*(from|import) allin1\b": {"services/pipeline/rhythm/allin1_runner.py"},
    r"^\s*(from|import) (homr|madmom)\b": set(),
}


def test_blocked_models_are_only_loaded_where_the_guard_is():
    for folder, _dirs, files in os.walk(BACKEND):
        rel = os.path.relpath(folder, BACKEND).replace("\\", "/")
        if rel.split("/")[0] in ("venv", ".venv", "tests", "evaluation") or "__pycache__" in rel:
            continue
        for name in (f for f in files if f.endswith(".py")):
            path = name if rel == "." else f"{rel}/{name}"
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                code = "\n".join(line for line in f.read().splitlines() if not line.lstrip().startswith("#"))
            code = re.sub(r'"""[\s\S]*?"""', "", code)
            for pattern, allowed in LOADERS.items():
                if re.search(pattern, code, re.MULTILINE):
                    assert path in allowed, f"{path} loads a blocked model outside the guard ({pattern})"


def test_requirements_do_not_install_agpl_or_blocked_packages():
    with open(os.path.join(BACKEND, "requirements.txt"), encoding="utf-8") as f:
        names = {re.split(r"[<>=\[;~! ]", line.strip(), maxsplit=1)[0].lower() for line in f if line.strip() and not line.startswith("#")}
    assert not names & {"homr", "madmom", "allin1", "lv-chordia", "lv_chordia", "essentia", "aubio"}


def test_onnx_engine_needs_no_blocked_package():
    folder = os.path.join(BACKEND, "services", "onnx_v1")
    for name in os.listdir(folder):
        if name.endswith(".py"):
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                assert not re.search(r"^\s*(from|import)\s+(demucs|torch|homr|madmom|lv_chordia|allin1|transformers)", f.read(), re.MULTILINE)
