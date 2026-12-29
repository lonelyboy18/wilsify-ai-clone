"""The limit under which a chord gets a "?": 0.50 in every engine and on the website, without changing which chords are found."""
import re
from pathlib import Path

from services import analysis_engine as v2


def test_the_limit_is_the_same_everywhere():
    assert v2.LOW_CONFIDENCE == 0.50
    root = Path(__file__).resolve().parents[2]
    site = (root / "frontend/src/lib/chordSync.ts").read_text(encoding="utf-8")
    assert float(re.search(r"DEFAULT_LOW_CONFIDENCE = ([\d.]+);", site)[1]) == v2.LOW_CONFIDENCE
    wavo = (root / "backend/services/wavo/engine.py").read_text(encoding="utf-8")
    assert '"lowConfidenceThreshold": v2.LOW_CONFIDENCE' in wavo


def test_chord_detection_keeps_its_own_limit():
    assert v2.WEAK_CHORD == 0.45
    assert v2.DecoderConfig().confidence_threshold == v2.WEAK_CHORD
