"""The genre test songs (ml_training/data/genre_test.py): labels that are what is played, nothing Wavo learned, and locked before scoring."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("numba")
from ml_training.data import genre_test as G, synth_dataset as S, theory as T  # noqa: E402

ALL = [G.setup(g, i) for g in G.GENRES for i in range(G.SONGS)]


def turns(chords):
    """A pattern in every rotation and without its key: C G Am F is the same as G Am F C and as D A Bm G."""
    bars = [tuple(T.parse(c) for c, _ in T.bars_of(b)) for b in chords]
    out = set()
    for i in range(len(bars)):
        seen = bars[i:] + bars[:i]
        home = seen[0][0][0]
        out.add(tuple(tuple(((r - home) % 12, q, (b - home) % 12) for r, q, b in bar) for bar in seen))
    return out


def test_every_label_is_what_is_played():
    for s in ALL:
        song = G.compose(dict(s))
        _, heard = G.play(dict(s), song)
        assert S.check_labels(song, heard, G.SECONDS) == [], G.name(s)
        ends = [c[1] for c in song["chords"]]
        assert all(b == pytest.approx(c[0]) for b, c in zip(ends, song["chords"][1:]))


def test_no_chord_pattern_is_one_wavo_learned():
    learned = {next(iter(sorted(turns(p)))) for p in T.ALL_MAJOR + T.ALL_MINOR}
    for style in S.STYLES.values():
        learned |= {next(iter(sorted(turns(p.split())))) for mode in ("maj", "min") for p in style[mode].split("|")}
    for genre in G.GENRES:
        for _, p in G.lines(genre):
            assert next(iter(sorted(turns(p)))) not in learned, (genre, p)


def test_keys_speeds_instruments_and_soundfonts_vary():
    for genre in G.GENRES:
        mine = [s for s in ALL if s["genre"] == genre]
        assert len(mine) == G.SONGS and {s["tonic"] for s in mine} == set(range(12))
        assert Counter(s["font"] for s in mine) == {0: G.SONGS / 2, 1: G.SONGS / 2}
        assert len(G.GENRES[genre]["band"]) >= 2 and len({s["bpm"] for s in mine}) == G.SONGS
    assert {s["meter"] for s in ALL if s["genre"] == "waltz_68"} == {"3/4", "6/8"}


def test_plenty_of_maj7_m7_sus_and_add9_in_every_genre():
    total = Counter()
    for genre in G.GENRES:
        time = Counter()
        for s in (s for s in ALL if s["genre"] == genre):
            for a, b, _, q, _ in G.compose(dict(s))["chords"]:
                time[q] += max(0, min(b, G.SECONDS) - a)
        assert sum(time[q] for q in G.COLOURS) > 0.25 * sum(time.values()), genre
        total += time
    assert all(total[q] > 120 for q in G.COLOURS), total  # seconds


def test_the_songs_are_locked_as_test_only():
    m = json.loads(G.MANIFEST and Path(G.MANIFEST).read_text(encoding="utf-8"))
    assert m["purpose"].startswith("TEST ONLY") and [s["song"] for s in m["songs"]] == [G.name(s) for s in ALL]
    assert all(re.fullmatch(r"[0-9a-f]{64}", s[k]) for s in m["songs"] for k in ("audio_sha256", "labels_sha256"))
    for s, locked in zip(ALL, m["songs"]):  # the recipe still makes the locked labels
        text = json.dumps({"purpose": G.PURPOSE, "song": G.name(s), "genre": s["genre"], "chords": G.labels(G.compose(dict(s)))})
        assert __import__("hashlib").sha256(text.encode()).hexdigest() == locked["labels_sha256"], G.name(s)
    licences = (ROOT / "ml_training/LICENSES.md").read_text(encoding="utf-8")
    assert all(f["sha256"] in licences for f in m["fonts"])


def test_a_changed_song_is_refused(tmp_path):
    (tmp_path / "x.flac").write_bytes(b"sound")
    (tmp_path / "x.json").write_text("{}")
    lock = tmp_path / "m.json"
    lock.write_text(json.dumps({"songs": [{"song": "x", "audio_sha256": G.sha(tmp_path / "x.flac"), "labels_sha256": G.sha(tmp_path / "x.json")}]}))
    assert G.verify(str(tmp_path), str(lock))
    (tmp_path / "x.flac").write_bytes(b"other sound")
    with pytest.raises(ValueError):
        G.verify(str(tmp_path), str(lock))


def test_nothing_that_trains_or_tunes_uses_them():
    for folder in ("ml_training", "backend/services", "backend/routes"):
        for p in (ROOT / folder).rglob("*.py"):
            if p.name != "genre_test.py" and "artifacts" not in p.parts:
                assert "genre_test" not in p.read_text(encoding="utf-8"), p
