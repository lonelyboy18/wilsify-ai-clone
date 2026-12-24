"""
Offline accuracy of the AI Tutor: 30 questions with known answers, then the verifier that every
answer (built-in, cached or Gemini) passes through.

Chord facts are checked against the small table below, written by hand, not against the tutor's own theory code.
"""
import json
import os
import re
import sys
import time

import pytest

os.environ["TESTING"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services import ai_tutor as at  # noqa: E402
from services.ai_tutor import ChordVoicing, ProgressionOption, TutorResponse  # noqa: E402

OPEN_STRINGS = [40, 45, 50, 55, 59, 64]
PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
FORMULA = {"": {0, 4, 7}, "m": {0, 3, 7}, "7": {0, 4, 7, 10}, "maj7": {0, 4, 7, 11}, "m7": {0, 3, 7, 10}, "dim7": {0, 3, 6, 9},
           "dim": {0, 3, 6}, "sus4": {0, 5, 7}, "sus2": {0, 2, 7}, "add9": {0, 2, 4, 7}, "m7b5": {0, 3, 6, 10}, "aug": {0, 4, 8}}


def pc(note):
    return (PC[note[0]] + note.count("#") - note[1:].count("b")) % 12


def assert_voicing_is_right(c):
    m = re.fullmatch(r"([A-G][#b]?)([^/]*)(?:/([A-G][#b]?))?", c.name)
    assert m, c.name
    root, bass = pc(m[1]), pc(m[3] or m[1])
    tones = {(root + i) % 12 for i in FORMULA[m[2]]}
    sounding = [o + f for o, f in zip(OPEN_STRINGS, c.frets) if f >= 0]
    assert len(c.frets) == len(c.fingers) == 6, c.name
    assert c.midi_notes == sounding, f"{c.name}: sound does not match the diagram"
    assert {n % 12 for n in sounding} <= tones | {bass}, f"{c.name} has a wrong note"
    third = {(root + i) % 12 for i in FORMULA[m[2]] if i in (2, 3, 4, 5)}
    assert third & {n % 12 for n in sounding}, f"{c.name} is missing its third or sus note"
    assert sounding[0] % 12 == bass, f"{c.name} has the wrong bass note"
    fretted = [f for f in c.frets if f > 0]
    assert not fretted or max(fretted) - min(fretted) <= 4, f"{c.name} can't be reached"
    for fret, finger in zip(c.frets, c.fingers):
        assert finger == {-1: "x", 0: "o"}.get(fret, finger) and (fret <= 0 or finger in "1234"), c.name


SONG = {  # shaped like the v2 / onnx_v1 result
    "title": "Test Song", "key": "G Major", "bpm": 74.0, "timeSignature": "4/4",
    "chordTimeline": [{"chord": c, "start": i * 3.2, "end": (i + 1) * 3.2} for i, c in enumerate(["G", "D/F#", "Em", "C"] * 4 + ["Am", "D"])],
}
SHEET = {"title": "Sheet", "key": "A Major", "bpm": 120, "chords": ["A", "F#m", "D", "E"]}  # what the Sheet page sends

# (question, context, text that must be in the answer, chords that must be in the widget)
QUESTIONS = [
    # beginner chords
    ("How do I play an A major chord?", None, ["x 0 2 2 2 0"], ["A"]),
    ("how to play em", None, ["0 2 2 0 0 0"], ["Em"]),
    ("Show me the Cadd9 chord", None, ["C, E, G, D"], ["Cadd9"]),
    ("What notes are in C#7?", None, ["C#, E#, G#, B"], ["C#7"]),
    ("What notes are in the chord Ebm?", None, ["Eb, Gb, Bb"], ["Ebm"]),
    # barre, capo, transposing
    ("How do I play F#m?", None, ["2 4 4 2 2 2", "barre"], ["F#m"]),
    ("How do I play a Bb barre chord?", None, ["x 1 3 3 3 1"], ["Bb"]),
    ("Capo 2 playing G shapes, what key is it?", None, ["A major"], []),
    ("Where do I put the capo to play in Eb major with easy shapes?", None, ["Capo 1", "D shapes", "Capo 3", "C shapes"], []),
    ("Transpose G D Em C up 2 semitones", None, ["A", "E", "F#m", "D"], ["A", "E", "F#m", "D"]),
    ("Transpose C G Am F to Eb", None, ["Eb", "Bb", "Cm", "Ab"], ["Eb", "Bb", "Cm", "Ab"]),
    # passing chords and slash walkdowns
    ("Passing chord from G to Em", None, ["G (43) -> F# (42) -> E (40)"], ["G", "D/F#", "Em"]),
    ("In guitar to go A to F#m in between I want to put a chord", None, ["A (45) -> G# (44) -> F# (42)"], ["A", "E/G#", "F#m"]),
    ("What passing chord goes between C and Am?", None, ["C (48) -> B (47) -> A (45)"], ["C", "G/B", "Am"]),
    ("What passing chords can I use between D and F#m?", None, ["C#7"], ["D", "C#7", "F#m"]),
    ("Passing chord from Bb to Gm", None, ["F/A", "D7"], ["Bb", "F/A", "Gm"]),
    ("Give me a chord between C and Dm", None, ["C#dim7", "A7"], ["C", "C#dim7", "Dm"]),
    # scales, modes, relative keys, function
    ("What is the relative minor of Eb major?", None, ["C minor"], []),
    ("relative major of F# minor", None, ["A major"], []),
    ("What are the notes in the D dorian scale?", None, ["D, E, F, G, A, B, C"], []),
    ("Which chords are in the key of A major?", None, ["A", "Bm", "C#m", "D", "E", "F#m", "G#dim"], ["A", "D", "E"]),
    ("What is a secondary dominant?", {"key": "C Major"}, ["V7/vi", "E7"], ["E7", "Am"]),
    # strumming
    ("Give me a worship strumming pattern", None, ["D", "DU", "UDU"], []),
    ("How do I strum in 6/8?", None, ["1 2 3 4 5 6"], []),
    # this song
    ("What key is this song in?", SONG, ["G major", "E minor"], []),
    ("What chords are in this song and what is their function?", SONG, ["G", "I", "D/F#", "V", "Em", "vi", "IV"], ["G", "D/F#", "Em", "C"]),
    ("What chord is at 0:07?", SONG, ["Em"], ["Em"]),
    ("How should I strum this song?", SONG, ["74 BPM", "4/4"], []),
    ("Which scale can I solo with over this song?", SHEET, ["A major pentatonic", "A, B, C#, E, F#"], []),
    # off topic
    ("Tell me about black holes", None, ["Music"], None),
]


@pytest.mark.parametrize("question,context,expected,chords", QUESTIONS, ids=[q[0] for q in QUESTIONS])
def test_offline_question(question, context, expected, chords):
    res = at.ask_music_tutor(question, context)
    TutorResponse.model_validate(res.model_dump())
    if chords is None:
        assert res.is_music_related is False and not res.options and res.difficulty_level == "Off-Topic"
        return
    assert res.is_music_related is True and res.difficulty_level in ("Beginner", "Intermediate", "Advanced")
    assert len(res.follow_up_suggestions) == 3
    for text in expected:
        assert re.search(rf"(?<![A-Za-z#]){re.escape(text)}(?![A-Za-z#])", res.answer_markdown), f"{text!r} not in:\n{res.answer_markdown}"
    shown = [[c.name for c in o.chords] for o in res.options]
    for option in res.options:
        for c in option.chords:
            assert_voicing_is_right(c)
    if chords:
        assert res.has_widget and any(all(c in names for c in chords) for names in shown), shown
    assert res.has_widget == bool(res.options)


def test_there_are_thirty_questions():
    assert len(QUESTIONS) == 30


def test_offline_answers_are_fast():
    for q, ctx, *_ in QUESTIONS:
        at.ask_music_tutor(q, ctx)  # warm the shape cache
    started = time.perf_counter()
    for q, ctx, *_ in QUESTIONS:
        at.ask_music_tutor(q, ctx)
    assert (time.perf_counter() - started) / len(QUESTIONS) < 0.02


# ── words that are not chords ──────────────────────────────────────────────

@pytest.mark.parametrize("question", ["What is a chord?", "Explain the chord progression in general", "I am a beginner, where do I start with chords?"])
def test_ordinary_words_are_not_read_as_chords(question):
    res = at.ask_music_tutor(question)
    assert not any(o.id in ("opt_a", "opt_e", "opt_am") for o in res.options)


# ── the verifier ───────────────────────────────────────────────────────────

def voicing(name, frets, midi, fingers=None):
    return ChordVoicing(name=name, frets=frets, fingers=fingers or ["1"] * 6, midi_notes=midi)


@pytest.mark.parametrize("bad", [
    voicing("F#m", [2, 4, 4, 3, 2, 2], [42, 49, 54, 58, 61, 66]),      # major third
    voicing("G/B", [3, 2, 0, 0, 3, 3], [43, 47, 50, 55, 62, 67]),      # wrong bass
    voicing("Cmaj7", [-1, 3, 2, 0, 0], [48, 52, 55, 59]),              # five strings
    voicing("A", [-1, 0, 14, 2, 2, 0], [45, 64, 57, 61, 64]),          # impossible stretch
    voicing("Eb", [0, 0, 0, 0, 0, 0], []),
    voicing("Bbm7b5", [99, -7, 0, 0, 0, 0], [1, 2, 3]),
    voicing("D7", [-1, -1, 0, -1, -1, -1], [50]),                      # one note
])
def test_wrong_voicings_are_replaced(bad):
    fixed, problems = at.validate_voicing_and_notes(bad)
    assert problems and fixed.name == bad.name
    assert_voicing_is_right(fixed)


def test_a_right_but_unusual_voicing_is_left_alone():
    good = voicing("Am", [5, 7, 7, 5, 5, 5], [45, 52, 57, 60, 64, 69], ["1", "3", "4", "1", "1", "1"])
    fixed, problems = at.validate_voicing_and_notes(good)
    assert not problems and fixed == good


def test_unknown_chord_names_cannot_be_shown():
    assert at.validate_voicing_and_notes(voicing("Hmaj", [0] * 6, []))[0] is None


def test_every_common_chord_has_a_correct_playable_shape():
    for root in ("C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B"):
        for quality in FORMULA:
            fixed, _ = at.validate_voicing_and_notes(voicing(root + quality, [], []))
            assert fixed is not None, root + quality
            assert_voicing_is_right(fixed)


def test_every_inversion_has_a_correct_shape():
    for name in ("C/E", "C/G", "G/B", "G/D", "D/F#", "D/A", "E/G#", "E/B", "A/C#", "A/E", "F/A", "F/C", "Bb/D", "Eb/G", "Ab/C", "B/D#",
                 "F#/A#", "Am/G", "Am/C", "Em/G", "Em/D", "Dm/F", "Bm/A", "C/D", "F/G"):
        fixed, _ = at.validate_voicing_and_notes(voicing(name, [], []))
        assert fixed is not None, name
        assert_voicing_is_right(fixed)


def test_built_in_data_needs_no_correction():
    stored = [c for d in at.COMMON_PASSING_CHORDS.values() for o in d["options"] for c in o.chords]
    for c in stored:
        assert at.validate_voicing_and_notes(c)[1] == [], c.name


BAD_GEMINI = TutorResponse(
    is_music_related=True, difficulty_level="Intermediate", has_widget=True, widget_title="Walkdown",
    answer_markdown="Play **E/G#** (`4 x 2 4 5 x`) and then F#m as `244322`. The notes in C#7 are C#, F, Ab, B. F#m (F# - A# - C#) is home.",
    options=[ProgressionOption(
        id="o", label="E/G#", vibe="Pop", theory_why="Bass walks down.", bass_movement="A (45) -> G (43) -> F# (42)",
        chords=[voicing("A", [0, 0, 2, 2, 2, 0], [40, 45, 52, 57, 61, 64]), voicing("E/Ab", [4, -1, 2, 4, 5, -1], [44, 52, 59, 64]),
                voicing("Gbm", [2, 4, 4, 3, 2, 2], [42])])],
)


@pytest.fixture
def gemini(monkeypatch, tmp_path):
    state = {"answer": BAD_GEMINI.model_copy(deep=True), "seen": []}

    def fake(question, context=None, history=None):
        state["seen"].append(context)
        return state["answer"].model_copy(deep=True)

    monkeypatch.setattr(at, "_query_gemini", fake)
    monkeypatch.setattr(at, "TUTOR_CACHE", at.TutorResponseCache(str(tmp_path / "c.json")))
    monkeypatch.setattr(at, "TUTOR_QUOTA", at.TutorQuota(daily_limit=50, ip_limit=50))
    return state


def test_gemini_mistakes_are_corrected_before_the_user_sees_them(gemini):
    res, meta = at.answer_with_budget("Suggest a smooth walkdown with inversions", {"key": "A Major"}, client_id="client-aaaa1111")
    assert meta["source"] == "gemini"
    a, passing, target = res.options[0].chords
    assert [a.name, passing.name, target.name] == ["A", "E/G#", "F#m"]  # spelled for A major
    for c in (a, passing, target):
        assert_voicing_is_right(c)
    assert res.options[0].bass_movement == "A (45) -> G# (44) -> F# (42)"
    text = res.answer_markdown
    assert "4 x 2 4 5 x" in text and "244222" in text and "244322" not in text
    assert "C#, E#, G#, B" in text and "F# - A - C#" in text


def test_ask_music_tutor_is_verified_too(gemini):
    for c in at.ask_music_tutor("Suggest a smooth walkdown with inversions").options[0].chords:
        assert_voicing_is_right(c)


def test_widget_is_dropped_when_nothing_in_it_can_be_verified(gemini):
    gemini["answer"].options[0].chords = [voicing("???", [0] * 6, [])]
    res = at.ask_music_tutor("Suggest a smooth walkdown with inversions")
    assert res.options == [] and res.has_widget is False


def test_answers_about_one_song_are_not_served_for_another(gemini):
    other = {**SONG, "chordTimeline": [{"chord": "C", "start": 0, "end": 4}]}
    at.answer_with_budget("Suggest a better ending for this song", SONG, client_id="client-aaaa1111")
    _, meta = at.answer_with_budget("Suggest a better ending for this song", other, client_id="client-aaaa1111")
    assert meta["cached"] is False
    _, meta = at.answer_with_budget("Suggest a better ending for this song", SONG, client_id="client-aaaa1111")
    assert meta["cached"] is True


# ── what Gemini is sent ────────────────────────────────────────────────────

def test_prompt_is_grounded_and_small():
    long_song = {**SONG, "chordTimeline": SONG["chordTimeline"] * 40, "waveform": list(range(5000)), "lyrics": "la " * 5000}
    system, prompt = at.build_prompt("How can I use a secondary dominant and a capo in this song?", long_song,
                                     [{"role": "user", "text": "x" * 5000}] * 6)
    assert "D/F#" in prompt and "74" in prompt and "G major" in prompt
    assert "waveform" not in prompt and "la la" not in prompt
    assert "V7/" in system and "apo" in system  # the matching knowledge entries
    assert len(system) + len(prompt) < 16000  # about 4,000 tokens, whatever the song


def test_exact_facts_for_the_chords_in_the_question_are_in_the_prompt():
    system, prompt = at.build_prompt("Why does C#7 lead to F#m?", None, None)
    assert "C#, E#, G#, B" in system + prompt and "F#, A, C#" in system + prompt


def test_strange_context_never_crashes():
    for ctx in ({}, {"key": None}, {"key": 5, "bpm": "fast"}, {"chordTimeline": "x"}, {"chordTimeline": [1, {"chord": None}, {"chord": "?"}]},
                {"chords": [None, {}, "H7", "G"]}, {"key": "Unknown", "chords": []}):
        res = at.ask_music_tutor("What chords are in this song and what key is it?", json.loads(json.dumps(ctx)))
        assert res.is_music_related is True


# ── found while trying to break it ─────────────────────────────────────────

@pytest.mark.parametrize("question,context,expected", [
    ("what is the 5 chord in E major", None, "The 5 chord in E major is **B** (V)"),
    ("what is the vi chord in D major?", None, "**Bm** (vi)"),
    ("transpose Bm G D A from D to G", None, "Transposed to G major"),
    ("Transpose this song down 2 semitones", SONG, "D/F# becomes **C/E**"),
    ("move this to C", SONG, "Transposed to C major"),
    ("What scale should I use to solo over Am F C G?", None, "A minor pentatonic"),
    ("what key has 3 sharps", None, "**A major** or **F# minor**"),
    ("What's a good chord after E7?", None, "**A** or **Am**"),
    ("how do I tune my guitar", None, "E A D G B E"),
    ("What does G#m7b5 contain?", None, "G#, B, D, F#"),
    ("do you know how to play g", None, "The **G** chord"),
    ("what bpm is this song", SONG, "74 BPM"),
    ("What chords are in this song?", SONG, "**G - D/F# - Em - C**"),
])
def test_harder_wording(question, context, expected):
    res = at.ask_music_tutor(question, context)
    assert expected in res.answer_markdown, res.answer_markdown
    for o in res.options:
        for c in o.chords:
            assert_voicing_is_right(c)


@pytest.mark.parametrize("text", [
    "Standard tuning low E to high e is E A D G B e. Play `x02210` for Am.",
    "The guitar shape, low E to high e, is `x32010`.",
    "Count 1 2 3 4 5 6 with C on beat 1.",
    "Am: x02210, C: x32010, G: 320003, D: xx0232",
    "The notes in G7 are G B D F, resolves to C",
    "In C: C - Dm - Em, then F (I) - Bb (IV) - C (V). A (45) -> G# (44)",
    "Dm7: x-5-7-5-6-5 at 120 BPM, bars 1 to 4",
])
def test_correct_prose_is_never_changed(text):
    assert at.theory.correct_text(text) == (text, [])


def test_random_passing_pairs_are_always_right():
    roots = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
    for a in roots:
        for b in roots:
            for qa, qb in (("", ""), ("", "m"), ("m", ""), ("m", "m")):
                if a + qa == b + qb:
                    continue
                res = at.ask_music_tutor(f"What passing chord goes between {a}{qa} and {b}{qb}?")
                assert res.options, (a + qa, b + qb)
                for o in res.options:
                    assert len(o.chords) == 3
                    for c in o.chords:
                        assert_voicing_is_right(c)
                    basses = [int(n) for n in re.findall(r"\((\d+)\)", o.bass_movement)]
                    assert basses == [min(c.midi_notes) for c in o.chords]


# ── requests that need more than a looked-up fact ──────────────────────────


def test_a_practice_plan_is_a_plan_not_a_scale():
    q = "Write me an 8 bar practice plan mixing Dorian licks with barre chord changes in B minor"
    r = at.ask_music_tutor(q)
    text = r.answer_markdown
    assert text.count("**Bar ") == 8 and "Barre chords:" in text and "BPM" in text
    assert "B, C#, D, E, F#, G#, A" in text and "Bm - E - A - Bm" in text
    for option in r.options:
        for chord in option.chords:
            assert_voicing_is_right(chord)


def test_a_timed_plan_adds_up_and_uses_the_song():
    song = {"key": "G major", "bpm": 100, "chordTimeline": [{"chord": c, "start": i * 2, "end": i * 2 + 2} for i, c in enumerate(["G", "D", "Em", "C"] * 3)]}
    text = at.ask_music_tutor("Give me a 30 minute practice routine for this song", song).answer_markdown
    assert sum(int(m) for m in re.findall(r"\*\*(\d+) min:", text)) == 30
    assert "G - D - Em - C" in text and "60 BPM" in text


@pytest.mark.parametrize("q", ["Compose a sad melody in A minor scale", "Compare the A minor scale with flamenco singing"])
def test_open_ended_questions_are_not_answered_with_a_scale(q):
    assert "can't answer that one offline" in at.ask_music_tutor(q).answer_markdown


def test_no_credits_stops_after_one_model(monkeypatch):
    pytest.importorskip("google.genai")
    from google import genai

    calls = []

    class NoCredits(Exception):
        code = 402

    class Client:
        def __init__(self, **_kw):
            self.models = self

        def generate_content(self, model, **_kw):
            calls.append(model)
            raise NoCredits("credits are depleted")

    monkeypatch.delenv("TESTING")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(genai, "Client", Client)
    assert at._query_gemini("Why does this work?") is None and len(calls) == 1


def test_songwriting_is_music_even_when_it_mentions_the_weather():
    assert not at.is_obviously_off_topic("Compose a sad song about rain")
    assert at.is_obviously_off_topic("Will it rain tomorrow?")
