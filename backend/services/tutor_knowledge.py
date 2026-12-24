"""
The AI Tutor's built-in knowledge: short theory notes, and answers worked out from them without any network.

The same notes ground Gemini: `grounding(question, song)` picks the few that match the question, and adds exact facts
computed by tutor_theory for the chords and key involved. `offline_answer` returns a dict in the TutorResponse shape,
or None when the question is outside what can be answered exactly.
"""
import re
from collections import Counter
from typing import NamedTuple, Optional

from services import tutor_theory as T
from services.tutor_theory import Chord, Key

C_MAJOR = Key("C", "major")


# ── the user's song ────────────────────────────────────────────────────────


class Song(NamedTuple):
    title: str
    key: Optional[Key]
    bpm: Optional[int]
    meter: str
    timeline: tuple  # (Chord, start, end), merged repeats
    chords: tuple    # distinct chords, most used first when there is a timeline

    @property
    def loop(self) -> list[Chord]:
        """The progression heard most often, or the first few chords."""
        seq = [c for c, _, _ in self.timeline][:400]
        best, covered = seq[:4], 0
        for size in range(2, 9):
            last_end: dict = {}
            count: Counter = Counter()
            for i in range(len(seq) - size + 1):
                gram = tuple(seq[i: i + size])
                if i >= last_end.get(gram, 0):  # repeats that don't overlap
                    count[gram] += 1
                    last_end[gram] = i + size
            for gram, n in count.items():
                if n > 1 and n * size > covered:  # ties go to the shorter loop
                    best, covered = list(gram), n * size
        return best or list(self.chords[:4])

    def fingerprint(self) -> str:
        return f"{self.bpm}|{self.meter}|" + ",".join(c.name for c in ([c for c, _, _ in self.timeline] or self.chords))


def read_song(context) -> Song:
    """Reads a v2 / onnx_v1 result, or the smaller object the app's pages send. Ignores anything malformed."""
    ctx = context if isinstance(context, dict) else {}
    key = T.parse_key(ctx.get("key"))
    try:
        bpm = int(round(float(ctx.get("bpm") or 0))) or None
    except (TypeError, ValueError, OverflowError):
        bpm = None
    bpm = bpm if bpm and 20 <= bpm <= 400 else None
    meter = str(ctx.get("timeSignature") or ctx.get("meter") or "")
    timeline: list[list] = []
    raw = ctx.get("chordTimeline")
    for seg in raw if isinstance(raw, list) else []:
        chord = T.parse_chord(seg.get("chord")) if isinstance(seg, dict) else None
        if not chord:
            continue
        try:
            start, end = float(seg.get("start", 0)), float(seg.get("end", 0))
        except (TypeError, ValueError):
            continue
        chord = T.respell(chord, key)
        if timeline and timeline[-1][0] == chord:
            timeline[-1][2] = end
        else:
            timeline.append([chord, start, end])
    if timeline:
        time_on: Counter = Counter()
        for c, s, e in timeline:
            time_on[c] += max(e - s, 0.01)
        chords = [c for c, _ in time_on.most_common()]
    else:
        names = ctx.get("chords") or ctx.get("chordProgression")
        found = [T.parse_chord(n) for n in (names if isinstance(names, list) else []) if isinstance(n, str)]
        chords = list(dict.fromkeys(T.respell(c, key) for c in found if c))
    return Song(str(ctx.get("title") or ctx.get("fileName") or "")[:80], key, bpm, meter if re.fullmatch(r"\d{1,2}/\d{1,2}", meter) else "",
                tuple(tuple(t) for t in timeline), tuple(chords))


_SONG_WORDS = re.compile(r"\b(song|track|tune|recording|sheet|this|here|my|chorus|verse|bridge|intro|outro|ending|\d{1,2}:\d{2})\b", re.IGNORECASE)


def is_song_question(question: str, song: Song) -> bool:
    return bool((song.key or song.bpm or song.chords) and _SONG_WORDS.search(question))


def describe_song(song: Song) -> str:
    """The song in a few lines, whatever its length: never the raw analysis."""
    out = []
    if song.title:
        out.append(f"Title: {song.title}")
    if song.key:
        out.append(f"Key: {song.key}")
    if song.bpm:
        out.append(f"Tempo: {song.bpm} BPM")
    if song.meter:
        out.append(f"Meter: {song.meter}")
    label = (lambda c: f"{c.name} ({T.role(c, song.key)})") if song.key else (lambda c: c.name)
    if song.chords:
        out.append("Chords, most used first: " + ", ".join(label(c) for c in song.chords[:14]))
    if song.timeline:
        out.append("Main progression: " + " - ".join(c.name for c in song.loop))
        out.append("Start of the timeline: " + ", ".join(f"{s:.1f}s {c.name}" for c, s, _ in song.timeline[:24]))
    return "\n".join(out)


# ── reading chords and keys out of a question ──────────────────────────────

_ACC = {"sharp": "#", "flat": "b"}
_WORDS = {"major": "", "maj": "", "minor": "m", "min": "m", "diminished": "dim", "augmented": "aug", "dominant": ""}
# Spellings that are fine in a chord field but turn ordinary words ("do", "go", "a 2") into chords in a sentence.
_NOT_IN_PROSE = {*_WORDS, "o", "o7", "-", "-7", "2", "4", "+"}
_TOKEN_RE = re.compile(
    rf"(?<![A-Za-z0-9#/'’])(?P<note>[A-Ga-g](?:#|b)?)(?P<suffix>{'|'.join(re.escape(s) for s in T._SUFFIXES if s and s not in _NOT_IN_PROSE)})?"
    r"(?:/(?P<bass>[A-Ga-g](?:#|b)?))?"
    r"(?:\s+(?P<word>major|minor|maj|min|diminished|augmented|dominant)\b(?:\s*(?P<seven>7th|7|seventh)\b)?)?(?![A-Za-z0-9#/])")


def _clean(question: str) -> str:
    q = question.replace("♯", "#").replace("♭", "b").replace("e.g.", "").replace("i.e.", "")
    return re.sub(r"\b([A-Ga-g])[ -](sharp|flat)\b", lambda m: m[1].upper() + _ACC[m[2].lower()], q, flags=re.IGNORECASE)


def find_chords(question: str) -> list[Chord]:
    """Chord names in the order written. "a", "A" and "am" are also English words, so those need more evidence."""
    q, out = _clean(question), []
    for m in _TOKEN_RE.finditer(q):
        note, suffix, word = m["note"], m["suffix"] or "", (m["word"] or "").lower()
        before, after = q[: m.start()].rstrip().lower(), q[m.end():].lstrip().lower()
        alone = not suffix and not m["bass"] and len(note) == 1 and not word
        if note in ("a", "A") and alone:
            joined = re.match(r"(to|and|or|->|→|-|,)\s*[a-g](#|b|m|\b)", after)
            starts = not before or before[-1] in ".?!:"
            listed = bool(re.search(r"(\ban|\bto|\bfrom|\bbetween|\band|,|-|→|\b[a-g][#b]?m?)$", before))
            if not (joined or (listed and (note == "A" or before.endswith("an"))) or (note == "A" and not starts)):
                continue
            if note == "A" and starts and not joined:
                continue
        if (note + suffix).lower() == "am" and note == "a" and (before.endswith((" i", "’")) or before == "i"):
            continue
        name = note[0].upper() + note[1:]
        if word:
            suffix = _WORDS[word]
            if m["seven"]:
                suffix = {"major": "maj7", "maj": "maj7", "minor": "m7", "min": "m7", "diminished": "dim7", "augmented": "aug7", "dominant": "7"}[word]
        bass = m["bass"]
        chord = T.parse_chord(name + suffix + (f"/{bass[0].upper()}{bass[1:]}" if bass else ""))
        if chord:
            out.append(chord)
    return out


def find_key(question: str) -> Optional[Key]:
    """An explicitly named key: "key of A", "in Bb major", "G minor scale"."""
    q = _clean(question)
    m = (re.search(r"\bkey\s+(?:of\s+)?([A-Ga-g][#b]?)(m\b|\s+(?:major|minor)\b)?", q)
         or re.search(r"(?<![A-Za-z#])([A-Ga-g][#b]?)(\s+(?:major|minor)\b)", q)
         or re.search(r"\b(?:in|to)\s+([A-G][#b]?)(m)?(?![A-Za-z0-9#/])", q))
    if not m or m[1] == "a" and not m[2]:
        return None
    return T.parse_key(m[1][0].upper() + m[1][1:] + " " + ("minor" if (m[2] or "").strip().lower() in ("m", "minor") else "major"))


# ── knowledge ──────────────────────────────────────────────────────────────
# Each note is true in every key. `example` lists (semitones above the tonic, degree, suffix, bass degree or None, role).

KNOWLEDGE = [
    {"id": "secondary_dominant", "words": ("secondary dominant", "v7/", "v of", "applied chord"), "title": "Secondary dominants", "level": "Advanced",
     "text": "A secondary dominant is a dominant 7th built a fifth above a chord other than the tonic, so it pulls to that chord. "
             "Its major third is a half step below the target's root. In a major key the usual ones are V7/ii, V7/IV, V7/V and V7/vi. Write them V7/x.",
     "example": ("major", [(0, 1, "", "I"), (4, 3, "7", "V7/vi"), (9, 6, "m", "vi")])},
    {"id": "voice_leading", "words": ("voice lead", "voice-lead", "smooth", "common tone"), "title": "Voice leading", "level": "Intermediate",
     "text": "Keep shared notes where they are and move the other voices by a half or whole step. Put the third or fifth in the bass to turn a jump in the "
             "bass into steps: I - V/7th - vi walks down (C - G/B - Am), I - I/3rd - IV walks up (C - C/E - F). Resolve the leading tone up and a chord's 7th down.",
     "example": ("major", [(0, 1, "", "I"), (7, 5, "/3", "V, 1st inversion"), (9, 6, "m", "vi")])},
    {"id": "inversion", "words": ("inversion", "slash chord", "slash"), "title": "Inversions and slash chords", "level": "Intermediate",
     "text": "The letter after the slash is the lowest note. If it is the chord's third, that is 1st inversion; the fifth, 2nd; the seventh, 3rd. "
             "Inversions keep the chord's function and only change how the bass moves.",
     "example": ("major", [(0, 1, "", "I"), (0, 1, "/3", "I, 1st inversion"), (5, 4, "", "IV")])},
    {"id": "borrowed", "words": ("borrowed", "modal interchange", "modal mixture", "minor iv"), "title": "Borrowed chords", "level": "Advanced",
     "text": "A major key can borrow chords from its parallel minor: iv, bVI, bVII, bIII and ii half-diminished. The minor iv is the most common: "
             "its third falls a half step to the fifth of the tonic chord.",
     "example": ("major", [(0, 1, "", "I"), (5, 4, "", "IV"), (5, 4, "m", "iv, borrowed"), (0, 1, "", "I")])},
    {"id": "cadence", "words": ("cadence", "resolve", "ending", "end a song"), "title": "Cadences", "level": "Intermediate",
     "text": "Authentic: V - I, the strongest ending. Plagal: IV - I, the 'Amen'. Half: stops on V and sounds unfinished. Deceptive: V - vi, a surprise. "
             "V7 is stronger than V because its third and seventh both resolve by step.",
     "example": ("major", [(5, 4, "", "IV"), (7, 5, "7", "V7"), (0, 1, "", "I")])},
    {"id": "two_five_one", "words": ("ii-v", "ii v", "2-5-1", "251", "two five one"), "title": "ii - V - I", "level": "Intermediate",
     "text": "The basic jazz cadence. In major: m7 on 2, dominant 7 on 5, maj7 on 1. In minor: half-diminished on 2, dominant 7 (often b9) on 5, minor on 1. "
             "Each chord's 7th falls a half step to the next chord's 3rd.",
     "example": ("major", [(2, 2, "m7", "ii7"), (7, 5, "7", "V7"), (0, 1, "maj7", "Imaj7")])},
    {"id": "circle", "words": ("circle of fifth", "circle of 5", "key signature", "how many sharps", "how many flats"), "title": "Circle of fifths", "level": "Beginner",
     "text": "Clockwise each key is a fifth higher and adds one sharp: C, G, D, A, E, B, F#. The other way adds one flat: C, F, Bb, Eb, Ab, Db, Gb. "
             "Neighbours share six of seven notes, so they are the easiest keys to move to. A minor key has the signature of its relative major.", "example": None},
    {"id": "major_minor", "words": ("difference between major and minor", "major vs minor", "major and minor chord", "major or minor"), "title": "Major and minor", "level": "Beginner",
     "text": "Only the third changes. A major triad is root, major third (4 semitones), fifth (7). A minor triad lowers the third to 3 semitones.",
     "example": ("major", [(0, 1, "", "major"), (0, 1, "m", "minor")])},
    {"id": "what_is_chord", "words": ("what is a chord", "what are chords", "chord progression in general", "what is a chord progression", "explain chords"), "title": "Chords and progressions",
     "level": "Beginner",
     "text": "A chord is three or more notes sounded together, usually built in thirds: root, third, fifth. A progression is chords in order. "
             "I feels like home, IV moves away, V wants to go home, vi is the minor cousin of I. I - V - vi - IV is behind thousands of songs.",
     "example": ("major", [(0, 1, "", "I"), (7, 5, "", "V"), (9, 6, "m", "vi"), (5, 4, "", "IV")])},
    {"id": "start", "words": ("beginner", "where do i start", "first chords", "getting started", "easy chords"), "title": "Where to start", "level": "Beginner",
     "text": "Learn Em, G, C and D first: they cover many songs in G. Change between two chords for one minute a day and count the clean changes. "
             "Keep the strumming hand moving even when a change is late.",
     "example": ("fixed", ["Em", "G", "C", "D"])},
    {"id": "barre", "words": ("barre", "bar chord"), "title": "Barre chords", "level": "Intermediate",
     "text": "Lay the index finger across the strings, slightly on its bony side and close to the fret. The E shapes have their root on the 6th string, "
             "the A shapes on the 5th. Moving a shape up one fret raises the chord a half step.",
     "example": ("fixed", ["F", "F#m", "Bm"])},
    {"id": "capo", "words": ("capo",), "title": "Capo", "level": "Beginner",
     "text": "Sounding key = shape key raised one half step per fret. Shape key = sounding key lowered by the capo fret. The chord functions do not change.", "example": None},
    {"id": "metronome", "words": ("metronome", "practice", "practise", "timing", "rhythm"), "title": "Practising in time", "level": "Beginner",
     "text": "Start at a tempo where you make no mistakes, often 60% of full speed. Play it clean three times, then add 4 to 5 BPM. "
             "Later put the click only on 2 and 4 to test your own time.", "example": None},
    {"id": "tuning", "words": ("tune my", "tune a guitar", "tune the guitar", "tuning"), "title": "Guitar tuning", "level": "Beginner",
     "text": "Standard tuning, thickest string to thinnest, is E A D G B E. The 5th fret of each string matches the next open string, except the G string, where it is the 4th fret. "
             "Tune up to the note, not down to it, so the string holds. The Tuner page in Wilsify listens through your microphone.", "example": None},
    {"id": "sus_add", "words": ("sus", "add9", "suspended"), "title": "Sus and add chords", "level": "Intermediate",
     "text": "Sus chords replace the third: sus2 has the 2nd, sus4 the 4th, and sus4 usually resolves down to the major chord. "
             "Add9 keeps the third and adds the 9th, with no 7th. Worship and pop guitar use them to keep top strings ringing.",
     "example": ("major", [(0, 1, "sus4", "sus4"), (0, 1, "", "resolves"), (0, 1, "sus2", "sus2"), (0, 1, "", "home")])},
]

STRUMS = {  # name -> (words, meter, count line, strokes, tip)
    "worship": (("worship", "ballad", "slow", "acoustic", "church"), "4/4", "1   2 &   & 4 &", "D   D U   U D U",
                "Written `D DU UDU`. Skip the downstroke on beat 3 but keep the hand moving. Play softly in verses, and let open strings ring."),
    "pop": (("pop", "folk", "island", "general", "basic", "easy"), "4/4", "1   2 &   & 4 &", "D   D U   U D U", "The all-purpose `D DU UDU`. Accent 2 and 4."),
    "rock": (("rock", "punk", "fast", "upbeat"), "4/4", "1 & 2 & 3 & 4 &", "D D D D D D D D", "All `D` eighth notes with a light palm mute; open up on 2 and 4."),
    "reggae": (("reggae", "ska"), "4/4", "  &   &   &   &", "  U   U   U   U", "Only the off-beats, cut short by releasing the fretting hand."),
    "waltz": (("waltz", "3/4"), "3/4", "1   2 & 3 &", "D   D U D U", "Bass note or strong strum on 1, lighter on 2 and 3."),
    "six_eight": (("6/8", "six eight", "mando", "12/8"), "6/8", "1 2 3 4 5 6", "D . . D D U", "Two big beats per bar: lean on 1 and 4. For worship in 6/8 pick `1 2 3 4 5 6` as an arpeggio."),
}


def select_notes(question: str, limit: int = 4) -> list[dict]:
    q = question.lower()
    return [k for k in KNOWLEDGE if any(w in q for w in k["words"])][:limit]


def grounding(question: str, song: Song) -> str:
    """Notes and exact facts for the prompt. Bounded: at most 4 notes and 6 chords."""
    out = [f"- {k['title']}: {k['text']}" for k in select_notes(question)]
    q = question.lower()
    if "strum" in q or "rhythm" in q:
        out += [f"- {n} strumming ({m}): count `{count}`, strokes `{strokes}`. {tip}" for n, (words, m, count, strokes, tip) in STRUMS.items()
                if any(w in q for w in words) or m == song.meter][:2]
    for c in list(dict.fromkeys(find_chords(question)))[:6]:
        frets = T.best_voicing(c)
        out.append(f"- {c.name}: notes {', '.join(c.notes)}" + (f"; guitar {T.fret_text(frets)}; MIDI {T.midi_of(frets)}" if frets else ""))
    key = find_key(question) or song.key
    if key:
        out.append(f"- {key}: notes {', '.join(key.notes)}; chords {', '.join(c.name for c in T.diatonic_chords(key))}; relative key {key.relative}")
        if "capo" in q:
            out.append("- Capo for this key: " + "; ".join(f"fret {f} with {k.tonic} shapes" if f else f"none, {k.tonic} shapes" for f, k in T.capo_options(key)))
    return "\n".join(out)


# ── offline answers ────────────────────────────────────────────────────────


def _voice(chord: Chord, role: str = "") -> Optional[dict]:
    frets = T.best_voicing(chord)
    if not frets:
        return None
    return {"name": chord.name, "frets": list(frets), "fingers": T.finger(frets), "midi_notes": T.midi_of(frets), "role": role}


def _option(id_: str, label: str, vibe: str, why: str, chords: list[tuple[Chord, str]]) -> Optional[dict]:
    voiced = [_voice(c, r) for c, r in chords]
    if not voiced or None in voiced:
        return None
    line = T.bass_line([(c, v["midi_notes"]) for (c, _), v in zip(chords, voiced)])
    return {"id": id_, "label": label, "vibe": vibe, "theory_why": why, "bass_movement": line, "chords": voiced}


def _answer(level: str, text: str, title: str = "", options=(), follow=(), bpm: Optional[int] = None) -> dict:
    options = [o for o in options if o]
    return {"is_music_related": True, "difficulty_level": level, "answer_markdown": text, "has_widget": bool(options),
            "widget_title": title if options else "", "default_bpm": bpm or 84, "options": options,
            "follow_up_suggestions": (list(follow) + ["Which chords are in the key of G major?", "Give me a worship strumming pattern", "How do I play F#m?"])[:3]}


def chord_answer(chord: Chord) -> dict:
    name, voiced = chord.name, _voice(chord, T.FAMILY.get(chord.suffix, "").capitalize())
    text = f"### The **{name}** chord\n\n**Notes:** {', '.join(chord.notes)}" + (f", with {chord.bass} in the bass" if chord.bass != chord.root else "") + "\n\n"
    if voiced:
        frets, fingers = voiced["frets"], voiced["fingers"]
        text += f"**Guitar, low E to high e:** `{T.fret_text(frets)}`\n\n"
        for s, f, g in zip(("6th (low E)", "5th (A)", "4th (D)", "3rd (G)", "2nd (B)", "1st (high e)"), frets, fingers):
            text += f"- **{s}:** " + ("mute" if f < 0 else "open" if f == 0 else f"fret {f}, finger {g}") + "\n"
        if fingers.count("1") > 1:
            text += "\nThis is a barre chord: finger 1 holds several strings at once. Roll it slightly onto its side and keep it close to the fret.\n"
        text += "\n**Check it:** pick the strings one at a time. If one buzzes, move that fingertip closer to the fret."
    options = [_option(f"opt_{re.sub(r'[^a-z0-9]+', '_', name.lower().replace('#', 'sharp')).strip('_')}", name, "Everyday shape",
                       f"{name} is made of {', '.join(chord.notes)}.", [(chord, voiced["role"])])] if voiced else []
    simple = chord.suffix in ("", "m", "7") and chord.bass == chord.root
    return _answer("Beginner" if simple else "Intermediate", text, f"{name} chord", options,
                   [f"What passing chord goes between {name} and {T.transpose(chord, 5).name}?", f"Transpose {name} up 2 semitones"], 75)


def _fits(chord: Chord, key: Key) -> bool:
    plain = "dim" if "dim" in chord.suffix or chord.suffix == "m7b5" else "m" if chord.is_minor else ""
    return any((c.root_pc, c.suffix) == (chord.root_pc, plain) for c in T.diatonic_chords(key))


def infer_key(chords: list[Chord]) -> Key:
    """The key most of the chords belong to; ties go to the first chord's key, then the last's."""
    def score(k: Key) -> tuple:
        pc, minor = T.pitch_class(k.tonic), k.mode == "minor"
        home = [c.root_pc == pc and c.is_minor == minor for c in chords]
        return sum(_fits(c, k) for c in chords), home[0], home[-1], any(home), not minor
    return max((T.key_at(pc, m) for m in ("major", "minor") for pc in range(12)), key=score)


def _shared_key(a: Chord, b: Chord, prefer: Optional[Key]) -> Key:
    def has(k: Key) -> bool:
        return _fits(a, k) and _fits(b, k)
    home = T.parse_key(f"{a.root} {'minor' if a.is_minor else 'major'}")
    goal = T.parse_key(f"{b.root} {'minor' if b.is_minor else 'major'}")
    options = [k for k in (prefer, home, goal) if k] + [T.key_at(pc, "major") for pc in range(12)]
    return next((k for k in options if has(k)), prefer or home)


def passing_answer(a: Chord, b: Chord, prefer: Optional[Key] = None) -> dict:
    key = _shared_key(a, b, prefer)
    a, b = T.respell(a, key), T.respell(b, key)
    start, goal = (a, T.role(a, key)), (b, T.role(b, key))
    step = (b.bass_pc - a.bass_pc) % 12
    ideas: list[tuple] = []
    scale_pcs = [T.pitch_class(n) for n in key.notes]
    if step in (8, 9):  # the bass falls a third: fill in the note between with a first inversion
        for down in (1, 2):
            pc = (a.bass_pc - down) % 12
            chord = next((c for c in T.diatonic_chords(key) if c.suffix == "" and (c.root_pc + 4) % 12 == pc), None)
            if pc in scale_pcs and chord:
                c = T.parse_chord(f"{chord.name}/{T.note_in_key(pc, key)}")
                ideas.append((c, "Diatonic walkdown", "Acoustic / Pop / Worship", f"The bass steps down {a.bass} - {c.bass} - {b.bass} while {chord.name} sits above it."))
                break
    elif step == 5 and a.suffix in ("", "m"):
        third = a.notes[1]
        ideas.append((T.parse_chord(f"{a.name}/{third}"), "Same chord, third in the bass", "Folk / Worship", f"The bass goes {a.bass} - {third} - {b.bass}, and {third} leads into {b.bass}. Only the lowest note of {a.name} changes."))
    elif step in (3, 4):
        between = next((c for c in T.diatonic_chords(key) if 0 < (c.root_pc - a.bass_pc) % 12 < step and c.suffix != "dim"), None)
        if between:
            ideas.append((between, "Scale step", "Pop / Folk", f"The roots follow the {key} scale: {a.bass} - {between.root} - {b.bass}."))
    dom = T.parse_chord(T.everyday(T.spell(b.root, 7, 5)) + "7")
    ideas.append((dom, f"V7 of {b.root}{'m' if b.is_minor else ''}", "Soul / Gospel / Jazz",
                  f"{dom.name} is the dominant of {b.name}. Its third, {dom.notes[1]}, rises a half step to {b.root}."))
    dim = T.parse_chord(T.everyday(T.spell(b.root, 11, 7)) + "dim7")
    if dim:
        ideas.append((dim, "Leading-tone diminished", "Gospel / Jazz / Hymn", f"{dim.name} ({', '.join(dim.notes)}) sits a half step under {b.name} and pushes up into it."))
    sub = T.parse_chord(T.everyday(T.spell(b.root, 1, 2)) + "7")
    if sub:
        ideas.append((sub, "Tritone substitution", "Jazz", f"{sub.name} replaces {dom.name}: both share the tritone, and the bass falls a half step to {b.root}."))
    options, text = [], f"### From **{a.name}** to **{b.name}**\n\n" + (f"Both chords fit {key}. " if _fits(a, key) and _fits(b, key) else "") + "Chords that connect them:\n\n"
    for i, (c, what, vibe, why) in enumerate(ideas, 1):
        opt = _option(f"opt_{i}", f"{c.name} ({what})", vibe, why, [start, (c, T.role(c, key)), goal])
        if opt:
            options.append(opt)
            text += f"**{len(options)}. {c.name}**: {what.lower() if what[0] != 'V' else what} ({vibe})\n- **Bass:** `{opt['bass_movement']}`\n- **Why it works:** {why}\n\n"
    text += "Give the passing chord the last beat (or half a bar) before the change."
    return _answer("Intermediate", text, f"{a.name} to {b.name}", options, [f"How do I play {ideas[0][0].name}?", "What is a secondary dominant?"], 80)


def _progression(chords: list[Chord], key: Optional[Key], title: str, id_: str = "opt_progression") -> Optional[dict]:
    chords = [c for c in chords if T.best_voicing(c)][:8]
    why = " - ".join(T.roman(c, key) for c in chords) + f" in {key}." if key and chords else "Played in order."
    return _option(id_, title, "Progression", why, [(c, T.role(c, key) if key else "") for c in chords])


def _capo(question: str, song: Song) -> Optional[dict]:
    q = _clean(question)
    fret = re.search(r"\bcapo\s*(?:on|at|is|=)?\s*(?:the\s+)?(?:fret\s*)?(\d{1,2})|(\d{1,2})(?:st|nd|rd|th)\s+fret", q, re.IGNORECASE)
    chords = find_chords(re.sub(r"\bkey of\s+\S+(\s+(major|minor))?", "", q))
    shapes = re.search(r"(?<![A-Za-z#])([A-Ga-g][#b]?m?)[\s-]+(?:major\s+|minor\s+)?(?:chord\s+)?shapes?\b", q)
    if fret and (shapes or chords):
        n = int(fret[1] or fret[2])
        if shapes and len(chords) <= 1:
            shape = T.parse_key(shapes[1][0].upper() + shapes[1][1:])
            sounding = T.key_at(T.pitch_class(shape.tonic) + n, shape.mode)
            table = "\n".join(f"- {a.name} shape sounds as **{T.transpose(a, n, sounding).name}**" for a in T.diatonic_chords(shape)[:6])
            return _answer("Beginner", f"### Capo {n} with {shape.tonic} shapes\n\nYou hear **{sounding}**: each fret raises the shapes one half step.\n\n{table}",
                           follow=[f"Which chords are in the key of {sounding}?", f"What is the relative minor of {sounding}?"])
        heard = [T.transpose(c, n) for c in chords]
        return _answer("Beginner", f"### Capo {n}\n\n" + "\n".join(f"- {a.name} shape sounds as **{b.name}**" for a, b in zip(chords, heard)),
                       "Sounding chords", [_progression(heard, None, "What you hear")])
    key = find_key(q) or song.key
    if not key:
        return None
    lines = [f"- **{'No capo' if f == 0 else f'Capo {f}'}:** {k.tonic}{'m' if k.mode == 'minor' else ''} shapes ("
             + ", ".join(c.name for c in T.diatonic_chords(k)[:6]) + ")" for f, k in T.capo_options(key)]
    note = f"\n\nFor this song, {song.loop[0].name} and the rest move down by the capo fret." if song.chords and key == song.key else ""
    return _answer("Beginner", f"### Capo positions for {key}\n\n" + "\n".join(lines) + "\n\nPick the lowest capo whose shapes you know: the guitar stays in tune more easily." + note,
                   follow=[f"Which chords are in the key of {key}?", "How do I play a Cadd9 chord?"])


def _transpose(question: str, song: Song) -> Optional[dict]:
    q = _clean(question)
    amount = re.search(r"\b(up|down)\s+(?:by\s+)?(\d{1,2}|a|one|two|three|four|five)\s*(half|whole|semi|step|tone|fret)?", q, re.IGNORECASE)
    target = re.search(r"\b(?:to|into)\s+(?:the\s+)?(?:key\s+of\s+)?([A-G][#b]?)(m\b|\s+minor|\s+major)?(?![A-Za-z0-9#/])", q)
    body = q[: target.start()] if target else q[: amount.start()] if amount else q
    chords = find_chords(re.sub(r"\bfrom\s+(?:the\s+)?(?:key\s+of\s+)?\S+(\s+(?:major|minor))?\s*$", "", body)) or list(song.loop if _SONG_WORDS.search(q) else ())
    if not chords or not (amount or target):
        return None
    stated = re.search(r"\bfrom\s+(?:the\s+)?(?:key\s+of\s+)?([A-G][#b]?)(m\b|\s+minor)?(?:\s+major)?\s+(?:in)?to\b", q)
    old = song.key if song.chords and _SONG_WORDS.search(q) else None
    old = (T.parse_key(stated[1] + (" minor" if stated[2] else " major")) if stated else old) or infer_key(chords)
    if target:
        new = T.parse_key(f"{target[1]} {old.mode}")
        shift = (T.pitch_class(new.tonic) - T.pitch_class(old.tonic)) % 12
    else:
        words = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
        shift = words.get(amount[2].lower()) or int(amount[2]) if not amount[2].isdigit() else int(amount[2])
        if (amount[3] or "").lower() in ("whole", "tone"):
            shift *= 2
        shift = shift if amount[1].lower() == "up" else -shift
        new = T.key_at(T.pitch_class(old.tonic) + shift, old.mode)
    moved = [T.transpose(c, shift, new) for c in chords]
    text = (f"### Transposed to {new}\n\n" + "\n".join(f"- {a.name} becomes **{b.name}**" for a, b in zip(chords, moved))
            + f"\n\nEvery root and bass note moves {abs(shift)} semitone{'s' if abs(shift) != 1 else ''} {'down' if shift < 0 else 'up'}. The chord types stay the same."
            + f" The starting key is {old}.")
    return _answer("Intermediate", text, f"In {new}", [_progression(moved, new, f"In {new}")], [f"Where do I put the capo to play in {new}?"])


def _solo_scale(key: Key, what: str) -> dict:
    penta = f"{key.mode} pentatonic"
    text = (f"### Scales over {what}\n\n- **{key.tonic} {penta}:** {', '.join(T.scale(key.tonic, penta))}. Start here: no note clashes badly.\n"
            f"- **{key}:** {', '.join(key.notes)}. All seven notes, for melodies.\n"
            f"- **{key.relative.tonic} {key.relative.mode} pentatonic** has the same notes as {key.tonic} {penta}.\n\n"
            "Land on a note of the chord that is playing, above all its third, when the chord changes.")
    return _answer("Intermediate", text, follow=[f"Which chords are in the key of {key}?", f"What are the notes in the {key.tonic} mixolydian scale?"])


def _strum(question: str, song: Song) -> dict:
    q = question.lower()
    pick = next((n for n, (words, *_rest) in STRUMS.items() if any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", q) for w in words)), None)
    about_song = is_song_question(question, song)
    if about_song and song.meter in ("3/4", "6/8"):
        pick = {"3/4": "waltz", "6/8": "six_eight"}[song.meter]
    elif not pick:
        pick = "rock" if about_song and (song.bpm or 0) > 135 else "pop"
    _, meter, count, strokes, tip = STRUMS[pick]
    where = ""
    if about_song:
        where = f"Your song is {song.bpm} BPM in {song.meter or meter}. " if song.bpm else ""
        if song.bpm and song.bpm > 100:
            where += f"Learn it at {round(song.bpm * 0.6)} BPM first. "
    return _answer("Beginner", f"### {pick.replace('_', '/').replace('six/eight', '6/8').capitalize()} strumming in {meter}\n\n" + (where.strip() + "\n\n" if where else "") +
                   f"- Count: `{count}`\n- Strokes: `{strokes}`\n\n(D = down, U = up)\n\n{tip}", follow=["How do I practise with a metronome?"], bpm=song.bpm if about_song else None)


def _song_answer(question: str, song: Song) -> Optional[dict]:
    q, key = question.lower(), song.key
    if re.search(r"\b(passing|spice|connect)", q) and len(song.loop) > 1:
        a, b = next(((x, y) for x, y in zip(song.loop, song.loop[1:]) if (y.bass_pc - x.bass_pc) % 12 in (8, 9)), song.loop[:2])
        return passing_answer(a, b, key)
    at = re.search(r"\b(\d{1,2}):(\d{2})\b", q) or re.search(r"\b(\d{1,4})(?:\.\d+)?\s*(?:s|sec|secs|seconds)\b", q)
    if at and song.timeline:
        t = int(at[1]) * 60 + int(at[2]) if at.lastindex == 2 else int(at[1])
        hit = next(((c, s, e) for c, s, e in song.timeline if s <= t < e), None)
        if not hit:
            return _answer("Beginner", f"The analysis has no chord at {t // 60}:{t % 60:02d}. It covers {song.timeline[0][1]:.0f} s to {song.timeline[-1][2]:.0f} s.")
        c = hit[0]
        text = f"At {t // 60}:{t % 60:02d} the analysis has **{c.name}** ({', '.join(c.notes)}), from {hit[1]:.1f} s to {hit[2]:.1f} s." + (f" In {key} that is {T.role(c, key)}." if key else "")
        return _answer("Beginner", text, c.name, [_option("opt_now", c.name, "This moment", text.replace("*", ""), [(c, T.role(c, key) if key else "")])], bpm=song.bpm)
    if re.search(r"\b(solo|scale|improvis|lick)", q) and key:
        return _solo_scale(key, f"this song, in {key}")
    wants_chords = re.search(r"\b(chords?|progression|roman|function|analy[sz]e|numerals?)\b", q)
    if wants_chords and song.chords:
        body = "\n".join(f"- **{c.name}**" + (f": {T.role(c, key)}" if key else "") + f" ({', '.join(c.notes)})" for c in song.chords[:12])
        head = f"### Chords in this song{f', in {key}' if key else ''}\n\n"
        if song.timeline:
            head += "Main progression: **" + " - ".join(c.name for c in song.loop) + "**\n\n"
        widget = song.loop if song.timeline else list(song.chords)
        return _answer("Intermediate", head + body + "\n\nThese come from the audio analysis, so check any chord that sounds off by ear.", "This song's chords",
                       [_progression(widget, key, "Main progression" if song.timeline else "Chords used")], ["Which scale can I solo with over this song?", "How should I strum this song?"], song.bpm)
    if "key" in q and key:
        return _answer("Beginner", f"### This song is in **{key}**\n\n- Notes: {', '.join(key.notes)}\n- Chords that fit: {', '.join(c.name for c in T.diatonic_chords(key))}\n"
                       f"- Relative key: {key.relative}, which uses the same notes. The home chord decides between the two.\n\nThe key comes from the audio analysis.",
                       follow=["What chords are in this song?", "Where do I put the capo for this song?"], bpm=song.bpm)
    if re.search(r"\b(bpm|tempo|fast|speed|time signature|meter)\b", q) and (song.bpm or song.meter):
        return _answer("Beginner", f"The analysis has this song at **{song.bpm or 'an unknown'} BPM**" + (f" in **{song.meter}**" if song.meter else "") + ". "
                       + (f"To learn it, start near {round(song.bpm * 0.6)} BPM and add 5 at a time." if song.bpm else ""), bpm=song.bpm)
    return None


def _concept(question: str, song: Song) -> Optional[dict]:
    notes = select_notes(question, 1)
    if not notes:
        return None
    note = notes[0]
    key = find_key(question) or (song.key if song.key and song.key.mode == "major" else None) or C_MAJOR
    options, extra = [], ""
    if note["example"]:
        mode, items = note["example"]
        if mode == "fixed":
            chords = [(T.parse_chord(n), "") for n in items]
        else:
            tonic = key.tonic if key.mode == "major" else key.relative.tonic
            chords = []
            for semis, degree, suffix, label in items:
                root = T.spell(tonic, semis, degree)
                chords.append((T.parse_chord(root + (f"/{T.spell(root, 4, 3)}" if suffix == "/3" else suffix)), label))
        if all(c for c, _ in chords):
            names = " - ".join(c.name for c, _ in chords)
            extra = f"\n\n**Example{'' if mode == 'fixed' else f' in {tonic} major'}:** {names}"
            if any(r for _, r in chords):
                extra += " (" + " - ".join(r for _, r in chords) + ")"
            options = [_option(f"opt_{note['id']}", names, note["title"], note["text"].split(". ")[0] + ".", chords)]
    return _answer(note["level"], f"### {note['title']}\n\n{note['text']}{extra}", note["title"], options)


_PASSING = re.compile(r"\b(passing|between|in between|transition|connect|walk\s*down|walk\s*up|walkdown|walkup|go(?:ing)?\s+from|from|lead(?:s|ing)?\s+(?:in)?to)\b", re.IGNORECASE)


def is_passing_question(question: str) -> bool:
    return bool(_PASSING.search(question)) and len(find_chords(question)) >= 2


def offline_answer(question: str, context=None) -> Optional[dict]:
    q, low, song = _clean(question), question.lower(), read_song(context)
    if is_practice_request(question):
        return practice_plan(question, song)
    if "capo" in low:
        found = _capo(question, song)
        if found:
            return found
    if re.search(r"\btranspos|\bchange (?:the )?key|\bmove .* (?:up|down|to)\b", low):
        found = _transpose(question, song)
        if found:
            return found
    if "strum" in low:
        return _strum(question, song)
    if is_song_question(question, song):
        found = _song_answer(question, song)
        if found:
            return found
    chords = find_chords(question)
    if is_passing_question(question):
        return passing_answer(chords[0], chords[1], song.key)
    if _OPEN_ENDED.search(question) and not re.search(r"\bchords\b.*\b(key|in)\b", low):
        return _concept(question, song)
    key = find_key(question)
    if "relative" in low and (key or song.key):
        k = key or song.key
        return _answer("Beginner", f"### The relative {k.relative.mode} of {k} is **{k.relative}**\n\nThey share the same notes: {', '.join(k.notes)}. "
                       f"The relative minor starts on the 6th note of the major scale, three semitones below its root.",
                       follow=[f"Which chords are in the key of {k.relative}?", f"What are the notes in the {k.relative.tonic} {k.relative.mode} scale?"])
    mode = next((m for m in [*T.PENTATONIC, "harmonic minor", "melodic minor", "dorian", "phrygian", "lydian", "mixolydian", "locrian", "ionian", "aeolian"] if m in low), None)
    if mode or re.search(r"\bscales?\b|\bnotes (?:in|of) (?:the )?(?:key|scale)", low):
        named = re.search(r"(?<![A-Za-z#])([A-G][#b]?|[b-g][#b]?)\s+(?=" + "|".join([*T.PENTATONIC, *T.MODES]) + ")", q, re.IGNORECASE)
        if named and mode:
            root = named[1][0].upper() + named[1][1:]
            return _answer("Intermediate", f"### {root} {mode}\n\n**Notes:** {', '.join(T.scale(root, mode))}\n\n"
                           + (f"Compared with {root} major: " + _mode_difference(root, mode) if mode in T.MODES else "Fits blues, rock and pop solos."),
                           follow=[f"Which chords are in the key of {root} major?"])
        if key:
            return _solo_scale(key, str(key)) if re.search(r"solo|over|improvis", low) else _answer(
                "Beginner", f"### The {key} scale\n\n**Notes:** {', '.join(key.notes)}", follow=[f"Which chords are in the key of {key}?"])
    if chords and re.search(r"\b(solo|improvis\w*|scales?|key)\b", low) and len(chords) > 1:
        return _solo_scale(infer_key(chords), " - ".join(c.name for c in chords))
    signature = re.search(r"\b([1-7]|one|two|three|four|five|six|seven)\s+(sharp|flat)s?\b", low)
    if signature:
        n = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}.get(signature[1]) or int(signature[1])
        major = Key(["G", "D", "A", "E", "B", "F#", "C#"][n - 1] if signature[2] == "sharp" else ["F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb"][n - 1], "major")
        marks = [x for x in major.notes if len(x) > 1]
        return _answer("Beginner", f"### {n} {signature[2]}{'s' if n > 1 else ''}: **{major}** or **{major.relative}**\n\nThe {signature[2]}s are {', '.join(marks)}.",
                       follow=[f"Which chords are in the key of {major}?"])
    degree = re.search(r"\b([1-7])(?:st|nd|rd|th)?\s+chord\b|\b(vii|vi|v|iv|iii|ii|i)\s+chord\b", low)
    if degree and key:
        n = int(degree[1]) if degree[1] else T._ROMAN.index(degree[2].upper()) + 1
        chord = T.diatonic_chords(key)[n - 1]
        found = chord_answer(chord)
        found["answer_markdown"] = f"The {n} chord in {key} is **{chord.name}** ({T.roman(chord, key)}).\n\n" + found["answer_markdown"]
        return found
    if chords and re.search(r"\b(after|next|follows?|goes with|go with|good with|well with)\b", low):
        c = chords[0]
        if c.suffix in ("7", "9", "7b9", "7#9", "13", "7sus4"):
            home = T.spell(c.root, 5, 4)
            goals = [T.parse_chord(home), T.parse_chord(home + "m")]
            return _answer("Intermediate", f"### After **{c.name}**\n\n{c.name} is a dominant chord, so it wants to fall a fifth to **{home}** or **{home}m**. "
                           f"Its third, {c.notes[1]}, rises a half step to {home}.", f"{c.name} resolving",
                           [_option(f"opt_{i}", f"{c.name} - {g.name}", "Resolution", f"{c.name} resolves to {g.name}.", [(c, "V7"), (g, "home")]) for i, g in enumerate(goals, 1)])
        key = key or infer_key(chords)
        low += " chords in key"
    if key and re.search(r"\bchords\b.*\b(key|in|fit|go|sound)\b|\bkey\b.*\bchords\b|\bdiatonic\b", low):
        fits = T.diatonic_chords(key)
        return _answer("Beginner", f"### Chords in {key}\n\n" + "\n".join(f"- **{c.name}**: {T.roman(c, key)} ({', '.join(c.notes)})" for c in fits)
                       + ("\n\nThe V chord is usually played major in a minor key." if key.mode == "minor" else ""), f"Chords in {key}",
                       [_progression(fits, key, f"Chords in {key}")], [f"What is the relative {key.relative.mode} of {key}?", f"Where do I put the capo to play in {key}?"])
    if chords and (re.search(r"\b(play|notes?|finger|shape|show|chord|voicing|barre|press|hold|contains?|made of)", low) or len(low.split()) <= 3):
        return chord_answer(chords[0])
    return _concept(question, song)


_PRACTICE = re.compile(r"\b(practi[cs]e|warm[- ]?up|routine|exercises?|drills?)\b", re.IGNORECASE)
_PLAN = re.compile(r"\b(plan|routine|schedule|exercises?|drills?|warm[- ]?up|bars?|minutes?|mins?|daily|weekly|session)\b", re.IGNORECASE)
# Asks for something written, compared or explained: a scale or chord found in the words is not the answer
_OPEN_ENDED = re.compile(r"\b(write|compose|create|invent|come up with|suggest|recommend|reharmoni[sz]\w*|compare|versus|vs|"
                         r"difference between|explain why|why (?:do|does|is|are)|creative|ideas?|improve|review|critique)\b", re.IGNORECASE)


def is_practice_request(question: str) -> bool:
    return bool(_PRACTICE.search(question) and _PLAN.search(question))


def practice_plan(question: str, song: Song) -> dict:
    """A plan worked out from the key, mode, chords and time in the question, or from the user's song."""
    low = question.lower()
    key = find_key(question) or song.key or C_MAJOR
    # "minor" and "major" belong to the key; "harmonic minor" is a scale of its own
    asked = next((m for m in T.MODES if m not in ("major", "minor") and re.search(rf"\b{m}\b", low)), None)
    pentatonic = f"{key.mode} pentatonic"
    scale_name = asked or next((p for p in T.PENTATONIC if p in low), pentatonic)
    notes = T.scale(key.tonic, scale_name)
    named = find_chords(question) if not find_key(question) else []
    if len(named) < 2 and song.key and key == song.key and len(song.loop) > 1:
        named = song.loop
    if len(named) < 2:  # triads that use only the notes of the chosen scale
        seven = T.scale(key.tonic, asked) if asked else key.notes
        pcs = [T.pitch_class(n) for n in seven]
        named = []
        bright = asked in ("ionian", "lydian", "harmonic minor", "melodic minor") or (not asked and key.mode == "major")
        for i in (0, 4, 5, 3) if bright else (0, 3, 6, 0):
            third, fifth = (pcs[(i + 2) % 7] - pcs[i]) % 12, (pcs[(i + 4) % 7] - pcs[i]) % 12
            suffix = {(4, 7): "", (3, 7): "m", (3, 6): "dim", (4, 8): "aug"}.get((third, fifth))
            if suffix is not None:
                named.append(T.parse_chord(seven[i] + suffix))
    chords = [c for c in named[:4] if c]
    names = " - ".join(c.name for c in chords)
    slow = round(song.bpm * 0.6) if song.bpm and key == song.key else 60
    bars = re.search(r"\b(\d{1,2})[- ]?bars?\b", low)
    minutes = re.search(r"\b(\d{1,3})[- ]?min", low)
    head = f"### Practice plan in {key.tonic} {asked or key.mode}\n\n**Scale:** {key.tonic} {scale_name}: {', '.join(notes)}\n\n**Chords:** {names}\n\n"
    if bars:
        n = max(2, min(32, int(bars[1])))
        lines = []
        for bar in range(n):
            chord = chords[(bar // 2) % len(chords)]
            lines.append(f"- **Bar {bar + 1}:** " + (f"strum {chord.name}, changing cleanly on beat 1" if bar % 2 == 0
                         else f"a short lick from the scale over {chord.name}, ending on one of its notes ({', '.join(chord.notes)})"))
        body = "\n".join(lines) + f"\n\nLoop it at {slow} BPM. When you can play it three times without a mistake, add 5 BPM."
    else:
        total = max(5, min(120, int(minutes[1]))) if minutes else 20
        parts = [max(1, round(total * share)) for share in (0.2, 0.3, 0.3)]
        parts.append(max(1, total - sum(parts)))
        steps = [f"Scale up and down, one note per beat at {slow} BPM. Say the note names.",
                 f"Chord changes {names}: four beats each, then two. Count only the clean changes.",
                 "Short licks from the scale over those chords. End each one on a note of the chord.",
                 "Put it together without stopping, record it, and pick one thing to fix tomorrow."]
        body = "\n".join(f"{i}. **{m} min:** {s}" for i, (m, s) in enumerate(zip(parts, steps), 1))
        body += "\n\nAdd 5 BPM only after three clean runs."
    if "barre" in low:
        body += "\n\n**Barre chords:** press with the side of your first finger, close to the fret, and check every string rings before you speed up."
    return _answer("Intermediate", head + body, f"Practice in {key.tonic} {asked or key.mode}", [_progression(chords, None, names)],
                   [f"What are the notes in the {key.tonic} {scale_name} scale?", "How do I practise with a metronome?"], slow)


def _mode_difference(root: str, mode: str) -> str:
    major, this = T.scale(root, "major"), T.scale(root, mode)
    moved = [f"{b} instead of {a}" for a, b in zip(major, this) if a != b]
    return (", ".join(moved) if moved else "the same notes") + "."
