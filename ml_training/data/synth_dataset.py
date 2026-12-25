"""
Deterministic synthetic songs with exact labels, made to sound like phone videos.

    python -m ml_training.data.synth_dataset --split train --count 4000 --seconds 24 --out ml_training/data/cache/train

One integer seed = one clip, always the same. Two sound sources are mixed:
  * FluidR3Mono_GM.sf3 (MIT, already shipped by the frontend): sampled guitars, pianos, organs, basses, drums...
  * our own physical models: Karplus-Strong plucked strings and a formant singing voice.
Then a phone chain: detune, room, mic EQ, compressor, noise, clipping.

Labels per 23.2 ms frame: root, quality, bass, beat, downbeat, chord change; per clip: key (-1 = no key).
"""
import argparse
import math
import os
import time
from multiprocessing import Pool

import numba as nb
import numpy as np
from scipy import signal

from ml_training import features as F
from ml_training.data import theory as T

HERE = os.path.dirname(os.path.abspath(__file__))
SF_PATH = os.environ.get("WILSIFY_SOUNDFONT") or os.path.join(
    HERE, "..", "..", "frontend", "public", "sounds", "FluidR3Mono_GM.sf3")
SPLIT_SEED = {"train": 1_000_000, "val": 900_000_000}
OPEN = np.array([40, 45, 50, 55, 59, 64])


# ── composition ──────────────────────────────────────────────────────────


def _embellish(rng, sym, amount):
    """Sometimes swaps a plain triad for a sus / add9 / seventh colour, the way strummers do."""
    root, q, bass = T.parse(sym)
    if rng.random() < amount:
        if q == 0:
            q = int(rng.choice([2, 3, 5, 6, 7], p=[0.15, 0.2, 0.2, 0.25, 0.2]))
            if q == 2 and root != 7:
                q = 7
        elif q == 1:
            q = int(rng.choice([4, 6, 5], p=[0.7, 0.15, 0.15]))
    return root, q, bass


def _enrich(rng, chord, amount):
    """For "rich" songs: every colour about equally often, on any chord."""
    root, q, bass = chord
    if rng.random() < amount and q in (0, 1):
        q = int(rng.choice([2, 3, 5, 6, 7], p=[0.2, 0.27, 0.16, 0.17, 0.2]) if q == 0 else rng.choice([4, 5, 6], p=[0.76, 0.12, 0.12]))
        if q == 3 and root == 7:  # the dominant takes a minor seventh
            q = 2
    return root, q, bass


def _passing(rng, chords, beats):
    """
    Quick chords, a half to one beat long, at the end of some chords: an approach to the next one, a sus that resolves, or
    the same chord with another colour or bass. chords: [[start, end, root, quality, bass]] in seconds.
    """
    out, often = [], float(rng.uniform(0.15, 0.6))
    for i, (a, b, r, q, bass) in enumerate(chords):
        beat = float(np.interp(a, beats[:-1], np.diff(beats)))
        nxt = chords[i + 1] if i + 1 < len(chords) else None
        if nxt is None or b - a < 1.9 * beat or rng.random() > often:
            out.append([a, b, r, q, bass])
            continue
        size = beat * float(rng.choice([0.5, 1.0], p=[0.4, 0.6]))
        kind = str(rng.choice(["approach", "colour", "resolve", "bass"], p=[0.4, 0.25, 0.2, 0.15]))
        if kind == "resolve" and q in (0, 1):  # Gsus4 G
            out += [[a, (a + b) / 2, r, int(rng.choice([6, 6, 5])), r], [(a + b) / 2, b, r, q, bass]]
            continue
        if kind == "approach":
            to = nxt[2]
            p = [((to - 1) % 12, 8), ((to + 7) % 12, 2), ((to + 2) % 12, 0), ((to - 2) % 12, 0), ((to + 2) % 12, 4), ((to + 5) % 12, 0)][int(rng.integers(6))]
            new = (*p, p[0])
        elif kind == "colour":
            new = (r, int(rng.choice([2, 3, 5, 6, 7] if q in (0, 2, 3, 5, 6, 7) else [4, 1, 5])), r)
        else:
            new = (r, q, (r + int(rng.choice(T.Q_INTERVALS[q][1:]))) % 12)
        out += [[a, b - size, r, q, bass], [b - size, b, *new]] if new != (r, q, bass) else [[a, b, r, q, bass]]
    return out


def _random_progression(rng, mode):
    """Functional random walk; starts anywhere, so the first or longest chord is not always the tonic."""
    if mode == "major":
        nodes = ["C", "Dm", "Em", "F", "G", "Am", "C/E", "G/B", "D7", "E7", "Bb", "Fm"]
        w = np.array([5, 2.5, 1.5, 4.5, 5, 3.5, .8, 1, .4, .4, .4, .3])
    else:
        nodes = ["Am", "Dm", "E", "E7", "F", "G", "C", "Em", "Bdim", "Am/G", "G/B", "D"]
        w = np.array([5, 3, 1.8, 1.8, 3.5, 3.5, 3, 1.5, .4, .4, .4, .4])
    out = []
    for _ in range(int(rng.choice([2, 3, 4, 4, 4, 6, 8]))):
        p = w.copy()
        if out:
            p[nodes.index(out[-1])] *= 0.15
        out.append(str(rng.choice(nodes, p=p / p.sum())))
    return out


def compose(rng, split, seconds, rich=False):
    """-> dict(chords=[(t0,t1,root,qual,bass)], beats, downbeats, key, meter, bpm)"""
    mode = "major" if rng.random() < 0.64 else "minor"
    tonic = int(rng.integers(12))
    meter = str(rng.choice(["4/4", "3/4", "6/8"], p=[0.72, 0.15, 0.13]))
    bpb = {"4/4": 4, "3/4": 3, "6/8": 2}[meter]
    bpm = float(rng.uniform(42, 82)) if meter == "6/8" else float(np.exp(rng.uniform(np.log(62), np.log(162))))
    atonal = rng.random() < 0.10
    colour = float(rng.choice([0, 0.1, 0.35], p=[0.4, 0.35, 0.25]))
    more = float(rng.choice([0.4, 0.65, 0.9])) if rich else 0.0

    def section():
        if atonal:
            prog = []
            for _ in range(8):
                r, q = int(rng.integers(12)), int(rng.integers(10))
                iv = T.Q_INTERVALS[q]
                prog.append([((r, q, (r + int(rng.choice(iv))) % 12 if rng.random() < 0.3 else r), 1.0)])
            return prog
        pool = T.PROGS[split][mode]
        if rng.random() < 0.65:
            prog = pool[int(rng.integers(len(pool)))]
        else:
            prog = _random_progression(rng, mode)
        rot = int(rng.integers(len(prog))) if rng.random() < 0.15 else 0
        prog = prog[rot:] + prog[:rot]
        bars = [[(_embellish(rng, s, colour), w) for s, w in T.bars_of(tok)] for tok in prog]
        return [[(_enrich(rng, c, more), w) for c, w in bar] for bar in bars] if rich else bars

    shift = 0 if atonal else (tonic if mode == "major" else tonic - 9)
    a, b = section(), section()
    plan = []
    while len(plan) < 200:
        plan += a * int(rng.integers(1, 4)) + b * int(rng.integers(0, 3))
    if rng.random() < 0.3:
        plan = plan[int(rng.integers(len(a))):]
    slow = rng.random() < 0.12  # two bars per chord
    fast = not slow and bpb == 4 and bpm < 85 and rng.random() < 0.3  # two chords per bar

    # beat grid with human tempo drift
    n_beats = int(seconds / 60 * bpm * 1.3) + 16
    drift = np.cumsum(rng.normal(0, rng.choice([0, 0.002, 0.006]), n_beats))
    periods = 60 / bpm * np.exp(np.clip(drift, -0.08, 0.08)) * (1 + rng.normal(0, 0.004, n_beats))
    t = float(rng.choice([0.0, rng.uniform(0, 0.6), rng.uniform(0.6, 3.5)], p=[0.3, 0.4, 0.3]))
    beats = t + np.concatenate([[0], np.cumsum(periods)])
    phase0 = int(rng.integers(bpb)) if rng.random() < 0.2 else 0  # clip starts mid-bar

    chords = []
    beat, bar = -phase0, 0
    while max(beat, 0) < n_beats - 2 * bpb:
        if fast:
            tok = [(c, 0.5) for c, _ in (plan[2 * bar % len(plan)][:1] + plan[(2 * bar + 1) % len(plan)][:1])]
        else:
            tok = plan[(bar // 2 if slow else bar) % len(plan)]
        if tok[0][1] < 0:
            cuts = [0, bpb - 1, bpb]
        else:
            cuts = [int(round(x)) for x in np.concatenate([[0], np.cumsum([w for _, w in tok])]) * bpb]
        for (ch, _), s, e in zip(tok, cuts, cuts[1:]):
            s, e = beat + s, beat + e
            if e > s and e > 0:
                chords.append([max(s, 0), e, *ch])
        beat += bpb
        bar += 1
    out = []
    push = rng.random() < 0.15  # chord anticipations ("pushed" an eighth early)
    for s, e, r, q, b in chords:
        out.append([beats[s], beats[e], (r + shift) % 12, q, (b + shift) % 12])
    if push:
        for x, y in zip(out, out[1:]):
            if rng.random() < 0.5:
                x[1] = y[0] = y[0] - 0.5 * periods[0]
    if rich and rng.random() < 0.75:
        out = _passing(rng, out, beats)
    end = seconds + 1
    beats = beats[:n_beats - 2 * bpb]
    keep = beats < end
    down = np.array([(i + phase0) % bpb == 0 for i in range(len(beats))])
    return {
        "chords": [c for c in out if c[0] < end], "beats": beats[keep], "downbeats": beats[keep & down],
        "bpb": bpb, "meter": meter, "bpm": bpm, "period": 60 / bpm, "pos": (np.arange(len(beats)) + phase0)[keep] % bpb,
        "key": -1 if atonal else tonic + (0 if mode == "major" else 12),
    }


# ── parts: every part is a list of (time, duration, midi, velocity 0..1) ─────


def _fret(rng_pos, capo, root, q, bass):
    """A playable guitar voicing: lowest sounding string plays the bass note, the rest chord tones."""
    pcs = {(root + i) % 12 for i in T.Q_INTERVALS[q]}
    strings = OPEN + capo
    first = None
    for s in range(4):
        for f in [0, 1, 2, 3, 4] if rng_pos == 0 else range(rng_pos, rng_pos + 4):
            if (strings[s] + f) % 12 == bass:
                first = (s, strings[s] + f)
                break
        if first:
            break
    if not first:
        s = 0
        first = (0, strings[0] + (bass - strings[0]) % 12)
    notes, have = [int(first[1])], {bass}
    for s in range(first[0] + 1, 6):
        opts = [strings[s] + f for f in ([0] if rng_pos < 4 else []) + list(range(rng_pos, rng_pos + 4 + (rng_pos == 0)))
                if (strings[s] + f) % 12 in pcs]
        if not opts:
            continue
        missing = [o for o in opts if o % 12 not in have]
        pick = int((missing or opts)[0])
        notes.append(pick)
        have.add(pick % 12)
    return notes


def _chord_at(song, t):
    for c in song["chords"]:
        if c[0] <= t + 1e-6 < c[1]:
            return c
    return None


def guitar_part(rng, song, seconds):
    capo = int(rng.integers(0, 8)) if rng.random() < 0.5 else 0
    pos = int(rng.choice([0, 0, 0, 3, 5, 7]))
    style = str(rng.choice(["strum", "strum", "pick", "arp", "boom", "hold"]))
    div = 3 if song["meter"] == "6/8" else (2 if song["bpm"] > 100 or rng.random() < 0.6 else 4)
    n = song["bpb"] * div
    dens = rng.uniform(0.35, 0.95)
    pattern = rng.random(n) < dens
    pattern[0] = True
    accent = np.where(np.arange(n) % div == 0, 1.0, rng.uniform(0.45, 0.9))
    order = rng.permutation(5)
    spread = rng.uniform(0.004, 0.02)
    ev = []
    beats = song["beats"]
    for i in range(len(beats) - 1):
        step = (beats[i + 1] - beats[i]) / div
        for d in range(div):
            k = int(song["pos"][i]) * div + d
            t = beats[i] + d * step + rng.normal(0, 0.008)
            c = _chord_at(song, beats[i] + (d + 0.02) * step)
            if c is None or t < 0:
                continue
            starts = c[0] >= beats[i] + (d - 0.5) * step
            hit = pattern[k] ^ (rng.random() < 0.06)
            if style == "hold":
                hit = starts or k == 0
            if not (hit or starts):
                continue
            notes = _fret(pos, capo, c[2], c[3], c[4])
            dur = min(c[1] - t, step * div * (4 if style in ("arp", "pick", "hold") else 1.2)) + 0.05
            v = accent[k] * rng.uniform(0.75, 1.0)
            if style in ("strum", "hold") or (style == "boom" and k % (2 * div) >= div):
                up = style == "strum" and d % 2 == 1
                seq = notes[::-1][: int(rng.integers(3, 6))] if up else notes
                for j, m in enumerate(seq):
                    ev.append((t + j * spread, dur, m, v * rng.uniform(0.75, 1)))
            elif style == "boom":
                ev.append((t, dur, notes[0], v))
            else:
                j = 0 if (starts or k == 0) else 1 + int(order[k % 5]) % max(1, len(notes) - 1)
                ev.append((t, dur * 1.3, notes[min(j, len(notes) - 1)], v))
                if style == "pick" and (starts or d == 0) and len(notes) > 2:
                    ev.append((t, dur, notes[-1 - int(rng.integers(2))], v * 0.8))
                    if starts:
                        ev += [(t + 0.01 * j, dur, m, v * 0.6) for j, m in enumerate(notes[1:-1])]
    return ev


def keys_part(rng, song, seconds, with_bass=True):
    style = str(rng.choice(["block", "pulse", "arp"]))
    centre = int(rng.integers(55, 68))
    ev = []
    beats = song["beats"]
    for i in range(len(beats) - 1):
        for d in range(2):
            step = (beats[i + 1] - beats[i]) / 2
            c = _chord_at(song, beats[i] + (d + 0.02) * step)
            if c is None:
                continue
            t = max(0, beats[i] + d * step + rng.normal(0, 0.006))
            starts = c[0] >= beats[i] + (d - 0.5) * step
            notes = [centre + ((c[2] + iv - centre) % 12) for iv in T.Q_INTERVALS[c[3]]]
            v = rng.uniform(0.55, 0.9)
            if starts and with_bass:
                low = 36 + (c[4] - 36) % 12 + (12 if rng.random() < 0.3 else 0)
                ev.append((t, c[1] - t, low, v))
            if style == "arp":
                ev.append((t, 2 * step, notes[(2 * i + d) % len(notes)], v))
                if starts:
                    ev += [(t, c[1] - t, m, 0.6 * v) for m in notes]
            elif starts or (style == "pulse" and d == 0):
                hold = c[1] - t if style == "block" else 2 * step
                ev += [(t, hold, m, v * rng.uniform(0.8, 1)) for m in notes]
    return ev


def bass_part(rng, song, seconds):
    busy = rng.random()
    ev = []
    beats = song["beats"]
    for i in range(len(beats) - 1):
        c = _chord_at(song, beats[i] + 0.02)
        if c is None:
            continue
        starts = c[0] >= beats[i] - 0.5 * song["period"]
        if starts or rng.random() < busy:
            m = 28 + (c[4] - 28) % 12
            if not starts and rng.random() < 0.25:
                m = 28 + (c[2] + 7 - 28) % 12
            ev.append((max(0, beats[i] + rng.normal(0, 0.006)), (beats[i + 1] - beats[i]) * 0.95, m, rng.uniform(0.7, 1)))
    return ev


def drum_part(rng, song, seconds):
    ev = []
    beats, bpb = song["beats"], song["bpb"]
    hat = int(rng.choice([42, 46, 51, 70]))
    for i in range(len(beats) - 1):
        p = int(song["pos"][i])
        step = beats[i + 1] - beats[i]
        if p == 0 or (bpb == 4 and p == 2) or rng.random() < 0.08:
            ev.append((beats[i], 0.2, 36, rng.uniform(0.8, 1)))
        if (bpb == 4 and p % 2 == 1) or (bpb == 3 and p > 0) or (bpb == 2 and p == 1):
            ev.append((beats[i], 0.2, 38, rng.uniform(0.6, 1)))
        sub = 3 if song["meter"] == "6/8" else 2
        for d in range(sub):
            ev.append((beats[i] + d * step / sub, 0.1, hat, rng.uniform(0.3, 0.7)))
    return [(max(0, t + rng.normal(0, 0.004)), d, m, v) for t, d, m, v in ev]


def melody(rng, song, seconds, low, high):
    """Singable line: chord tones on strong beats, steps in between, with breaths."""
    key = song["key"]
    scale = [0, 2, 4, 5, 7, 9, 11] if key < 12 else [0, 2, 3, 5, 7, 8, 10]
    allowed = [m for m in range(low, high) if key < 0 or (m - key) % 12 in scale]
    cur = int(rng.choice(allowed))
    t = float(song["beats"][0]) + rng.uniform(0, 4) if len(song["beats"]) else 0.0
    out = []
    P = song["period"] * (1.5 if song["meter"] == "6/8" else 1)
    while t < seconds:
        phrase = t + rng.uniform(2, 6)
        while t < min(phrase, seconds):
            c = _chord_at(song, t)
            d = float(rng.choice([0.5, 1, 1, 2, 3])) * P * rng.uniform(0.9, 1.05)
            pool = np.array(allowed)
            if c is not None and (d >= P or rng.random() < 0.5):
                tones = {(c[2] + i) % 12 for i in T.Q_INTERVALS[c[3]]}
                pool = np.array([m for m in allowed if m % 12 in tones] or allowed)
            w = np.exp(-np.abs(pool - cur) / 2.5)
            cur = int(rng.choice(pool, p=w / w.sum()))
            out.append((t, d, cur, rng.uniform(0.6, 1)))
            t += d
        t += rng.uniform(0.3, 3.0)
    return out


# ── sound sources ────────────────────────────────────────────────────────

_synth_cache: dict = {}


def _soundfont():
    if "synth" not in _synth_cache:  # loading takes ~2 s, so keep one per process
        import tinysoundfont
        synth = tinysoundfont.Synth(samplerate=F.SR, gain=-6)
        _synth_cache["synth"] = synth, synth.sfload(SF_PATH)
    return _synth_cache["synth"]


def render_sf(parts, seconds, detune):
    """parts = [(events, program, is_drum, gain)] rendered through the soundfont; detune in semitones."""
    synth, sid = _soundfont()
    sr = F.SR
    synth.sounds_off()
    synth.generate(64)
    todo = []
    for ch, (ev, prog, drum, gain) in enumerate(parts):
        channel = 9 if drum else (ch if ch < 9 else ch + 1)
        synth.program_select(channel, sid, 128 if drum else 0, prog, drum)
        synth.set_tuning(channel, 0.0 if drum else detune)
        for t, d, m, v in ev:
            if t < seconds and 0 < m < 128:
                vel = int(np.clip(127 * v * gain, 1, 127))
                todo.append((t, 1, channel, int(m), vel))
                todo.append((t + max(d, 0.03), 0, channel, int(m), 0))
    todo.sort()
    out = np.zeros(int(seconds * sr) + 1, np.float32)
    pos = 0
    for t, on, ch, m, v in todo + [(seconds, 0, 0, 1, 0)]:
        upto = min(int(t * sr), len(out))
        if upto > pos:
            buf = np.frombuffer(bytes(synth.generate(upto - pos)), np.float32).reshape(-1, 2).mean(axis=1)
            out[pos: pos + len(buf)] = buf
            pos = upto
        (synth.noteon(ch, m, v) if on else synth.noteoff(ch, m))
    return out


@nb.njit(cache=True, fastmath=True)
def _ks(out, start, n, period, vel, bright, decay, pick, noise):
    """Karplus-Strong string: fractional delay line with a damping low-pass."""
    L = int(period) + 2
    buf = np.zeros(L, np.float32)
    P = int(period)
    prev = 0.0
    for i in range(P):  # pluck: low-passed noise, combed by the picking position
        prev += (noise[i % len(noise)] - prev) * bright
        buf[i] = prev
    comb = max(1, int(P * pick))
    exc = buf.copy()
    for i in range(P):
        buf[i] = exc[i] - exc[(i - comb) % P]
    frac = period - P
    w, last = P % L, 0.0
    N = min(n, len(out) - start)
    for i in range(N):
        a = buf[(w - P) % L]
        b = buf[(w - P - 1) % L]
        x = (1 - frac) * a + frac * b
        y = decay * (0.5 * (1 + bright * 0.9) * x + 0.5 * (1 - bright * 0.9) * last)
        last = x
        buf[w] = y
        w = (w + 1) % L
        fade = 1.0 if i < N - 400 else (N - i) / 400
        out[start + i] += vel * y * fade


def render_strings(rng, ev, seconds, sr, detune):
    out = np.zeros(int(seconds * sr) + 1, np.float32)
    noise = rng.uniform(-1, 1, 4096).astype(np.float32)
    bright, pick, t60 = rng.uniform(0.35, 0.95), rng.uniform(0.08, 0.3), rng.uniform(1.0, 4.5)
    for t, d, m, v in ev:
        f = 440 * 2 ** ((m + detune - 69) / 12)
        s = int(t * sr)
        if s < len(out) - 10:
            decay = 10 ** (-3 / (f * t60 * (1.2 - m / 140)))
            _ks(out, s, int((d + 0.08) * sr), sr / f - 0.5, v, bright, decay, pick, np.roll(noise, int(rng.integers(4096))))
    body = out * 0.6  # guitar-body resonances
    for f0, g in ((rng.uniform(95, 120), 1.0), (rng.uniform(180, 230), 0.8), (rng.uniform(350, 480), 0.5)):
        b, a = signal.iirpeak(f0, 6, fs=sr)
        body += g * signal.lfilter(b, a, out).astype(np.float32)
    return body


@nb.njit(cache=True, fastmath=True)
def _voice(f0, amp, formants, bw, gains, vowel, sr):
    n = len(f0)
    out = np.zeros(n, np.float32)
    phase = 0.0
    H = 28
    g = np.zeros(H)
    for i in range(n):
        phase += 2 * math.pi * f0[i] / sr
        if phase > 2 * math.pi:
            phase -= 2 * math.pi
        if amp[i] < 1e-4:
            continue
        if i % 128 == 0:
            v = vowel[i]
            for h in range(H):
                f = f0[i] * (h + 1)
                s = 0.0
                for k in range(4):
                    s += gains[k] / (1 + ((f - formants[v, k]) / bw[k]) ** 2)
                g[h] = s / (h + 1) ** 0.6 if f < 0.45 * sr else 0.0
        c, s1, s0 = 2 * math.cos(phase), math.sin(phase), 0.0
        acc = g[0] * s1
        for h in range(1, H):
            s2 = c * s1 - s0
            s0, s1 = s1, s2
            acc += g[h] * s2
        out[i] = amp[i] * acc
    return out


VOWELS = np.array([[800, 1200, 2500, 3500], [400, 2100, 2700, 3400], [300, 2500, 3000, 3700],
                   [500, 900, 2500, 3400], [350, 700, 2400, 3300], [600, 1700, 2500, 3500]], float)


def render_voice(rng, ev, seconds, sr, female, detune):
    n = int(seconds * sr) + 1
    pitch, amp, vowel = np.zeros(n), np.zeros(n), np.zeros(n, np.int64)
    off = detune + rng.normal(0, 0.12)
    for t, d, m, v in ev:
        s, e = int(t * sr), min(n, int((t + d) * sr))
        if e - s < 50:
            continue
        pitch[s:e] = m + off + rng.normal(0, 0.18)
        a = np.ones(e - s) * v
        k = min(len(a) // 2, int(0.04 * sr))
        a[:k] *= np.linspace(0.1, 1, k)
        a[-k:] *= np.linspace(1, 0.1, k)
        amp[s:e] = a
        vowel[s:e] = int(rng.integers(len(VOWELS)))
    idx = np.where(pitch > 0, np.arange(n), 0)
    pitch = pitch[np.maximum.accumulate(idx)]
    pitch[pitch == 0] = 60
    a1 = math.exp(-1 / (rng.uniform(0.015, 0.05) * sr))  # glide between notes
    pitch = signal.lfilter([1 - a1], [1, -a1], pitch, zi=[a1 * pitch[0]])[0]
    tt = np.arange(n) / sr
    pitch = pitch + rng.uniform(0.05, 0.45) * np.sin(2 * np.pi * rng.uniform(4.5, 6.5) * tt)
    f0 = 440 * 2 ** ((pitch - 69) / 12)
    scale = rng.uniform(1.05, 1.2) if female else rng.uniform(0.88, 1.02)
    y = _voice(f0, amp, VOWELS * scale, np.array([90., 120, 180, 250]), np.array([1, .6, .35, .25]), vowel, float(sr))
    breath = signal.lfilter(*signal.butter(2, 2500, "high", fs=sr), rng.normal(0, 1, n)) * amp * rng.uniform(0.005, 0.05)
    return (y + breath).astype(np.float32)


# ── phone chain ──────────────────────────────────────────────────────────


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-9)


def coloured_noise(rng, n, power):
    spec = np.fft.rfft(rng.normal(0, 1, n))
    f = np.maximum(np.fft.rfftfreq(n), 1e-4)
    x = np.fft.irfft(spec / f ** (power / 2), n)
    return x / _rms(x)


def phone(rng, y, sr, strength=1.0):
    y = y / (np.abs(y).max() + 1e-9)
    if rng.random() < 0.85 * strength:  # room
        t60 = rng.uniform(0.12, 0.9)
        n = int(t60 * sr)
        ir = rng.normal(0, 1, n) * 10 ** (-3 * np.arange(n) / n)
        ir = signal.lfilter(*signal.butter(1, rng.uniform(1500, 6000), fs=sr), ir)
        ir[: int(0.004 * sr)] = 0
        for _ in range(6):
            ir[int(rng.uniform(0.004, 0.04) * sr) % n] += rng.normal(0, 6)
        ir /= np.sqrt((ir ** 2).sum())
        y = y + rng.uniform(0.1, 0.9) * signal.fftconvolve(y, ir)[: len(y)]
    if rng.random() < 0.9 * strength:  # microphone response
        sos = signal.butter(2, [rng.uniform(60, 190), rng.uniform(4500, 9500)], "band", fs=sr, output="sos")
        y = signal.sosfilt(sos, y)
        for _ in range(int(rng.integers(0, 4))):
            b, a = signal.iirpeak(np.exp(rng.uniform(np.log(150), np.log(4000))), rng.uniform(0.7, 3), fs=sr)
            y = y + rng.uniform(-0.6, 1.5) * signal.lfilter(b, a, y)
    if rng.random() < 0.5 * strength:  # automatic gain control
        a = math.exp(-1 / (rng.uniform(0.05, 0.4) * sr))
        env = np.sqrt(signal.lfilter([1 - a], [1, -a], y ** 2)) + 0.05 * _rms(y)
        y = y / env ** rng.uniform(0.3, 0.8)
    y = y / _rms(y)
    snr = rng.uniform(6, 25) if rng.random() < 0.8 * strength else rng.uniform(25, 50)
    y = y + 10 ** (-snr / 20) * coloured_noise(rng, len(y), rng.choice([0.0, 1.0, 2.0]))
    y = y / (np.abs(y).max() + 1e-9)
    r = rng.random()
    if r < 0.25 * strength:
        y = np.clip(y * rng.uniform(1.2, 3.0), -1, 1)
    elif r < 0.5 * strength:
        y = np.tanh(y * rng.uniform(1, 3))
    return y.astype(np.float32)


# ── one clip ─────────────────────────────────────────────────────────────


def make_song(seed: int, split: str, seconds: float, rich: bool = False):
    """-> (audio at F.SR, song dict with exact labels)."""
    rng = np.random.default_rng(SPLIT_SEED[split] + seed)
    detune = rng.uniform(-0.35, 0.35) if rng.random() < 0.7 else 0.0
    sr, dur = F.SR, seconds + 0.1
    song = compose(rng, split, dur, rich)
    kind = str(rng.choice(["guitar", "guitar+voice", "keys", "keys+voice", "band"], p=[.22, .36, .06, .11, .25]))
    sf, layers = [], []
    if "guitar" in kind or (kind == "band" and rng.random() < 0.75):
        for _ in range(2 if rng.random() < 0.12 else 1):
            ev = guitar_part(rng, song, dur)
            if rng.random() < 0.35:
                layers.append((render_strings(rng, ev, dur, sr, detune), 1.0))
            else:
                sf.append((ev, int(rng.choice([24, 25, 25, 25, 26, 27, 28, 29])), False, 0.9))
    if "keys" in kind or (kind == "band" and (not sf and not layers or rng.random() < 0.5)):
        prog = int(rng.choice([0, 0, 1, 2, 4, 5, 11, 16, 19, 21, 48, 49, 89]))
        sf.append((keys_part(rng, song, dur, with_bass=kind != "band" or rng.random() < 0.5), prog, False, 0.8))
    if kind == "band":
        if rng.random() < 0.85:
            sf.append((bass_part(rng, song, dur), int(rng.choice([32, 33, 34, 35, 38])), False, 1.0))
        if rng.random() < 0.8:
            sf.append((drum_part(rng, song, dur), int(rng.choice([0, 0, 8, 16, 32])), True, rng.uniform(0.5, 1)))
    if kind == "band" and rng.random() < 0.4 or rng.random() < 0.06:  # lead instrument
        sf.append((melody(rng, song, dur, 60, 82), int(rng.choice([22, 40, 56, 65, 66, 73, 52, 53, 54])), False, 0.9))
    y = np.zeros(int(dur * sr) + 1, np.float32)
    if sf:
        z = render_sf(sf, dur, detune)
        y[: len(z)] += z / _rms(z)
    for z, g in layers:
        y += g * z / _rms(z)
    if "voice" in kind or (kind == "band" and rng.random() < 0.7):
        female = bool(rng.random() < 0.5)
        lo = int(rng.integers(55, 60)) if female else int(rng.integers(43, 50))
        for h in range(2 if rng.random() < 0.15 else 1):
            v = render_voice(rng, melody(rng, song, dur, lo + 4 * h, lo + 17 + 4 * h), dur, sr, female, detune)
            y += v / _rms(v) * _rms(y) * 10 ** (rng.uniform(-9, 7) / 20)
    # a break: accompaniment stops, leaving room noise only -> "no chord"
    breaks = []
    if rng.random() < 0.12:
        s = rng.uniform(0.2, 0.9) * dur
        breaks.append((s, s + rng.uniform(0.8, 3)))
        a, b = int(s * sr), int(breaks[0][1] * sr)
        y[a:b] *= np.exp(-np.arange(len(y[a:b])) / (0.05 * sr))
    y = phone(rng, y, F.SR)
    song["silent"], song["kind"], song["detune"] = breaks, kind, detune
    return y[: int(seconds * F.SR)], song


def frame_labels(song, n):
    t = np.arange(n) / F.FPS
    root, qual = np.full(n, T.N_ROOT, np.int8), np.full(n, T.N_QUAL, np.int8)
    bass, change = np.full(n, T.N_ROOT, np.int8), np.zeros(n, np.int8)
    prev = None
    for a, b, r, q, bs in song["chords"]:
        m = (t >= a) & (t < b)
        root[m], qual[m], bass[m] = r, q, bs
        i = int(round(a * F.FPS))
        if (r, q, bs) != prev and i < n:
            change[i] = 1
        prev = (r, q, bs)
    for a, b in song["silent"]:
        m = (t >= a + 0.15) & (t < b)
        root[m], qual[m], bass[m] = T.N_ROOT, T.N_QUAL, T.N_ROOT
    beat, down = np.zeros(n, np.int8), np.zeros(n, np.int8)
    for src, dst in ((song["beats"], beat), (song["downbeats"], down)):
        i = np.round(np.asarray(src) * F.FPS).astype(int)
        dst[i[(i >= 0) & (i < n)]] = 1
    return np.stack([root, qual, bass, beat, down, change])


def _job(args):
    seed, split, seconds, rich = args
    y, song = make_song(seed, split, seconds, rich)
    _, spec = F.log_vqt(y)
    n = int(seconds * F.FPS)
    return spec[:, :n], frame_labels(song, n), song["key"], song["bpm"], song["meter"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=list(SPLIT_SEED), required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--seconds", type=float, default=24)
    p.add_argument("--out", required=True)
    p.add_argument("--rich", action="store_true", help="many sevenths, sus and add9 chords and quick passing chords")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    n = int(a.seconds * F.FPS)
    X = np.lib.format.open_memmap(os.path.join(a.out, f"x_{a.start}.npy"), "w+", np.uint8, (a.count, F.N_STORE, n))
    Y = np.lib.format.open_memmap(os.path.join(a.out, f"y_{a.start}.npy"), "w+", np.int8, (a.count, 6, n))
    keys, bpms, meters = [], [], []
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (x, y, k, b, m) in enumerate(pool.imap(_job, [(a.start + i, a.split, a.seconds, a.rich) for i in range(a.count)], 4)):
            X[i], Y[i] = x, y
            keys.append(k); bpms.append(b); meters.append(m)
            if i % 200 == 0:
                print(f"{i}/{a.count} {time.time() - t0:.0f}s", flush=True)
    X.flush(); Y.flush()
    np.savez(os.path.join(a.out, f"meta_{a.start}.npz"), key=np.array(keys), bpm=np.array(bpms), meter=np.array(meters))
    print(f"done {a.count} clips in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
