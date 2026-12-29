"""
Turns the model's per-frame probabilities into music: key, chord segments, beats, downbeats, meter.
Pure numpy. All arrays are (frames, classes) of log-probabilities unless noted.
"""
import numpy as np

QUALITY_SUFFIX = ["", "m", "7", "maj7", "m7", "sus2", "sus4", "add9", "dim", "aug"]
N_STATES = 121  # 12 roots x 10 qualities + no-chord
NO_CHORD = 120

# Chord-quality index by degree above the tonic, for each mode.
_DIATONIC = {
    "major": {0: (0, 3, 5, 6, 7), 2: (1, 4, 6), 4: (1, 4), 5: (0, 3, 5, 7), 7: (0, 2, 5, 6, 7), 9: (1, 4, 5, 6), 11: (8,)},
    "minor": {0: (1, 4, 5, 6), 2: (8,), 3: (0, 3, 5, 7), 5: (1, 4, 5, 6), 7: (0, 1, 2, 4, 6), 8: (0, 3, 5, 7), 10: (0, 2, 5, 6, 7), 11: (8,)},
}
_BORROWED = {
    "major": {(2, 0), (2, 2), (4, 0), (4, 2), (5, 1), (10, 0), (8, 0), (9, 0), (9, 2), (0, 2), (0, 9)},
    "minor": {(5, 0), (0, 0), (0, 2), (2, 1), (1, 0), (2, 0), (2, 2)},
}

DEFAULTS = {
    "change_cost": 5.0,      # nats to leave a chord
    "change_gain": 1.0,      # how much the change head lowers or raises that cost
    "borrowed_cost": 0.7,
    "foreign_cost": 1.6,     # extra cost of entering a chord outside the key
    "min_seconds": 0.20,
    "bass_margin": 0.0,      # slash bass must beat the root by this many nats per frame
    "key_head": 1.0,         # weight of the model's own key head against the chord-based evidence
    "quality_scale": 1.0,
    # Chords heard over half beats (needs a beat): the probabilities are averaged, so one odd moment can't change a chord.
    # Chosen on 120 made songs and GuitarSet players 00-02; players 03-05 and tinyAAM were only used to check it.
    "beat_weight": 4.0,      # how many independent moments one beat counts for
    "beat_change_cost": 4.0,
}
MIN_BEATS = 4  # fewer than this is no pulse to follow
OPTIONS = 3  # likeliest chords kept for every part


def key_costs(tonic: int, mode: str, borrowed: float, foreign: float) -> np.ndarray:
    cost = np.full(N_STATES, foreign)
    for root in range(12):
        deg = (root - tonic) % 12
        for q in range(10):
            if q in _DIATONIC[mode].get(deg, ()):
                cost[root * 10 + q] = 0.0
            elif (deg, q) in _BORROWED[mode]:
                cost[root * 10 + q] = borrowed
    cost[NO_CHORD] = 0.5 * foreign
    return cost


def chord_logp(root: np.ndarray, quality: np.ndarray, quality_scale: float = 1.0) -> np.ndarray:
    chords = root[:, :12, None] + quality_scale * quality[:, None, :10]
    none = root[:, 12:13]
    return np.concatenate([chords.reshape(len(root), 120), none], axis=1)


def viterbi_segments(emit: np.ndarray, change_cost: np.ndarray, enter: np.ndarray) -> np.ndarray:
    """
    Best state path when staying is free and moving to state j at frame t costs change_cost[t] + enter[j].
    That shape needs only the single best predecessor, so it is O(frames x states).
    """
    n, s = emit.shape
    back = np.zeros((n, s), np.int16)
    score = emit[0] - 0.5 * enter
    idx = np.arange(s)
    for t in range(1, n):
        best = int(score.argmax())
        jump = score[best] - change_cost[t] - enter
        stay = score >= jump
        back[t] = np.where(stay, idx, best)
        score = np.where(stay, score, jump) + emit[t]
    path = np.empty(n, np.int64)
    path[-1] = int(score.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def key_evidence(emit: np.ndarray) -> np.ndarray:
    """(24,) mean log-likelihood of the chords under each key: major 0-11, minor 12-23."""
    p = np.exp(emit - emit.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    w = p[:, :120].mean(axis=0)
    out = np.zeros(24)
    tonic_bonus = {"major": (0, 3, 7, 5, 6), "minor": (1, 4, 5, 6)}
    for k in range(24):
        mode = "major" if k < 12 else "minor"
        cost = key_costs(k % 12, mode, 0.6, 1.0)[:120]
        tonic = sum(w[(k % 12) * 10 + q] for q in tonic_bonus[mode])
        out[k] = -3.0 * float((w * cost).sum()) + 1.0 * float(tonic)
    return out


def pick_key(key_logp: np.ndarray, emit: np.ndarray, head_weight: float) -> tuple[int, str, float, np.ndarray]:
    """-> (tonic, mode, confidence, combined log scores)"""
    score = head_weight * key_logp + 4.0 * key_evidence(emit)
    score -= score.max()
    prob = np.exp(score) / np.exp(score).sum()
    k = int(score.argmax())
    return k % 12, "major" if k < 12 else "minor", float(prob[k]), score


def segments(path: np.ndarray) -> list[list[int]]:
    cuts = np.flatnonzero(np.diff(path)) + 1
    edges = [0, *cuts.tolist(), len(path)]
    return [[int(path[a]), a, b] for a, b in zip(edges, edges[1:])]


def half_beats(beats: np.ndarray, frames: int, fps: float) -> np.ndarray:
    """Edges, in frames, of the half beats that cover the whole clip."""
    mids = np.concatenate([beats[:-1, None], (beats[:-1, None] + beats[1:, None]) / 2], axis=1).ravel()
    edges = np.unique(np.clip(np.round(np.concatenate([[0], mids * fps, beats[-1:] * fps, [frames]])).astype(int), 0, frames))
    edges = edges[np.concatenate([[True], np.diff(edges) > 1])]
    edges[-1] = frames
    return edges


def beat_path(norm: np.ndarray, change_logit: np.ndarray, enter: np.ndarray, edges: np.ndarray, c: dict) -> np.ndarray:
    """The best chord for every frame, changing only on half beats."""
    size = np.diff(edges)
    mean = np.log(np.add.reduceat(np.exp(norm), edges[:-1], axis=0) / size[:, None] + 1e-9)
    mean -= np.logaddexp.reduce(mean, axis=1, keepdims=True)
    weight = c["beat_weight"] / 2 * np.minimum(size / np.median(size), 1.5)
    near = np.array([0.0] + [change_logit[max(0, i - 3): i + 4].max() for i in edges[1:-1]])
    cost = np.clip(c["beat_change_cost"] - c["change_gain"] * near, 0.3, None)
    return np.repeat(viterbi_segments(mean * weight[:, None], cost, enter), size)


def decode_chords(root, quality, bass, change_logit, tonic, mode, fps, cfg=None, beats=None) -> list[dict]:
    """
    -> [{state, bass, start, end, confidence, alternative, options}] with start/end in frames. `beats` in seconds: chords
    then change on half beats; without them on any frame. `options`: [(state, average probability)], the shown one first.
    """
    c = {**DEFAULTS, **(cfg or {})}
    emit = chord_logp(root, quality, c["quality_scale"])
    enter = key_costs(tonic, mode, c["borrowed_cost"], c["foreign_cost"])
    norm = emit - np.logaddexp.reduce(emit, axis=1, keepdims=True)
    if beats is not None and len(beats) >= MIN_BEATS:
        path = beat_path(norm, change_logit, enter, half_beats(np.asarray(beats, float), len(emit), fps), c)
    else:
        path = viterbi_segments(emit, np.clip(c["change_cost"] - c["change_gain"] * change_logit, 0.3, None), enter)
    segs = segments(path)
    shortest = max(1, int(round(c["min_seconds"] * fps)))
    i = 0
    while len(segs) > 1 and i < len(segs):  # give very short pieces to the neighbour that explains them best
        s, a, b = segs[i]
        if b - a >= shortest:
            i += 1
            continue
        near = [j for j in (i - 1, i + 1) if 0 <= j < len(segs)]
        j = max(near, key=lambda j: emit[a:b, segs[j][0]].sum())
        segs[j][1], segs[j][2] = min(segs[j][1], a), max(segs[j][2], b)
        del segs[i]
        i = max(0, i - 1)
        if 0 < i < len(segs) and segs[i][0] == segs[i - 1][0]:
            segs[i - 1][2] = segs[i][2]
            del segs[i]
            i -= 1
    out = []
    for s, a, b in segs:
        mean = np.exp(norm[a:b]).mean(axis=0)
        others = [int(k) for k in np.argsort(mean[:120])[::-1][:OPTIONS] if k != s][:OPTIONS - 1]
        bass_pc = s // 10
        if s != NO_CHORD:
            m = bass[a:b, :12].mean(axis=0)
            top = int(m.argmax())
            if top != bass_pc and m[top] - m[bass_pc] > c["bass_margin"]:
                bass_pc = top
        out.append({"state": s, "bass": bass_pc, "start": a, "end": b,
                    "confidence": float(mean[s]), "alternative": others[0], "options": [(k, float(mean[k])) for k in (s, *others)]})
    return out


METER_PRIOR = (0.0, -1.5, -2.5)  # nats for 4/4, 3/4, 6/8
METER_WEIGHT = 4.0


# ── beats ────────────────────────────────────────────────────────────────


def track_beats(beat_logit: np.ndarray, fps: float, lo=48.0, hi=200.0, tempo_change=60.0, prior_bpm=100.0) -> np.ndarray:
    """
    Bar-pointer style Viterbi: a state is (beat period, frames since the last beat). The pointer advances one
    frame at a time, and the period may change slightly only when a beat falls. -> beat times in seconds.
    """
    n = len(beat_logit)
    periods = np.arange(int(np.ceil(60 * fps / hi)), int(np.floor(60 * fps / lo)) + 1)
    if n < 2 * periods[0]:
        return np.zeros(0)
    on = -np.logaddexp(0, -beat_logit)   # log p(beat)
    off = -np.logaddexp(0, beat_logit)
    first = np.concatenate([[0], np.cumsum(periods)[:-1]])
    last = first + periods - 1
    total = int(periods.sum())
    trans = -tempo_change * np.abs(np.log(periods[None, :] / periods[:, None]))  # from row to column
    # A steady tempo rarely lands on a whole number of frames, so one frame either way is nearly free.
    trans = np.where(np.abs(periods[None, :] - periods[:, None]) == 1, -0.4, trans)
    prior = -0.5 * (np.log2(60 * fps / periods / prior_bpm) / 0.9) ** 2
    score = np.repeat(prior, periods) - np.log(np.repeat(periods, periods))
    back = np.zeros((n, len(periods)), np.int16)
    for t in range(n):
        if t:
            ends = score[last]
            cand = ends[:, None] + trans
            src = cand.argmax(axis=0)
            back[t] = src
            new = np.empty(total)
            new[1:] = score[:-1]
            new[first] = cand[src, np.arange(len(periods))]
            score = new
        score = score + off[t]
        score[first] += on[t] - off[t]
    s = int(score.argmax())
    p = int(np.searchsorted(first, s, side="right") - 1)
    phase, t, beats = s - first[p], n - 1, []
    while True:
        t -= phase
        if t < 0:
            break
        beats.append(t)
        if t == 0:
            break
        p = int(back[t, p])
        phase = periods[p]
    beats = np.array(beats[::-1], float)
    prob = 1 / (1 + np.exp(-beat_logit))
    fine = []
    for b in beats.astype(int):  # sub-frame position from the local peak
        a, z = max(0, b - 2), min(n, b + 3)
        w = prob[a:z] ** 2 + 1e-6
        fine.append((np.arange(a, z) * w).sum() / w.sum())
    return np.array(fine) / fps


def tempo_of(beats: np.ndarray) -> float:
    if len(beats) < 3:
        return 0.0
    k = min(8, len(beats) - 1)
    return float(60.0 / np.median((beats[k:] - beats[:-k]) / k))


def track_downbeats(down_logit: np.ndarray, beats: np.ndarray, fps: float, meter_logp: np.ndarray | None = None,
                    meter_weight: float = METER_WEIGHT, meter_prior: tuple = METER_PRIOR) -> tuple[int, np.ndarray]:
    """
    -> (beats per bar: 4, 3 or 2, indexes of the beats that start a bar). Two beats per bar means 6/8, whose beat
    is a dotted quarter. meter_logp: the network's own opinion for (4/4, 3/4, 6/8).
    """
    if len(beats) < 4:
        return 4, np.arange(0, len(beats), 4)
    f = np.clip(np.round(beats * fps).astype(int), 0, len(down_logit) - 1)
    act = np.array([down_logit[max(0, i - 2): i + 3].max() for i in f])
    act = np.clip(act, -6, 6)
    lp, ln = -np.logaddexp(0, -act), -np.logaddexp(0, act)
    best = None
    opinion = np.zeros(3) if meter_logp is None else meter_weight * meter_logp
    for bpb, prior in zip((4, 3, 2), np.asarray(meter_prior) + opinion):
        # Viterbi over position in the bar; slipping a beat is allowed but costs 6 nats.
        emit = np.where(np.arange(bpb)[None] == 0, lp[:, None], ln[:, None])
        score, back = emit[0].copy(), np.zeros((len(f), bpb), int)
        for t in range(1, len(f)):
            step = np.roll(score, 1)
            jump = score.max() - 6.0
            src = np.where(step >= jump, (np.arange(bpb) - 1) % bpb, int(score.argmax()))
            back[t], score = src, np.maximum(step, jump) + emit[t]
        total = score.max() + prior
        if best is None or total > best[0]:
            pos = [int(score.argmax())]
            for t in range(len(f) - 1, 0, -1):
                pos.append(int(back[t, pos[-1]]))
            best = (total, bpb, np.flatnonzero(np.array(pos[::-1]) == 0))
    return best[1], best[2]
