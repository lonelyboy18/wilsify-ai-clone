"""What the recording page hears: is it loud enough, is it distorted, is the click leaking in, and when was each strum really played.

The click only says when to play. A chord starts where its strum starts in the audio, and a strum that is more than
150 ms off the click is flagged. All times are seconds from the start of the recording.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

OFF = 0.150        # flag a strum this far from the click
HOP = 0.005
CLICK_HZ = (1760, 2637)  # the click's two tones (first beat of the bar, other beats); the page plays the same


def _flux(y, sr):
    """How much new sound starts, every 5 ms."""
    n, hop = int(sr * .021) // 2 * 2, int(sr * HOP)
    y = np.pad(y, (n // 2, n))
    frames = np.lib.stride_tricks.sliding_window_view(y, n)[::hop]
    f = np.fft.rfftfreq(n, 1 / sr)
    keep, win = (f > 70) & (f < 7000), np.hanning(n).astype(np.float32)
    mag = np.concatenate([np.abs(np.fft.rfft(frames[i:i + 2000] * win, axis=1))[:, keep] for i in range(0, len(frames), 2000)])
    mag = np.log1p(mag * 100 / (np.percentile(mag.max(axis=1), 95) + 1e-9))
    rise = np.maximum(0, mag[2:] - mag[:-2]).sum(axis=1)
    return np.concatenate([[0], rise, [0]])


def strums(y, sr) -> list[tuple[float, float]]:
    """(time, strength) of every place where strings are struck."""
    y = np.asarray(y, np.float32)
    if len(y) < sr // 2 or np.abs(y).max() < 1e-3:
        return []
    flux = _flux(y, sr)
    around = np.convolve(flux, np.ones(41) / 41, "same")
    top = np.percentile(flux, 99.5)
    peaks = [i for i in range(4, len(flux) - 4) if flux[i] == flux[i - 4:i + 5].max() and flux[i] > 1.5 * around[i] and flux[i] > .12 * top]
    high = np.abs(sosfiltfilt(butter(2, 300, "high", fs=sr, output="sos"), y))
    ms = max(1, sr // 1000)
    env = np.convolve(high, np.ones(3 * ms) / (3 * ms), "same")[::ms]
    out = []
    for p in peaks:  # move to where the sound starts to rise
        t = int(p * HOP * 1000)
        a, b = max(0, t - 30), min(len(env), t + 25)
        part = env[a:b]
        if len(part) < 10:
            continue
        floor, peak = np.median(part[:8]), part.max()
        k = int(np.argmax(part > floor + .2 * (peak - floor)))
        out.append(((a + k) / 1000, float(flux[p] / top)))
    return out


def match(found, asked: list[float]) -> list[dict]:
    """For each time a strum was asked for: when it was played, and how far off the click that is.

    A window never reaches the strums before and after it. Between several sounds in the window (a squeak, an early finger) only
    those at least half as strong as the strongest count, and of those the nearest to the click."""
    out = []
    for i, t in enumerate(asked):
        before = t - asked[i - 1] if i else 1.0
        after = asked[i + 1] - t if i + 1 < len(asked) else 1.0
        near = [(s, v) for s, v in found if -min(.45, .45 * before) <= s - t <= min(.45, .6 * after)]
        strongest = max((v for _, v in near), default=0)
        near = [s for s, v in near if v >= .5 * strongest]
        if not near:
            out.append({"asked": round(t, 4), "played": None, "off_ms": None, "flag": "no strum found"})
            continue
        s = min(near, key=lambda s: abs(s - t))
        off = s - t
        out.append({"asked": round(t, 4), "played": round(s, 4), "off_ms": round(off * 1000), "flag": ("late" if off > 0 else "early") if abs(off) > OFF else None})
    return out


def db(v) -> float:
    return float(20 * np.log10(max(float(v), 1e-6)))


def level(y, quiet=None) -> dict:
    """Loudness of the playing, distortion, and what to do about it. `quiet`: a piece where nobody plays."""
    y = np.asarray(y, np.float32)
    peak = float(np.abs(y).max()) if len(y) else 0
    flat = np.abs(y) >= .985
    run = flat[2:] & flat[1:-1] & flat[:-2]
    clipped = int((run & ~np.r_[False, run[:-1]]).sum()) if len(y) > 2 else 0
    blocks = y[:len(y) // 2400 * 2400].reshape(-1, 2400)
    rms = np.sqrt((blocks ** 2).mean(axis=1)) if len(blocks) else np.zeros(1)
    loud = db(np.percentile(rms, 90))
    noise = db(np.sqrt(np.mean(np.asarray(quiet, np.float32) ** 2))) if quiet is not None and len(quiet) else None
    say = []
    if clipped >= 3:
        say.append("The sound is distorted. Move the mic further away or turn the mic level down in Windows sound settings.")
    if peak < .003:
        say.append("There is almost no sound. Check that the right mic is chosen and not muted.")
    elif loud < -38:
        say.append("It is too quiet. Move the mic closer or turn the mic level up in Windows sound settings.")
    if noise is not None and peak >= .003 and loud - noise < 20:
        say.append("There is a lot of background noise. Turn off the fan, close the window or move the mic closer.")
    return {"peak_db": round(db(peak), 1), "loud_db": round(loud, 1), "noise_db": None if noise is None else round(noise, 1), "distorted": clipped, "warnings": say}


def _tone(y, sr, t, hz, length=.03):
    a = int(t * sr)
    part = np.asarray(y[max(0, a):a + int(length * sr)], np.float32)
    if len(part) < length * sr * .9:
        return 0.0
    return float(abs(np.exp(-2j * np.pi * hz * np.arange(len(part)) / sr) @ (part * np.hanning(len(part)))) / len(part))


def click_heard(y, sr, clicks) -> bool:
    """Is the click in the recording? Looks at the count-in, before anything is played. `clicks`: [(time, tone)]."""
    heard = 0
    for t, hz in clicks:
        on = max(_tone(y, sr, t + d, hz) for d in (-.01, 0, .01, .02, .03))
        off = max(_tone(y, sr, t + d, hz) for d in (.15, .2, .25))
        heard += on > 4 * off and on > 1e-5
    return len(clicks) >= 3 and heard >= len(clicks) - 1


def delay(y, sr, clicks) -> dict:
    """Milliseconds between a click being sent out and being recorded, from clicks played next to the mic."""
    y, found = np.asarray(y, np.float64), []
    for t, hz in clicks:
        a, n = int(t * sr), int(.03 * sr)
        part = y[a:a + int(.6 * sr)]
        if len(part) < .5 * sr:
            continue
        w = np.exp(-2j * np.pi * hz * np.arange(n) / sr) * np.hanning(n)
        power = np.abs(np.convolve(part, w[::-1], "valid"))
        k = int(power.argmax())
        if power[k] > 6 * np.median(power) and power[k] / n > 1e-5:
            found.append(k / sr * 1000)
    if len(found) < max(3, .7 * len(clicks)):
        return {"ok": False, "why": "The clicks were not heard. Hold one side of the headphones right against the mic, turn the volume up and try again."}
    mid = float(np.median(found))
    spread = float(np.percentile(np.abs(np.array(found) - mid), 80))
    if spread > 8:
        return {"ok": False, "why": "The delay keeps changing. Close other programs, use wired headphones and try again."}
    warn = "The delay is long, as with Bluetooth headphones. Use wired headphones." if mid > 180 else None
    return {"ok": True, "delay_ms": round(mid, 1), "spread_ms": round(spread, 1), "warning": warn}


def look(y, sr, plan: dict, clicks: list, delay_ms: float) -> dict:
    """Everything about one take. `clicks`: [time, tone, beat] as sent out; beats below 0 are the count-in."""
    beat, d = 60 / plan["bpm"], delay_ms / 1000
    start = next(c[0] for c in clicks if c[2] == 0) + d
    bar = plan["beats"] * beat
    asked = [start + b * bar + r * beat for b in range(len(plan["chords"])) for r in plan["rhythm"]]
    # what sounds in the count-in isn't a strum of the pattern
    found = [f for f in strums(y, sr) if f[0] > start - .45 * bar / plan["beats"]]
    hits = match(found, asked)
    n = len(plan["rhythm"])
    firsts = hits[::n]
    end = start + len(plan["chords"]) * bar
    times = [h["played"] if h["played"] is not None else h["asked"] for h in firsts] + [min(end, len(y) / sr)]
    chords = [{**c, "start": round(times[i], 4), "end": round(times[i + 1], 4), "asked": h["asked"], "off_ms": h["off_ms"], "flag": h["flag"],
               "strums": hits[i * n:i * n + n], "wrong": False} for i, (c, h) in enumerate(zip(plan["chords"], firsts))]
    counting = [(c[0] + d, c[1]) for c in clicks if c[2] < 0]
    calm = y[max(0, int((counting[0][0] - .3) * sr)):int(counting[0][0] * sr)] if counting else None
    info = level(y[int(start * sr):int(end * sr)], calm)
    if click_heard(y, sr, counting):
        info["warnings"].append("The click can be heard in the recording. Turn the headphones down or use closed headphones.")
    if len(y) / sr < end - .05:
        info["warnings"].append("The recording stopped early. Record it again.")
    return {"chords": chords, "level": info, "count_in_end": round(start, 4)}
