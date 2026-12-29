"""The small server behind the recording page. It answers only this laptop, and nothing is sent anywhere."""
import json
import os
import re
import struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from . import hearing, plan, store
from .store import Problem

HERE = Path(__file__).parent
MOST = 60 * 48000 * 2 * 3  # three minutes of sound in one request
LOST = .1  # seconds of sound that went missing before a take no longer counts
RATES = range(16000, 192001)


def sound(body: bytes) -> tuple[dict, np.ndarray, np.ndarray]:
    """A request with sound: 4 bytes length, that much JSON, then 16-bit samples."""
    n = struct.unpack("<I", body[:4])[0] if len(body) > 4 else 0
    if not 0 < n <= 200_000 or len(body) < 4 + n:
        raise Problem("The recording didn't arrive whole. Record it again.")
    info, raw = json.loads(body[4:4 + n]), body[4 + n:]
    audio = np.frombuffer(raw[:len(raw) // 2 * 2], "<i2")
    if not isinstance(info, dict) or info.get("rate") not in RATES or len(audio) < info["rate"] // 2:
        raise Problem("The recording is empty. Check the mic and record it again.")
    return info, audio, audio.astype(np.float32) / 32768


class App:
    def __init__(self, folder, today=None):
        self.store = store.Store(folder, **({"today": today} if today else {}))

    def state(self, _):
        out = []
        for pid, p in self.store.players().items():
            folders = [f for f in store.KINDS[p["role"]] if f != "practice"]
            made = {f: self.store.progress(pid, f) for f in folders}
            out.append({"id": pid, "name": p["name"], "role": p["role"], "withdrawn": p.get("withdrawn"), "skipped": p["skipped"], "kinds": store.KINDS[p["role"]],
                        "minutes": {f: round(sum(m["seconds"].values()) / 60, 1) for f, m in made.items()}, **{k: self.store.progress(pid, *folders)[k] for k in ("seconds", "details", "takes")}})
        contacts = [p["project_contact"] for p in self.store.players().values()]
        return {"folder": str(self.store.folder), "players": out, "goal": store.GOAL, "share": plan.SHARE, "consent": store.CONSENT, "today": self.store.today().isoformat(),
                "project_contact": contacts[-1] if contacts else "", "styles": plan.STYLES}

    def consent(self, d):
        return {"player": self.store.consent(d)}

    def setup(self, d):
        self.store.may_record(d.get("player"), d.get("kind"))
        return {"details": self.store.details(d.get("details") or {})}

    def next(self, d):
        pid, kind = d.get("player"), d.get("kind")
        p = self.store.may_record(pid, kind)
        made = self.store.progress(pid, *[f for f in store.KINDS[p["role"]] if f != "practice"])
        practice = self.store.progress(pid, "practice")["takes"] if kind == "practice" else 0
        try:
            return plan.next_take("test" if p["role"] == "test" else "train", made["seconds"], made["used"], {s["id"] for s in p["skipped"]},
                                  made["takes"] + 1000 * practice + 100_000 * int(d.get("again") or 0))
        except ValueError as e:
            raise Problem(str(e)) from None

    def skip(self, d):
        chord = d.get("chord") or {}
        known = {s["id"]: s for pos in plan.S.POSITIONS for s in plan.S.find(chord.get("root"), chord.get("kind"), pos, True) + plan.S.find(chord.get("root"), chord.get("kind"), pos, False)} \
            if type(chord.get("root")) is int and 0 <= chord["root"] < 12 and chord.get("kind") in plan.S.KINDS else {}
        if d.get("back"):
            self.store.skip(d.get("player"), {"id": str(chord.get("id"))}, back=True)
        elif chord.get("id") in known:
            self.store.skip(d.get("player"), {**known[chord["id"]], "label": text_label(chord)})
        else:
            raise Problem("That shape isn't known.")
        return {}

    def level(self, body):
        info, _, y = sound(body)
        q = int(info["rate"] * float(info.get("quiet", 2)))
        return hearing.level(y[q:], y[int(.3 * info["rate"]):q])

    def timing(self, body):
        info, _, y = sound(body)
        return hearing.delay(y, info["rate"], clicks(info))

    def take(self, body):
        info, raw, y = sound(body)
        p, wanted = self.store.may_record(info.get("player"), info.get("kind")), info["plan"]
        role = "test" if p["role"] == "test" else "train"
        if wanted.get("role") != role or not all(c["id"] and c["kind"] in plan.SHARE for c in wanted["chords"]):
            raise Problem("This pattern belongs to another player. Load a new one.")
        delay = info.get("delay_ms")
        if type(delay) not in (int, float) or not 0 <= delay <= 1000:
            raise Problem("Do the timing check first.")
        sent = clicks(info)
        found = hearing.look(y, info["rate"], wanted, [[t, hz, b] for (t, hz), (_, _, b) in zip(sent, info["clicks"])], delay)
        lost = float(info.get("lost") or 0) > LOST
        if lost:
            found["level"]["warnings"].insert(0, "The laptop's sound stopped for a moment, so part of your playing is missing. Close other programs and redo it.")
        return self.store.save(info["player"], info["kind"], raw, info["rate"], {"used": not lost, "lost": round(float(info.get("lost") or 0), 3),
            "plan": {k: v for k, v in wanted.items() if k != "chords"}, "chords": found["chords"], "count_in_end": found["count_in_end"], "level": found["level"],
            "details": self.store.details(info.get("details") or {}), "delay_ms": delay, "browser_sound": info.get("browser_sound"), "browser": str(info.get("browser"))[:200]})

    def change(self, d):
        return self.store.change(d.get("id"), d.get("wrong"), d.get("used"))

    def drives(self, _):
        return {"drives": store.drives(self.store.folder)}

    def backup(self, d):
        if d.get("drive") not in [x["path"] for x in store.drives(self.store.folder)]:
            raise Problem("Plug in a USB drive and choose it from the list.")
        return self.store.backup(d["drive"])

    def withdraw(self, d):
        return {"deleted": self.store.withdraw(d.get("player"), d.get("name"))}


def text_label(chord) -> str:
    return re.sub(r"[^A-Ga-z0-9#/]", "", str(chord.get("label")))[:12]


def clicks(info) -> list:
    out = [(float(c[0]), float(c[1])) for c in info["clicks"]]
    if not 1 <= len(out) <= 1000 or not all(0 <= t < 600 and 100 < hz < 8000 for t, hz in out):
        raise Problem("The click times are missing. Load the page again.")
    return out


JSON = {"state", "consent", "setup", "next", "skip", "change", "drives", "backup", "withdraw"}
SOUND = {"level", "timing", "take"}
FILES = {"/": ("page.html", "text/html; charset=utf-8"), "/recorder.js": ("recorder.js", "text/javascript; charset=utf-8"), "/worklet.js": ("worklet.js", "text/javascript; charset=utf-8")}


def handler(app: App, port_of):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def send(self, code, body: bytes, kind="application/json; charset=utf-8", **headers):
            self.send_response(code)
            for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
                         "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; media-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
                         "Permissions-Policy": "microphone=(self)", **headers}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def ours(self) -> bool:
            """Only this page may talk to the server: not another website open in the browser, not another computer."""
            here = {f"127.0.0.1:{port_of()}", f"localhost:{port_of()}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in here and (origin is None or origin in {f"http://{h}" for h in here})

        def do_GET(self):
            path = urlsplit(self.path).path
            if not self.ours():
                return self.send(403, b"{}")
            if path in FILES:
                name, kind = FILES[path]
                return self.send(200, (HERE / name).read_bytes(), kind)
            if path.startswith("/audio/"):
                try:
                    return self.audio(app.store.path(path[7:]).with_suffix(".wav").read_bytes())
                except (Problem, OSError):
                    pass
            self.send(404, b"{}")

        def audio(self, data: bytes):
            """In parts when the player asks for a part, so that it can jump to a chord."""
            m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            if not m or int(m[1]) >= len(data):
                return self.send(200, data, "audio/wav", **{"Accept-Ranges": "bytes"})
            a, b = int(m[1]), min(int(m[2] or len(data) - 1), len(data) - 1)
            self.send(206, data[a:b + 1], "audio/wav", **{"Accept-Ranges": "bytes", "Content-Range": f"bytes {a}-{b}/{len(data)}"})

        def do_POST(self):
            name = self.path.removeprefix("/api/")
            size = int(self.headers.get("Content-Length") or 0)
            if not self.ours() or self.headers.get("X-Recorder") != "1" or name not in JSON | SOUND or not 0 <= size <= MOST:
                self.close_connection = True
                self.rfile.read(max(0, min(size, 65536)))  # Windows drops the answer when a sent body is left unread
                return self.send(403, b"{}")
            body = self.rfile.read(size)
            try:
                if name in JSON:
                    body = json.loads(body or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError
                code, out = 200, getattr(app, name)(body)
            except Problem as e:
                code, out = 400, {"problem": str(e)}
            except (ValueError, KeyError, TypeError, StopIteration) as e:
                code, out = 400, {"problem": f"The page sent something that doesn't fit ({type(e).__name__}). Load the page again."}
            except OSError as e:
                code, out = 500, {"problem": f"The laptop could not save or read a file: {e.strerror or e}."}
            self.send(code, json.dumps(out, ensure_ascii=False).encode())

    return Handler


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"  # on Windows it would let two recorders share one port
    daemon_threads = True


def serve(folder, port: int, today=None) -> Server:
    server = Server(("127.0.0.1", port), None)
    server.RequestHandlerClass = handler(App(folder, today), lambda: server.server_address[1])
    return server
