"""The recordings on this laptop: consent forms, sound files, chord times and the copy on a USB drive.

    wilsify-recordings/
      consent/p01.json        name, contact, date, what was agreed. The only place with a name in it.
      training/p01/...        your recordings
      choosing/p01/...        yours from another day, to choose between trained models
      test/p02/...            the friend's; only ever used for testing
      practice/p01/...        2-minute tries; never used
Each take is a .wav and a .json with the same name. Players are numbers (p01) everywhere but in their consent form.
"""
import hashlib
import json
import os
import re
import shutil
import threading
import wave
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import numpy as np

SOUND_FOLDERS = ("training", "choosing", "test", "practice")
KINDS = {"training": ("practice", "training", "choosing"), "test": ("practice", "test")}  # what each player may record
GOAL = {"training": 35, "choosing": 5, "test": 20}  # minutes
DETAILS = {"guitar": 60, "strings": 40, "mic": 120, "distance": 20, "room": 60}
BACKUP = "wilsify-recordings-backup"
CONSENT = [  # a draft, not legal advice
    "These guitar recordings are made to train and to test Wavo, the program in Wilsify AI that finds the chords in a song.",
    "Wilsify AI may use them in an app that people pay for. I am not paid for that unless we agree on it separately in writing.",
    "My name and contact stay in this form. The recordings carry only a number.",
    "I can ask for my recordings to be deleted at any time before training starts, through the contact named in this form. All copies are then deleted.",
    "Once a program has been trained with a recording, what it learned can't be taken out again. I can still ask that the recording isn't used in later training.",
    "I play the patterns myself and nobody else's recording is in the sound.",
]
CONSENT_VERSION = "draft 1"


class Problem(Exception):
    """Something to tell the person at the page."""


def text(value, name: str, most: int = 120, need: bool = True) -> str:
    out = " ".join(str(value or "").split())
    if need and not out:
        raise Problem(f"Fill in: {name}.")
    if len(out) > most:
        raise Problem(f"Too long: {name}.")
    return out


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def safe_place(folder: Path) -> None:
    """Recordings must not end up in git or in a folder that is copied to the cloud."""
    folder = folder.resolve()
    for p in (folder, *folder.parents):
        if (p / ".git").exists():
            raise Problem(f"{folder} is inside a git project. Choose another folder.")
        if re.match(r"(onedrive|dropbox|google drive|icloud)", p.name, re.I):
            raise Problem(f"{folder} is copied to the cloud by {p.name}. Choose another folder.")


class Store:
    def __init__(self, folder, today=date.today):
        self.folder, self.today, self.lock = Path(folder), today, threading.RLock()
        safe_place(self.folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    # --- players ---------------------------------------------------------------------------------------------------
    def consent(self, form: dict) -> str:
        role = form.get("role")
        if role not in KINDS:
            raise Problem("Choose what this player's recordings are for.")
        out = {"role": role, "name": text(form.get("name"), "the player's name"), "player_contact": text(form.get("player_contact"), "the player's phone or email"),
               "project_contact": text(form.get("project_contact"), "who to contact to have recordings deleted", 160)}
        if form.get("adult") not in (True, False):
            raise Problem("Say whether the player is 18 or older.")
        if not form["adult"]:
            out["parent"] = text(form.get("parent"), "the name of a parent or guardian")
            out["parent_contact"] = text(form.get("parent_contact"), "the parent's phone or email")
            if form.get("parent_agrees") is not True:
                raise Problem("A parent or guardian has to agree too.")
        if form.get("agrees") is not True or form.get("paid_app") is not True:
            raise Problem("The player has to agree to both points before recording.")
        with self.lock:
            numbers = [int(p.stem[1:]) for p in (self.folder / "consent").glob("p*.json")]
            for p in self.players().values():
                if not p.get("withdrawn") and p["name"].casefold() == out["name"].casefold():
                    raise Problem(f"{p['name']} already has a form. One player can't record for training and for testing.")
            pid = f"p{max(numbers, default=0) + 1:02d}"
            write_json(self.folder / "consent" / f"{pid}.json", {"player": pid, **out, "adult": form["adult"], "agreed": True, "paid_app": True,
                                                                "date": self.today().isoformat(), "text": CONSENT, "version": CONSENT_VERSION, "skipped": []})
        return pid

    def players(self) -> dict:
        return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((self.folder / "consent").glob("p*.json"))}

    def player(self, pid: str) -> dict:
        if not re.fullmatch(r"p\d{2,4}", str(pid)) or pid not in (all_ := self.players()):
            raise Problem("Choose a player first.")
        if all_[pid].get("withdrawn"):
            raise Problem("This player took back their permission. Nothing can be recorded for them.")
        return all_[pid]

    def skip(self, pid: str, chord: dict, back: bool = False) -> None:
        with self.lock:
            p = self.player(pid)
            kept = [s for s in p["skipped"] if s["id"] != chord["id"]]
            p["skipped"] = kept if back else kept + [{k: chord[k] for k in ("id", "label", "kind", "frets")}]
            write_json(self.folder / "consent" / f"{pid}.json", p)

    def withdraw(self, pid: str, name: str) -> int:
        """Deletes a player's recordings. The form stays, marked, so that it is clear what happened."""
        with self.lock:
            p = self.player(pid)
            if text(name, "the player's name").casefold() != p["name"].casefold():
                raise Problem("The name doesn't match. Nothing was deleted.")
            gone = 0
            for f in SOUND_FOLDERS:
                place = self.folder / f / pid
                gone += len(list(place.rglob("*.wav")))
                if place.is_dir():
                    shutil.rmtree(place)
            write_json(self.folder / "consent" / f"{pid}.json", {**p, "withdrawn": self.today().isoformat(), "deleted_recordings": gone})
        return gone

    # --- takes -----------------------------------------------------------------------------------------------------
    def takes(self, pid: str, *folders) -> list[dict]:
        return [json.loads(f.read_text(encoding="utf-8")) for name in folders or SOUND_FOLDERS for f in sorted((self.folder / name / pid).rglob("take-*.json"))]

    def may_record(self, pid: str, kind: str) -> dict:
        p = self.player(pid)
        if kind not in KINDS[p["role"]]:
            raise Problem("This player only records for testing." if p["role"] == "test" else "This player records for training, never for the test.")
        other = {"training": "choosing", "choosing": "training"}.get(kind)
        if other and any(t["date"] == self.today().isoformat() and t["used"] for t in self.takes(pid, other)):
            raise Problem("Recordings for choosing between models must come from a different day than training. Do this one tomorrow.")
        return p

    def details(self, d: dict) -> dict:
        out = {k: text(d.get(k), k, most, need=k in ("guitar", "distance")) for k, most in DETAILS.items()}
        if d.get("tuned") is not True:
            raise Problem("Tune the guitar to standard tuning, take the capo off, and tick the box.")
        return {**out, "tuned": True}

    def save(self, pid: str, kind: str, audio: np.ndarray, rate: int, take: dict) -> dict:
        """Writes one take. The sound is on the disk before the chord times, and both under a new name."""
        with self.lock:
            self.may_record(pid, kind)
            day = self.today().isoformat()
            place = self.folder / kind / pid / day
            place.mkdir(parents=True, exist_ok=True)
            n = max([int(f.stem[5:8]) for f in place.glob("take-*.wav")], default=0) + 1
            stem = f"take-{n:03d}"
            part = place / f"{stem}.wav.part"
            with wave.open(str(part), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(np.asarray(audio, "<i2").tobytes())
            os.replace(part, place / f"{stem}.wav")
            out = {"id": f"{kind}/{pid}/{day}/{stem}", "player": pid, "kind": kind, "date": day, "saved": datetime.now().isoformat(timespec="seconds"),
                   "rate": rate, "seconds": round(len(audio) / rate, 2), "used": True, **take}
            write_json(place / f"{stem}.json", out)
        return out

    def path(self, take_id: str) -> Path:
        if not re.fullmatch(rf"(?:{'|'.join(SOUND_FOLDERS)})/p\d{{2,4}}/\d{{4}}-\d\d-\d\d/take-\d{{3}}", str(take_id)) or not (p := self.folder / f"{take_id}.json").exists():
            raise Problem("That recording isn't there.")
        return p

    def change(self, take_id: str, wrong=None, used=None) -> dict:
        """Marks chords as played wrong, or the whole take as redone. The sound is never touched."""
        with self.lock:
            path = self.path(take_id)
            take = json.loads(path.read_text(encoding="utf-8"))
            if wrong is not None:
                if not all(type(i) is int and 0 <= i < len(take["chords"]) for i in wrong):
                    raise Problem("That chord isn't in this take.")
                for i, c in enumerate(take["chords"]):
                    c["wrong"] = i in wrong
            if used is not None:
                take["used"] = bool(used)
            write_json(path, take)
        return take

    # --- how far along ---------------------------------------------------------------------------------------------
    @staticmethod
    def good(take: dict) -> list[dict]:
        """The chords that count: not marked as wrong, and with a strum that was found."""
        return [c for c in take["chords"] if not c["wrong"] and c["flag"] != "no strum found"] if take["used"] else []

    def progress(self, pid: str, *folders) -> dict:
        seconds, used, details = Counter(), {k: Counter() for k in ("key", "bpm", "style", "position")}, {k: Counter() for k in ("guitar", "distance", "style", "date")}
        takes = self.takes(pid, *folders)
        for t in takes:
            total = 0.0
            for c in self.good(t):
                seconds[c["kind"]] += c["end"] - c["start"]
                total += c["end"] - c["start"]
            if not t["used"]:
                continue
            for k, v in (("key", t["plan"]["key_number"]), ("bpm", t["plan"]["bpm"]), ("style", t["plan"]["style"]), ("position", t["plan"]["position"])):
                used[k][v] += 1
            for k, v in (("guitar", t["details"]["guitar"]), ("distance", t["details"]["distance"]), ("style", t["plan"]["style"]), ("date", t["date"])):
                details[k][v] += total
        return {"seconds": dict(seconds), "used": used, "details": {k: {a: round(b) for a, b in v.items()} for k, v in details.items()}, "takes": len(takes)}

    # --- copy to a USB drive ---------------------------------------------------------------------------------------
    def backup(self, drive) -> dict:
        """Copies everything to a folder on the drive and reads every copy back to check it. Never deletes anything there."""
        drive = Path(drive)
        if not drive.is_dir():
            raise Problem("That drive isn't there. Plug it in and choose it again.")
        if self.folder.resolve().is_relative_to(drive.resolve()) or drive.resolve().is_relative_to(self.folder.resolve()):
            raise Problem("That is the drive the recordings are already on. Choose a USB drive.")
        with self.lock:
            files = [f for f in sorted(self.folder.rglob("*")) if f.is_file() and not f.name.endswith(".part")]
            target, copied, bad = drive / BACKUP, 0, []
            need = sum(f.stat().st_size for f in files if not (t := target / f.relative_to(self.folder)).exists() or t.stat().st_size != f.stat().st_size)
            if need > shutil.disk_usage(drive).free:
                raise Problem(f"The drive is too full. It needs {need // 1_000_000 + 1} MB free.")
            for f in files:
                t = target / f.relative_to(self.folder)
                try:
                    want = sha(f)
                    if not t.exists() or sha(t) != want:
                        t.parent.mkdir(parents=True, exist_ok=True)
                        part = t.with_name(t.name + ".part")
                        with open(f, "rb") as a, open(part, "wb") as b:
                            shutil.copyfileobj(a, b, 1 << 20)
                            b.flush()
                            os.fsync(b.fileno())
                        os.replace(part, t)
                        copied += 1
                    if sha(t) != want:
                        bad.append(str(f.relative_to(self.folder)))
                except OSError as e:
                    bad.append(f"{f.relative_to(self.folder)} ({e.strerror or e})")
            here = {f.relative_to(self.folder) for f in files}
            extra = [str(t.relative_to(target)) for t in sorted(target.rglob("*")) if t.is_file() and t.relative_to(target) not in here and not t.name.endswith(".part")] if target.is_dir() else []
            gone = [p for p, form in self.players().items() if form.get("withdrawn")]
        return {"place": str(target), "files": len(files), "copied": copied, "matches": not bad, "bad": bad[:20], "extra": len(extra),
                "delete_by_hand": sorted({str(target / Path(*Path(e).parts[:2])) for e in extra if len(Path(e).parts) > 2 and Path(e).parts[1] in gone})}


def drives(recordings: Path) -> list[dict]:
    """Drives to back up to. Windows only; the one that holds the recordings is left out."""
    if os.name != "nt":
        return []
    import ctypes
    k = ctypes.windll.kernel32
    out = []
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        root, kind = f"{letter}:\\", k.GetDriveTypeW(f"{letter}:\\")
        if kind not in (2, 3) or recordings.resolve().drive.upper() == f"{letter}:":  # 2 removable, 3 fixed (most USB hard disks)
            continue
        name = ctypes.create_unicode_buffer(261)
        if k.GetVolumeInformationW(root, name, 261, None, None, None, None, 0):
            out.append({"path": root, "name": name.value or ("USB drive" if kind == 2 else "Disk"), "usb": kind == 2, "free_gb": round(shutil.disk_usage(root).free / 1e9, 1)})
    return out
