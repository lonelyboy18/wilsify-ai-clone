"""
Photo / scan of printed sheet music -> MusicXML (optical music recognition).

Runs Score Reader (https://github.com/Luckolite/Score-Reader, Apache-2.0 code and weights) as its own program: it needs
Python 3.11, TensorFlow and Java 17, so it lives in a separate environment (see requirements.txt), and a crash in it
must not take the API down. One scan at a time. RapidOCR adds the title, composer, tempo and part names.
"""

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import xml.etree.ElementTree as ET

from services import sheet_photo, sheet_repair

logger = logging.getLogger(__name__)

SCAN_TIMEOUT_SECONDS = 10 * 60
_scan_lock = threading.Lock()


class SheetScanError(Exception):
    """User-safe error - the message is shown in the UI as-is."""


TEMPO_TERMS = {
    "marziale": 108,
    "allegro": 120,
    "allegretto": 105,
    "andante": 84,
    "andantino": 90,
    "moderato": 96,
    "adagio": 66,
    "largo": 52,
    "lento": 56,
    "presto": 140,
    "vivace": 132,
    "grave": 40,
    "maestoso": 88,
}
CHORD_REGEX = re.compile(r"^[A-G][#b]?(?:m|min|maj|maj7|m7|7|dim|aug|sus2|sus4)?$", re.IGNORECASE)
PART_KEYWORDS = {"trumpet", "violins", "violin", "bass", "soprano", "alto", "tenor", "voice", "flute", "guitar", "piano", "organ", "cello", "satb"}


def extract_sheet_text(image_path: str) -> dict:
    """Uses RapidOCR to extract title, composer, tempo, chords, and parts with coordinates."""
    try:
        from rapidocr import RapidOCR
        engine = RapidOCR()
        res = engine(image_path)
    except Exception as e:
        logger.warning("RapidOCR failed: %s", e)
        return {}

    if not res or not hasattr(res, "txts") or not res.txts:
        return {}

    boxes = getattr(res, "boxes", [])
    scores = getattr(res, "scores", [])
    txts = getattr(res, "txts", [])

    items = []
    for t, s, b in zip(txts, scores, boxes):
        if s < 0.4:
            continue
        text = t.strip()
        ymin = min(pt[1] for pt in b)
        xmin = min(pt[0] for pt in b)
        ymax = max(pt[1] for pt in b)
        xmax = max(pt[0] for pt in b)
        items.append({"text": text, "score": s, "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax})

    if not items:
        return {}

    items.sort(key=lambda it: it["ymin"])

    title = ""
    composer = ""
    tempo_mark = ""
    tempo_bpm = None  # only what the page itself says
    parts = []
    chords = []

    # Check top area for title, composer, and tempo
    top_items = [it for it in items if it["ymin"] < 300]
    for it in top_items:
        txt = it["text"]
        low = txt.lower()

        # Tempo check
        for term, bpm in TEMPO_TERMS.items():
            if term in low and not tempo_mark:
                tempo_mark = term.capitalize()
                tempo_bpm = bpm
                break
        if "♩" in txt or "bpm" in low or "= " in txt:
            m = re.search(r"=\s*(\d+)", txt)
            if m:
                tempo_bpm = int(m.group(1))
                tempo_mark = f"♩ = {tempo_bpm}"

        # Composer / Arranger check
        if any(w in low for w in ["composer", "arranger", "by ", "music by", " : "]):
            composer = txt
        elif not title and len(txt) > 3 and not any(term in low for term in TEMPO_TERMS):
            title = txt

    if not title and top_items:
        for it in top_items:
            if it["text"] != composer and it["text"] != tempo_mark:
                title = it["text"]
                break

    for it in items:
        txt = it["text"]
        low = txt.lower()
        # Parts (e.g. Trumpet, Violins, Bass)
        if any(pk in low for pk in PART_KEYWORDS) and len(txt) < 30:
            if txt not in parts:
                parts.append(txt)
        # Chords
        c_clean = txt.replace("min", "m")
        if CHORD_REGEX.match(c_clean) and len(txt) <= 6:
            chords.append({"name": c_clean, "ymin": it["ymin"], "xmin": it["xmin"]})

    return {
        "title": title or "Sheet Music",
        "composer": composer,
        "tempo_mark": tempo_mark,
        "tempo_bpm": tempo_bpm,
        "parts": parts,
        "chords": chords,
    }


def _make_harmony_element(chord_name: str) -> ET.Element:
    """Builds a MusicXML <harmony> element for chord symbol."""
    harmony = ET.Element("harmony", {"default-y": "30"})
    root = ET.SubElement(harmony, "root")
    root_step = ET.SubElement(root, "root-step")
    root_step.text = chord_name[0].upper()
    rest = chord_name[1:]
    if rest.startswith("#"):
        root_alt = ET.SubElement(root, "root-alter")
        root_alt.text = "1"
        rest = rest[1:]
    elif rest.startswith("b") or rest.startswith("-"):
        root_alt = ET.SubElement(root, "root-alter")
        root_alt.text = "-1"
        rest = rest[1:]

    kind = ET.SubElement(harmony, "kind")
    if rest == "m":
        kind.set("text", "m")
        kind.text = "minor"
    elif rest == "7":
        kind.set("text", "7")
        kind.text = "dominant"
    elif rest in ("maj7", "M7"):
        kind.set("text", "maj7")
        kind.text = "major-seventh"
    elif rest == "m7":
        kind.set("text", "m7")
        kind.text = "minor-seventh"
    elif rest == "dim":
        kind.set("text", "dim")
        kind.text = "diminished"
    elif rest in ("sus4", "sus"):
        kind.set("text", "sus4")
        kind.text = "suspended-fourth"
    else:
        kind.text = "major"
    return harmony


def inject_ocr_into_musicxml(xml_str: str, ocr_data: dict) -> str:
    """Injects OCR title, composer, tempo, parts, and chords into MusicXML."""
    if not ocr_data:
        return xml_str
    try:
        root = ET.fromstring(xml_str.encode("utf-8"))

        # 1. Title
        title = ocr_data.get("title")
        if title:
            work = root.find("work")
            if work is None:
                work = ET.Element("work")
                root.insert(0, work)
            work_title = work.find("work-title")
            if work_title is None:
                work_title = ET.SubElement(work, "work-title")
            work_title.text = title

            mov_title = root.find("movement-title")
            if mov_title is not None:
                mov_title.text = title

        # 2. Composer
        composer = ocr_data.get("composer")
        if composer:
            ident = root.find("identification")
            if ident is None:
                ident = ET.SubElement(root, "identification")
            creator = ident.find("creator[@type='composer']")
            if creator is None:
                creator = ET.SubElement(ident, "creator", {"type": "composer"})
            creator.text = composer

        # 3. Part names
        parts = ocr_data.get("parts", [])
        if parts:
            part_list = root.find("part-list")
            if part_list is not None:
                score_parts = part_list.findall("score-part")
                if len(score_parts) == len(parts):
                    for sp, p_name in zip(score_parts, parts):
                        pname_el = sp.find("part-name")
                        if pname_el is not None:
                            pname_el.text = p_name
                elif len(score_parts) == 1:
                    pname_el = score_parts[0].find("part-name")
                    if pname_el is not None:
                        pname_el.text = " / ".join(parts)

        # 4. Tempo in Measure 1
        tempo_mark = ocr_data.get("tempo_mark") or ""
        tempo_bpm = ocr_data.get("tempo_bpm")

        part_el = root.find("part")
        if part_el is not None:
            first_m = part_el.find("measure")
            if first_m is not None:
                if tempo_mark or tempo_bpm:  # nothing invented when the page shows no tempo
                    dir_el = ET.Element("direction", {"placement": "above"})
                    dir_type = ET.SubElement(dir_el, "direction-type")
                    words = ET.SubElement(dir_type, "words", {"font-size": "12", "font-weight": "bold"})
                    words.text = tempo_mark or f"♩ = {tempo_bpm}"
                    if tempo_bpm:
                        ET.SubElement(dir_el, "sound", {"tempo": str(tempo_bpm)})
                    first_m.insert(0, dir_el)

                # 5. Chords
                chords = ocr_data.get("chords", [])
                if chords:
                    measures = part_el.findall("measure")
                    # Distribute chords into measures
                    for i, chord_info in enumerate(chords):
                        c_name = chord_info["name"]
                        target_m = measures[min(i * 2, len(measures) - 1)] if measures else first_m
                        h_el = _make_harmony_element(c_name)
                        target_m.insert(0, h_el)

        return ET.tostring(root, encoding="utf-8", xml_declaration=True).decode("utf-8")
    except Exception as e:
        logger.warning("Failed to inject OCR data into MusicXML: %s", e)
        return xml_str


def restructure_sequential_staves_to_parts(xml_str: str, ocr_data: dict) -> str:
    """Detects when an OMR engine outputs multi-staff systems sequentially into a single part,

    and regroups them into parallel <part> tracks.
    """
    try:
        root = ET.fromstring(xml_str.encode("utf-8"))
        parts = root.findall("part")
        if len(parts) != 1:
            return xml_str

        single_part = parts[0]
        measures = single_part.findall("measure")
        part_names = ocr_data.get("parts", [])
        num_parts = len(part_names) if len(part_names) in (2, 3, 4, 5, 6) else 5

        if len(measures) < num_parts * 2:
            return xml_str

        measures_per_part = len(measures) // num_parts
        if measures_per_part * num_parts != len(measures):
            return xml_str

        # Build new part-list
        part_list = root.find("part-list")
        if part_list is not None:
            part_list.clear()
            for idx in range(num_parts):
                p_name = part_names[idx] if idx < len(part_names) else f"Part {idx + 1}"
                sp = ET.SubElement(part_list, "score-part", {"id": f"P{idx + 1}"})
                pname_el = ET.SubElement(sp, "part-name")
                pname_el.text = p_name

        root.remove(single_part)
        for idx in range(num_parts):
            new_part = ET.SubElement(root, "part", {"id": f"P{idx + 1}"})
            part_measures = measures[idx * measures_per_part:(idx + 1) * measures_per_part]
            for m_idx, m in enumerate(part_measures):
                m.set("number", str(m_idx + 1))
                new_part.append(m)

        return ET.tostring(root, encoding="utf-8", xml_declaration=True).decode("utf-8")
    except Exception as e:
        logger.warning("Failed to restructure multi-staff MusicXML: %s", e)
        return xml_str


def reader_command() -> str | None:
    """The score-reader program: SHEET_READER_CMD if set, else the one on PATH. None when it isn't installed."""
    named = os.environ.get("SHEET_READER_CMD", "").strip()
    return shutil.which(named or "score-reader")


def _read_page(reader: str, image: str, work: str, meter: str = "", notes: list | None = None) -> tuple[str | None, dict | None]:
    """Runs the reader once: (MusicXML, its first page of JSON), or (None, None) when it finds no music."""
    out, data = os.path.join(work, "page.musicxml"), os.path.join(work, "page.json")
    for old in (out, data):
        if os.path.exists(old):
            os.remove(old)
    extra = []
    if meter:
        known = os.path.join(work, "annotations.json")
        with open(known, "w", encoding="utf-8") as f:
            json.dump(notes, f)
        extra = ["--meter", meter, "--annotations", known]
    proc = subprocess.run(
        [reader, image, "-o", data, "--musicxml", out, "--threads", str(min(8, os.cpu_count() or 2)), *extra],
        cwd=work, capture_output=True, text=True, errors="replace", timeout=SCAN_TIMEOUT_SECONDS,
    )
    if proc.returncode != 0 or not os.path.exists(out):
        logger.error("score-reader failed (%s): %s", proc.returncode, (proc.stderr or proc.stdout)[-1500:])
        return None, None
    with open(out, encoding="utf-8") as f:
        xml = f.read()
    try:
        with open(data, encoding="utf-8") as f:
            return xml, json.load(f)["pages"][0]
    except (OSError, ValueError, KeyError, IndexError):
        return xml, None


def _repair(xml: str, page: dict, image: str) -> tuple[str, dict]:
    import cv2

    return sheet_repair.fix(xml, page, cv2.imread(image, cv2.IMREAD_GRAYSCALE))


def _add_chords(xml: str, page: dict, image: str) -> str:
    import cv2
    from rapidocr import RapidOCR

    return sheet_photo.put_chords(xml, sheet_photo.chord_symbols(cv2.imread(image, cv2.IMREAD_GRAYSCALE), page, RapidOCR()))


def scan(image_path: str, on_progress=None) -> str:
    """Reads one image (png/jpg/webp/bmp/tiff) and returns enriched MusicXML text."""
    report = on_progress or (lambda _stage, _pct, _eta=None: None)

    reader = reader_command()
    if reader is None:
        raise ImportError("score-reader is not installed")

    report("ocr", 15, 90.0)
    ocr_data = extract_sheet_text(image_path)

    report("omr", 40, 75.0)
    with tempfile.TemporaryDirectory(prefix="wilsify_omr_") as work:
        ext = os.path.splitext(image_path)[1].lower() or ".png"
        local = os.path.join(work, f"page{ext}")
        shutil.copyfile(image_path, local)
        ready = os.path.join(work, "ready.png")
        try:
            if sheet_photo.prepare(local, ready):
                local = ready
        except Exception as e:  # read the original instead
            logger.warning("Could not prepare the sheet photo: %s", e)
        with _scan_lock:
            try:
                xml, page = _read_page(reader, local, work)
                if xml is None and local == ready:  # the prepared page can't be read: try the original
                    local = os.path.join(work, f"page{ext}")
                    xml, page = _read_page(reader, local, work)
                meter = sheet_photo.guess_meter(page) if page else None
                if meter:
                    report("omr", 65, 60.0)
                    again, page_again = _read_page(reader, local, work, meter, sheet_photo.annotations(page, meter))
                    if again:
                        xml, page = again, page_again
            except subprocess.TimeoutExpired:
                raise SheetScanError("Reading that page took too long. Try a smaller, sharper photo of one page.")
        if xml is None:
            raise SheetScanError("Couldn't find any music in that picture. Use a straight, well-lit photo of one page of printed notes.")
        if page:
            try:
                xml, page = _repair(xml, page, local)
            except Exception as e:  # the reader's own result still plays
                logger.warning("Could not correct the sheet: %s", e)
            try:
                xml = _add_chords(xml, page, local)
            except Exception as e:
                logger.warning("Could not read the chord names: %s", e)

    if "<note" not in xml:
        raise SheetScanError("Couldn't find any notes in that picture. Use a straight, well-lit photo of one page of printed notes.")

    report("enrich", 85, 3.0)
    # Score Reader already separates the parts and puts each chord symbol on its beat
    enriched_xml = inject_ocr_into_musicxml(xml, {**ocr_data, "chords": []})
    report("complete", 100, 0.0)
    return enriched_xml
