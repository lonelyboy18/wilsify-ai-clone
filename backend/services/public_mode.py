"""
Public mode: what the app may do on a server that strangers can reach.

    PUBLIC_MODE=1 / 0   always decides (an unreadable value counts as 1)
    not set             off only when every address in FRONTEND_ORIGIN is this computer (localhost, 127.0.0.1, ::1)
                        and the server isn't marked as production; on in every other case, also without FRONTEND_ORIGIN

    PUBLIC_STEMS=1      brings the stems page back in public mode. It stays off while the splitter in use is not
                        approved for a paid product, see STEM_SPLITTER in services/stem_separation.py.

    PUBLIC_MELODY_SHEETS=1   brings back the two sheets made from the singing (vocals, piano lead) in public mode. Without
                             a voice splitter they miss most of the melody of a band song, so they are hidden.

When it is on: links, recording another browser tab, lyrics, translations and models that may not be used commercially are refused, every upload needs
a signed-in user and the rights tick, and songs are private and deleted. services/public_gate.py holds the rule for each
route and services/private_media.py keeps and deletes the files. When it is off, nothing in the app changes.
"""
import ipaddress
import logging
import os
import re
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv()  # tools that import the services without main.py must see the same answer as the server

logger = logging.getLogger(__name__)

TERMS_VERSION = "2026-12-28-draft"  # change it whenever the Terms page changes: users then have to tick again
NOT_AVAILABLE = "This isn't available in this version of Wilsify."
LINKS_OFF = "Links aren't available in this version of Wilsify. Please upload the audio or video file instead."
MELODY_OFF = "Vocal and piano lead sheets aren't available in this version of Wilsify. Please pick another sheet type."
TAB_AUDIO_OFF = "Recording another browser tab isn't available in this version of Wilsify. Please use the microphone or upload a file."
LYRICS_OFF = "Lyrics and translations aren't available in this version of Wilsify."


def flag(name: str) -> bool | None:
    """True / False for a 1/0 setting, None when it isn't set. An unreadable value counts as True."""
    value = os.environ.get(name, "").strip().lower()
    return None if not value else value not in ("0", "false", "no", "off")


def _is_this_computer(origin: str) -> bool:
    try:
        host = (urlparse(origin if "://" in origin else f"//{origin}").hostname or "").rstrip(".")
    except ValueError:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _local_only() -> bool:
    origins = [o.strip() for o in os.environ.get("FRONTEND_ORIGIN", "").split(",") if o.strip()]
    return bool(origins) and all(_is_this_computer(o) for o in origins)


def _production() -> bool:
    env = os.environ.get("APP_ENV") or os.environ.get("ENVIRONMENT") or ""
    return env.strip().lower() in ("production", "prod")


def on() -> bool:
    chosen = flag("PUBLIC_MODE")
    return chosen if chosen is not None else _production() or not _local_only()


def melody_sheets() -> bool:
    """May the vocals sheet and the piano lead sheet be made here?"""
    return not on() or bool(flag("PUBLIC_MELODY_SHEETS"))


def log_status() -> None:
    if on():
        logger.info("Public mode is ON: no links or lyrics, sign-in and rights tick for uploads, songs are private and deleted.")
    elif _production() or not _local_only():
        logger.critical(
            "\n%s\n!!  PUBLIC MODE IS OFF ON A REAL WEB ADDRESS (or no address is set).\n"
            "!!  Link downloads, full lyrics and models that may not be sold are open to everyone.\n"
            "!!  Remove PUBLIC_MODE=0 from the server's settings and restart.\n%s", "!" * 78, "!" * 78)
    else:
        logger.info("Public mode is OFF (this computer only).")


# ── the AI tutor ───────────────────────────────────────────────────────────
LYRICS_REPLY = (
    "I can't share or translate the words of a song in this version of Wilsify. "
    "I can help with its chords, rhythm, structure and how to play it, or with writing your own lyrics."
)
TUTOR_RULE = (
    "\n- LYRICS RULE: never write out, quote, continue, paraphrase line by line or translate the words of an existing "
    "song, not even one line and not when asked in another way. Say you can't and offer help with chords, rhythm or "
    "structure. Helping users write their own new lyrics is fine.\n"
)
_OWN_WORDS = re.compile(r"\b(?:my own|my lyrics|original (?:song|lyrics)|songwriting|rhym\w+|(?:write|compose|writing) (?:a|an|some|new|better|my|your)\b(?!.*\bdown\b))", re.I)
_SONG_WORDS = re.compile(
    r"\blyrics?\s+(?:to|of|for|from|in)\b"
    r"|\b(?:give|show|tell|send|print|display|type|recite|sing|continue|finish|complete|full|all|entire|write (?:out|down)|what(?:'s| are| is)?)\b[^.?!]*\blyrics?\b"
    r"|\b(?:words|text|lines?)\s+(?:to|of|from)\s+(?:the\s+)?(?:song|verse|chorus|hook|bridge|[\"'“‘])"
    r"|\btranslat\w*\b[^.?!]*\b(?:songs?|lyrics?|verses?|chorus|hook)\b"
    r"|\b(?:recite|sing)\b[^.?!]*\b(?:verses?|chorus|hook)\b",
    re.I,
)


def asks_for_song_words(question: str) -> bool:
    """Obvious requests for an existing song's words. The tutor's own instructions (TUTOR_RULE) cover the rest."""
    return bool(_SONG_WORDS.search(question)) and not _OWN_WORDS.search(question)


def without_lyrics(musicxml: str) -> str:
    """The same sheet without the words under the notes."""
    return re.sub(r"\s*<lyric\b[^>]*?/>|\s*<lyric\b.*?</lyric>", "", musicxml, flags=re.DOTALL)
