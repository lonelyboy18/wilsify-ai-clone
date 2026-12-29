"""
Reads a chord name ("F#m7b5", "Bb", "G/B") into root, suffix and bass.

Use this instead of writing another parser. A name that isn't a chord ("N.C.", "N", "H7") gives None,
never a default root, so a mistake can't quietly turn into a C chord.
"""

import re
from typing import NamedTuple, Optional

_NATURAL = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_SHIFT = {"": 0, "#": 1, "♯": 1, "b": -1, "♭": -1}
_SYMBOL = re.compile(r"([A-G])([#♯b♭]?)([^/]*)(?:/([A-G])([#♯b♭]?))?")


class ChordSymbol(NamedTuple):
    root_pc: int  # 0-11, C = 0
    suffix: str  # as written: "", "m7", "add9"; not checked against a list of known chords
    bass_pc: int  # the slash bass, or the root when there is none


def parse_chord_symbol(symbol: Optional[str]) -> Optional[ChordSymbol]:
    m = _SYMBOL.fullmatch((symbol or "").strip())
    if not m:
        return None
    letter, accidental, suffix, bass, bass_accidental = m.groups()
    root_pc = (_NATURAL[letter] + _SHIFT[accidental]) % 12
    bass_pc = (_NATURAL[bass] + _SHIFT[bass_accidental]) % 12 if bass else root_pc
    return ChordSymbol(root_pc, suffix, bass_pc)
