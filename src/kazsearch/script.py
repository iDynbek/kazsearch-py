"""Script detection and Latin→Cyrillic transliteration.

Port of ``core/src/script.rs``.

Kazakh is written in both Cyrillic and (increasingly) Latin. The stemmer works
in Cyrillic only, so Latin input is transliterated first and always stems to a
Cyrillic root — that way ``almalar`` and ``алмалар`` meet at the same index
term.

Two Latin letters are genuinely ambiguous: ``h`` is either х or һ, and ``i`` is
either и or й. Rather than guess, every combination is generated and the
stemmer picks whichever candidate scores best, which is why this returns a
*list*.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .text import lower_kazakh

MAX_LATIN_CANDIDATES = 32


class ScriptClass(Enum):
    CYRILLIC = "cyrillic"
    LATIN = "latin"
    MIXED = "mixed"
    UNSUPPORTED = "unsupported"


# Letters unique to the modern Kazakh Latin orthography. Their presence is
# strong evidence the token really is Kazakh rather than an English word.
DIACRITIC_MARKERS = frozenset("äöüūğşñı")

LATIN_CHAR_OPTIONS: dict[str, tuple[str, ...]] = {
    "a": ("а",), "ä": ("ә",), "b": ("б",), "d": ("д",), "e": ("е",),
    "f": ("ф",), "g": ("г",), "ğ": ("ғ",), "h": ("х", "һ"), "ı": ("і",),
    "i": ("и", "й"), "j": ("ж",), "k": ("к",), "l": ("л",), "m": ("м",),
    "n": ("н",), "ñ": ("ң",), "o": ("о",), "ö": ("ө",), "p": ("п",),
    "q": ("қ",), "r": ("р",), "s": ("с",), "ş": ("ш",), "t": ("т",),
    "u": ("у",), "ū": ("ұ",), "ü": ("ү",), "v": ("в",), "w": ("у",),
    "y": ("ы",), "z": ("з",),
}


@dataclass(slots=True)
class LatinAnalysis:
    candidates: list[str] = field(default_factory=list)
    has_diacritic: bool = False
    has_q_or_w: bool = False


@dataclass(slots=True)
class InputAnalysis:
    lowered: str
    script_class: ScriptClass
    latin: LatinAnalysis | None = None


def is_cyrillic_letter(ch: str) -> bool:
    return "Ѐ" <= ch <= "ӿ" or "Ԁ" <= ch <= "ԯ"


def is_latin_letter(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch in DIACRITIC_MARKERS


def classify_script(s: str) -> ScriptClass:
    """Any non-letter, or a letter from a third script, makes it unsupported."""
    has_cyr = has_lat = False
    for ch in s:
        if not ch.isalpha():
            return ScriptClass.UNSUPPORTED
        if is_cyrillic_letter(ch):
            has_cyr = True
        elif is_latin_letter(ch):
            has_lat = True
        else:
            return ScriptClass.UNSUPPORTED
    if has_cyr and has_lat:
        return ScriptClass.MIXED
    if has_cyr:
        return ScriptClass.CYRILLIC
    if has_lat:
        return ScriptClass.LATIN
    return ScriptClass.UNSUPPORTED


def transliterate_latin(s: str) -> LatinAnalysis | None:
    """Expand Latin text into every Cyrillic reading.

    Returns ``None`` when a character has no mapping, or when the ambiguity
    blows past ``MAX_LATIN_CANDIDATES`` — both mean "do not guess", and the
    caller leaves the token unstemmed.
    """
    candidates: list[str] = [""]
    has_diacritic = False
    has_q_or_w = False

    for ch in s:
        if ch in DIACRITIC_MARKERS:
            has_diacritic = True
        if ch in ("q", "w"):
            has_q_or_w = True

        options = LATIN_CHAR_OPTIONS.get(ch)
        if options is None:
            return None

        nxt: list[str] = []
        for base in candidates:
            for mapped in options:
                if len(nxt) >= MAX_LATIN_CANDIDATES:
                    return None
                nxt.append(base + mapped)
        candidates = nxt

    if not candidates:
        return None

    seen: set[str] = set()
    deduped = [c for c in candidates if not (c in seen or seen.add(c))]
    return LatinAnalysis(deduped, has_diacritic, has_q_or_w)


def analyze_input(word: str) -> InputAnalysis:
    lowered = lower_kazakh(word)
    cls = classify_script(lowered)
    latin = transliterate_latin(lowered) if cls is ScriptClass.LATIN else None
    return InputAnalysis(lowered=lowered, script_class=cls, latin=latin)
