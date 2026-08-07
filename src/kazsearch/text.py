"""Phonological primitives: vowels, harmony, syllables, prefix tables.

Port of ``core/src/text.rs`` from pg_kazsearch.

One porting decision runs through this whole package: the Rust original indexes
everything by **UTF-8 byte offset**, because it slices `&str` directly. Python
strings are sequences of code points, so every offset here is a **character
index** instead. The two are not interchangeable — Cyrillic is two bytes per
character in UTF-8 — but nothing in the algorithm depends on byte-ness, only on
"a position in the word", so the translation is exact as long as it is applied
consistently. Suffix lengths, prefix tables and candidate lengths are therefore
all in characters.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

# Harmony classes, mirroring rules.rs
HARM_ANY = 0
HARM_BACK = 1
HARM_FRONT = 2

BACK_VOWELS = frozenset("аоұыу")
FRONT_VOWELS = frozenset("әеөүіиё")
GLIDES = frozenset("уию")
LOAN_VOWELS = frozenset("яэ")

# The Rust MAX_STEM_BYTES is 128 bytes. Kazakh Cyrillic is two bytes per
# character in UTF-8, so the equivalent character bound is 64. Words this long
# are skipped rather than explored, exactly as in the original.
MAX_STEM_CHARS = 64


def is_back_vowel(ch: str) -> bool:
    return ch in BACK_VOWELS


def is_front_vowel(ch: str) -> bool:
    return ch in FRONT_VOWELS


def is_vowel(ch: str) -> bool:
    return ch in BACK_VOWELS or ch in FRONT_VOWELS


def is_loan_vowel(ch: str) -> bool:
    return ch in LOAN_VOWELS


def is_vocalic(ch: str) -> bool:
    """Vowel including loan vowels (я/э).

    Used by guards that care whether a stem ends in a vowel sound at all,
    rather than which harmony class it belongs to.
    """
    return is_vowel(ch) or is_loan_vowel(ch)


def is_glide(ch: str) -> bool:
    return ch in GLIDES


def count_syllables(s: str) -> int:
    return sum(1 for c in s if is_vowel(c) or is_loan_vowel(c))


def strong_vowel_class(s: str) -> bool | None:
    """Harmony class of the last harmony-bearing vowel.

    ``True`` = back, ``False`` = front, ``None`` = no strong vowel at all.
    Glide-only loanwords like ``туризм`` are harmony-neutral and accept
    suffixes of either class; without the ``None`` case they would be
    unstemmable. Loan vowels take a class rather than being invisible: я
    patterns back (идеяға), э patterns front.
    """
    cls: bool | None = None
    for ch in s:
        if is_glide(ch):
            continue
        if is_back_vowel(ch) or ch == "я":
            cls = True
        elif is_front_vowel(ch) or ch == "э":
            cls = False
    return cls


def word_is_back(s: str) -> bool:
    cls = strong_vowel_class(s)
    return True if cls is None else cls


def tail_is_back(s: str) -> bool:
    """Harmony class of the final vowel, used by the 4+ syllable fallback."""
    last_two: list[str] = ["", ""]
    n = 0
    for ch in s:
        if is_glide(ch):
            continue
        if is_back_vowel(ch) or is_front_vowel(ch) or is_loan_vowel(ch):
            last_two[0] = last_two[1]
            last_two[1] = ch
            n += 1
    if n == 0:
        return True
    if is_loan_vowel(last_two[1]):
        return is_back_vowel(last_two[0]) if last_two[0] else True
    return is_back_vowel(last_two[1])


def harmony_ok(s: str, harmony: int) -> bool:
    """Scalar form of the harmony check (the BFS uses the table version)."""
    if harmony == HARM_ANY:
        return True
    if not s:
        return False
    full_back = strong_vowel_class(s)
    if full_back is None:
        return True
    if harmony == HARM_BACK and full_back:
        return True
    if harmony == HARM_FRONT and not full_back:
        return True
    if count_syllables(s) >= 4:
        tb = tail_is_back(s)
        return tb if harmony == HARM_BACK else not tb
    return False


@dataclass(slots=True)
class PrefixTables:
    """Prefix sums indexed by character offset ``i`` over ``s[:i]``.

    Precomputing these turns every harmony and length check inside the BFS
    into an O(1) lookup instead of a rescan of the prefix.
    """

    syll: list[int]
    harm_back: list[bool]
    tail_back: list[bool]
    has_strong: list[bool]

    def harmony_ok_at(self, i: int, harmony: int) -> bool:
        """O(1) equivalent of ``harmony_ok(s[:i], harmony)``."""
        if harmony == HARM_ANY:
            return True
        if i == 0:
            return False
        # Harmony-neutral prefix (glide-only vowels): accept either class,
        # otherwise no classed ending can ever attach.
        if not self.has_strong[i]:
            return True
        full_back = self.harm_back[i]
        if harmony == HARM_BACK and full_back:
            return True
        if harmony == HARM_FRONT and not full_back:
            return True
        if self.syll[i] >= 4:
            tb = self.tail_back[i]
            return tb if harmony == HARM_BACK else not tb
        return False


def fill_prefix_tables(s: str) -> PrefixTables:
    """Build :class:`PrefixTables` for ``s``, indexed by character offset."""
    n = len(s)
    syll = [0] * (n + 1)
    harm_back = [True] * (n + 1)
    tail_back = [True] * (n + 1)
    has_strong = [False] * (n + 1)

    nsyll = 0
    wb_back = True
    strong_seen = False
    last_two = ["", ""]

    for i, ch in enumerate(s):
        if is_vowel(ch) or is_loan_vowel(ch):
            nsyll += 1

        if not is_glide(ch):
            if is_back_vowel(ch) or ch == "я":
                wb_back = True
                strong_seen = True
            elif is_front_vowel(ch) or ch == "э":
                wb_back = False
                strong_seen = True
            if is_back_vowel(ch) or is_front_vowel(ch) or is_loan_vowel(ch):
                last_two[0] = last_two[1]
                last_two[1] = ch

        if not last_two[1]:
            tb = True
        elif is_loan_vowel(last_two[1]):
            tb = is_back_vowel(last_two[0]) if last_two[0] else True
        else:
            tb = is_back_vowel(last_two[1])

        syll[i + 1] = nsyll
        harm_back[i + 1] = wb_back
        tail_back[i + 1] = tb
        has_strong[i + 1] = strong_seen

    return PrefixTables(syll=syll, harm_back=harm_back, tail_back=tail_back,
                        has_strong=has_strong)


def lower_kazakh(word: str) -> str:
    """Lowercase with the Turkic dotted/dotless I convention, then NFC.

    Python's ``str.lower`` maps ``I`` to ``i``, which is wrong for Kazakh Latin
    where ``I`` is the dotless letter and lowercases to ``ı``.
    """
    out: list[str] = []
    for ch in word:
        if ch == "I":
            out.append("ı")
        elif ch == "İ":
            out.append("i")
        else:
            out.append(ch.lower())
    return unicodedata.normalize("NFC", "".join(out))
