"""Dictionary of known lemmas — the stemmer's safety valve.

Port of ``core/src/lexicon.rs``.

The lexicon is what stops the BFS from over-stripping: a candidate that lands
on a real dictionary word is preferred, and an input that *is* a dictionary
word is left alone when stripping would cost it a syllable. Without it the
scorer happily reduces ``қорған`` "fortress" to ``қор``.

The optional ``<dict>.verbs`` sibling file gates verb-root reductions so they
never land on a noun homograph.
"""

from __future__ import annotations

from pathlib import Path

from .text import MAX_STEM_CHARS


def _read_entries(path: Path) -> set[str]:
    entries: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            trimmed = line.strip()
            if not trimmed or trimmed.startswith("#"):
                continue
            if len(trimmed) >= MAX_STEM_CHARS:
                raise ValueError(f"lexicon entry too long: {trimmed!r}")
            entries.add(trimmed)
    return entries


class Lexicon:
    """A set of lemmas, plus an optional verb-root subset."""

    __slots__ = ("_entries", "_verbs")

    def __init__(self, entries: set[str] | None = None, verbs: set[str] | None = None):
        self._entries: set[str] = entries or set()
        self._verbs: set[str] = verbs or set()

    @classmethod
    def load(cls, path: str | Path) -> "Lexicon":
        """Load ``path``, plus ``path.verbs`` if it exists alongside."""
        path = Path(path)
        entries = _read_entries(path)
        verbs_path = path.with_name(path.name + ".verbs")
        verbs = _read_entries(verbs_path) if verbs_path.is_file() else set()
        return cls(entries, verbs)

    def contains(self, word: str) -> bool:
        return word in self._entries

    __contains__ = contains

    def is_verb_root(self, word: str) -> bool:
        """Known verb root, falling back to plain membership without a verb set."""
        if not self._verbs:
            return word in self._entries
        return word in self._verbs

    def has_verb_set(self) -> bool:
        return bool(self._verbs)

    def insert(self, word: str) -> None:
        self._entries.add(word)

    def insert_verb(self, word: str) -> None:
        self._verbs.add(word)
        self._entries.add(word)

    def __len__(self) -> int:
        return len(self._entries)
