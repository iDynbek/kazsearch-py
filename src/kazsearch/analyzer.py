"""Text → search terms, mirroring the ``kazakh_cfg`` Postgres configuration.

The extension wires the stemmer into a text-search configuration as::

    ALTER TEXT SEARCH CONFIGURATION kazakh_cfg
        ALTER MAPPING FOR word, hword, ...
        WITH pg_kazsearch_stop, pg_kazsearch_dict, simple;

so a token is lowercased, dropped if it is a stopword, and only then stemmed.
Order matters: stopwords are matched against the *surface* form, not the stem,
because several of them stem to something else entirely.

Numeric and URL-ish tokens are mapped to ``simple`` in the same configuration —
kept as-is rather than dropped, so dates and versions stay searchable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .lexicon import Lexicon
from .stemmer import StemConfig, stem
from .text import lower_kazakh

# A word token: letters, optionally joined by hyphens or apostrophes. Mirrors
# the compound handling in stem_separated_cyrillic, which stems the final
# element of жекпе-жек style compounds.
WORD_RE = re.compile(r"[^\W\d_]+(?:[-'’ʼ][^\W\d_]+)*", re.UNICODE)
# Tokens that are not words but must stay searchable.
NUMLIKE_RE = re.compile(r"\d[\w.,:/-]*", re.UNICODE)
TOKEN_RE = re.compile(f"{WORD_RE.pattern}|{NUMLIKE_RE.pattern}", re.UNICODE)


def load_stopwords(path: str | Path) -> frozenset[str]:
    """Load a Postgres ``.stop`` file: one lowercase word per line."""
    words: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        w = line.strip()
        if w and not w.startswith("#"):
            words.add(lower_kazakh(w))
    return frozenset(words)


@dataclass(slots=True)
class Term:
    """One indexable term and where it occurred."""

    term: str
    position: int
    surface: str


@dataclass(slots=True)
class Analyzer:
    """Tokenise, drop stopwords, stem — the indexing and query pipeline.

    Stemming is memoised. It is a pure function of the token, and real text
    repeats tokens heavily, so the cache is a large win on documents and
    changes no results. Pass ``cache=False`` to measure raw throughput.
    """

    config: StemConfig = field(default_factory=StemConfig)
    stopwords: frozenset[str] = frozenset()
    cache: bool = True
    _memo: dict[str, str] = field(default_factory=dict, repr=False)

    def stem_token(self, token: str) -> str:
        if not self.cache:
            return stem(token, self.config)
        hit = self._memo.get(token)
        if hit is None:
            hit = stem(token, self.config)
            self._memo[token] = hit
        return hit

    @classmethod
    def from_files(cls, lexicon_path: str | Path,
                   stopwords_path: str | Path | None = None,
                   **cfg_kwargs) -> "Analyzer":
        cfg = StemConfig(lexicon=Lexicon.load(lexicon_path), **cfg_kwargs)
        stops = load_stopwords(stopwords_path) if stopwords_path else frozenset()
        return cls(config=cfg, stopwords=stops)

    def tokenize(self, text: str) -> list[str]:
        return TOKEN_RE.findall(text)

    def terms(self, text: str) -> list[Term]:
        """Full analysis with positions, 1-based as in a ``tsvector``."""
        out: list[Term] = []
        pos = 0
        for raw in self.tokenize(text):
            pos += 1
            lowered = lower_kazakh(raw)
            if lowered in self.stopwords:
                continue
            if raw[0].isdigit():
                out.append(Term(lowered, pos, raw))
                continue
            out.append(Term(self.stem_token(raw), pos, raw))
        return out

    def analyze(self, text: str) -> list[str]:
        """Just the terms, in order — what you index or query with."""
        return [t.term for t in self.terms(text)]

    def tsvector(self, text: str) -> dict[str, list[int]]:
        """``{term: [positions]}``, the shape of a Postgres ``tsvector``."""
        vec: dict[str, list[int]] = {}
        for t in self.terms(text):
            vec.setdefault(t.term, []).append(t.position)
        return vec

    def matches(self, query: str, text: str) -> bool:
        """Would ``query`` match ``text``? All query terms must be present.

        Both sides run through the same pipeline, which is the point of the
        fixed-point stemmer: an inflected query and an inflected document meet
        at the same stem.
        """
        doc = set(self.analyze(text))
        q = self.analyze(query)
        return bool(q) and all(term in doc for term in q)
