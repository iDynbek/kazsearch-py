"""Ladder stemming: keep every rung, not just the winner.

:func:`kazsearch.stem` commits to one analysis. When its scorer picks wrong the
term is simply lost — and it picks wrong in both directions:

``маманда``    → ``мама``   over-stripped past the real root ``маман``
``жанышта``    → ``жанышта`` under-stripped, never reaching ``жаныш``

In both cases the *correct* root was reachable in the BFS; only the scoring
rejected it. A ladder keeps all of them::

    ladder("саһатымыз")  ->  ['саһатымыз', 'саһаты', 'саһат', 'саһа']

Indexing every rung and querying with every rung means the two sides meet
whenever they agree at *any* depth, which no longer depends on the scorer
making the same call for the inflected and the base form.

This is additive: :func:`kazsearch.stem` is untouched, so its byte-for-byte
parity with the Rust reference still holds.

The cost is precision — deeper rungs are shorter and collide with unrelated
words — so rungs carry their depth and callers are expected to rank by it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from . import explore as ex
from .rules import NOUN_LAYERS, VERB_LAYERS, POSS_VOWEL_SUFFIXES
from .script import ScriptClass, analyze_input
from .stemmer import StemConfig, restore_lexicon_vowel, stem
from .text import MAX_STEM_CHARS, fill_prefix_tables

# Rungs below this many characters are too short to identify anything.
MIN_RUNG_CHARS = 2


@dataclass(frozen=True, slots=True)
class Rung:
    """One reachable analysis of a word."""

    form: str
    steps: int      # how many suffixes were stripped to get here (0 = input)

    def __str__(self) -> str:  # pragma: no cover - convenience only
        return self.form


def _reachable(word: str, cfg: StemConfig) -> dict[str, int]:
    """Every candidate the BFS can reach, mapped to its shallowest depth.

    This mirrors :func:`kazsearch.explore.explore_track_best` exactly — same
    guards, same layer transitions — but records every state instead of
    scoring them. Any divergence here would make the ladder inconsistent with
    what the stemmer itself considers legal.
    """
    length = len(word)
    prefix = fill_prefix_tables(word)
    max_steps = min(max(cfg.max_steps, 1), 16)
    out: dict[str, int] = {}

    for layers, noun_track in ((NOUN_LAYERS, True), (VERB_LAYERS, False)):
        nlayer = len(layers)
        start = ex.Candidate(length=length,
                             penalty_flags=ex.penalty_flags_at(word, length))
        queue: deque[tuple[int, int, ex.Candidate]] = deque([(length, 0, start)])
        visit: set[tuple[int, int, int]] = {(length, 0, 0)}

        while queue:
            if len(queue) > ex.QUEUE_MAX:
                break
            st_len, state_idx, c = queue.popleft()

            form = word[: c.length]
            if len(form) >= MIN_RUNG_CHARS:
                prev = out.get(form)
                if prev is None or c.steps < prev:
                    out[form] = c.steps
                # A rung reached by stripping a possessive may need its sound
                # change undone before it looks like the real root:
                # кітабы -> кітаб -> кітап.
                if c.steps > 0 and c.nominal_inf > 0 and c.last_suffix in POSS_VOWEL_SUFFIXES:
                    repaired = ex.apply_elision_restore(ex.apply_mutation(form))
                    if len(repaired) >= MIN_RUNG_CHARS:
                        prev = out.get(repaired)
                        if prev is None or c.steps < prev:
                            out[repaired] = c.steps

            if state_idx >= nlayer or c.steps >= max_steps:
                continue

            key = (st_len, state_idx + 1, c.steps)
            if key not in visit:
                visit.add(key)
                queue.append((st_len, state_idx + 1, c))

            layer = layers[state_idx]
            if not cfg.derivation and layer.layer_id == 5:
                continue

            prefix_word = word[:st_len]
            for rule in layer.rules:
                n = len(rule.suffix)
                if n == 0 or n >= st_len or not prefix_word.endswith(rule.suffix):
                    continue
                base_len = st_len - n
                if base_len < 2 or prefix.syll[base_len] < 1:
                    continue
                if not prefix.harmony_ok_at(base_len, rule.harmony):
                    continue
                if not ex.layer_guard(layer.layer_id, rule.suffix,
                                      word[:base_len], c.steps, cfg.lexicon):
                    continue

                new_idx = ex.next_state_idx(noun_track, state_idx,
                                            layer.layer_id, rule.suffix)
                new_c = ex.Candidate(
                    length=base_len,
                    steps=c.steps + 1,
                    nominal_inf=c.nominal_inf + (1 if layer.kind == 1 else 0),
                    verbal_inf=c.verbal_inf + (1 if layer.kind == 2 else 0),
                    deriv=c.deriv + (1 if layer.kind == 3 else 0),
                    weak=c.weak + (1 if rule.weak else 0),
                    single_char=c.single_char + (1 if rule.n_chars == 1 else 0),
                    penalty_flags=ex.penalty_flags_at(word, base_len),
                    last_suffix=rule.suffix,
                    last_layer=layer.layer_id,
                )
                key = (base_len, new_idx, new_c.steps)
                if key not in visit:
                    visit.add(key)
                    queue.append((base_len, new_idx, new_c))
    return out


def rungs(word: str, cfg: StemConfig | None = None,
          max_rungs: int = 8) -> list[Rung]:
    """All plausible analyses of ``word``, shallowest (longest) first.

    The canonical :func:`stem` result is always included even when the BFS
    route to it is not a plain prefix — it can differ after vowel restoration.
    """
    cfg = cfg or StemConfig()
    if not word:
        return []

    analyzed = analyze_input(word)
    if analyzed.script_class is not ScriptClass.CYRILLIC:
        # Non-Cyrillic goes through the normal stemmer only: transliteration
        # already multiplies readings, and laddering on top of that is noise.
        s = stem(word, cfg)
        base = analyzed.lowered
        out = [Rung(base, 0)]
        if s != base:
            out.append(Rung(s, 1))
        return out

    txt = analyzed.lowered
    if len(txt) >= MAX_STEM_CHARS:
        return [Rung(txt, 0)]

    found = _reachable(txt, cfg)

    if cfg.lexicon is not None:
        # A rung that is one vowel short of a dictionary entry is really that
        # entry: орн -> орын. Add the restored form alongside.
        for form, steps in list(found.items()):
            if steps >= 2:
                restored = restore_lexicon_vowel(form, cfg.lexicon, steps)
                if restored != form and restored not in found:
                    found[restored] = steps

    canonical = stem(word, cfg)
    if canonical and canonical not in found:
        found[canonical] = max(found.values(), default=0)

    ordered = sorted(found.items(), key=lambda kv: (-len(kv[0]), kv[1], kv[0]))
    return [Rung(f, s) for f, s in ordered[:max_rungs]]


def ladder(word: str, cfg: StemConfig | None = None,
           max_rungs: int = 8) -> list[str]:
    """Just the forms — ``[input, …, deepest stem]``."""
    return [r.form for r in rungs(word, cfg, max_rungs)]
