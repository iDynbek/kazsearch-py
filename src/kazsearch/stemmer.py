"""The stemmer driver: track selection, fixed point, script dispatch.

Port of ``core/src/lib.rs``.

Both the noun and verb tracks are explored for every word and the better
analysis wins. On top of that sit two corrections that matter more than the
scoring itself:

* the **lexicon safety valve** — an input that is already a dictionary word is
  returned unchanged when stripping would cost it a syllable;
* a **fixed point** — one BFS pass is not idempotent (``таратқандар`` →
  ``таратқан`` but ``таратқан`` → ``тарат``), so the winner is re-stemmed until
  it stops changing. That makes ``stem(stem(w)) == stem(w)`` hold by
  construction, which is what keeps a query and the index it searches in
  agreement.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import explore as ex
from .explore import Candidate, ExploreResult, PenaltyWeights
from .lexicon import Lexicon
from .rules import NOUN_LAYERS, POSS_VOWEL_SUFFIXES, VERB_LAYERS
from .script import ScriptClass, analyze_input, is_cyrillic_letter
from .text import (
    MAX_STEM_CHARS,
    count_syllables,
    fill_prefix_tables,
    is_loan_vowel,
    is_vowel,
    strong_vowel_class,
)

SEPARATORS = ("-", "'", "’", "ʼ")


@dataclass(slots=True)
class StemConfig:
    """Knobs for :func:`stem`. Defaults match the Rust ``StemConfig``."""

    derivation: bool = True
    max_steps: int = 8
    lexicon: Lexicon | None = None
    weights: PenaltyWeights = field(default_factory=PenaltyWeights)
    cyrillic_only: bool = False


@dataclass(slots=True)
class StemOutcome:
    stem: str
    best: Candidate


def _no_strip(length: int) -> Candidate:
    return Candidate(length=length)


def strong_syllables(s: str) -> int:
    """Syllables excluding у/ю only — *not* the same as the glide-excluding
    count used inside the BFS.

    и is counted here. The two differ deliberately: this guard exists so
    ``сауда`` "trade" is not reduced to ``сау`` "healthy" merely because у
    counts as a back vowel.
    """
    return sum(1 for c in s
               if (is_vowel(c) or is_loan_vowel(c)) and c != "у" and c != "ю")


def restore_lexicon_vowel(lexeme: str, lexicon: Lexicon, steps: int) -> str:
    """Re-attach a final vowel the suffix absorbed, if that yields a lemma."""
    if steps < 2 or not lexeme or len(lexeme) >= MAX_STEM_CHARS:
        return lexeme
    if is_vowel(lexeme[-1]):
        return lexeme

    cls = strong_vowel_class(lexeme)
    if cls is True:
        candidates = ("ы", "а")
    elif cls is False:
        candidates = ("і", "е")
    else:
        candidates = ("ы", "і", "а", "е")

    for sfx in candidates:
        trial = lexeme + sfx
        if len(trial) < MAX_STEM_CHARS and lexicon.contains(trial):
            return trial
    return lexeme


def reduce_to_lexicon_root(stem_s: str, lex: Lexicon) -> str | None:
    """Collapse a stem onto the lexicon root it was derived from.

    Frequent participles and verbal nouns are themselves dictionary entries, so
    the safety valve keeps them whole and they never meet the finite forms of
    the same verb. This walks them down one more level. The two-syllable guard
    blocks participle-shaped nominal homographs (``қорған`` "fortress" → ``қор``).
    """
    if stem_s.endswith("у"):
        base = stem_s[:-1]
        if strong_syllables(base) >= 2 and lex.is_verb_root(base):
            return base
        return None
    if stem_s.endswith("ю"):
        base = stem_s[:-1]
        if strong_syllables(base) >= 2:
            root = base + "й"
            if lex.is_verb_root(root):
                return root
        return None
    for sfx in ("ған", "ген", "қан", "кен"):
        if stem_s.endswith(sfx):
            base = stem_s[: -len(sfx)]
            if strong_syllables(base) >= 2 and lex.is_verb_root(base):
                return base
            return None
    # Converb -ып/-іп/-п: only with an explicit verb set. Suffixes are tried
    # longest-first without early return — оқып parses as оқ+ып (fails, one
    # syllable) and then correctly as оқы+п.
    if lex.has_verb_set() and not lex.contains(stem_s):
        for sfx in ("ып", "іп", "п"):
            if stem_s.endswith(sfx):
                base = stem_s[: -len(sfx)]
                if strong_syllables(base) >= 2 and lex.is_verb_root(base):
                    return base
    for sfx in ("да", "де", "та", "те", "ла", "ле"):
        if stem_s.endswith(sfx):
            base = stem_s[: -len(sfx)]
            if strong_syllables(base) >= 2 and lex.contains(base):
                return base
            return None
    return None


def _undo_sound_changes(lexeme: str, best: Candidate) -> str:
    if best.nominal_inf > 0 and best.last_suffix in POSS_VOWEL_SUFFIXES:
        lexeme = ex.apply_mutation(lexeme)
        lexeme = ex.apply_elision_restore(lexeme)
    return lexeme


def _should_keep_input(candidate: Candidate, txt: str, prefix, lex: Lexicon) -> bool:
    """Is the input itself a lemma that stripping would damage?"""
    if not lex.contains(txt):
        return False
    length = len(txt)
    shallow_ambiguous = candidate.steps == 1 and prefix.syll[length] <= 2
    lost_syllables = prefix.syll[candidate.length] < prefix.syll[length]
    return shallow_ambiguous or lost_syllables


def _pick_best_lexhit(noun: ExploreResult, verb: ExploreResult, original_chars: int,
                      prefix, weights) -> Candidate | None:
    nc, vc = noun.best_lexhit, verb.best_lexhit
    if nc is not None and vc is not None:
        np = ex.candidate_penalty(nc, original_chars, False, prefix, weights)
        vp = ex.candidate_penalty(vc, original_chars, True, prefix, weights)
        return vc if ex.candidate_beats(vc, nc, vp, np, prefix) else nc
    return nc if nc is not None else vc


def _pick_best_scored(noun: ExploreResult, verb: ExploreResult, txt: str,
                      original_chars: int, prefix, weights,
                      lexicon: Lexicon | None) -> Candidate:
    np = ex.candidate_penalty(noun.best_scored, original_chars, False, prefix, weights)
    vp = ex.candidate_penalty(verb.best_scored, original_chars, True, prefix, weights)
    best = (verb.best_scored
            if ex.candidate_beats(verb.best_scored, noun.best_scored, vp, np, prefix)
            else noun.best_scored)

    if lexicon is not None and lexicon.contains(txt):
        only_single_char = best.steps > 0 and best.single_char == best.steps
        lost_syllables = prefix.syll[best.length] < prefix.syll[len(txt)]
        hits_lex = ex.candidate_hits_lexicon(best, txt, lexicon)
        if (not hits_lex) or only_single_char or lost_syllables:
            return _no_strip(len(txt))
    return best


def _select_best(noun: ExploreResult, verb: ExploreResult, txt: str,
                 original_chars: int, prefix, cfg: StemConfig) -> Candidate:
    lex = cfg.lexicon
    if lex is None:
        return _pick_best_scored(noun, verb, txt, original_chars, prefix,
                                 cfg.weights, None)

    if noun.best_lexhit is None and verb.best_lexhit is None:
        return _pick_best_scored(noun, verb, txt, original_chars, prefix,
                                 cfg.weights, lex)

    bl = _pick_best_lexhit(noun, verb, original_chars, prefix, cfg.weights)
    if bl is None:
        return _pick_best_scored(noun, verb, txt, original_chars, prefix,
                                 cfg.weights, lex)
    if _should_keep_input(bl, txt, prefix, lex):
        return _no_strip(len(txt))
    return bl


def stem_canonical(txt: str, cfg: StemConfig) -> StemOutcome:
    """One BFS pass over both tracks, plus post-strip repairs."""
    length = len(txt)

    # Adversarially long tokens: skip exploration entirely.
    if length >= MAX_STEM_CHARS:
        return StemOutcome(txt, _no_strip(length))

    prefix = fill_prefix_tables(txt)
    if prefix.syll[length] < 2:
        return StemOutcome(txt, _no_strip(length))

    noun = ex.explore_track_best(txt, length, NOUN_LAYERS, cfg, True, prefix)
    verb = ex.explore_track_best(txt, length, VERB_LAYERS, cfg, False, prefix)

    best = _select_best(noun, verb, txt, length, prefix, cfg)
    if best.steps == 0:
        return StemOutcome(txt, _no_strip(length))

    lexeme = txt[: best.length]
    lexeme = _undo_sound_changes(lexeme, best)
    if cfg.lexicon is not None:
        lexeme = restore_lexicon_vowel(lexeme, cfg.lexicon, best.steps)

    return StemOutcome(lexeme, best)


def stem_cyrillic(txt: str, cfg: StemConfig) -> StemOutcome:
    """Fixed-point driver — re-stem the winner until it stabilises.

    Only meaningful with a lexicon: the safety valve is what stops repeated
    passes from compounding into overstemming.
    """
    first = stem_canonical(txt, cfg)
    lex = cfg.lexicon
    if lex is None:
        return first

    cur = reduce_to_lexicon_root(first.stem, lex) or first.stem

    seen: list[str] = []
    for _ in range(4):
        if not cur:
            break
        nxt = stem_canonical(cur, cfg).stem
        reduced = reduce_to_lexicon_root(nxt, lex)
        if reduced is not None:
            nxt = reduced
        if nxt == cur:
            break
        if nxt in seen:
            # Oscillation (stem <-> repaired form). Pick a deterministic
            # representative so both cycle members map to the same stem.
            if (len(nxt.encode("utf-8")), nxt) < (len(cur.encode("utf-8")), cur):
                cur = nxt
            break
        seen.append(cur)
        cur = nxt

    return StemOutcome(cur, first.best)


def stem_separated_cyrillic(lowered: str, cfg: StemConfig) -> str | None:
    """Stem the last element of a hyphenated/apostrophised compound.

    ``жекпе-жекте``, ``көші-қонның``: Kazakh inflects only the final element,
    so the rest of the token is kept verbatim.
    """
    has_sep = False
    for ch in lowered:
        if ch in SEPARATORS:
            has_sep = True
        elif not is_cyrillic_letter(ch):
            return None
    if not has_sep:
        return None

    last_run: tuple[int, int] | None = None
    cur_start: int | None = None
    for i, ch in enumerate(lowered):
        if is_cyrillic_letter(ch):
            if cur_start is None:
                cur_start = i
            last_run = (cur_start, i + 1)
        else:
            cur_start = None
    if last_run is None:
        return None

    start, end = last_run
    stemmed = stem_cyrillic(lowered[start:end], cfg).stem
    return lowered[:start] + stemmed + lowered[end:]


def _is_inflectional_strip(best: Candidate) -> bool:
    return best.steps > 0 and (best.nominal_inf > 0 or best.verbal_inf > 0)


def _latin_confident(latin, best: Candidate, stem_chars: int, stem_syll: int,
                     lex_word_hit: bool, lex_stem_hit: bool) -> bool:
    if lex_word_hit or lex_stem_hit:
        return True
    if not _is_inflectional_strip(best) or stem_chars < 3:
        return False
    if latin.has_diacritic:
        return stem_syll >= 1
    return stem_syll >= 2


def _latin_score(latin, best: Candidate, stem_chars: int, stem_syll: int,
                 lex_word_hit: bool, lex_stem_hit: bool) -> int:
    score = 0
    if lex_stem_hit:
        score += 120
    if lex_word_hit:
        score += 80
    if _is_inflectional_strip(best):
        score += 35 + best.steps * 6
    if latin.has_diacritic:
        score += 12
    elif latin.has_q_or_w:
        score += 8
    score += stem_syll * 2
    return score + min(stem_chars, 8)


def stem_latin(latin, cfg: StemConfig) -> str | None:
    """Stem every Cyrillic reading of a Latin token and keep the best.

    Transliterated queries must land on the stems the index was built with, so
    each candidate goes through the same fixed-point path as native Cyrillic.
    """
    best_key: tuple | None = None
    best_stem: str | None = None

    for candidate in latin.candidates:
        outcome = stem_cyrillic(candidate, cfg)
        stem_chars = len(outcome.stem)
        stem_syll = count_syllables(outcome.stem)

        if cfg.lexicon is not None:
            lex_word_hit = cfg.lexicon.contains(candidate)
            lex_stem_hit = cfg.lexicon.contains(outcome.stem)
        else:
            lex_word_hit = lex_stem_hit = False

        if not _latin_confident(latin, outcome.best, stem_chars, stem_syll,
                                lex_word_hit, lex_stem_hit):
            continue

        key = (
            _latin_score(latin, outcome.best, stem_chars, stem_syll,
                         lex_word_hit, lex_stem_hit),
            int(lex_stem_hit),
            int(lex_word_hit),
            outcome.best.steps,
            outcome.best.nominal_inf + outcome.best.verbal_inf,
            stem_chars,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_stem = outcome.stem

    return best_stem


def stem(word: str, cfg: StemConfig | None = None) -> str:
    """Reduce a Kazakh word to its stem. Entry point of the library."""
    if not word:
        return ""
    cfg = cfg or StemConfig()

    analyzed = analyze_input(word)

    if cfg.cyrillic_only:
        if analyzed.script_class is ScriptClass.CYRILLIC:
            return stem_cyrillic(analyzed.lowered, cfg).stem
        return stem_separated_cyrillic(analyzed.lowered, cfg) or analyzed.lowered

    if analyzed.script_class is ScriptClass.CYRILLIC:
        return stem_cyrillic(analyzed.lowered, cfg).stem
    if analyzed.script_class is ScriptClass.LATIN:
        if analyzed.latin is None:
            return analyzed.lowered
        return stem_latin(analyzed.latin, cfg) or analyzed.lowered
    return stem_separated_cyrillic(analyzed.lowered, cfg) or analyzed.lowered
