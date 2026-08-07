"""Breadth-first suffix stripping, scoring, and the lexicon safety valve.

Port of ``core/src/explore.rs`` — the core of the algorithm.

Kazakh stacks suffixes, so a word like ``мектептерімізде`` has many possible
analyses and the stemmer cannot commit greedily. Instead it enumerates every
legal sequence of strips as a BFS over (remaining length, current layer, steps)
and scores the resulting candidates.

Two winners come out of each track:

``best_scored``  lowest penalty overall
``best_lexhit``  lowest penalty among candidates landing on a dictionary word

Keeping them separate is what lets the driver prefer dictionary evidence when
it exists and fall back to pure scoring when it does not.

All offsets are character indices; see the note in :mod:`kazsearch.text`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

from .lexicon import Lexicon
from .rules import (
    KIND_DERIV,
    KIND_NOMINAL,
    KIND_VERBAL,
    LAYER_CASE,
    LAYER_DERIV,
    LAYER_POSS,
    LAYER_VNEG,
    LAYER_VPERSON,
    LAYER_VTENSE,
    LAYER_VVOICE,
    LayerDef,
)
from .text import (
    MAX_STEM_CHARS,
    PrefixTables,
    count_syllables,
    is_glide,
    is_loan_vowel,
    is_vocalic,
    is_vowel,
    is_back_vowel,
    strong_vowel_class,
)

QUEUE_MAX = 1 << 18

PENALTY_NIK_DERIV = 1
PENALTY_FINAL_CONS = 2


@dataclass(slots=True, frozen=True)
class PenaltyWeights:
    """Scoring constants, kept identical to the Rust defaults."""

    w_no_strip: float = 6.0
    w_short_char: float = 120.0
    w_no_syll: float = 90.0
    w_two_char: float = 8.0
    w_three_one: float = 2.5
    w_deriv: float = 3.2
    w_weak: float = 2.5
    w_single_char: float = 1.2
    w_verb_all_weak: float = 10.0
    w_nik_deriv: float = 20.0
    w_final_cons: float = 4.0
    w_nominal_inf: float = 3.9
    w_verbal_inf: float = 4.2
    w_removed: float = 0.32
    w_verb_track: float = 1.2


@dataclass(slots=True, frozen=True)
class Candidate:
    """One reachable analysis: how much is left, and how we got there."""

    length: int = 0          # characters of the word that remain
    steps: int = 0
    nominal_inf: int = 0
    verbal_inf: int = 0
    deriv: int = 0
    weak: int = 0
    single_char: int = 0
    penalty_flags: int = 0
    last_suffix: str | None = None
    last_layer: int = 0


@dataclass(slots=True)
class ExploreResult:
    best_scored: Candidate
    best_lexhit: Candidate | None


def _sfx_shorter(s: str, suffix: str) -> bool:
    """Match only when the suffix is strictly shorter than the string."""
    return len(suffix) < len(s) and s.endswith(suffix)


def penalty_flags_at(word: str, length: int) -> int:
    """Flag stem shapes that are usually the result of over-stripping.

    The Rust original tests byte lengths (``< 2``, ``< 6``); Cyrillic is two
    bytes per character, so the character equivalents are ``< 1`` and ``< 3``.
    """
    s = word[:length]
    flags = 0

    if length < 1:
        return 0

    if (_sfx_shorter(s, "д") or _sfx_shorter(s, "г")
            or _sfx_shorter(s, "ғ") or _sfx_shorter(s, "б")):
        flags |= PENALTY_FINAL_CONS

    if length < 3:
        return flags

    for tail in ("дағ", "дег", "тағ", "тег", "нік", "дік", "тік"):
        if _sfx_shorter(s, tail):
            flags |= PENALTY_NIK_DERIV
            break

    return flags


def count_strong_syllables(base: str) -> int:
    """Syllables excluding glides (у/и/ю).

    Glides are transparent and must not make a base look bisyllabic — ``оқушы``
    would otherwise pass the two-syllable guard on ``оқу``.
    """
    return sum(1 for c in base
               if (is_vowel(c) or is_loan_vowel(c)) and not is_glide(c))


def layer_guard(layer_id: int, sfx: str, base: str, steps_so_far: int,
                lex: Lexicon | None) -> bool:
    """Per-layer conditions that a strip must satisfy to be legal."""
    if layer_id == LAYER_CASE:
        if sfx == "н":
            return (base.endswith("сы") or base.endswith("сі")
                    or base.endswith("ы") or base.endswith("і"))
        if sfx in ("а", "е"):
            poss_tails = ("ымыз", "іміз", "ыңыз", "іңіз",
                          "мыз", "міз", "ңыз", "ңіз",
                          "ым", "ім", "ың", "ің",
                          "сы", "сі", "ы", "і")
            if any(base.endswith(t) for t in poss_tails):
                return True
            if base and (base.endswith("м") or base.endswith("ң")):
                if len(base) >= 2:
                    return is_vowel(base[-2])
            return False
        if not base:
            return False
        last = base[-1]
        if sfx in ("ны", "ні"):
            return is_vocalic(last)
        if sfx in ("ын", "ін", "ды", "ді", "ты", "ті"):
            return not is_vocalic(last)

    elif layer_id == LAYER_POSS:
        if sfx in ("м", "ң"):
            return bool(base) and is_vowel(base[-1])

    elif layer_id == LAYER_VTENSE:
        if sfx == "у":
            return len(base) >= 2 and count_syllables(base) >= 1
        if sfx == "й":
            return steps_so_far > 0
        if sfx in ("а", "е"):
            return steps_so_far > 0 and count_syllables(base) >= 2

    elif layer_id == LAYER_VNEG:
        return len(base) >= 3

    elif layer_id == LAYER_VPERSON:
        if sfx in ("м", "ң", "қ", "к"):
            return count_syllables(base) >= 2

    elif layer_id == LAYER_DERIV:
        if sfx in ("лық", "лік", "дық", "дік", "тық", "тік"):
            return count_syllables(base) >= 2
        # Adjectival -лы/-лі ("having X"): a dictionary base is plausible at
        # any length (қарлы → қар "snow"), otherwise require two syllables.
        if sfx in ("лы", "лі"):
            return count_syllables(base) >= 2 or (lex is not None and lex.contains(base))
        # Agent nouns -ушы/-уші attach to verb stems; two strong syllables
        # keeps lexicalized professions whole (оқушы "pupil").
        if sfx in ("ушы", "уші"):
            return count_strong_syllables(base) >= 2

    return True


def next_state_idx(noun_track: bool, cur_idx: int, layer_id: int, suffix: str) -> int:
    """Where the walk resumes after a strip.

    Most layers advance by one. Verb voice loops back so it can repeat, and
    the locative-derivational suffixes (-дағы) re-enter at the possessive
    layer because they can be followed by possessive and case marking.
    """
    if not noun_track:
        if layer_id == LAYER_VVOICE:
            return 3
        return cur_idx + 1

    if layer_id == LAYER_DERIV and suffix in (
        "ндағы", "ндегі", "дағы", "дегі", "тағы", "тегі"
    ):
        return 2
    if layer_id == LAYER_DERIV:
        return 4
    return cur_idx + 1


def candidate_penalty(c: Candidate, original_chars: int, verb_track: bool,
                      prefix: PrefixTables, w: PenaltyWeights) -> float:
    """Score a candidate. Lower is better.

    Rewards inflectional strips and material removed; punishes short or
    vowel-less stems, derivational strips, and weak (ambiguous) suffixes.
    """
    chars = c.length
    syll = prefix.syll[c.length]
    removed = max(original_chars - chars, 0)
    p = 0.0

    if c.steps == 0:
        p += w.w_no_strip
    if chars < 2:
        p += w.w_short_char
    if syll < 1:
        p += w.w_no_syll
    if chars == 2:
        p += w.w_two_char
    if chars == 3 and syll == 1:
        p += w.w_three_one

    p += c.deriv * w.w_deriv + c.weak * w.w_weak + c.single_char * w.w_single_char

    if verb_track and c.verbal_inf > 0 and c.verbal_inf == c.weak:
        p += w.w_verb_all_weak

    if c.penalty_flags & PENALTY_NIK_DERIV:
        p += w.w_nik_deriv
    if c.penalty_flags & PENALTY_FINAL_CONS:
        p += w.w_final_cons

    p -= (c.nominal_inf * w.w_nominal_inf
          + c.verbal_inf * w.w_verbal_inf
          + min(removed, 10) * w.w_removed)

    if verb_track:
        p += w.w_verb_track

    return p


def candidate_beats(challenger: Candidate, current: Candidate,
                    p_challenger: float, p_current: float,
                    prefix: PrefixTables) -> bool:
    """Total order on candidates: penalty, then structural tie-breakers."""
    if p_challenger != p_current:
        return p_challenger < p_current
    if challenger.deriv != current.deriv:
        return challenger.deriv < current.deriv
    if challenger.weak != current.weak:
        return challenger.weak < current.weak

    inf_ch = challenger.nominal_inf + challenger.verbal_inf
    inf_cu = current.nominal_inf + current.verbal_inf
    if inf_ch != inf_cu:
        return inf_ch > inf_cu

    return challenger.length > current.length


def apply_mutation(lexeme: str) -> str:
    """Undo word-final devoicing exposed by stripping a vowel-initial suffix.

    ``кітабы`` → strip ``-ы`` → ``кітаб`` → ``кітап``. The г→к case is skipped
    after a rounded vowel, where the г is part of the root.
    """
    if len(lexeme) < 1:
        return lexeme
    if lexeme.endswith("б"):
        return lexeme[:-1] + "п"
    if lexeme.endswith("ғ"):
        return lexeme[:-1] + "қ"
    if lexeme.endswith("г"):
        base = lexeme[:-1]
        if base and base[-1] in ("о", "ө", "ұ", "ү", "у"):
            return lexeme
        return lexeme[:-1] + "к"
    return lexeme


def try_elision_restore(s: str) -> str | None:
    """Reinsert a vowel elided before a possessive suffix.

    ``орны`` → strip ``-ы`` → ``орн`` → ``орын``. Only н/з-final stems elide,
    and only when the preceding character is a consonant.
    """
    if not s:
        return None
    last = s[-1]
    if last not in ("н", "з"):
        return None
    if len(s) < 2:
        return None
    prev = s[-2]

    # Loan vowels (я/э) count: no elision happened after "агрессия" + н.
    if (is_vowel(prev) or is_loan_vowel(prev)) and not (s.endswith("уз") or s.endswith("із")):
        return None

    vowels = [c for c in s if is_vowel(c)]
    if not vowels:
        return None
    ins = "ы" if is_back_vowel(vowels[-1]) else "і"

    result = s[:-1] + ins + s[-1]
    if len(result) >= MAX_STEM_CHARS:
        return None
    return result


def apply_elision_restore(lexeme: str) -> str:
    return try_elision_restore(lexeme) or lexeme


def candidate_hits_lexicon(c: Candidate, word: str, lexicon: Lexicon) -> bool:
    """Does this candidate land on a dictionary word, allowing for repairs?

    A stem is accepted directly, or after undoing the sound changes that
    stripping a possessive suffix exposes, or — for multi-step candidates —
    after restoring a vowel that the suffix absorbed.
    """
    if c.length <= 0 or c.length >= MAX_STEM_CHARS:
        return False

    stem_s = word[:c.length]
    if lexicon.contains(stem_s):
        return True

    if c.steps > 0 and c.nominal_inf > 0 and c.last_suffix is not None:
        from .rules import POSS_VOWEL_SUFFIXES
        if c.last_suffix in POSS_VOWEL_SUFFIXES:
            alt = apply_mutation(stem_s)
            if lexicon.contains(alt):
                return True
            restored = try_elision_restore(alt)
            if restored is not None and lexicon.contains(restored):
                return True

            restored = try_elision_restore(stem_s)
            if restored is not None:
                if lexicon.contains(restored):
                    return True
                if lexicon.contains(apply_mutation(restored)):
                    return True

    if c.steps < 2:
        return False
    if not stem_s or is_vowel(stem_s[-1]):
        return False

    # Harmony-neutral stems (glide-only vowels) try both vowel classes.
    cls = strong_vowel_class(stem_s)
    if cls is True:
        vowels = ("ы", "а")
    elif cls is False:
        vowels = ("і", "е")
    else:
        vowels = ("ы", "і", "а", "е")

    for v in vowels:
        if len(stem_s) + len(v) < MAX_STEM_CHARS and lexicon.contains(stem_s + v):
            return True

    alt = apply_mutation(stem_s)
    for v in vowels:
        if len(alt) + len(v) < MAX_STEM_CHARS and lexicon.contains(alt + v):
            return True

    return False


def explore_track_best(word: str, length: int, layers: tuple[LayerDef, ...],
                       cfg, noun_track: bool, prefix: PrefixTables) -> ExploreResult:
    """BFS over every legal sequence of suffix strips for one track."""
    nlayer = len(layers)
    verb_track = not noun_track
    original_chars = length
    max_steps = min(max(cfg.max_steps, 1), 16)
    weights = cfg.weights
    lexicon = cfg.lexicon

    start_flags = penalty_flags_at(word, length)
    start = Candidate(length=length, penalty_flags=start_flags)

    best_scored = start
    best_pen = candidate_penalty(start, original_chars, verb_track, prefix, weights)
    best_lexhit: Candidate | None = None
    best_lex_pen = 0.0

    queue: deque[tuple[int, int, Candidate]] = deque()
    visit: set[tuple[int, int, int]] = {(length, 0, 0)}
    queue.append((length, 0, start))

    while queue:
        if len(queue) > QUEUE_MAX:
            # Fail closed: a truncated BFS could report a wrong stem as best.
            # Returning the input unchanged understems, which is safe.
            return ExploreResult(
                best_scored=Candidate(length=length, penalty_flags=start_flags),
                best_lexhit=None,
            )

        st_len, state_idx, c = queue.popleft()
        cur_pen = candidate_penalty(c, original_chars, verb_track, prefix, weights)

        if candidate_beats(c, best_scored, cur_pen, best_pen, prefix):
            best_scored = c
            best_pen = cur_pen

        if c.steps > 0 and lexicon is not None:
            if candidate_hits_lexicon(c, word, lexicon):
                if best_lexhit is None or candidate_beats(
                    c, best_lexhit, cur_pen, best_lex_pen, prefix
                ):
                    best_lexhit = c
                    best_lex_pen = cur_pen

        if state_idx >= nlayer or c.steps >= max_steps:
            continue

        # Option 1: skip this layer.
        key = (st_len, state_idx + 1, c.steps)
        if key not in visit:
            visit.add(key)
            queue.append((st_len, state_idx + 1, c))

        layer = layers[state_idx]
        if not cfg.derivation and layer.layer_id == LAYER_DERIV:
            continue

        # Option 2: strip a suffix that matches here.
        prefix_word = word[:st_len]
        for rule in layer.rules:
            n = len(rule.suffix)
            if n == 0 or n >= st_len:
                continue
            if not prefix_word.endswith(rule.suffix):
                continue
            base_len = st_len - n
            if base_len < 2:
                continue
            if prefix.syll[base_len] < 1:
                continue
            if not prefix.harmony_ok_at(base_len, rule.harmony):
                continue
            if not layer_guard(layer.layer_id, rule.suffix, word[:base_len],
                               c.steps, lexicon):
                continue

            new_idx = next_state_idx(noun_track, state_idx, layer.layer_id, rule.suffix)

            nominal_inf = c.nominal_inf
            verbal_inf = c.verbal_inf
            deriv = c.deriv
            if layer.kind == KIND_NOMINAL:
                nominal_inf += 1
            elif layer.kind == KIND_VERBAL:
                verbal_inf += 1
            else:
                deriv += 1

            new_c = Candidate(
                length=base_len,
                steps=c.steps + 1,
                nominal_inf=nominal_inf,
                verbal_inf=verbal_inf,
                deriv=deriv,
                weak=c.weak + (1 if rule.weak else 0),
                single_char=c.single_char + (1 if rule.n_chars == 1 else 0),
                penalty_flags=penalty_flags_at(word, base_len),
                last_suffix=rule.suffix,
                last_layer=layer.layer_id,
            )

            key = (base_len, new_idx, new_c.steps)
            if key not in visit:
                visit.add(key)
                queue.append((base_len, new_idx, new_c))

    return ExploreResult(best_scored=best_scored, best_lexhit=best_lexhit)
