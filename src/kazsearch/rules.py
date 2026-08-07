"""Suffix inventory and layer ordering.

Port of ``core/src/rules.rs``. Kazakh suffixes attach in a fixed order, so the
stemmer models each position as a *layer* and walks them left to right. The
noun track is predicative → case → possessive → plural → derivational; the verb
track is person → tense → negation → voice.

``kind`` decides which counter a strip increments, and those counters are what
the penalty function scores: inflectional strips (1 = nominal, 2 = verbal) are
rewarded, derivational ones (3) are penalised, because removing derivation
changes the lexeme rather than just its form.

``weak`` marks suffixes that are ambiguous with ordinary word-final material —
a bare ``-ы`` could be a possessive or part of the root — so they cost extra.
"""

from __future__ import annotations

from dataclasses import dataclass

from .text import HARM_ANY, HARM_BACK, HARM_FRONT

LAYER_PRED = 1
LAYER_CASE = 2
LAYER_POSS = 3
LAYER_PLUR = 4
LAYER_DERIV = 5
LAYER_VPERSON = 11
LAYER_VTENSE = 12
LAYER_VNEG = 13
LAYER_VVOICE = 14

KIND_NOMINAL = 1
KIND_VERBAL = 2
KIND_DERIV = 3


@dataclass(frozen=True, slots=True)
class SuffixRule:
    suffix: str
    harmony: int
    weak: bool

    @property
    def n_chars(self) -> int:
        return len(self.suffix)


@dataclass(frozen=True, slots=True)
class LayerDef:
    rules: tuple[SuffixRule, ...]
    layer_id: int
    repeat: bool
    kind: int


def _r(suffix: str, harmony: int, weak: bool = False) -> SuffixRule:
    return SuffixRule(suffix, harmony, weak)


PRED_RULES = (
    _r("сыңдар", HARM_ANY), _r("сіңдер", HARM_ANY), _r("сыздар", HARM_ANY), _r("сіздер", HARM_ANY),
    _r("сыз", HARM_BACK), _r("сіз", HARM_FRONT), _r("сың", HARM_BACK), _r("сің", HARM_FRONT),
    _r("мын", HARM_BACK), _r("мін", HARM_FRONT), _r("бын", HARM_BACK), _r("бін", HARM_FRONT),
    _r("пын", HARM_BACK), _r("пін", HARM_FRONT), _r("мыз", HARM_BACK), _r("міз", HARM_FRONT),
)

CASE_RULES = (
    _r("ның", HARM_BACK), _r("нің", HARM_FRONT), _r("дың", HARM_BACK),
    _r("дің", HARM_FRONT), _r("тың", HARM_BACK), _r("тің", HARM_FRONT), _r("нан", HARM_BACK),
    _r("нен", HARM_FRONT), _r("дан", HARM_BACK), _r("ден", HARM_FRONT), _r("тан", HARM_BACK),
    _r("тен", HARM_FRONT), _r("нда", HARM_BACK), _r("нде", HARM_FRONT), _r("бен", HARM_ANY),
    _r("пен", HARM_ANY), _r("мен", HARM_ANY), _r("ға", HARM_BACK), _r("ге", HARM_FRONT),
    _r("қа", HARM_BACK), _r("ке", HARM_FRONT), _r("на", HARM_BACK), _r("не", HARM_FRONT),
    _r("ңа", HARM_BACK), _r("ңе", HARM_FRONT), _r("ны", HARM_BACK), _r("ні", HARM_FRONT),
    _r("а", HARM_BACK, True), _r("е", HARM_FRONT, True), _r("ды", HARM_BACK), _r("ді", HARM_FRONT),
    _r("ты", HARM_BACK), _r("ті", HARM_FRONT),
    _r("ын", HARM_BACK), _r("ін", HARM_FRONT), _r("да", HARM_BACK), _r("де", HARM_FRONT),
    _r("та", HARM_BACK), _r("те", HARM_FRONT), _r("н", HARM_ANY, True),
)

POSS_RULES = (
    _r("ымыз", HARM_BACK), _r("іміз", HARM_FRONT), _r("ыңыз", HARM_BACK), _r("іңіз", HARM_FRONT),
    _r("лары", HARM_BACK), _r("лері", HARM_FRONT), _r("дары", HARM_BACK), _r("дері", HARM_FRONT),
    _r("тары", HARM_BACK), _r("тері", HARM_FRONT), _r("мыз", HARM_BACK), _r("міз", HARM_FRONT),
    _r("ңыз", HARM_BACK), _r("ңіз", HARM_FRONT), _r("сы", HARM_BACK, True), _r("сі", HARM_FRONT, True),
    _r("ым", HARM_BACK), _r("ім", HARM_FRONT), _r("ың", HARM_BACK), _r("ің", HARM_FRONT),
    _r("ы", HARM_BACK, True), _r("і", HARM_FRONT, True), _r("м", HARM_ANY, True), _r("ң", HARM_ANY, True),
)

PLUR_RULES = (
    _r("дар", HARM_BACK), _r("дер", HARM_FRONT), _r("лар", HARM_BACK),
    _r("лер", HARM_FRONT), _r("тар", HARM_BACK), _r("тер", HARM_FRONT),
)

DERIV_RULES = (
    _r("ндағы", HARM_BACK), _r("ндегі", HARM_FRONT), _r("дағы", HARM_BACK), _r("дегі", HARM_FRONT),
    _r("тағы", HARM_BACK), _r("тегі", HARM_FRONT), _r("нікі", HARM_ANY, True), _r("дікі", HARM_ANY, True),
    _r("тікі", HARM_ANY, True),
    _r("ырақ", HARM_BACK), _r("ірек", HARM_FRONT), _r("рақ", HARM_BACK), _r("рек", HARM_FRONT),
    _r("лау", HARM_BACK), _r("леу", HARM_FRONT), _r("дау", HARM_BACK), _r("деу", HARM_FRONT),
    _r("тау", HARM_BACK), _r("теу", HARM_FRONT), _r("лы", HARM_BACK, True), _r("лі", HARM_FRONT, True),
    _r("лық", HARM_BACK), _r("лік", HARM_FRONT),
    _r("дық", HARM_BACK), _r("дік", HARM_FRONT), _r("тық", HARM_BACK), _r("тік", HARM_FRONT),
    _r("ушы", HARM_BACK, True), _r("уші", HARM_FRONT, True),
    _r("шы", HARM_BACK, True), _r("ші", HARM_FRONT, True), _r("ша", HARM_BACK, True), _r("ше", HARM_FRONT, True),
    _r("сыз", HARM_BACK), _r("сіз", HARM_FRONT), _r("ғы", HARM_BACK, True), _r("гі", HARM_FRONT, True),
    _r("ншы", HARM_BACK), _r("нші", HARM_FRONT), _r("дай", HARM_BACK), _r("дей", HARM_FRONT),
    _r("тай", HARM_BACK), _r("тей", HARM_FRONT), _r("ба", HARM_BACK, True), _r("бе", HARM_FRONT, True),
)

VPERSON_RULES = (
    _r("сыңдар", HARM_ANY), _r("сіңдер", HARM_ANY), _r("сыздар", HARM_BACK), _r("сіздер", HARM_FRONT),
    _r("мыз", HARM_BACK), _r("міз", HARM_FRONT), _r("сыз", HARM_BACK), _r("сіз", HARM_FRONT),
    _r("сың", HARM_BACK), _r("сің", HARM_FRONT), _r("мын", HARM_BACK), _r("мін", HARM_FRONT),
    _r("бын", HARM_BACK), _r("бін", HARM_FRONT), _r("пын", HARM_BACK), _r("пін", HARM_FRONT),
    _r("м", HARM_ANY, True), _r("ң", HARM_ANY, True), _r("қ", HARM_BACK, True), _r("к", HARM_FRONT, True),
)

VTENSE_RULES = (
    _r("майды", HARM_BACK), _r("мейді", HARM_FRONT), _r("байды", HARM_BACK), _r("бейді", HARM_FRONT),
    _r("пайды", HARM_BACK), _r("пейді", HARM_FRONT), _r("атын", HARM_BACK), _r("етін", HARM_FRONT),
    _r("йтын", HARM_BACK), _r("йтін", HARM_FRONT), _r("ыпты", HARM_BACK), _r("іпті", HARM_FRONT),
    _r("пты", HARM_BACK), _r("пті", HARM_FRONT), _r("йды", HARM_ANY), _r("йді", HARM_ANY),
    _r("ады", HARM_BACK), _r("еді", HARM_FRONT), _r("ған", HARM_BACK), _r("ген", HARM_FRONT),
    _r("қан", HARM_BACK), _r("кен", HARM_FRONT), _r("май", HARM_BACK), _r("мей", HARM_FRONT),
    _r("саң", HARM_BACK), _r("сең", HARM_FRONT), _r("сақ", HARM_BACK), _r("сек", HARM_FRONT),
    _r("тын", HARM_BACK), _r("тін", HARM_FRONT), _r("мақ", HARM_BACK), _r("мек", HARM_FRONT),
    _r("бақ", HARM_BACK), _r("бек", HARM_FRONT), _r("пақ", HARM_BACK), _r("пек", HARM_FRONT),
    _r("ды", HARM_BACK), _r("ді", HARM_FRONT), _r("ты", HARM_BACK), _r("ті", HARM_FRONT),
    _r("ып", HARM_BACK), _r("іп", HARM_FRONT), _r("са", HARM_BACK), _r("се", HARM_FRONT),
    _r("у", HARM_ANY, True), _r("й", HARM_ANY, True), _r("а", HARM_BACK, True), _r("е", HARM_FRONT, True),
)

VNEG_RULES = (
    _r("ма", HARM_BACK), _r("ме", HARM_FRONT), _r("ба", HARM_BACK),
    _r("бе", HARM_FRONT), _r("па", HARM_BACK), _r("пе", HARM_FRONT),
)

VVOICE_RULES = (
    _r("қыз", HARM_BACK), _r("кіз", HARM_FRONT), _r("ғыз", HARM_BACK), _r("гіз", HARM_FRONT),
    _r("тыр", HARM_BACK), _r("тір", HARM_FRONT), _r("дыр", HARM_BACK), _r("дір", HARM_FRONT),
    _r("ыл", HARM_BACK), _r("іл", HARM_FRONT), _r("ыс", HARM_BACK), _r("іс", HARM_FRONT),
    _r("ын", HARM_BACK), _r("ін", HARM_FRONT),
)

NOUN_LAYERS = (
    LayerDef(PRED_RULES, LAYER_PRED, False, KIND_NOMINAL),
    LayerDef(CASE_RULES, LAYER_CASE, False, KIND_NOMINAL),
    LayerDef(POSS_RULES, LAYER_POSS, False, KIND_NOMINAL),
    LayerDef(PLUR_RULES, LAYER_PLUR, False, KIND_NOMINAL),
    LayerDef(DERIV_RULES, LAYER_DERIV, True, KIND_DERIV),
)

VERB_LAYERS = (
    LayerDef(VPERSON_RULES, LAYER_VPERSON, False, KIND_VERBAL),
    LayerDef(VTENSE_RULES, LAYER_VTENSE, False, KIND_VERBAL),
    LayerDef(VNEG_RULES, LAYER_VNEG, False, KIND_VERBAL),
    LayerDef(VVOICE_RULES, LAYER_VVOICE, True, KIND_VERBAL),
)

# Possessive suffixes whose removal can expose a sound change that must be
# undone (consonant mutation and vowel elision).
POSS_VOWEL_SUFFIXES = frozenset(
    ("ы", "і", "сы", "сі", "ым", "ім", "ың", "ің", "ымыз", "іміз", "ыңыз", "іңіз")
)
