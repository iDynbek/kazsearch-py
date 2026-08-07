"""Unit tests for the Kazakh stemmer port.

Parity against the Rust reference is covered separately by ``tests/parity.py``
over 243k tokens. These tests pin the *behaviours* that parity alone would not
explain — the invariants and the linguistic edge cases the original guards
against — so a future refactor that breaks one fails loudly here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kazsearch import Lexicon, StemConfig, stem
from kazsearch import explore as ex
from kazsearch import text as T
from kazsearch.analyzer import Analyzer, load_stopwords
from kazsearch.script import ScriptClass, analyze_input, classify_script

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="session")
def cfg() -> StemConfig:
    return StemConfig(lexicon=Lexicon.load(DATA / "kaz_stems.dict"))


@pytest.fixture(scope="session")
def bare() -> StemConfig:
    """No lexicon — pure scoring, no safety valve and no fixed point."""
    return StemConfig()


# ------------------------------------------------------------------ stemming
class TestAgglutination:
    @pytest.mark.parametrize(
        "word,expected",
        [
            ("мектеп", "мектеп"),
            ("мектептер", "мектеп"),
            ("мектептерімізде", "мектеп"),
            ("президенттің", "президент"),
            ("алмаларымыздағы", "алма"),
            ("кітаптар", "кітап"),
        ],
    )
    def test_strips_stacked_suffixes(self, cfg, word, expected):
        assert stem(word, cfg) == expected


class TestIdempotence:
    """stem(stem(w)) == stem(w) — the property the fixed point exists for."""

    @pytest.mark.parametrize(
        "word",
        ["таратқандар", "таратқан", "мектептерімізде", "алмаларымыздағы",
         "президенттің", "кітаптар", "жазылған", "оқушылар"],
    )
    def test_stable(self, cfg, word):
        once = stem(word, cfg)
        assert stem(once, cfg) == once

    def test_inflections_converge(self, cfg):
        # The case the fixed point was introduced for: a bare participle and
        # its plural must land on the same stem.
        assert stem("таратқандар", cfg) == stem("таратқан", cfg)


class TestOverstemmingGuards:
    def test_dictionary_word_is_kept(self, cfg):
        # қорған "fortress" is participle-shaped; the syllable guard keeps it.
        assert stem("қорған", cfg) == "қорған"

    def test_short_root_homograph_not_reached(self, cfg):
        # сауда "trade" must not reduce to сау "healthy".
        assert stem("сауда", cfg) == "сауда"

    def test_lexicalized_profession_kept(self, cfg):
        assert stem("оқушы", cfg) == "оқушы"

    def test_single_syllable_input_untouched(self, cfg):
        assert stem("ат", cfg) == "ат"


class TestScriptHandling:
    def test_latin_converges_on_cyrillic(self, cfg):
        assert stem("almalar", cfg) == stem("алмалар", cfg) == "алма"

    def test_case_insensitive(self, cfg):
        assert stem("МЕКТЕПТЕР", cfg) == stem("мектептер", cfg)

    def test_dotless_i_lowercasing(self):
        # Python's str.lower maps I->i, which is wrong for Kazakh Latin.
        assert T.lower_kazakh("I") == "ı"
        assert T.lower_kazakh("İ") == "i"

    def test_hyphenated_compound_stems_final_element(self, cfg):
        assert stem("жекпе-жекте", cfg) == "жекпе-жек"

    @pytest.mark.parametrize(
        "word,cls",
        [
            ("мектеп", ScriptClass.CYRILLIC),
            ("mektep", ScriptClass.LATIN),
            ("мектепter", ScriptClass.MIXED),
            ("мектеп5", ScriptClass.UNSUPPORTED),
            ("жекпе-жек", ScriptClass.UNSUPPORTED),
        ],
    )
    def test_classification(self, word, cls):
        assert classify_script(word) == cls

    def test_ambiguous_latin_expands_to_all_readings(self):
        # h is х or һ, i is и or й — the stemmer picks, we must not guess.
        latin = analyze_input("hi").latin
        assert latin is not None
        assert set(latin.candidates) == {"хи", "хй", "һи", "һй"}

    def test_english_word_left_alone(self, cfg):
        assert stem("computer", cfg) == "computer"


class TestDegenerateInput:
    def test_empty(self, cfg):
        assert stem("", cfg) == ""

    def test_single_char(self, cfg):
        assert stem("а", cfg) == "а"

    def test_absurdly_long_token_is_returned_unchanged(self, cfg):
        w = "мектеп" * 12
        assert stem(w, cfg) == w

    def test_non_kazakh_script(self, cfg):
        assert stem("日本語", cfg) == "日本語"

    def test_works_without_a_lexicon(self, bare):
        # No safety valve, but must not crash and must stay deterministic.
        assert stem("мектептерімізде", bare) == stem("мектептерімізде", bare)


# ------------------------------------------------------------------- phonology
class TestHarmony:
    def test_back_and_front_classes(self):
        assert T.strong_vowel_class("мектеп") is False
        assert T.strong_vowel_class("алма") is True

    def test_glide_only_word_is_neutral(self):
        # туризм has no harmony-bearing vowel, so either class may attach;
        # without the None case it would be unstemmable.
        assert T.strong_vowel_class("тур") is None
        assert T.harmony_ok("тур", T.HARM_BACK)
        assert T.harmony_ok("тур", T.HARM_FRONT)

    def test_loan_vowels_take_a_class(self):
        assert T.strong_vowel_class("идея") is True   # я patterns back
        assert T.strong_vowel_class("э") is False     # э patterns front

    def test_prefix_table_matches_scalar_harmony(self):
        for w in ["мектептерімізде", "алмаларымыздағы", "туризм", "идеяға"]:
            pt = T.fill_prefix_tables(w)
            for i in range(1, len(w) + 1):
                for h in (T.HARM_ANY, T.HARM_BACK, T.HARM_FRONT):
                    assert pt.harmony_ok_at(i, h) == T.harmony_ok(w[:i], h), (w, i, h)


class TestSoundChanges:
    @pytest.mark.parametrize(
        "stem_in,expected",
        [("кітаб", "кітап"), ("қағаз", "қағаз"), ("жүрег", "жүрек")],
    )
    def test_mutation(self, stem_in, expected):
        assert ex.apply_mutation(stem_in) == expected

    def test_mutation_skipped_after_rounded_vowel(self):
        # The г belongs to the root here, so it must not become к.
        assert ex.apply_mutation("тог") == "тог"

    def test_elision_restore(self):
        assert ex.try_elision_restore("орн") == "орын"

    def test_no_elision_after_a_vowel(self):
        assert ex.try_elision_restore("агрессиян") is None

    def test_elision_needs_n_or_z_ending(self):
        assert ex.try_elision_restore("мектеп") is None


class TestSyllableCounts:
    def test_bfs_count_excludes_all_glides(self):
        # оқу: у is a glide, so this is one strong syllable, not two.
        assert ex.count_strong_syllables("оқу") == 1

    def test_driver_count_excludes_only_u_and_yu(self):
        # The two counts differ deliberately; и is counted here but not above.
        from kazsearch.stemmer import strong_syllables
        assert strong_syllables("ки") == 1
        assert ex.count_strong_syllables("ки") == 0


# -------------------------------------------------------------------- analyzer
@pytest.fixture(scope="session")
def an() -> Analyzer:
    return Analyzer.from_files(DATA / "kaz_stems.dict", DATA / "kaz_stopwords.stop")


class TestAnalyzer:
    def test_stopwords_are_dropped(self, an):
        assert "ал" in an.stopwords
        assert "ал" not in an.analyze("ал мектептер")

    def test_stopwords_match_surface_not_stem(self, an):
        # The stop dictionary runs before the stemmer in kazakh_cfg.
        assert an.analyze("мектептер") == ["мектеп"]

    def test_positions_are_one_based_and_count_stopwords(self, an):
        vec = an.tsvector("ал мектептер")
        assert vec == {"мектеп": [2]}

    def test_numbers_are_kept(self, an):
        assert "2026" in an.analyze("2026 жылы")

    def test_query_and_document_meet(self, an):
        assert an.matches("мектеп", "Біздің мектептерімізде оқимыз")
        assert an.matches("мектептерге", "Біздің мектеп")

    def test_no_false_match(self, an):
        assert not an.matches("президент", "Біздің мектеп")

    def test_stopwords_file_loads(self):
        assert len(load_stopwords(DATA / "kaz_stopwords.stop")) > 50


# -------------------------------------------------------------------- ladder
from kazsearch.ladder import ladder, rungs  # noqa: E402


class TestLadder:
    """Ladder stemming keeps every reachable analysis, not just the winner."""

    @pytest.mark.parametrize(
        "word,target",
        [
            # Cases where stem() picks wrong in BOTH directions but the
            # correct root is still reachable in the BFS.
            ("маманда", "маман"),      # stem() over-strips to мама
            ("саһатымыз", "саһат"),    # stem() over-strips to саһа
            ("гуртымыз", "гурт"),      # stem() over-strips to гур
            ("жанышта", "жаныш"),      # stem() under-strips, keeps the input
            # Cases stem() already gets right must not regress.
            ("мектептерімізде", "мектеп"),
            ("балаларға", "бала"),
            ("кітабы", "кітап"),       # via sound-change repair
            ("орны", "орын"),          # via elision restore
        ],
    )
    def test_correct_root_is_on_the_ladder(self, cfg, word, target):
        assert target in ladder(word, cfg)

    def test_input_is_always_the_first_rung(self, cfg):
        assert ladder("мектептер", cfg)[0] == "мектептер"

    def test_rungs_are_ordered_longest_first(self, cfg):
        forms = ladder("мектептерімізде", cfg)
        assert forms == sorted(forms, key=len, reverse=True)

    def test_canonical_stem_is_always_included(self, cfg):
        for w in ["мектептерімізде", "балаларға", "таратқандар", "кітабы"]:
            assert stem(w, cfg) in ladder(w, cfg)

    def test_steps_increase_down_the_ladder(self, cfg):
        rs = rungs("мектептерімізде", cfg)
        assert rs[0].steps == 0
        assert rs[-1].steps > 0

    def test_glide_only_loanword_cannot_be_laddered(self, cfg):
        # шлюз has no harmony-bearing vowel (ю is a glide, and is not counted
        # as a vowel at all), so it has zero syllables and no strip is legal.
        # This is the one failure class the ladder cannot reach.
        assert ladder("шлюздар", cfg) == ["шлюздар"]

    def test_max_rungs_is_respected(self, cfg):
        assert len(ladder("мектептерімізде", cfg, max_rungs=2)) == 2

    def test_empty_and_degenerate(self, cfg):
        assert ladder("", cfg) == []
        assert ladder("а", cfg) == ["а"]

    def test_latin_is_not_laddered(self, cfg):
        # Transliteration already multiplies readings; laddering on top is noise.
        assert ladder("almalar", cfg) == ["almalar", "алма"]

    def test_stem_is_unchanged_by_ladder_module(self, cfg):
        # The ladder is additive — parity with the Rust reference must hold.
        assert stem("мектептерімізде", cfg) == "мектеп"
        assert stem("маманда", cfg) == "мама"
