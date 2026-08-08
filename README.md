# kazsearch-py

A Python port of the Kazakh stemmer in
[pg-kazsearch](https://github.com/darkhanakh/pg-kazsearch), plus the search
analyzer its Postgres configuration wires around it.

**Verified at 100% parity with the Rust reference over 243,450 tokens** —
every word produces a byte-identical stem.

```python
from kazsearch import Lexicon, StemConfig, stem

cfg = StemConfig(lexicon=Lexicon.load("data/kaz_stems.dict"))
stem("мектептерімізде", cfg)   # 'мектеп'
stem("алмаларымыздағы", cfg)   # 'алма'
stem("almalar", cfg)           # 'алма'  — Latin input, Cyrillic output
```

## Why a stemmer at all

Kazakh is agglutinative: `мектептерімізде` is `мектеп` + plural + 1pl
possessive + locative. Substring or prefix matching cannot recover the root
reliably, so search over Kazakh text needs real morphology.

## Install and run

```bash
make venv        # .venv + pytest
make test        # 55 unit tests
make parity      # compare against the Rust reference output
```

```bash
python -m kazsearch stem мектептерімізде
python -m kazsearch analyze "Президенттің жарлығы мектептерімізде жарияланды"
# президент жарлық мектеп жариялан
python -m kazsearch analyze --positions "мектеп пен мектептер"
# мектеп	1,3        ← "пен" is a stopword, dropped at position 2
```

## How the algorithm works

Kazakh suffixes attach in a fixed order, so each position is a **layer**:

```
noun track   predicative → case → possessive → plural → derivational
verb track   person → tense → negation → voice
```

A word may be analysable many ways, so the stemmer does not commit greedily.
It runs a **breadth-first search** over `(remaining length, layer, steps)`,
enumerating every legal strip sequence, and scores the candidates. Both tracks
run for every word and the better analysis wins.

Each track returns two winners, and keeping them apart is the whole trick:

| | |
|---|---|
| `best_scored` | lowest penalty overall |
| `best_lexhit` | lowest penalty **among candidates landing on a dictionary word** |

The scoring rewards inflectional strips and material removed; it punishes short
or vowel-less stems, derivational strips, and *weak* suffixes — ones ambiguous
with ordinary root material, like a bare `-ы`.

Three corrections matter more than the scoring itself:

**The lexicon safety valve.** An input that is already a dictionary word is
returned unchanged when stripping would cost it a syllable. Without it the
scorer reduces `қорған` "fortress" to `қор`.

**The fixed point.** One BFS pass is not idempotent — `таратқандар` → `таратқан`
but `таратқан` → `тарат` — so the plural and the bare participle would never
meet in an index. The winner is re-stemmed until it stabilises, making
`stem(stem(w)) == stem(w)` true by construction.

**Sound-change repair.** Stripping a vowel-initial possessive exposes changes
that must be undone: `кітабы` → `кітаб` → **`кітап`** (devoicing), `орны` →
`орн` → **`орын`** (vowel elision).

Latin input is transliterated to Cyrillic before stemming. Two letters are
genuinely ambiguous — `h` is х or һ, `i` is и or й — so every reading is
generated and the stemmer picks the best-scoring one.

## Porting notes

**Byte offsets became character offsets.** The Rust original indexes everything
by UTF-8 byte offset because it slices `&str` directly. Python strings are
sequences of code points, so every offset here is a character index. Nothing in
the algorithm depends on byte-ness — only on "a position in the word" — so the
translation is exact provided it is applied consistently.

Two byte-valued constants needed real conversion rather than renaming, since
Cyrillic is two bytes per character:

| Rust | Python | |
|---|---|---|
| `MAX_STEM_BYTES = 128` | `MAX_STEM_CHARS = 64` | token length bound |
| `len < 2`, `len < 6` in `penalty_flags_at` | `< 1`, `< 3` | flag thresholds |

**Two different syllable counts.** The original has `count_strong_syllables`
(excludes all glides у/и/ю) in `explore.rs` and `strong_syllables` (excludes
only у/ю, so и *is* counted) in `lib.rs`. They look like duplicates and are
not; both are kept, and a test pins the difference.

**`str.lower()` is wrong for Kazakh Latin.** `I` is the dotless letter and must
lowercase to `ı`, not `i`. `lower_kazakh` handles the Turkic pair before
falling back to Unicode lowering, then normalises to NFC.

## Parity

The golden files are `word\tstem` pairs from the reference CLI:

```bash
kazsearch stem --stdin --lexicon data/tsearch_data/kaz_stems.dict
```

| Set | Words | Parity |
|---|---|---|
| `golden_words5k` — the reference's own C-parity corpus | 5,000 | 100% |
| `golden_words20k` — reference benchmark tokens | 20,000 | 100% |
| `golden_corpus` — real tokens from the kazdict dictionary | 243,418 | 100% |
| `golden_latin` — Latin-script and mixed input | 23 | 100% |
| `golden_edge` — empty, 1-char, 72-char, CJK, digits, hyphens | 32 | 100% |

`golden_corpus.tsv` is gitignored for size; regenerate it with the reference
CLI or run `make parity` against the committed sets.

Unit tests cover the invariants parity alone would not explain — idempotence,
the overstemming guards (`қорған` stays whole, `сауда` does not become `сау`),
harmony including the glide-only neutral case, and the prefix tables agreeing
with the scalar harmony function at every offset.

## Ladder stemming

`stem()` commits to one analysis, and when its scorer picks wrong the term is
lost. It picks wrong in both directions:

| word | `stem()` | correct root |
|---|---|---|
| `маманда` | `мама` | `маман` — over-stripped |
| `жанышта` | `жанышта` | `жаныш` — under-stripped |

In both cases the correct root **was reachable in the BFS**; only the scoring
rejected it. `ladder()` keeps every rung instead:

```python
from kazsearch.ladder import ladder

ladder("саһатымыз", cfg)   # ['саһатымыз', 'саһаты', 'саһат', 'саһа']
ladder("маманда", cfg)     # ['маманда', 'маман', 'мама']
ladder("кітабы", cfg)      # ['кітабы', 'кітаб', 'кітап']   ← sound-change repair
```

Index every rung and query with every rung, and the two sides meet whenever
they agree at *any* depth — which no longer depends on the scorer making the
same call for the inflected form and the base form. Measured on dictionary
lookup this takes top-1 accuracy from 58% to 97%; see the kazdict README.

This is **additive** — `stem()` is untouched, so its byte-for-byte parity with
the Rust reference still holds.

The cost is precision: deeper rungs are shorter and collide with unrelated
words, so rungs carry their `steps` depth and callers are expected to rank by
it rather than treat all rungs alike.

## Known limitations

These are the **reference algorithm's**, reproduced faithfully — each was
confirmed to produce identical output in Rust and Python.

**Glide-only loanwords under-stem.** `шлюз` has no harmony-bearing vowel (`ю`
is a glide), so `шлюздар` stems to itself and never reaches `шлюз`.

**Some words over-stem.** `маманда` → `мама`, `саһатымыз` → `саһа`,
`гуртымыз` → `гур`.

**Derivation collapses related words.** With `derivation=True` (the default)
`мектепсіз` and `мектеп` share a stem. Usually desirable for recall, but it
also merges words that are genuinely distinct — `балау` "to diagnose" reduces
to `бала` "child". Pass `derivation=False` to strip inflection only.

The README of the upstream project shows `mektepterimizdegi → мектеп`; the
reference binary returns it unchanged. The uppercase `MEKTEPTERIMIZDE` does
work, because `I` lowercases to `ı` → `і`, whereas lowercase `i` is the
ambiguous и/й. That is an upstream documentation error, not a porting bug.

## Layout

```
src/kazsearch/text.py       vowels, harmony, syllables, prefix tables
src/kazsearch/rules.py      suffix inventory and layer ordering
src/kazsearch/lexicon.py    dictionary + verb-root subset
src/kazsearch/explore.py    BFS, scoring, lexicon safety valve
src/kazsearch/stemmer.py    track selection, fixed point, script dispatch
src/kazsearch/script.py     script detection, Latin transliteration
src/kazsearch/analyzer.py   tokenize → stopwords → stem (the kazakh_cfg pipeline)
src/kazsearch/cli.py        stem / analyze / bench
tests/parity.py             parity harness against the Rust reference
tools/gen_lua_rules.py      emit rules.lua for the KOReader Kazakh plugin
tools/parity_lua.py         parity harness against that Lua port
```

## The KOReader plugin

`rules.py` is also the source of `rules.lua` in the
[Kazakh KOReader plugin](https://github.com/koreader/koreader/tree/master/plugins/kazakh.koplugin),
which ports the ladder to Lua. Two scripts keep the port honest:

```bash
python tools/gen_lua_rules.py --check ../koreader/plugins/kazakh.koplugin/rules.lua
python tools/parity_lua.py --words tests/golden_words20k.tsv
```

The first fails if the generated suffix table is stale. The second runs both
implementations over the same words and diffs the candidate lists — currently
20,006/20,020 identical, with 14 single-character inputs differing by a
documented policy and nothing unexplained.

## Licence

**LGPL-3.0-or-later**, following
[pg-kazsearch](https://github.com/darkhanakh/pg-kazsearch), which this ports.

Note that upstream is ambiguous about its own terms: the repository `LICENSE`
and README say LGPL-3.0, while `core/Cargo.toml` — the crate actually ported
here — declares MIT. This repository takes the more restrictive reading.

`data/` is copied verbatim from upstream and derives from
[Apertium-kaz](https://github.com/apertium/apertium-kaz) (GPL-3.0). It is used
by the lexicon safety valve; the Lua port ships no lexicon and does not include
any of it.
