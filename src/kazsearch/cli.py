"""Command-line interface, mirroring the reference ``kazsearch`` CLI.

    python -m kazsearch stem мектептерімізде
    python -m kazsearch stem --stdin < words.txt
    python -m kazsearch analyze "Президенттің жарлығы жарияланды"
    python -m kazsearch bench words.txt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .analyzer import Analyzer
from .lexicon import Lexicon
from .stemmer import StemConfig, stem

DEFAULT_LEXICON = Path(__file__).resolve().parents[2] / "data" / "kaz_stems.dict"
DEFAULT_STOPWORDS = Path(__file__).resolve().parents[2] / "data" / "kaz_stopwords.stop"


def _config(args) -> StemConfig:
    lex = None
    path = args.lexicon or (DEFAULT_LEXICON if DEFAULT_LEXICON.is_file() else None)
    if path:
        lex = Lexicon.load(path)
    return StemConfig(
        lexicon=lex,
        derivation=not args.no_derivation,
        max_steps=args.max_steps,
        cyrillic_only=args.cyrillic_only,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kazsearch", description=__doc__)
    p.add_argument("--lexicon", type=Path, help="path to kaz_stems.dict")
    p.add_argument("--cyrillic-only", action="store_true",
                   help="disable Latin auto-detection")
    p.add_argument("--no-derivation", action="store_true",
                   help="strip inflection only, keep derivational suffixes")
    p.add_argument("--max-steps", type=int, default=8)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("stem", help="stem words, printing word<TAB>stem")
    s.add_argument("words", nargs="*")
    s.add_argument("--stdin", action="store_true", help="read words from stdin")

    a = sub.add_parser("analyze", help="tokenize, drop stopwords, stem")
    a.add_argument("text", nargs="*")
    a.add_argument("--stopwords", type=Path)
    a.add_argument("--positions", action="store_true", help="print a tsvector")

    b = sub.add_parser("bench", help="measure stemming throughput")
    b.add_argument("file", type=Path, help="one word per line")

    args = p.parse_args(argv)
    cfg = _config(args)

    if args.cmd == "stem":
        words = args.words
        if args.stdin or not words:
            words = [ln.strip() for ln in sys.stdin if ln.strip()]
        out = sys.stdout
        for w in words:
            out.write(f"{w}\t{stem(w, cfg)}\n")
        return 0

    if args.cmd == "analyze":
        stops = args.stopwords or (DEFAULT_STOPWORDS if DEFAULT_STOPWORDS.is_file() else None)
        an = Analyzer(config=cfg)
        if stops:
            from .analyzer import load_stopwords
            an.stopwords = load_stopwords(stops)
        text = " ".join(args.text) if args.text else sys.stdin.read()
        if args.positions:
            for term, pos in sorted(an.tsvector(text).items()):
                print(f"{term}\t{','.join(map(str, pos))}")
        else:
            print(" ".join(an.analyze(text)))
        return 0

    words = [ln.strip() for ln in args.file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    t0 = time.perf_counter()
    for w in words:
        stem(w, cfg)
    dt = time.perf_counter() - t0
    print(f"{len(words):,} words in {dt:.2f}s  =  {len(words)/dt:,.0f} words/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
