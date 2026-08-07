"""Parity harness: compare this port against the Rust reference output.

The golden files are ``word\tstem`` pairs produced by the reference CLI::

    kazsearch stem --stdin --lexicon data/tsearch_data/kaz_stems.dict

Run with::

    python tests/parity.py [golden.tsv ...]
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kazsearch import Lexicon, StemConfig, stem  # noqa: E402


def run(paths: list[Path], show: int = 25) -> int:
    cfg = StemConfig(lexicon=Lexicon.load(ROOT / "data" / "kaz_stems.dict"))
    total = matches = 0
    mismatches: list[tuple[str, str, str]] = []

    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            word, _, expected = line.partition("\t")
            if not _:
                continue
            got = stem(word, cfg)
            total += 1
            if got == expected:
                matches += 1
            else:
                mismatches.append((word, expected, got))

    pct = 100.0 * matches / total if total else 0.0
    print(f"words      {total:,}")
    print(f"matches    {matches:,}")
    print(f"mismatches {len(mismatches):,}")
    print(f"parity     {pct:.3f}%")

    if mismatches:
        print(f"\nfirst {show} mismatches:")
        print(f"{'WORD':<26} {'RUST':<20} {'PYTHON':<20}")
        print("-" * 68)
        for w, e, g in mismatches[:show]:
            print(f"{w:<26} {e:<20} {g:<20}")

        print("\nmismatch shapes:")
        shapes: Counter[str] = Counter()
        for w, e, g in mismatches:
            if g == w:
                shapes["python understemmed (returned input)"] += 1
            elif e == w:
                shapes["python overstemmed (rust kept input)"] += 1
            elif len(g) < len(e):
                shapes["python stem shorter"] += 1
            else:
                shapes["python stem longer"] += 1
        for k, v in shapes.most_common():
            print(f"  {v:6,}  {k}")

    return 0 if not mismatches else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    files = [Path(a) for a in args] if args else sorted(
        (ROOT / "tests").glob("golden_*.tsv")
    )
    raise SystemExit(run(files))
