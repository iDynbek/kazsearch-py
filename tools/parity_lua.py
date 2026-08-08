"""Check the KOReader Lua port against the Python ladder, word for word.

`rules.lua` is generated, so the suffix tables cannot drift. The *walk* in
`stemmer.lua` is a hand port, and that is where a port silently diverges —
byte-vs-character indexing, harmony handling for glides, sort order. This runs
both implementations over the same words and diffs the candidate lists.

    python tools/parity_lua.py --plugin ../koreader/plugins/kazakh.koplugin
    python tools/parity_lua.py --words tests/golden_words20k.tsv

Needs `luajit` (or `lua`) on PATH.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kazsearch.ladder import ladder  # noqa: E402

# Reads one word per line, prints the ladder tab-separated. Kept inline so the
# harness is a single file.
DRIVER = """
package.path = (...) .. "/?.lua;" .. package.path
local S = require("stemmer")
for line in io.lines() do
    io.write(line, "\\t", table.concat(S.ladder(line), " "), "\\n")
end
"""

UNCAPPED = 1024

DEFAULT_WORDS = [
    ROOT / "tests/golden_edge.tsv",
    ROOT / "tests/golden_latin.tsv",
    ROOT / "tests/golden_words5k.tsv",
]


def is_cyrillic(w: str) -> bool:
    return any("Ѐ" <= c <= "ӿ" for c in w)


def load_words(paths: list[Path]) -> tuple[list[str], dict[str, int]]:
    """Words as the plugin would hand them to the stemmer, plus what was skipped.

    `main.lua` lowercases the tapped word and returns early unless it contains
    Cyrillic, so comparing raw uppercase or Latin input measures a difference
    the plugin never encounters. Two things the Python side does and the port
    deliberately does not:

    * **case folding** — done by the caller, not the stemmer;
    * **Latin transliteration** — `kazsearch` maps `almalar` to `алма`; the
      plugin skips non-Cyrillic words outright, because books are in Cyrillic
      and transliterating English words in a Kazakh book produces nonsense.

    Skips are counted and printed rather than quietly dropped.
    """
    seen, out = set(), []
    skipped = {"not Cyrillic": 0, "empty": 0}
    for p in paths:
        if not p.is_file():
            sys.exit(f"word list not found: {p}")
        for line in p.read_text(encoding="utf-8").splitlines():
            w = line.split("\t")[0].strip().lower()
            if not w:
                skipped["empty"] += 1
                continue
            if not is_cyrillic(w):
                skipped["not Cyrillic"] += 1
                continue
            if w not in seen:
                seen.add(w)
                out.append(w)
    return out, skipped


def lua_ladders(plugin: Path, words: list[str]) -> dict[str, list[str]]:
    lua = shutil.which("luajit") or shutil.which("lua")
    if not lua:
        sys.exit("neither luajit nor lua found on PATH")
    driver = ROOT / "build" / "parity_driver.lua"
    driver.parent.mkdir(exist_ok=True)
    driver.write_text(DRIVER, encoding="utf-8")
    proc = subprocess.run(
        [lua, str(driver), str(plugin)],
        input="\n".join(words), capture_output=True, text=True,
    )
    if proc.returncode != 0:
        sys.exit(f"lua failed:\n{proc.stderr}")
    out = {}
    for line in proc.stdout.splitlines():
        word, _, rungs = line.partition("\t")
        out[word] = rungs.split() if rungs else []
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plugin", type=Path,
                    default=ROOT.parent / "koreader/plugins/kazakh.koplugin")
    ap.add_argument("--words", type=Path, nargs="*")
    ap.add_argument("--show", type=int, default=10, help="how many mismatches to print")
    args = ap.parse_args()

    words, skipped = load_words(args.words or DEFAULT_WORDS)
    print(f"{len(words):,} words from "
          f"{', '.join(p.name for p in (args.words or DEFAULT_WORDS))}")
    for reason, n in skipped.items():
        if n:
            print(f"  skipped {n:,}: {reason}")

    lua = lua_ladders(args.plugin, words)

    # `kazsearch.ladder` caps at 8 rungs by default and the plugin caps at
    # `max_candidates` (also 8) — but it caps in main.lua, *after* the walk. So
    # the two caps are the same policy applied at different layers, and
    # comparing a capped list against an uncapped one measures the cap rather
    # than the port. Compare the full walk.
    bad, known = [], 0
    for w in words:
        want = ladder(w, max_rungs=UNCAPPED)
        got = lua.get(w)
        if got == want:
            continue
        # The one deliberate difference: the port drops single-character rungs
        # (MIN_RUNG_CHARS), because KOReader has already looked the tapped word
        # up and a one-character candidate can only duplicate or mislead.
        if len(w) == 1 and want == [w] and got == []:
            known += 1
            continue
        bad.append((w, want, got))

    for w, want, got in bad[: args.show]:
        print(f"\n  {w}\n    python {want}\n    lua    {got}")
    if len(bad) > args.show:
        print(f"\n  … {len(bad) - args.show} more")

    ok = len(words) - len(bad) - known
    print(f"\n{ok:,}/{len(words):,} identical")
    print(f"{known:,} differ only by the single-character policy")
    print(f"{len(bad):,} unexplained")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
