"""Write the "v1 baseline vs Strategy v2" tables into README.md from the stored results.

The tables sit between the markers ``<!-- comparison:start -->`` and
``<!-- comparison:end -->``. The numbers come from ``src/compare.py`` (the same
source the dashboard uses); nothing is recomputed.

Usage:
    python scripts/make_comparison_table.py           # print the block
    python scripts/make_comparison_table.py --write   # replace the block in README.md
    python scripts/make_comparison_table.py --check   # exit 1 if README.md is out of date
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.compare import markdown_block  # noqa: E402

README = ROOT / "README.md"
START, END = "<!-- comparison:start -->", "<!-- comparison:end -->"


def readme_block(text: str) -> str:
    """The current content between the markers (stripped)."""
    i, j = text.index(START) + len(START), text.index(END)
    return text[i:j].strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    block = markdown_block()
    if not (a.write or a.check):
        print(block)
        return 0
    text = README.read_text(encoding="utf-8")
    if a.check:
        ok = readme_block(text) == block
        print("README comparison table is up to date" if ok else "README comparison table is OUT OF DATE")
        return 0 if ok else 1
    i, j = text.index(START) + len(START), text.index(END)
    README.write_text(text[:i] + "\n" + block + "\n" + text[j:], encoding="utf-8")
    print("README comparison table written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
