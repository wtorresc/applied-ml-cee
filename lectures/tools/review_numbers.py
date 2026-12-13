"""Compare unmatched slide numbers with the instructor's source notes."""

import csv
import sys
from collections import Counter
from pathlib import Path

import deck_numbers

ROOT = Path(__file__).resolve().parent.parent
type Mention = tuple[str, int, str]


def reviewed(path: Path) -> Counter[Mention]:
    """Read each line's numbers, preserving signs, rendering and repeated tokens."""
    mentions: Counter[Mention] = Counter()
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            if not row["basis"] or not row["kind"]:
                raise ValueError(f"Missing evidence for {row}")
            lines = row["lines"].split(",")
            groups = row["mentions"].split(" | ")
            for line, group in zip(lines, groups, strict=True):
                mentions.update((row["lecture"], int(line), value) for value in group.split())
    return mentions


def current(root: Path) -> Counter[Mention]:
    """Collect the exact same findings as the unfiltered 'make numbers' report."""
    mentions: Counter[Mention] = Counter()
    for deck in sorted(root.glob("cee_l*.md")):
        table = root / "build" / "fig" / deck.stem / "numbers.json"
        scan = deck_numbers.scan(deck, table)
        mentions.update((deck.stem[5:7], line, value) for line, value, _ in scan.missing)
    return mentions


def main() -> int:
    """Fail on changes in either direction. Evidence still needs human review."""
    expected = reviewed(ROOT / "number_sources.tsv")
    actual = current(ROOT)
    for label, changes in (("review", actual - expected), ("stale", expected - actual)):
        for lecture, line, value in changes.elements():
            print(f"{label} L{lecture} line {line}: {value}")
    print(f"{actual.total()} unmatched mentions. See lectures/number_sources.tsv for evidence.")
    return int(actual != expected)


if __name__ == "__main__":
    sys.exit(main())
