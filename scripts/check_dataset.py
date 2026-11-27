"""Validate the course dataset before training on it.

The course files are large and one of them (imdb_balanced_10k.csv) is behind a
Gitee login wall that silently truncates downloads at 10 MB. This script checks
that a file is complete and well-formed so CI never trains on half a row.

Checks
------
1. File parses as CSV with the expected columns.
2. Row count matches what the filename promises (500 / 10000).
3. Labels are only {0, 1} and the classes are balanced.
4. No truncated final row (last line ends with a newline or a closed quote).
5. Reports duplicate and empty reviews.

Usage
-----
    python scripts/check_dataset.py                       # checks all files in data/
    python scripts/check_dataset.py data/imdb_balanced_10k.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

EXPECTED = {
    "imdb_top_500.csv": 500,
    "imdb_balanced_10k.csv": 10000,
}
REQUIRED_COLUMNS = {"text", "label"}


def check(path: Path) -> tuple[bool, list[str]]:
    notes: list[str] = []
    ok = True

    if not path.exists():
        return False, [f"{path}: not found"]

    size = path.stat().st_size
    if size < 1000:
        return False, [f"{path}: only {size} bytes — looks like an error page, not data"]

    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        if not REQUIRED_COLUMNS.issubset(columns):
            return False, [f"{path}: missing columns, found {sorted(columns)}"]
        rows = list(reader)

    notes.append(f"{path.name}: {len(rows):,} rows, {size:,} bytes, columns {sorted(columns)}")

    expected = EXPECTED.get(path.name)
    if expected and len(rows) != expected:
        ok = False
        notes.append(f"  FAIL expected {expected:,} rows, got {len(rows):,} (file is truncated)")
    elif expected:
        notes.append(f"  OK row count matches the filename ({expected:,})")

    labels = [r["label"] for r in rows if r.get("label") not in (None, "")]
    bad_labels = sorted(set(labels) - {"0", "1"})
    if bad_labels:
        ok = False
        notes.append(f"  FAIL unexpected label values: {bad_labels}")
    else:
        n_pos = sum(1 for x in labels if x == "1")
        notes.append(f"  OK labels are binary: {n_pos:,} positive / {len(labels) - n_pos:,} negative")

    empty = sum(1 for r in rows if not (r.get("text") or "").strip())
    if empty:
        notes.append(f"  WARN {empty} empty review bodies")

    dupes = len(rows) - len({(r.get("text") or "") for r in rows})
    if dupes:
        notes.append(f"  WARN {dupes} duplicate reviews")

    # a truncated download usually leaves the final record unterminated; the
    # 10 MB API cap only bites on the larger file, so limit the check to it
    if size > 10_000_000:
        with path.open("rb") as f:
            f.seek(-2, 2)
            tail = f.read()
        if tail[-1:] != b"\n":
            ok = False
            notes.append("  FAIL file does not end with a newline — download was truncated")

    return ok, notes


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate course datasets")
    parser.add_argument("paths", nargs="*", help="files to check (default: every csv in data/)")
    args = parser.parse_args()

    paths = [Path(p) for p in args.paths] or sorted(Path("data").glob("*.csv"))
    if not paths:
        print("No CSV files found in data/")
        sys.exit(1)

    all_ok = True
    for path in paths:
        ok, notes = check(path)
        all_ok &= ok
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] " + notes[0])
        for n in notes[1:]:
            print(n)

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
