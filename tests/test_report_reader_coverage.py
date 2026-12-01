#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The reader finds a wrapped declaration, and counts rows past it.

Three properties decide what the declared-count control can see:

  - a declaration split across a line break is found, at the line it ends
    on. A declaration that matched nothing would leave its class recorded
    as having no declaration, which the count control does not cover;
  - the row scan continues past the declared count and returns the
    surplus. A scan that stopped at the count would make parsed equal
    declared by construction, so a list carrying more rows than it
    declares would read as agreeing;
  - a repeated row is counted as a duplicate rather than dropped.

Each is exercised on constructed text, through the reader's own table
scanner, so none depends on a real report happening to contain the case.

Run: ./.venv/bin/python -I tests/test_report_reader_coverage.py
Exit 0 every case holds, 1 any fails.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

failures: list[str] = []
checked = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global checked
    checked += 1
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}"
          + (f"   [{detail}]" if detail and not cond else ""))
    if not cond:
        failures.append(f"{name}: {detail}")


def main() -> int:
    from depverdict.diagnose import valreport_pdf as V

    decl, row, fields = V.DECLARED["rotamer"]

    # Three rows under a declaration of two.
    lines = ["All (2) residues with a non-rotameric sidechain are listed",
             "  1 A 10 LEU",
             "  1 A 11 ARG",
             "  1 A 12 LYS"]
    rows, extra, dupes = V._rows_after(lines, 0, row, fields, 2)
    check("the scan returns the declared number of rows", len(rows) == 2,
          str(rows))
    check("and counts the rows past it rather than stopping", extra == 1,
          f"extra {extra}")

    rows, extra, dupes = V._rows_after(lines[:3], 0, row, fields, 2)
    check("a list of exactly the declared length reports no surplus",
          len(rows) == 2 and extra == 0, f"{len(rows)} rows, extra {extra}")

    rows, extra, dupes = V._rows_after(lines[:2], 0, row, fields, 2)
    check("a short list is still short, which the caller reports as SHORT",
          len(rows) == 1 and extra == 0, f"{len(rows)} rows, extra {extra}")

    # The declaration itself, split across a line break. Neither half
    # matches alone and the joined pair does. The finder is checked further
    # down, where the index it returns is the line the declaration ends on,
    # so that the rows are scanned.
    import re
    whole = "All (2) residues with a non-rotameric sidechain are listed"
    # A line wrap falls at a space, where text extraction breaks the line.
    cut = whole.index(" sidechain")
    first, second = whole[:cut], whole[cut + 1:]
    check("neither half carries the declaration on its own",
          not re.search(decl, first) and not re.search(decl, second),
          "the split is not a split")
    joined = " ".join((first + " " + second).split())
    m = re.search(decl, joined)
    check("and the joined pair does", m is not None and m.group(1) == "2",
          joined)

    # Scope of the joined pass. A break inside a word, which hyphenated
    # justification can produce, is not recovered by joining on a space.
    # The class is then reported as having no declaration rather than as a
    # count of zero. The check asserts that the joined text does not match.
    mid = " ".join((whole[:34] + " " + whole[34:]).split())
    check("a break inside a word is NOT recovered, and is not silently "
          "treated as a count of zero",
          re.search(decl, mid) is None, mid)

    # The finder is called rather than searched for in the source, so the
    # checks bind what it returns and not how it is spelled.
    one_line = ["noise", whole, "1 A 10 ARG", "1 A 11 ARG"]
    got = V._find_declaration(one_line, decl)
    check("a declaration on one line is found at that line",
          got == (1, 2), f"{got}, expected (1, 2)")
    split = ["noise", first, second, "1 A 10 ARG", "1 A 11 ARG"]
    got = V._find_declaration(split, decl)
    check("a declaration split across two lines is found at the SECOND, "
          "so the row scan does not start on its own tail",
          got == (2, 2), f"{got}, expected (2, 2)")
    check("and a declaration that is not there returns None rather than a "
          "count of zero",
          V._find_declaration(["noise", "1 A 10 ARG"], decl) is None,
          str(V._find_declaration(["noise", "1 A 10 ARG"], decl)))
    # The same finder serves the close contacts, so a wrapped contact
    # declaration is found as well.
    cwhole = ("All (2) close contacts within the same asymmetric unit are "
              "listed below:")
    # Split at a space. A break inside a word is covered by the check
    # above.
    ccut = cwhole.index(" ", len(cwhole) // 2)
    cfirst, csecond = cwhole[:ccut], cwhole[ccut + 1:]
    got = V._find_declaration(["noise", cfirst, csecond], V.CONTACT_DECL)
    check("a wrapped close-contact declaration is found too, at the second "
          "line",
          got == (2, 2), f"{got}, expected (2, 2)")
    check("and a close-contact declaration on one line is found at it",
          V._find_declaration(["noise", cwhole], V.CONTACT_DECL) == (1, 2),
          str(V._find_declaration(["noise", cwhole], V.CONTACT_DECL)))

    # A repeated row is counted as a duplicate. It enters neither the rows
    # nor the surplus, so the count is what says why a class reads SHORT.
    dup_lines = [whole, "1 A 10 ARG", "1 A 10 ARG", "1 A 11 ARG"]
    rows, extra, dupes = V._rows_after(dup_lines, 0, row, fields, 2)
    check("a duplicate row is counted rather than silently dropped",
          dupes == 1, f"dupes {dupes}, rows {len(rows)}, extra {extra}")
    check("and the rows that remain are the distinct ones",
          len(rows) == 2, str(rows))
    check("a list with no duplicates reports none",
          V._rows_after([whole, "1 A 10 ARG", "1 A 11 ARG"], 0, row,
                        fields, 2)[2] == 0,
          str(V._rows_after([whole, "1 A 10 ARG", "1 A 11 ARG"], 0, row,
                            fields, 2)))

    src = (ROOT / "depverdict" / "diagnose" / "valreport_pdf.py").read_text()
    check("and the surplus reaches the accounting",
          '"rows_past_the_declared_count"' in src, "")
    check("which gives the state a third value",
          'else "SHORT" if len(rows) < want else "LONG"' in src, "")

    print(f"\n  {checked - len(failures)} of {checked} check(s) passed")
    if failures:
        for f in failures:
            print(f"    {f}")
        return 1
    print("  WHAT THIS DOES NOT ESTABLISH: that a report's own declared "
          "count is right, or that a row this reader cannot parse is not "
          "an outlier. It establishes that a declaration survives a line "
          "break and that a surplus is counted rather than unseen.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
