#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every row the rotamer evaluator prints is keyed or recorded.

`evaluate` splits each row's residue header into chain, number and
residue name. A row whose header cannot be keyed is recorded and raises,
so the outlier set cannot describe fewer residues than the program found
while reading as though it described all of them.

The control replaces the subprocess call with crafted output, so it needs
no CCP4 and no model, and requires:

  1. a two-token header is keyed rather than dropped. A blank chain
     gives that shape and is keyed with an empty chain. A chain name
     abutting a four-digit residue number gives it too and is split,
     with its insertion code kept. A two-token header that is neither
     is recorded and raises;
  2. a header of any other width is recorded and raises, as an unkeyable
     row does;
  3. an ordinary three-token row parses, so the control is not satisfied
     by a parser that refuses everything;
  4. an altloc prefix on the residue name is split off, since that is the
     same field;
  5. output with no residue row at all raises rather than returning an
     empty set;
  6. the score, the four torsions and the rotamer name are each read
     from their own column of the nine-field row, and the outlier flag
     is read from the row rather than inferred from the rotamer name: a
     row the program marks Favored is not an outlier.

Not established here: which header shapes the real program emits.

Run: ./.venv/bin/python -I tests/test_evaluator_parser_rows.py
Exit 0 every case holds, 1 any fails.
"""
from __future__ import annotations

import pathlib
import subprocess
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


#: The real format has nine colon-separated fields. It is taken from a
#: capture of `molprobity.rotalyze` and not from a reading of the parser:
#:
#:   residue:occupancy:score%:chi1:chi2:chi3:chi4:evaluation:rotamer
#:
#: Captured header and first body row:
#:   'residue:occupancy:score%:chi1:chi2:chi3:chi4:evaluation:rotamer'
#:   ' A   0  SER:1.00:24.9:53.6::::Favored:p'
#:
#: The fixture carries the occupancy column. A fixture built from the
#: parser's own indices would omit it, and a fixture one column short
#: cannot detect an offset shift: every index moves together and the row
#: still parses.
FIELDS = ("residue", "occupancy", "score%", "chi1", "chi2", "chi3", "chi4",
          "evaluation", "rotamer")


def row(head: str, score="0.1", rot="OUTLIER", occ="1.00",
        chis=("62.0", "180.0", "", ""), evaluation=None) -> str:
    """One rotalyze body row, nine fields, in the program's own order."""
    ev = evaluation if evaluation is not None else (
        "OUTLIER" if rot == "OUTLIER" else "Favored")
    assert len(chis) == 4, chis
    return ":".join((head, occ, score, *chis, ev, rot))


def run_with(stdout: str):
    """Call `evaluate` with the subprocess replaced by this output."""
    from depverdict.geometry import rotamer as R
    from depverdict import ccp4

    class Done:
        returncode = 0
        stderr = ""

    def fake_run(argv, **kw):
        d = Done()
        d.stdout = stdout
        return d, "fake"

    real = ccp4.run
    ccp4.run = fake_run
    try:
        return R.evaluate("MODEL"), None
    except Exception as exc:                                # noqa: BLE001
        return None, exc
    finally:
        ccp4.run = real


def main() -> int:
    from depverdict.geometry import rotamer as R

    # 3. the ordinary row.
    ok, err = run_with(row("A 52 SER"))
    check("a three-token row parses", ok is not None and len(ok["rows"]) == 1,
          f"{err or ok}")
    if ok:
        k = next(iter(ok["rows"]))
        check("and it is keyed by the evaluator's five fields",
              k == ("A", 52, "", "", "SER"), str(k))

    # 1. the blank-chain shape.
    ok, err = run_with(row(" 52 SER"))
    check("a two-token row is keyed with a blank chain rather than dropped",
          ok is not None and ("", 52, "", "", "SER") in ok["rows"],
          f"{err or (ok and list(ok['rows']))}")

    # 1b. The two-token shape that occurs in real output. The header is
    # fixed-width, so a four-digit residue number abuts the chain name. On
    # one cohort entry 319 of 1040 rows have this shape.
    ok, err = run_with(row("F1109 CYS"))
    check("a chain name glued to a four-digit number is split, not dropped",
          ok is not None and ("F", 1109, "", "", "CYS") in ok["rows"],
          f"{err or (ok and list(ok['rows']))}")
    ok, err = run_with(row("F1109A CYS"))
    check("and the insertion code survives the same split",
          ok is not None and ("F", 1109, "A", "", "CYS") in ok["rows"],
          f"{err or (ok and list(ok['rows']))}")
    ok, err = run_with(row("?? CYS"))
    check("a two-token header that is not a chain and number raises",
          ok is None and isinstance(err, R.EvaluatorFailed), f"{err!r}")

    # 4. the altloc prefix.
    ok, err = run_with(row("A 52 BSER"))
    check("an altloc prefixed to the residue name is split off",
          ok is not None and ("A", 52, "", "B", "SER") in ok["rows"],
          f"{err or (ok and list(ok['rows']))}")

    # 2. anything else is recorded and raises.
    ok, err = run_with(row("A 52 SER EXTRA"))
    check("a four-token row raises instead of being dropped",
          ok is None and isinstance(err, R.EvaluatorFailed), f"{err!r}")
    if err is not None:
        check("and the message names the row it could not read",
              "EXTRA" in str(err), str(err)[:120])

    # 5. nothing parsed at all.
    ok, err = run_with("SUMMARY: nothing here\n")
    check("output carrying no residue row raises rather than returning an "
          "empty outlier set",
          ok is None and isinstance(err, R.EvaluatorFailed), f"{err!r}")

    # The values are checked as well as the keys. Every check above
    # asserts that a row is keyed or recorded, and a column offset leaves
    # that true: every index moves together and the row still parses. The
    # score, the four torsions and the rotamer name are therefore each
    # asserted against a row whose fields all differ, so a shift is
    # visible.
    head = " A  16  MET"
    r = row(head, score="0.1", rot="mmm", occ="1.00",
            chis=("178.2", "225.6", "273.4", ""), evaluation="OUTLIER")
    check("the crafted row has the nine fields the program prints",
          r.count(":") == len(FIELDS) - 1,
          f"{r.count(':') + 1} field(s) in {r!r}, expected {len(FIELDS)}")
    out, exc = run_with("residue:" + ":".join(FIELDS[1:]) + "\n"
                        + r + "\n")
    check("a nine-field row parses", out is not None and exc is None,
          f"{type(exc).__name__}: {exc}" if exc else "no output")
    rows = (out or {}).get("rows") or {}
    if not rows:
        check("THE VALUE CHECKS BELOW COMPARED NOTHING", False,
              "the crafted row produced no parsed row, so the score, "
              "torsion and rotamer checks have no subject. NOT A PASS.")
        print(f"\n  {checked - len(failures)} of {checked} check(s) passed")
        for f in failures:
            print(f"    {f}")
        return 1
    k = next(iter(rows))
    got = rows[k]
    check("the score comes from the score column and not the occupancy",
          got["score_pct"] == 0.1,
          f"score_pct {got['score_pct']}, expected 0.1. An offset shifted "
          f"one column left reads the occupancy, 1.00, as the score")
    check("the four torsions come from the four torsion columns",
          got["chis"] == [178.2, 225.6, 273.4, None],
          f"chis {got['chis']}, expected [178.2, 225.6, 273.4, None]")
    check("the rotamer name comes from the last column and not the "
          "evaluation",
          got["rotamer"] == "mmm",
          f"rotamer {got['rotamer']!r}, expected 'mmm'. A shift reads the "
          f"evaluation column, 'OUTLIER', as the rotamer name")
    check("and the outlier flag is read from the row rather than inferred "
          "from the rotamer name",
          got["outlier"] is True, str(got))
    # The negative half: a row the program marks Favored is not an
    # outlier, so the flag is not constant.
    r2 = row(" A  17  SER", score="24.9", rot="p", occ="1.00",
             chis=("53.6", "", "", ""), evaluation="Favored")
    out2, exc2 = run_with("residue:" + ":".join(FIELDS[1:]) + "\n"
                          + r2 + "\n")
    rows2 = (out2 or {}).get("rows") or {}
    check("the Favored row parses too", bool(rows2),
          f"{type(exc2).__name__}: {exc2}" if exc2 else "no row")
    g2 = next(iter(rows2.values())) if rows2 else {"outlier": None,
                                                   "score_pct": None,
                                                   "rotamer": None}
    check("a Favored row is not an outlier, so the flag is read and not "
          "assumed",
          g2["outlier"] is False and g2["score_pct"] == 24.9
          and g2["rotamer"] == "p", str(g2))

    print(f"\n  {checked - len(failures)} of {checked} check(s) passed")
    if failures:
        for f in failures:
            print(f"    {f}")
        return 1
    print("  WHAT THIS DOES NOT ESTABLISH: which header shapes the real "
          "program emits. It establishes that this parser keys or records "
          "every row it is given.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
