#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Supplying an irrelevant document cannot move the answer towards ready.

The cross-file checks declare that they need accompanying text. Supplying
text is not enough to count as coverage. A check that finds none of the
quantities or components it reads in the text supplied reports UNCHECKED,
which the verdict counts as missing coverage, so its silence is not read
as a clean comparison.

The verdict therefore does not improve when the document that conflicts
is left out and one that is merely irrelevant is kept.

Four rows are run on one model: no notes, the conflicting note, an
irrelevant note only, and both. They are compared with each other, because
the claim under test is about the relation between the rows and not about
any one of them.

Run: ./.venv/bin/python -I tests/test_document_selection.py
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from depverdict.report import verdict                           # noqa: E402
from depverdict.run import run as dcrun                         # noqa: E402

FIXTURE = HERE / "synthetic" / "synthetic.cif"
results = []

CONFLICTING = ("The structure was refined at 2.30 A resolution to R-work "
               "0.2210 and R-free 0.3100.\n")
IRRELEVANT = ("Crystals were grown by hanging-drop vapour diffusion at 291 K "
              "and cryoprotected before shipping.\n")


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def state(model, notes) -> tuple:
    r = dcrun(str(model), "", [str(n) for n in notes])
    v = verdict(r)
    return v["state"], v["coverage_complete"], r["counts"]


def main() -> int:
    if not FIXTURE.exists():
        print(f"{FIXTURE} is absent. NOT A PASS: this control did not run.")
        return 2
    root = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_docsel_"))
    try:
        d = root / "in"
        d.mkdir()
        model = d / "m.cif"
        shutil.copy2(FIXTURE, model)
        conflict = d / "methods.md"
        conflict.write_text(CONFLICTING)
        other = d / "crystallisation.md"
        other.write_text(IRRELEVANT)

        rows = {
            "no notes": state(model, []),
            "the conflicting note": state(model, [conflict]),
            "an irrelevant note only": state(model, [other]),
            "both": state(model, [other, conflict]),
        }
        for label, (st, cov, counts) in rows.items():
            print(f"    {label:26} {st:18} coverage_complete={cov}  "
                  f"{ {k: v for k, v in counts.items()} }")

        # 1. The claim. Dropping the conflicting document and keeping the
        #    irrelevant one does not produce a better answer than keeping
        #    both, and does not report complete coverage.
        _st_i, cov_i, _c_i = rows["an irrelevant note only"]
        check("an irrelevant document does not buy complete coverage",
              cov_i is False, f"coverage_complete={cov_i}")

        order = {"READY": 0, "READY_WITH_POINTS": 1, "INCOMPLETE": 2,
                 "NOT_READY": 3, "ALREADY_DEPOSITED": 3,
                 "INTEGRITY_FAILED": 4}
        st_both = rows["both"][0]
        st_irr = rows["an irrelevant note only"][0]
        check("and does not read better than supplying both",
              order.get(st_irr, 9) >= order.get(st_both, 9),
              f"{st_irr} against {st_both}")

        # 1b. The stricter form. Every row of this fixture carries a
        #     blocker, so the state word cannot separate them and the count
        #     of UNCHECKED findings does. An irrelevant document leaves more
        #     checks unchecked than the relevant one, and supplying both
        #     leaves no more than the relevant one alone.
        unchecked = {k: v[2].get("UNCHECKED", 0) for k, v in rows.items()}
        check("an irrelevant document leaves more unchecked than a relevant "
              "one",
              unchecked["an irrelevant note only"]
              > unchecked["the conflicting note"],
              f"{unchecked}")
        check("and supplying both is no worse than the relevant one alone",
              unchecked["both"] <= unchecked["the conflicting note"],
              f"{unchecked}")

        # 2. The converse, which shows that the rule does not make every
        #    run incomplete: the relevant document is read and produces
        #    its warnings.
        st_c, _cov_c, counts_c = rows["the conflicting note"]
        check("the relevant document still produces its warnings",
              counts_c.get("WARNING", 0) > 0,
              f"{counts_c.get('WARNING', 0)} warning(s)")

        # 3. With no document at all, coverage is reported as incomplete
        #    rather than as a pass.
        _st_n, cov_n, _c_n = rows["no notes"]
        check("no document at all is still incomplete", cov_n is False,
              f"coverage_complete={cov_n}")

        # 4. Negative control. The ordering used above has to separate
        #    two states, or every comparison made with it is vacuous.
        check("the state ordering can separate two states",
              order["READY"] < order["NOT_READY"])
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: whether a document that DOES name "
          "the quantities was read correctly. It checks that a document "
          "naming none of them is not counted as a comparison.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
