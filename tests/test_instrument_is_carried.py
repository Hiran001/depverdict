#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A flag row carries which instrument produced it, and its own bar.

Two instruments produce the rows in the `bond` and `angle` classes of
a validation report, and they validate against different references at
different bars:

  * `bond-outlier` and `angle-outlier` are standard geometry, against
    Engh-Huber, flagged at |Z| > 5;
  * the `mog-*` family is MOGUL, against its own distribution of
    observed small-molecule geometry, flagged at |Z| > 2.

The producer puts them in one class and tags every row with `source`.
`_flag_row` carries the tag, so that a consumer applies the bar of the
instrument that flagged the row.

Measured on a released report (1a0l): the `angle` class carries 87
rows, 43 standard geometry and 44 MOGUL. The `bond` class carries 22,
all MOGUL. A restraint-library correction asserts Engh-Huber as the
reference, so it applies to a standard-geometry row and is not proposed
for a row MOGUL flagged against a different distribution.

Arms:
  1. the producer separates the instruments on a real report;
  2. `_flag_row` carries `source`, the bar for that source, and whether
     a library correction applies;
  3. the two bars differ, so the bar that applies depends on the source;
  4. a MOGUL row proposes no library correction;
  5. a row with no instrument recorded is refused, not assumed to be
     standard geometry, so the unknown case fails closed.
"""
import pathlib
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from depverdict.orchestrate import state as S                    # noqa: E402

REPORT = (pathlib.Path(__file__).resolve().parent.parent / "bench"
          / "downloads" / "valreports_cohort" / "1a0l_validation.xml")

_fail = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}" + (f": {detail}" if detail else ""))
        _fail.append(name)


def main():
    # 1. the producer, on a real report
    if REPORT.is_file():
        from depverdict.diagnose import valreport as V
        d = V.ValidationReport(str(REPORT)).geometry_outliers()
        by = {cls: Counter(x.get("source") for x in (d.get(cls) or []))
              for cls in ("bond", "angle")}
        check("the producer separates the instruments within one class",
              by["angle"].get("standard_geometry", 0) > 0
              and by["angle"].get("mogul", 0) > 0,
              f"angle sources: {dict(by['angle'])}")
        check("and both are present in the class the write path reads",
              sum(by["angle"].values()) == (
                  by["angle"].get("standard_geometry", 0)
                  + by["angle"].get("mogul", 0)),
              f"an unexpected source: {dict(by['angle'])}")
    else:
        # NOT A PASS: nothing was compared. The arms below still run,
        # because they do not need the report.
        print(f"  NOTE  the released report is absent at {REPORT}, so the "
              f"producer arm did not run and establishes nothing")

    # 3. the bars differ, which is why the tag matters
    bars = S._OUTLIER_BAR_BY_SOURCE
    check("the two instruments carry different bars",
          bars.get("standard_geometry") != bars.get("mogul")
          and bars.get("standard_geometry") and bars.get("mogul"),
          f"got {bars}")

    # 2 and 4 and 5. the row, for each instrument and for none
    for source, applicable in (("standard_geometry", True),
                               ("mogul", False),
                               (None, False)):
        o = {"atoms": ["C1", "C2", "C3"], "observed": 120.0, "z": 6.0,
             "report_mean": 111.0, "report_stdev": 1.5}
        if source is not None:
            o["source"] = source
        row = S._flag_row("A/10 GLY", o, "angle")
        label = source or "no instrument recorded"
        check(f"the row carries source for {label}",
              row.get("source") == (source or "unknown"),
              f"got {row.get('source')!r}")
        check(f"and the bar that applies, for {label}",
              row.get("outlier_bar_abs_z") == bars.get(source),
              f"got {row.get('outlier_bar_abs_z')!r}, "
              f"expected {bars.get(source)!r}")
        check(f"and whether a library correction applies, for {label}",
              row.get("library_correction_applicable") is applicable,
              f"got {row.get('library_correction_applicable')!r}, "
              f"expected {applicable}")

    # 5 again, at the policy, where the correction is decided: the gate
    # refuses a row it cannot attribute rather than assuming standard
    # geometry. The policy source is read for the field and for the
    # comparison `is not True` that follows its first use.
    import inspect

    from depverdict.orchestrate import policy as P
    src = inspect.getsource(P)
    check("the policy gates on library_correction_applicable",
          "library_correction_applicable" in src,
          "the policy does not consult the field")
    check("and it requires True rather than merely truthy-or-absent",
          "is not True" in src.split(
              "library_correction_applicable")[1][:120],
          "a missing field could pass the gate")

    print()
    if _fail:
        print(f"FAILED: {len(_fail)}")
        for f in _fail:
            print(f"  - {f}")
        return 1
    print("  all instrument-tagging controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that MOGUL's bar is the right "
          "one to act on, or what operation a MOGUL row should drive. It "
          "establishes that the instrument is on the row and that a "
          "library correction is not proposed from the wrong one.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
