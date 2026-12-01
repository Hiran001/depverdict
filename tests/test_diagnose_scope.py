#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A count means what its scope says, and the scope is reported.

The density diagnosis prints a headline count whose meaning depends on
whether a validation report was read. With a report, the count is over the
residues the report flags, and it is printed under the heading DO NOT FIX
GEOMETRICALLY with the sentence "These are residues the report flags, on
atoms the data does not place". With no report, no residue carries a flag
and the count is over every residue in the model, so the heading, the
sentence and the scope fields of the result say that instead.

The filter that restricts the assessed set reads

    if only_flagged and report and not fl: continue

so `only_flagged` restricts nothing when no report was read. Passing
--all-residues without a report changes neither the assessed count nor the
headline count, and `residue_scope` states that it had no effect.

Both scopes are controlled here. With a report the flagged wording is
correct, and a control asserts that it is printed.

Exit status: 0 every control passed, 1 one or more failed, 2 could not run.

Run: ./.venv/bin/python -I tests/test_diagnose_scope.py
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.diagnose.run import diagnose, text_report      # noqa: E402

MODEL = ROOT / "tests" / "synthetic" / "synthetic.cif"
MAPS = ROOT / "tests" / "synthetic" / "synthetic_maps.mtz"
def _report_for(model: pathlib.Path, dest: pathlib.Path,
                flag_first: int = 1) -> pathlib.Path:
    """A validation report that describes this model, written from it.

    The package refuses a report whose composition does not match the
    coordinates, so a stock report describing a different structure cannot
    serve as the accepting arm. The report is generated from the model, so
    that the accepting arm exercises the matched path rather than the
    refusal.

    One residue is marked a Ramachandran outlier, so the flagged set is
    non-empty and the restricted scope has something to restrict to.
    """
    st = gemmi.read_structure(str(model))
    rows, flagged = [], 0
    for ch in st[0]:
        for res in ch:
            if res.name == "HOH":
                continue
            n = sum(1 for a in res)
            rama = "Favored"
            if flagged < flag_first:
                rama, flagged = "OUTLIER", flagged + 1
            rows.append(
                f'<ModelledSubgroup chain="{ch.name}" '
                f'resnum="{res.seqid.num}" resname="{res.name}" '
                f'NatomsEDS="{n}" rama="{rama}" rota="Favored"/>')
    dest.write_text(
        '<?xml version="1.0"?><wwPDB-validation-information>'
        '<Entry pdbid="SYNT" PDB-resolution="2.00" PDB-Rfree="0.230"/>'
        + "".join(rows) + "</wwPDB-validation-information>")
    return dest

results = []


def check(name: str, ok, detail: str = "") -> None:
    ok = bool(ok)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + str(detail)) if detail else ''}")


def with_no_report_nothing_is_called_flagged() -> None:
    d = diagnose(str(MODEL), str(MAPS))
    txt = text_report(d)
    check("no report read is recorded as such",
          d["report_was_read"] is False, d.get("report_was_read"))
    check("and no residue carries a report flag",
          sum(1 for r in d["residues"] if r["report_flags"]) == 0)
    check("and the scope says the count is over every residue",
          "every residue in the model" in d["residue_scope"],
          d["residue_scope"])
    check("and the scope says --all-residues had no effect",
          "had no effect" in d["residue_scope"], d["residue_scope"])
    check("and the count's own scope field refuses the word flagged",
          "no report was read" in d["do_not_fix_geometrically_scope"].lower(),
          d["do_not_fix_geometrically_scope"])
    if txt:
        check("and the rendered heading does not claim a flag",
              "These are residues the report flags" not in txt
              and "NO VALIDATION REPORT WAS READ" in txt,
              txt[:200])


def all_residues_is_not_silent_without_a_report() -> None:
    a = diagnose(str(MODEL), str(MAPS))
    b = diagnose(str(MODEL), str(MAPS), only_flagged=False)
    check("the two runs assess the same residues",
          a["residues_assessed"] == b["residues_assessed"],
          f"{a['residues_assessed']} against {b['residues_assessed']}")
    check("and both say so in their scope rather than leaving it inferred",
          a["residue_scope"] == b["residue_scope"]
          and "had no effect" in a["residue_scope"], a["residue_scope"])


def the_cli_prints_the_scope() -> None:
    r = subprocess.run([sys.executable, "-m", "depverdict.cli", str(MODEL),
                        "--maps", str(MAPS), "--diagnose", "--all-residues"],
                       capture_output=True, text=True, cwd=str(ROOT))
    check("the CLI prints a scope line", "scope" in r.stdout, r.stdout[:200])
    check("and does not print the flagged wording with no report",
          "These are residues the report flags" not in r.stdout)
    check("and names the heading for what it is",
          "ATOMS THE DATA DOES NOT PLACE" in r.stdout,
          [l for l in r.stdout.splitlines() if "DOES NOT PLACE" in l
           or "DO NOT FIX" in l][:2])


def with_a_report_the_flagged_wording_returns(root) -> None:
    """Negative control: the flagged wording is correct when a report was
    read, so it is printed in that case and only in that case."""
    rep = _report_for(MODEL, root / "matched_report.xml")
    d = diagnose(str(MODEL), str(MAPS), report=str(rep))
    check("a report read is recorded as such", d["report_was_read"] is True,
          d.get("map_error"))
    check("and the scope names flagged residues only",
          "report-flagged residues only" in d["residue_scope"],
          d["residue_scope"])
    check("and the count's scope uses the word flags",
          "flags" in d["do_not_fix_geometrically_scope"],
          d["do_not_fix_geometrically_scope"])
    check("and only the flagged residues are assessed",
          d["residues_assessed"] == 1, d["residues_assessed"])
    txt = text_report(d)
    check("and the rendered heading says these are flagged",
          "These are residues the report flags" in txt
          and "NO VALIDATION REPORT WAS READ" not in txt,
          [l for l in txt.splitlines() if "FIX" in l or "PLACE" in l][:2])
    full = diagnose(str(MODEL), str(MAPS), report=str(rep),
                    only_flagged=False)
    check("while --all-residues now DOES something, because a report was "
          "read", full["residues_assessed"] > d["residues_assessed"],
          f"{d['residues_assessed']} flagged against "
          f"{full['residues_assessed']} all")


def main() -> int:
    for f in (MODEL, MAPS):
        if not f.is_file():
            print(f"{f} is absent. NOT A PASS: this control did not run.")
            return 2
    import tempfile
    with tempfile.TemporaryDirectory(prefix="depverdict_scope_") as t:
        root = pathlib.Path(t)
        for fn in (with_no_report_nothing_is_called_flagged,
                   all_residues_is_not_silent_without_a_report,
                   the_cli_prints_the_scope,
                   with_a_report_the_flagged_wording_returns):
            try:
                fn(root) if fn is with_a_report_the_flagged_wording_returns \
                    else fn()
            except Exception as e:                            # noqa: BLE001
                check(f"{fn.__name__} ran without an unhandled error", False,
                      f"{type(e).__name__}: {e}")
    bad = len([x for x in results if x is not True])
    print(f"\n  {len([x for x in results if x is True])} of {len(results)} "
          f"diagnose-scope controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that the advice itself is right. "
          "It establishes that the headline count names the set it was "
          "computed over, and that the two scopes are distinguishable in the "
          "result rather than inferred from the presence of a flag. Whether "
          "'do not fix geometrically' is sound advice for a flagged residue "
          "is a separate question and is not asked here.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
