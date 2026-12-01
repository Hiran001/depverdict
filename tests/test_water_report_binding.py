#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The water triage refuses a report that does not describe its model.

Water verdicts join the report to the model by chain and residue number
alone. A report produced from a different model would attach its real-space
correlation and its clash list to whatever water carries that number, and
the triage would condemn that water and write a pruned copy without it.
Because the operation writes, the water path makes the comparison of report
against model that the diagnosis path makes, and it raises on a mismatch
rather than reporting one.

Both directions are controlled: a report that does describe the model is
accepted and used.

Run: ./.venv/bin/python -I tests/test_water_report_binding.py
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gemmi                                                   # noqa: E402
from depverdict.diagnose.run import ReportModelMismatch          # noqa: E402
from depverdict.refine.run import review_waters                  # noqa: E402

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def model_with_water(path: pathlib.Path, resname: str) -> pathlib.Path:
    """One alanine and one water, so a report can disagree about either."""
    st = gemmi.Structure()
    st.name = "WTR"
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    model, chain = gemmi.Model("1"), gemmi.Chain("A")
    res = gemmi.Residue()
    res.name, res.seqid = resname, gemmi.SeqId(10, " ")
    for an, el, xyz in (("N", "N", (0, 0, 0)), ("CA", "C", (1.46, 0, 0)),
                        ("C", "C", (2.0, 1.4, 0)), ("O", "O", (1.3, 2.4, 0)),
                        ("CB", "C", (2.0, -0.8, 1.2))):
        a = gemmi.Atom()
        a.name, a.element = an, gemmi.Element(el)
        a.pos = gemmi.Position(*xyz)
        a.occ, a.b_iso = 1.0, 20.0
        res.add_atom(a)
    chain.add_residue(res)
    w = gemmi.Residue()
    w.name, w.seqid, w.het_flag = "HOH", gemmi.SeqId(100, " "), "H"
    o = gemmi.Atom()
    o.name, o.element = "O", gemmi.Element("O")
    o.pos = gemmi.Position(10.0, 10.0, 10.0)
    o.occ, o.b_iso = 1.0, 30.0
    w.add_atom(o)
    chain.add_residue(w)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))
    return path


REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<wwPDB-validation-information>
  <Entry pdbid="xxxx"/>
  <ModelledSubgroup chain="A" resnum="10" resname="{resname}" said="A"
     NatomsEDS="5" rscc="0.95" rsrz="0.5"/>
  <ModelledSubgroup chain="A" resnum="100" resname="HOH" said="A"
     NatomsEDS="1" rscc="0.21" rsrz="4.5">
    <clash atom="O" cid="1" clashmag="1.4" dist="1.6"/>
  </ModelledSubgroup>
</wwPDB-validation-information>
"""


def main() -> int:
    root = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_wbind_"))
    # Inputs and outputs are in separate trees, because the guard refuses
    # an output directory that sits under an input.
    inp = root / "in"
    inp.mkdir()
    try:
        # The report names ALA at A/10. The model carries SER there, so the
        # report describes a different model.
        other = model_with_water(inp / "other.cif", "SER")
        rep = inp / "report.xml"
        rep.write_text(REPORT.format(resname="ALA"))
        out = root / "out"
        out.mkdir()
        try:
            review_waters(str(other), validation_report=str(rep),
                          out_dir=str(out))
            check("a report for another model is refused", False,
                  "it was accepted and a pruned copy may have been written")
        except ReportModelMismatch as exc:
            check("a report for another model is refused", True,
                  str(exc)[:54])
        except Exception as exc:                            # noqa: BLE001
            check("a report for another model is refused", False,
                  f"refused as {type(exc).__name__}: {str(exc)[:44]}")
        written = sorted(p.name for p in out.glob("*"))
        check("and nothing was written", not written, f"{written}")

        # The converse. A report that does describe the model is accepted
        # and used.
        # No out_dir here. The claim under test needs no write, and a
        # one-residue synthetic chain is classed as a non-polymer, so
        # pruning it would refuse for a reason unrelated to the binding.
        # The write path is covered by tests/test_waters_end_to_end.py.
        same = model_with_water(inp / "same.cif", "ALA")
        try:
            r = review_waters(str(same), validation_report=str(rep))
            check("a matching report is accepted", True,
                  f"{r['n_waters_in_model']} water(s), verdicts "
                  f"{r['summary']['keep']}/{r['summary']['review']}/"
                  f"{r['summary']['remove']}")
            check("and the binding travels in the result",
                  (r.get("report_matches_model") or {}).get("status")
                  in ("agrees", "agrees_partial_coverage", "UNCHECKED"),
                  str((r.get("report_matches_model") or {}).get("status")))
        except Exception as exc:                            # noqa: BLE001
            check("a matching report is accepted", False,
                  f"{type(exc).__name__}: {str(exc)[:50]}")
            check("and the binding travels in the result", False, "not run")
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that a report agreeing on these keys "
          "was generated from this model. The keys establish composition, "
          "not coordinates.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
