#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A residue is identified by more than its chain and its number.

Validation evidence is joined to the model by a key. Chain and residue
number alone do not make that key, for two reasons:

* **An insertion code.** `A/100` and `A/100A` are different residues sharing
  a chain and a number, and antibody numbering produces runs of them. On a
  key without the code, one residue's outlier flags and real-space figures
  would be attached to the other, and the verdict would be about the wrong
  residue.
* **An alternate conformation.** A report carries one row per conformer and
  a model holds them in one residue, so two rows land on one key. If the
  last row read replaced the first, the order of the file would decide the
  verdict.

The insertion code is part of the key. The alternate-location indicator is
not, because a key carrying it would fail to join rather than join wrongly.
Conformers are merged instead: their flags are unioned, the worse figure is
kept, and the number of rows is recorded so that a reader can see there was
more than one.

Run: ./.venv/bin/python -I tests/test_residue_identity.py
"""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gemmi                                                   # noqa: E402
from depverdict.diagnose.run import diagnose                     # noqa: E402
from depverdict.diagnose.valreport import ValidationReport       # noqa: E402

results = []

REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<wwPDB-validation-information>
  <Entry pdbid="xxxx"/>
  <ModelledSubgroup chain="A" resnum="100" resname="ALA" said="A"
     NatomsEDS="5" rscc="0.95" rsrz="0.4"/>
  <ModelledSubgroup chain="A" resnum="100" icode="A" resname="SER" said="A"
     NatomsEDS="6" rscc="0.40" rsrz="4.5" rota="OUTLIER"/>
  <ModelledSubgroup chain="A" resnum="101" altcode="A" resname="VAL"
     said="A" NatomsEDS="7" rscc="0.91" rsrz="0.9" rama="OUTLIER"/>
  <ModelledSubgroup chain="A" resnum="101" altcode="B" resname="VAL"
     said="A" NatomsEDS="7" rscc="0.35" rsrz="5.1" rota="OUTLIER"/>
</wwPDB-validation-information>
"""


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def model(path: pathlib.Path) -> pathlib.Path:
    """A/100 ALA, A/100A SER and A/101 VAL, which is the report's shape."""
    st = gemmi.Structure()
    st.name = "IDENT"
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    for num, icode, name, n_at in ((100, " ", "ALA", 5),
                                   (100, "A", "SER", 6),
                                   (101, " ", "VAL", 7)):
        res = gemmi.Residue()
        res.name = name
        res.seqid = gemmi.SeqId(num, icode)
        for i in range(n_at):
            a = gemmi.Atom()
            a.name = ("N", "CA", "C", "O", "CB", "OG", "CG1")[i]
            a.element = gemmi.Element("O" if a.name.startswith("O")
                                      else "N" if a.name == "N" else "C")
            a.pos = gemmi.Position(num + i * 0.1, 0.0,
                                   0.0 if icode == " " else 5.0)
            a.occ, a.b_iso = 1.0, 20.0
            res.add_atom(a)
        ch.add_residue(res)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))
    return path


def main() -> int:
    root = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_ident_"))
    try:
        d = root / "in"
        d.mkdir()
        cif = model(d / "m.cif")
        rep = d / "report.xml"
        rep.write_text(REPORT)

        vr = ValidationReport(str(rep))
        rows = vr.residues()
        check("the report parser carries the insertion code",
              any(r.get("icode") == "A" for r in rows),
              f"{[ (r['chain'], r['resnum'], r.get('icode')) for r in rows ]}")
        check("and the shared key separates the two positions",
              vr.key_of({"chain": "A", "resnum": 100, "icode": ""})
              != vr.key_of({"chain": "A", "resnum": 100, "icode": "A"}))

        got = diagnose(str(cif), "", str(rep), only_flagged=False)
        by = {(r["chain"], r["seqid"], r.get("icode", "")): r
              for r in got["residues"]}
        plain = by.get(("A", 100, ""))
        inserted = by.get(("A", 100, "A"))
        check("both positions appear in the result",
              plain is not None and inserted is not None,
              f"{sorted(by)}")
        check("the clean residue carries no rotamer flag",
              "rotamer" not in (plain or {}).get("report_flags", []),
              str((plain or {}).get("report_flags")))
        check("and the inserted residue carries its own",
              "rotamer" in (inserted or {}).get("report_flags", []),
              str((inserted or {}).get("report_flags")))
        # The clean residue is not flagged, so it carries no report figure.
        # The check is that it does not carry the inserted residue's figure.
        check("the clean residue does not carry the inserted one's figure",
              (plain or {}).get("report_rscc") != 0.40,
              f"{(plain or {}).get('report_rscc')}")
        check("and the inserted residue carries its own",
              (inserted or {}).get("report_rscc") == 0.40,
              f"{(inserted or {}).get('report_rscc')}")

        # The conformers: two rows on one key. The result says so and
        # carries the worse of the two figures rather than the last read.
        alt = by.get(("A", 101, ""))
        check("a position with two conformer rows says how many it had",
              (alt or {}).get("report_rows_for_this_position") == 2,
              str((alt or {}).get("report_rows_for_this_position")))
        check("and names the conformers",
              (alt or {}).get("report_altcodes") == ["A", "B"],
              str((alt or {}).get("report_altcodes")))
        check("the flags of both conformers are kept",
              set((alt or {}).get("report_flags", []))
              >= {"ramachandran", "rotamer"},
              str((alt or {}).get("report_flags")))
        check("and the worse real-space figure is the one reported",
              (alt or {}).get("report_rscc") == 0.35
              and (alt or {}).get("report_rsrz") == 5.1,
              f"rscc {(alt or {}).get('report_rscc')}, "
              f"rsrz {(alt or {}).get('report_rsrz')}")
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print(f"\n  {sum(results)} of {len(results)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: the model number, which this join "
          "does not carry, so a report describing a second model of a "
          "multi-model file would still land on the first.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
