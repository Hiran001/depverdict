#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What was supplied is inspected before anything is judged.

Every check declares what it needs, and the input layer inspects what was
given. A reflection file carrying a whole refinement's output, supplied
as a deposition's structure factors, and a coordinate file with no
sequence, supplied as a deposition, are each usable enough not to raise,
and each makes the work that follows wrong. The inspection reports both
before any check runs.

Three kinds of finding are kept distinct.

  A problem is a defect in a file that was supplied. It is reported for
  the purposes it matters for and cannot be declined.

  A missing input is an absence, scoped to the purpose: a ligand fit is
  not asked for the construct's sequence.

  A waived input was asked for and declined by the caller. The decline
  is recorded, so that a waived input can be told from one that was
  never considered.

A defect is relative to a purpose. A refinement's output is wrong to
deposit and is what a ligand fit needs, because it carries the map
coefficients.

Exit 0 every control passed, 1 one or more failed, 2 could not run.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import gemmi                                              # noqa: E402
    import numpy as np                                        # noqa: E402
    from depverdict import inputs as I                          # noqa: E402
except Exception as exc:                                      # noqa: BLE001
    print(f"COULD NOT RUN: {type(exc).__name__}: {exc}")
    raise SystemExit(2)

results = []


def check(name: str, ok, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


def mtz(path, labels, types):
    m = gemmi.Mtz(with_base=True)
    m.spacegroup = gemmi.find_spacegroup_by_name("P 1")
    m.set_cell_for_all(gemmi.UnitCell(50, 50, 50, 90, 90, 90))
    m.add_dataset("d")
    for lab, t in zip(labels, types):
        m.add_column(lab, t)
    rows = [[h, 1, 1] + [10.0] * len(labels) for h in range(1, 40)]
    m.set_data(np.array(rows, dtype="float32"))
    m.write_to_file(str(path))
    return str(path)


def model(path, with_seq: bool):
    txt = "data_t\n_entry.id t\n"
    if with_seq:
        txt += ("loop_\n_entity_poly.entity_id\n_entity_poly.type\n"
                "1 'polypeptide(L)'\n")
    txt += ("loop_\n_atom_site.group_PDB\n_atom_site.id\n"
            "_atom_site.type_symbol\n_atom_site.label_atom_id\n"
            "_atom_site.label_comp_id\n_atom_site.label_asym_id\n"
            "_atom_site.label_seq_id\n_atom_site.Cartn_x\n"
            "_atom_site.Cartn_y\n_atom_site.Cartn_z\n"
            "_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
            "ATOM 1 C CA ALA A 1 1.0 1.0 1.0 1.0 20.0\n")
    pathlib.Path(path).write_text(txt)
    return str(path)


def main() -> int:
    """Run every control. 0 all passed, 1 one or more failed."""
    td = pathlib.Path(tempfile.mkdtemp())
    obs = mtz(td / "obs.mtz", ["IMEAN", "SIGIMEAN", "FreeR_flag"],
              ["J", "Q", "I"])
    refout = mtz(td / "ref.mtz",
                 ["F", "SIGF", "FWT", "PHWT", "DELFWT", "FreeR_flag"],
                 ["F", "Q", "F", "P", "F", "I"])
    with_seq = model(td / "seq.cif", True)
    no_seq = model(td / "noseq.cif", False)

    # 1. A file is classified by content, not by name or by the flag it
    #    arrived under. Both files here are MTZs with plausible names.
    check("a refinement's output is recognised as one",
          I.classify_reflections(refout)["kind"] == "refinement_output",
          str(I.classify_reflections(refout)["kind"]))
    check("and observations are recognised as observations",
          I.classify_reflections(obs)["kind"] == "observations",
          str(I.classify_reflections(obs)["kind"]))

    # 2. The defect is reported for a deposition.
    r = I.inspect(with_seq, purpose="deposit", structure_factors=refout)
    check("depositing a refinement's output is a PROBLEM",
          any("refinement's output" in p["what"] for p in r["problems"]),
          str([p["what"][:40] for p in r["problems"]]))

    # 3. It is not reported for a ligand fit, which needs that file.
    #    This arm holds a finding to the purposes it matters for.
    r2 = I.inspect(with_seq, purpose="fit_ligand",
                   structure_factors=refout)
    check("the same file is NOT a problem for a ligand fit",
          r2["n_problems"] == 0,
          str([p["what"][:40] for p in r2["problems"]]))
    check("and a ligand fit is ready on it, because it carries the maps",
          r2["ready"] is True, str(r2["ready"]))

    # 4. Absences are scoped. A ligand fit is not asked for the
    #    sequence, and a deposition is.
    r3 = I.inspect(no_seq, purpose="fit_ligand",
                   structure_factors=refout)
    check("a ligand fit is not asked for the sequence",
          not any(m["input"] == "sequence" for m in r3["missing"]),
          str([m["input"] for m in r3["missing"]]))
    r4 = I.inspect(no_seq, purpose="deposit", structure_factors=obs)
    check("a deposition IS asked for the sequence",
          any(m["input"] == "sequence" for m in r4["missing"]),
          str([m["input"] for m in r4["missing"]]))

    # 5. Declining. The sequence is declinable for a deposition. The
    #    observations are not.
    r5 = I.inspect(no_seq, purpose="deposit", structure_factors=obs,
                   declined=("sequence",))
    check("declining the sequence moves it to waived",
          any(w["input"] == "sequence" for w in r5["waived"]),
          str(r5["waived"]))
    check("and it is no longer missing",
          not any(m["input"] == "sequence" for m in r5["missing"]),
          str([m["input"] for m in r5["missing"]]))
    check("and the decline is RECORDED, not silent",
          bool(r5["waived"][0].get("recorded")) if r5["waived"] else False,
          "no record of the waiver")
    check("so a deposition with only the sequence missing becomes ready",
          r5["ready"] is True, str(r5["ready"]))

    # 6. An input the purpose requires cannot be declined, so a decline
    #    does not remove a requirement.
    r6 = I.inspect(with_seq, purpose="refine", structure_factors="",
                   declined=("observations",))
    check("declining a required input is a PROBLEM, not a waiver",
          any("does not allow" in p["what"] for p in r6["problems"]),
          str([p["what"][:50] for p in r6["problems"]]))
    check("and it does not make the purpose ready",
          r6["ready"] is False, str(r6["ready"]))

    # 7. Nothing supplied is not a pass.
    r7 = I.inspect(with_seq, purpose="deposit")
    check("supplying nothing is not ready",
          r7["ready"] is False, str(r7["ready"]))
    check("and every absence carries an ask",
          all(m.get("ask") for m in r7["missing"]), str(r7["missing"]))

    # 8. An unknown purpose is refused, with the known ones named.
    r8 = I.inspect(with_seq, purpose="nonsense")
    check("an unknown purpose is refused with the known ones named",
          r8.get("state") == "NOT RUN" and "deposit" in (r8.get("why") or ""),
          str(r8)[:80])

    bad = [n for n, ok, _ in results if not ok]
    print()
    print(f"  {len(results) - len(bad)} of {len(results)} control(s) passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that a file it accepts is "
          "correct. It establishes that a file is classified by its "
          "content, that a defect is reported for the purposes it "
          "matters for and not others, that an absence is scoped, and "
          "that a decline is recorded and cannot silence an input the "
          "purpose requires.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
