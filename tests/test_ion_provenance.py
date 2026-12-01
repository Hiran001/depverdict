#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for depverdict.checks.metadata.ion_provenance.

The check asks whether each modelled heteroatom component has a source in
the recorded experiment. Two properties of it are controlled here.

  1. With no crystallisation record and no notes there is nothing to
     search, and the check reports UNCHECKED. "No source in the recorded
     crystallisation" would be a statement about an absent input rather
     than a finding about the model.
  2. The warning is confined to components of at most 5 heavy atoms. The
     rationale of the check is that density cannot separate species
     differing by one or two electrons, which is an argument about
     isoelectronic ambiguity. It holds for a monatomic ion or a small
     oxyanion and not for a 43-atom haem or a 44-atom NAD, whose identity
     the map settles.

Run: ./.venv/bin/python -I tests/test_ion_provenance.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi  # noqa: E402

from depverdict.cif import Cif  # noqa: E402
from depverdict.checks import metadata  # noqa: E402
from depverdict.checks.registry import (INFO, UNCHECKED, WARNING,
                                      Context)  # noqa: E402

COLS = """loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
"""


def build(path: pathlib.Path, hets, conditions: str | None) -> None:
    """hets: list of (comp, n_heavy_atoms)."""
    rows = ["ATOM 1 N N . ALA A 1 1 1.000 1.000 1.000 1.00 20.00 1 A N 1"]
    i, seq = 1, 1
    for comp, natoms in hets:
        seq += 1
        for k in range(natoms):
            i += 1
            rows.append(f"HETATM {i} C C{k} . {comp} B 2 . "
                        f"{i:.3f} {i:.3f} {i:.3f} 1.00 30.00 {seq} B C{k} 1")
    grow = ""
    if conditions is not None:
        grow = f"_exptl_crystal_grow.pdbx_details  '{conditions}'\n"
    path.write_text("data_TEST\n_entry.id TEST\n"
                    "_exptl.method 'X-RAY DIFFRACTION'\n"
                    + grow + "#\n" + COLS + "\n".join(rows) + "\n")


def run(path: pathlib.Path, notes: str = ""):
    st = gemmi.read_structure(str(path))
    ctx = Context(model_path=str(path), st=st, cif=Cif(str(path)),
                  notes_text=notes)
    return metadata.ion_provenance(ctx)


def main() -> int:
    fails, checks = [], 0
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t)

        # 1. Nothing recorded to search. UNCHECKED, never a warning.
        f = d / "no_conditions.cif"
        build(f, [("ZN", 1)], conditions=None)
        out = run(f)
        checks += 1
        # The severity is asserted as well as the wording.
        # `report.verdict` builds its could-not-run list from
        # `severity == "UNCHECKED"`, so a finding at INFO with the word
        # in its text would be absent from the coverage line and would
        # count as a pass to anything filtering on severity.
        ok = (len(out) == 1 and out[0].severity == UNCHECKED
              and "UNCHECKED" in out[0].summary)
        print(f"  {'PASS' if ok else 'FAIL'}  no conditions and no notes: "
              f"reported UNCHECKED, not as a missing source")
        if not ok:
            fails.append(f"absent input: {[(x.severity, x.summary[:60]) for x in out]}")

        # 2. The positive case: a monatomic ion with recorded conditions
        #    that do not mention it is a WARNING.
        f = d / "zn_unexplained.cif"
        build(f, [("ZN", 1)], conditions="0.1 M Tris pH 8.0, 20% PEG 3350")
        out = run(f)
        checks += 1
        ok = any(x.severity == WARNING and "ZN" in x.summary for x in out)
        print(f"  {'PASS' if ok else 'FAIL'}  a monatomic ion absent from real "
              f"conditions is a WARNING")
        if not ok:
            fails.append("unexplained ZN not warned")

        # 3. The same ion, named in the conditions, is not a warning.
        f = d / "zn_explained.cif"
        build(f, [("ZN", 1)], conditions="0.1 M Tris pH 8.0, 1 mM zinc acetate")
        out = run(f)
        checks += 1
        ok = not any(x.severity == WARNING for x in out)
        print(f"  {'PASS' if ok else 'FAIL'}  an ion named in the conditions is "
              f"not warned")
        if not ok:
            fails.append("explained ZN still warned")

        # 4. A large component the map identifies on its own is not subject to
        #    the isoelectronic-ambiguity argument.
        f = d / "hem.cif"
        build(f, [("HEM", 43)], conditions="0.1 M Tris pH 8.0, 20% PEG 3350")
        out = run(f)
        checks += 1
        ok = out and all(x.severity != WARNING for x in out)
        print(f"  {'PASS' if ok else 'FAIL'}  a 43-atom haem absent from the "
              f"conditions is reported without a warning")
        if not ok:
            fails.append(f"HEM warned: {[(x.severity, x.summary[:50]) for x in out]}")

        # 5. Sulfate has 5 heavy atoms and is the motivating case, so it is
        #    inside the warning. This fixes the boundary at 5.
        f = d / "so4.cif"
        build(f, [("SO4", 5)], conditions="0.1 M Tris pH 8.0, 20% PEG 3350")
        out = run(f)
        checks += 1
        ok = any(x.severity == WARNING and "SO4" in x.summary for x in out)
        print(f"  {'PASS' if ok else 'FAIL'}  sulfate, 5 heavy atoms, stays "
              f"inside the ambiguity warning")
        if not ok:
            fails.append("SO4 no longer warned, so the boundary moved")

        # 6. Notes are searched when the crystallisation record is absent, so
        #    an absent category is not the same as an absent input.
        f = d / "notes_only.cif"
        build(f, [("ZN", 1)], conditions=None)
        out = run(f, notes="Purified in buffer containing 1 mM zinc acetate.")
        checks += 1
        ok = not any(x.severity == WARNING for x in out) and not any(
            "UNCHECKED" in x.summary for x in out)
        print(f"  {'PASS' if ok else 'FAIL'}  notes alone are searched when the "
              f"crystallisation record is absent")
        if not ok:
            fails.append(f"notes ignored: {[(x.severity, x.summary[:60]) for x in out]}")

    print(f"\n  {checks - len(fails)} of {checks} ion-provenance controls passed")
    for x in fails:
        print(f"    FAILED: {x}")
    print("\n  WHAT THIS DOES NOT CHECK: whether a flagged ion is actually "
          "misassigned. The check searches recorded text for a source; it "
          "cannot see a purification buffer or a cryoprotectant that nobody "
          "wrote down, so a warning is a prompt to state the provenance, not "
          "a claim that the species is wrong.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
