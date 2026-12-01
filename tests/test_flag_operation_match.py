#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""An operation is credited to a flag only if it addresses that flag.

Two conditions are controlled.

  The match is on every atom the flag names, not on a shared atom. An edit
  ledger entry for CA-CB shares CA with a flag on N-CA and does not touch
  the restraint that flag names, so it is not credited to it. The
  operation also has to be of a kind that can address the flag's class.

  A flag whose residue the model does not carry is placed in the
  `unchecked` outcome, with a reason that says the model does not carry
  it. Every other explanation in the triage describes a residue in the
  model, and none of them is given to such a flag.

Both are exercised here on constructed flags and operations, so the cases
do not depend on a report or a model happening to contain them.

Run: ./.venv/bin/python -I tests/test_flag_operation_match.py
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
    from depverdict.triage import run as T

    bond_flag = {"kind": "bond", "chain": "A", "resnum": "52", "icode": "",
                 "resname": "LEU", "atoms": "N-CA"}

    # An operation that shares one atom with the flag and no more.
    unrelated = {"op": "bond", "chain": "A", "seqid": 52,
                 "atoms": ["CA", "CB"], "atoms_moved": ["CB", "CG"]}
    check("an operation on CA-CB is NOT credited to a flag on N-CA",
          not T._targets(bond_flag, unrelated),
          "they share CA and nothing else")

    related = {"op": "bond", "chain": "A", "seqid": 52,
               "atoms": ["N", "CA"], "atoms_moved": ["CA", "CB", "CG"]}
    check("an operation on N-CA IS credited to that flag",
          T._targets(bond_flag, related),
          "every atom the flag names was touched")

    # The converse, so the rule is not satisfied by refusing everything.
    angle_flag = {"kind": "angle", "chain": "A", "resnum": "52", "icode": "",
                  "resname": "LEU", "atoms": "N-CA-C"}
    angle_op = {"op": "angle", "chain": "A", "seqid": 52,
                "atoms": ["N", "CA", "C"], "atoms_moved": ["C", "O"]}
    check("an angle operation naming all three atoms is credited",
          T._targets(angle_flag, angle_op), "")

    partial = {"op": "angle", "chain": "A", "seqid": 52,
               "atoms": ["CA", "C", "O"], "atoms_moved": ["O"]}
    check("an angle operation covering two of three atoms is not",
          not T._targets(angle_flag, partial), "")

    # A kind that cannot address the class is refused whatever the atoms.
    wrong_kind = {"op": "flip", "chain": "A", "seqid": 52,
                  "atoms": ["N", "CA"], "atoms_moved": ["N", "CA"]}
    check("an operation of the wrong kind is refused on any atoms",
          not T._targets(bond_flag, wrong_kind), "")

    # A flag naming no atom cannot be matched by atom.
    no_atoms = dict(bond_flag)
    no_atoms.pop("atoms")
    check("a flag naming no atom is not credited to anything",
          not T._targets(no_atoms, related), "")

    # The absent-residue branch is executed rather than searched for in
    # the source. A search for `absent_keys` and its sentences would still
    # succeed with `absent_keys = set()`, which leaves the strings in
    # place and the branch unreachable. `triage` needs a model file and a
    # report, so a minimal mmCIF is written and the report reader is
    # replaced.
    import tempfile
    model_cif = """data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . SER A 1 10 ? 0.0 0.0 0.0 1.00 20.0 10 A 1
ATOM 2 C CA . SER A 1 10 ? 1.5 0.0 0.0 1.00 20.0 10 A 1
ATOM 3 C CB . SER A 1 10 ? 2.5 1.0 0.0 1.00 20.0 10 A 1
ATOM 4 O OG . SER A 1 10 ? 3.5 1.0 0.0 1.00 20.0 10 A 1
"""

    def flag(chain, resnum, resname, kind="rotamer"):
        return {"chain": chain, "resnum": resnum, "icode": "",
                "resname": resname, "kind": kind, "severity": "WARNING"}

    present = flag("A", "10", "SER")
    absent = flag("A", "999", "ARG")
    real_reader = T.flags_from_report
    with tempfile.TemporaryDirectory(prefix="t10_") as td:
        mp = pathlib.Path(td) / "model.cif"
        mp.write_text(model_cif)
        T.flags_from_report = lambda report: (
            [present, absent],
            {"accounting": {}, "report": str(report),
             "is_preliminary": False})
        try:
            res = T.triage(str(mp), "REPORT")
        except Exception as exc:                            # noqa: BLE001
            res = None
            check("triage runs over a constructed model and flag set",
                  False, f"{type(exc).__name__}: {exc}")
        finally:
            T.flags_from_report = real_reader
    rows = {(r["chain"], r["resnum"]): r for r in (res or {}).get("flags", [])
            } if res else {}
    check("triage returned a row for each flag", len(rows) == 2,
          f"{len(rows)} row(s): {sorted(rows)}")
    if len(rows) == 2:
        a = rows[("A", "999")]
        pr = rows[("A", "10")]
        check("a flag whose residue the model does not carry is placed in "
              "the unchecked outcome",
              a.get("outcome") == "unchecked", str(a.get("outcome")))
        check("and the reason says the model does not carry it rather than "
              "describing a residue that is not there",
              "does not carry" in (a.get("because") or ""),
              (a.get("because") or "")[:120])
        check("and it claims no outcome",
              "no outcome is claimed" in (a.get("because") or ""),
              (a.get("because") or "")[:120])
        # The negative half. A flag whose residue the model carries does
        # not take that branch, so the branch is not taken for every flag.
        check("a flag whose residue the model does carry is NOT placed in "
              "that branch",
              "does not carry" not in (pr.get("because") or ""),
              (pr.get("because") or "")[:120])
    check("the outcome it uses is one of the declared outcomes",
          "unchecked" in T.OUTCOMES, str(T.OUTCOMES))

    print(f"\n  {checked - len(failures)} of {checked} check(s) passed")
    if failures:
        for f in failures:
            print(f"    {f}")
        return 1
    print("  WHAT THIS DOES NOT ESTABLISH: that an operation credited to a "
          "flag cleared it, which only a later report says, nor that the "
          "report and the model belong together, which no comparison here "
          "can confirm.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
