#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""An edit leaves a file that describes a chemical object.

The editor checks the mechanics of each operation: the rows it meant to
touch were touched, no mmCIF category was dropped, the inventory accounts
for every atom. It also checks that the result is a possible structure.
Four conditions are controlled here:

  A donor file may hold the component more than once. `add_instance`
  copies one residue, so a donor holding two instances is refused unless
  a selector names one. An atom name identifies an atom within a residue,
  and two sulfates gathered into one residue would carry S, O1, O2, O3
  and O4 twice. A donor residue that repeats an atom name or carries a
  non-finite coordinate is refused as well.

  A declaration stands for every instance. Recoding one of two sulfates
  to PO4 keeps the SO4 declaration, because the untouched sulfate is
  still in the coordinates, and the record reports that PO4 needs one.

  A B factor has a physical range. A value below 0, above 999.99 or not
  finite is refused. A non-finite occupancy is refused with a message
  that says it is not a finite number rather than that it is out of
  range.

  Occupancy and atom identity are properties of the file. No single
  operation can check them, because each knows only what it changed, so
  they are postconditions on the whole operation list.

Every refusing case asserts the refusal. The ambiguous donor, the
out-of-range B factors and the merged conformers also assert that
nothing was written. Each group has a negative control beside it: the
same operation on an unambiguous donor, on the component's only
instance, with a physical value, or with both conformers rebalanced in
one list succeeds.

Not assessed: chemistry. A PO4 whose geometry is a sulfate's passes every
control here. `ligand_identity` addresses that question.

Exit status: 0 every control passed, 1 one or more failed, 2 could not run.

Run: ./.venv/bin/python -I tests/test_edit_semantics.py
"""
from __future__ import annotations

import math
import pathlib
import shutil
import sys
import tempfile

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.ligand.edit import (apply, AtomSiteEditor,   # noqa: E402
                                  EditError)

FIXTURE = ROOT / "tests" / "portable" / "portable_ligand.cif"

results = []


def check(name: str, ok, detail: str = "") -> None:
    ok = bool(ok)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def _case(root: pathlib.Path, name: str):
    f = root / name
    inp, out = f / "input", f / "output"
    inp.mkdir(parents=True)
    out.mkdir()
    model = inp / "model.cif"
    shutil.copy2(FIXTURE, model)
    return model, out


def _refuse(model, ops, out):
    """(refused, message). Never raises."""
    try:
        apply(str(model), ops, str(out))
    except EditError as e:
        return True, str(e)
    except Exception as e:                                   # noqa: BLE001
        return True, f"{type(e).__name__}: {e}"
    return False, ""


def _two_instances(model: pathlib.Path, code: str, new_seqid: int,
                   dx: float = 8.0) -> None:
    """Give `model` a second copy of `code`, in the same chain."""
    st = gemmi.read_structure(str(model))
    for ch in st[0]:
        for res in list(ch):
            if res.name.strip().upper() != code:
                continue
            clone = res.clone()
            clone.seqid = gemmi.SeqId(new_seqid, " ")
            for a in clone:
                a.pos.x += dx
            ch.add_residue(clone)
            st.make_mmcif_document().write_file(str(model))
            return
    raise AssertionError(f"{code} is not in the fixture")


# --------------------------------------------------------------- the donor

def an_ambiguous_donor_is_refused(root) -> None:
    model, out = _case(root, "donor_ambiguous")
    donor = model.parent / "donor.cif"
    shutil.copy2(FIXTURE, donor)
    _two_instances(donor, "SO4", 103)
    refused, msg = _refuse(model, [{"op": "add_instance", "code": "SO4",
                                    "chain": "Z", "seqid": 500,
                                    "from_file": str(donor)}], out)
    check("a donor holding two SO4 is refused", refused,
          "ten atoms were written under one residue instead")
    check("and the refusal names both candidates",
          "101" in msg and "103" in msg, msg[:160])
    check("and nothing was written",
          not list(out.glob("*.cif")), [p.name for p in out.glob("*")])


def a_selector_resolves_the_ambiguity(root) -> None:
    model, out = _case(root, "donor_selected")
    donor = model.parent / "donor.cif"
    shutil.copy2(FIXTURE, donor)
    _two_instances(donor, "SO4", 103)
    rec = apply(str(model), [{"op": "add_instance", "code": "SO4",
                              "chain": "Z", "seqid": 500,
                              "from_file": str(donor),
                              "from_chain": "B", "from_seqid": 103}],
                str(out))
    res = gemmi.read_structure(rec["output"])[0]["Z"][0]
    names = [a.name for a in res]
    check("naming the instance places exactly one residue",
          len(res) == 5, f"{len(res)} atoms")
    check("with no repeated atom name",
          len(names) == len(set(names)), str(names))
    check("and the provenance records which instance was copied",
          any("residue 103" in n for n in rec["notes"]),
          "; ".join(rec["notes"])[:200])


def a_unique_donor_still_works(root) -> None:
    """Negative control. The refusal does not cover the ordinary case."""
    model, out = _case(root, "donor_unique")
    donor = model.parent / "donor.cif"
    shutil.copy2(FIXTURE, donor)
    rec = apply(str(model), [{"op": "add_instance", "code": "SO4",
                              "chain": "Z", "seqid": 500,
                              "from_file": str(donor)}], str(out))
    res = gemmi.read_structure(rec["output"])[0]["Z"][0]
    check("a donor holding one SO4 is still accepted", len(res) == 5,
          f"{len(res)} atoms")


def a_selector_matching_nothing_is_refused(root) -> None:
    model, out = _case(root, "donor_no_match")
    donor = model.parent / "donor.cif"
    shutil.copy2(FIXTURE, donor)
    refused, msg = _refuse(model, [{"op": "add_instance", "code": "SO4",
                                    "chain": "Z", "seqid": 500,
                                    "from_file": str(donor),
                                    "from_chain": "Q"}], out)
    check("a selector matching no instance is refused", refused)
    check("and the refusal lists the codes the donor does hold",
          "SO4" in msg and "GOL" in msg, msg[:160])


def a_donor_repeating_an_atom_name_is_refused(root) -> None:
    model, out = _case(root, "donor_repeat")
    donor = model.parent / "donor.cif"
    shutil.copy2(FIXTURE, donor)
    doc = gemmi.cif.read(str(donor))
    ed = AtomSiteEditor(doc.sole_block())
    rows = ed.select("B", 101, "SO4")
    for r in rows[1:2]:
        ed.set_pair(r, "label_atom_id", "auth_atom_id", "S")
    doc.write_file(str(donor))
    refused, msg = _refuse(model, [{"op": "add_instance", "code": "SO4",
                                    "chain": "Z", "seqid": 500,
                                    "from_file": str(donor)}], out)
    check("a donor residue repeating an atom name is refused", refused)
    check("and the refusal says so rather than naming the count",
          "repeat" in msg.lower(), msg[:160])


def a_donor_with_a_nonfinite_coordinate_is_refused(root) -> None:
    model, out = _case(root, "donor_nonfinite")
    donor = model.parent / "donor.cif"
    shutil.copy2(FIXTURE, donor)
    txt = donor.read_text().splitlines(keepends=True)
    hit = False
    for i, line in enumerate(txt):
        if " SO4 " in line and not hit:
            parts = line.split()
            for j, tok in enumerate(parts):
                try:
                    float(tok)
                except ValueError:
                    continue
            # Replace the first coordinate-looking field with a NaN literal.
            line_new = line
            for tok in parts:
                try:
                    v = float(tok)
                except ValueError:
                    continue
                if abs(v) > 0.001 and "." in tok:
                    line_new = line.replace(tok, "NaN", 1)
                    break
            if line_new != line:
                txt[i] = line_new
                hit = True
    if not hit:
        check("a donor with a non-finite coordinate is refused", False,
              "NOT A PASS: the fixture could not be made non-finite")
        return
    donor.write_text("".join(txt))
    refused, msg = _refuse(model, [{"op": "add_instance", "code": "SO4",
                                    "chain": "Z", "seqid": 500,
                                    "from_file": str(donor)}], out)
    check("a donor with a non-finite coordinate is refused", refused,
          "it was copied into the model")
    check("and the refusal names the value rather than the row",
          "non-finite" in msg or "nan" in msg.lower(), msg[:160])


# -------------------------------------------------------- the declarations

def recoding_one_of_two_keeps_the_declaration(root) -> None:
    model, out = _case(root, "recode_subset")
    _two_instances(model, "SO4", 103)
    rec = apply(str(model), [{"op": "set_code", "chain": "B", "seqid": 101,
                              "code": "SO4", "to": "PO4"}], str(out))
    b = gemmi.cif.read(rec["output"]).sole_block()
    coords = {v.strip().upper()
              for v in b.find_values("_atom_site.label_comp_id")}
    declared = {v.strip().upper() for v in b.find_values("_chem_comp.id")}
    check("recoding one of two instances keeps SO4 in the coordinates",
          "SO4" in coords, str(sorted(coords)))
    check("and keeps its declaration", "SO4" in declared,
          str(sorted(declared)))
    check("and says why it was kept",
          any("KEPT" in n for n in rec["notes"]),
          "; ".join(rec["notes"])[:200])
    check("and reports the new code as needing a declaration",
          any("PO4" in n and "_chem_comp" in n for n in rec["notes"]),
          "; ".join(rec["notes"])[:240])


def recoding_the_only_instance_renames_the_declaration(root) -> None:
    """Negative control. With one instance the declaration follows the
    code, and no further declaration is requested."""
    model, out = _case(root, "recode_only")
    rec = apply(str(model), [{"op": "set_code", "chain": "B", "seqid": 101,
                              "code": "SO4", "to": "PO4"}], str(out))
    b = gemmi.cif.read(rec["output"]).sole_block()
    declared = {v.strip().upper() for v in b.find_values("_chem_comp.id")}
    check("recoding the only instance renames the declaration",
          "PO4" in declared and "SO4" not in declared, str(sorted(declared)))
    check("and does not ask for a declaration that now exists",
          not any("PO4 now appear" in n for n in rec["notes"]),
          "; ".join(rec["notes"])[:200])


def a_preexisting_undeclared_component_is_attributed(root) -> None:
    model, out = _case(root, "undeclared_before")
    txt = model.read_text().replace("GOL .\n", "", 1)
    assert "GOL .\n" not in txt
    model.write_text(txt)
    rec = apply(str(model), [{"op": "set_b_iso", "chain": "B", "seqid": 101,
                              "code": "SO4", "to": 30}], str(out))
    joined = " ".join(rec["notes"])
    check("a component already undeclared is reported as pre-existing",
          "already in the coordinates" in joined, joined[:240])
    check("and is not reported as something this edit introduced",
          "GOL now appear" not in joined, joined[:240])


# ------------------------------------------------------------ the numerics

def b_factors_outside_the_physical_range_are_refused(root) -> None:
    for i, (val, why) in enumerate([
            (-20, "negative"), (-0.01, "just negative"),
            (1000.0, "above the PDB field width"),
            (float("nan"), "not a number"),
            (float("inf"), "infinite")]):
        model, out = _case(root, f"b_bad_{i}")
        refused, msg = _refuse(model, [{"op": "set_b_iso", "chain": "B",
                                        "seqid": 101, "code": "SO4",
                                        "to": val}], out)
        check(f"a B factor that is {why} is refused", refused, f"wrote {val}")
        if refused:
            check(f"  and nothing was written for {why}",
                  not list(out.glob("*.cif")))


def physical_b_factors_are_still_accepted(root) -> None:
    """Negative control, including the boundary values."""
    for i, val in enumerate([0.0, 30.0, 999.99]):
        model, out = _case(root, f"b_ok_{i}")
        rec = apply(str(model), [{"op": "set_b_iso", "chain": "B",
                                  "seqid": 101, "code": "SO4",
                                  "to": val}], str(out))
        got = [a.b_iso for a in gemmi.read_structure(rec["output"])[0]["B"][0]]
        check(f"a B factor of {val} is accepted and written",
              all(abs(x - val) < 0.005 for x in got), str(got))


def a_nonfinite_occupancy_is_refused(root) -> None:
    model, out = _case(root, "occ_nan")
    refused, msg = _refuse(model, [{"op": "set_occupancy", "chain": "B",
                                    "seqid": 101, "code": "SO4",
                                    "to": float("nan")}], out)
    check("a non-finite occupancy is refused", refused)
    check("and the refusal says it is not a finite number, not that it is "
          "out of range", "finite" in msg, msg[:160])


# -------------------------------------------------------- the file as a whole

def _split_into_two_conformers(model: pathlib.Path, occ="0.50") -> None:
    doc = gemmi.cif.read(str(model))
    ed = AtomSiteEditor(doc.sole_block())
    rows = ed.select("B", 101, "SO4")
    for r in rows:
        ed.set_value(r, "label_alt_id", "A")
        ed.set_value(r, "occupancy", occ)
    src = {t: [ed.value(r, t) for r in rows] for t in ed.tags}
    nid = ed.next_atom_id()
    for k in range(len(rows)):
        v = {t: src[t][k] for t in ed.tags}
        v.update({"id": str(nid + k), "label_alt_id": "B", "occupancy": occ})
        ed.append(v)
    doc.write_file(str(model))


def an_occupancy_total_above_one_is_refused(root) -> None:
    model, out = _case(root, "occ_sum")
    _split_into_two_conformers(model)
    refused, msg = _refuse(model, [{"op": "set_occupancy", "chain": "B",
                                    "seqid": 101, "code": "SO4",
                                    "altloc": "A", "to": 0.6}], out)
    check("naming one conformer and leaving the other above a total of 1 "
          "is refused", refused, "the file was written")
    check("and the refusal gives the total it would have left",
          "1.10" in msg, msg[:200])
    check("and says both conformers belong in one operation list",
          "same list" in msg, msg[:240])


def rebalancing_both_conformers_is_accepted(root) -> None:
    """Negative control. The postcondition is on the transaction, not on
    the operation, so a rebalance in one list passes."""
    model, out = _case(root, "occ_rebalance")
    _split_into_two_conformers(model)
    rec = apply(str(model), [{"op": "set_occupancy", "chain": "B",
                              "seqid": 101, "code": "SO4",
                              "altloc": "A", "to": 0.6},
                             {"op": "set_occupancy", "chain": "B",
                              "seqid": 101, "code": "SO4",
                              "altloc": "B", "to": 0.4}], str(out))
    st = gemmi.read_structure(rec["output"])
    sums = {}
    for r in st[0]["B"]:
        if r.seqid.num != 101:
            continue
        for a in r:
            sums[a.name] = sums.get(a.name, 0.0) + a.occ
    check("rebalancing both conformers in one list is accepted",
          sums and max(sums.values()) <= 1.001, str(sums))


def a_repeated_atom_identity_is_refused(root) -> None:
    """Two forms, caught by different checks.

    Writing one label to every conformer is refused by a guard inside the
    operation. Relabelling conformer A to B names the conformer, so the
    operation is well formed and only the file is wrong: two rows then
    carry the same atom name and the same altloc. No single operation can
    see that, so the file-level postcondition refuses it.
    """
    model, out = _case(root, "altloc_collapse")
    _split_into_two_conformers(model)
    refused, msg = _refuse(model, [{"op": "set_altloc", "chain": "B",
                                    "seqid": 101, "code": "SO4",
                                    "to": ""}], out)
    check("writing one altloc to every conformer is refused per-operation",
          refused, "the file was written with each atom name twice")

    model2, out2 = _case(root, "altloc_merge")
    _split_into_two_conformers(model2)
    refused2, msg2 = _refuse(model2, [{"op": "set_altloc", "chain": "B",
                                       "seqid": 101, "code": "SO4",
                                       "altloc": "A", "to": "B"}], out2)
    check("relabelling one conformer onto another is refused by the "
          "file-level postcondition", refused2,
          "the file was written with two rows per atom identity")
    check("and the refusal names an atom and its conformer",
          "claimed by more than one row" in msg2, msg2[:220])
    check("and nothing was written", not list(out2.glob("*.cif")))


def a_preexisting_overfull_occupancy_does_not_block_an_edit(root) -> None:
    """Negative control. A file that arrives with an occupancy total above
    1 still needs editing, so the edit proceeds and the record attributes
    the condition to the file."""
    model, out = _case(root, "occ_sum_inherited")
    _split_into_two_conformers(model, occ="0.90")        # sums to 1.80
    rec = apply(str(model), [{"op": "set_b_iso", "chain": "B", "seqid": 101,
                              "code": "SO4", "to": 30}], str(out))
    joined = " ".join(rec["notes"])
    check("an edit to a file that already sums above 1 still runs",
          pathlib.Path(rec["output"]).is_file())
    check("and the record attributes the defect to the file, not the edit",
          "already carried" in joined, joined[:240])


def main() -> int:
    if not FIXTURE.is_file():
        print(f"{FIXTURE} is absent. NOT A PASS: this control did not run. "
              f"Run tests/make_portable_ligand_fixture.py first.")
        return 2
    with tempfile.TemporaryDirectory(prefix="depverdict_semantics_") as t:
        root = pathlib.Path(t)
        for fn in (an_ambiguous_donor_is_refused,
                   a_selector_resolves_the_ambiguity,
                   a_unique_donor_still_works,
                   a_selector_matching_nothing_is_refused,
                   a_donor_repeating_an_atom_name_is_refused,
                   a_donor_with_a_nonfinite_coordinate_is_refused,
                   recoding_one_of_two_keeps_the_declaration,
                   recoding_the_only_instance_renames_the_declaration,
                   a_preexisting_undeclared_component_is_attributed,
                   b_factors_outside_the_physical_range_are_refused,
                   physical_b_factors_are_still_accepted,
                   a_nonfinite_occupancy_is_refused,
                   an_occupancy_total_above_one_is_refused,
                   rebalancing_both_conformers_is_accepted,
                   a_repeated_atom_identity_is_refused,
                   a_preexisting_overfull_occupancy_does_not_block_an_edit):
            try:
                fn(root)
            except Exception as e:                           # noqa: BLE001
                check(f"{fn.__name__} ran without an unhandled error", False,
                      f"{type(e).__name__}: {e}")
    bad = len([x for x in results if x is not True])
    print(f"\n  {len([x for x in results if x is True])} of {len(results)} "
          f"edit-semantics controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that the editor cannot produce an "
          "impossible file. It covers the four routes that were demonstrated "
          "plus two file-level postconditions (atom identity, summed "
          "occupancy), each with the accepting case beside it. Chemistry is "
          "not checked here at all: a PO4 whose geometry is a sulfate's "
          "passes every control in this file, and ligand_identity is where "
          "that question is asked.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
