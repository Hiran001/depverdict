# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""An atom accounted for by a renaming is neither lost nor gained.

`inventory.diff` reports a name change at an unchanged position as a
renaming. The atoms a renaming accounts for are therefore absent from
`atoms_lost` and `atoms_gained`, so a requested `rename_atoms` onto a
component whose atom names differ is reconciled by `edit.apply` as a
change that was asked for, and `--fix-ligands` exits 0. A loss or a gain
beside a renaming is still reported, including a name the renaming gave
to an atom other than the one that carried it before, and the loss of one
conformer of an atom whose other conformer was renamed. Atoms are
accounted for one by one, so a name carried by two conformers is two
atoms.

A renaming no operation asked for is reconciled as a loss is: it is
`unexpected_renames`, and `--fix-ligands` exits 1. An operation that does
more than it was asked is simulated by wrapping the package's own
operation, because the reconciliation is the guard against exactly that.

The ligands are built here: in memory for the diff, with gemmi for the
editor, and from the Chemical Component Dictionary's ideal coordinates
for the renaming the editor derives from a code. The last arm needs a
local dictionary and reports that it did not run without one.
"""
from __future__ import annotations

import json
import pathlib

import gemmi
import pytest

from depverdict import cli
from depverdict.ligand import edit
from depverdict.ligand import inventory as inv


def _lig(names, xs=None, code="LIG", altlocs=None, ys=None):
    """One instance on a line, 1.5 A apart unless `xs` places them."""
    i = inv.Instance(chain="A", seqid=1, icode=" ", code=code)
    for k, n in enumerate(names):
        x = xs[k] if xs is not None else 1.5 * k
        alt = altlocs[k] if altlocs is not None else ""
        i.atoms.append(inv.Atom(name=n, element=n[0],
                                occ=0.5 if alt else 1.0, b_iso=20.0,
                                altloc=alt, x=x,
                                y=ys[k] if ys is not None else 0.0, z=0.0))
    return i


def _names(rows):
    return [x["atoms"] for x in rows]


def test_a_renaming_alone_is_neither_a_loss_nor_a_gain():
    # C1 takes a name no atom carried before, so the two name sets differ.
    d = inv.diff([_lig(["C1", "C2", "O1"])], [_lig(["C9", "C2", "O1"])])
    # The record carries the instance's structured key and the conformer,
    # so a caller reconciles it with a request without parsing a string.
    assert d["atoms_renamed"] == [{"ligand": "A/LIG1", "from": "C1",
                                   "to": "C9", "altloc": "", "chain": "A",
                                   "seqid": 1, "icode": "", "code": "LIG"}
                                  ], d["atoms_renamed"]
    assert d["atoms_lost"] == [] and d["atoms_gained"] == [], d["changed"]
    assert d["changed"] == ["atoms_renamed"], d["changed"]
    s = inv.summarise_diff(d)
    assert "atoms renamed" in s and "atoms gone" not in s \
        and "atoms appeared" not in s, s
    # A chain of renamings and an exchange: every atom is accounted for.
    for after in (["C2", "C3", "O1"], ["C2", "C1", "O1"]):
        d = inv.diff([_lig(["C1", "C2", "O1"])], [_lig(after)])
        assert d["changed"] == ["atoms_renamed"], (after, d["changed"])


@pytest.mark.parametrize("before, after, xs, lost, gained", [
    # An atom removed beside a renaming.
    (["C1", "C2", "O1"], ["C9", "C2"], None, [["O1"]], []),
    # An atom added beside a renaming.
    (["C1", "C2"], ["C9", "C2", "N5"], None, [], [["N5"]]),
    # C1 is renamed C2 and the atom that carried C2 is gone: the name is
    # present on both sides and names a different atom after the edit.
    (["C1", "C2", "O1"], ["C2", "O1"], [0.0, 3.0], [["C2"]], []),
    # C1 is renamed C9 and a new atom far from any old position takes C1.
    (["C1", "C2"], ["C9", "C2", "C1"], [0.0, 1.5, 7.0], [], [["C1"]]),
])
def test_a_loss_or_gain_beside_a_renaming_is_still_reported(
        before, after, xs, lost, gained):
    d = inv.diff([_lig(before)], [_lig(after, xs)])
    assert d["atoms_renamed"], d
    assert _names(d["atoms_lost"]) == lost, d["atoms_lost"]
    assert _names(d["atoms_gained"]) == gained, d["atoms_gained"]
    assert d["preserved"] is False


def test_a_conformer_lost_beside_a_renamed_conformer_is_a_loss():
    """C1 in conformers A and B: A is renamed C9 and B is gone."""
    before = _lig(["C1", "C1", "C2"], xs=[0.0, 0.0, 1.5],
                  ys=[0.0, 0.8, 0.0], altlocs=["A", "B", ""])
    after = _lig(["C9", "C2"], xs=[0.0, 1.5], altlocs=["A", ""])
    d = inv.diff([before], [after])
    assert _names(d["atoms_lost"]) == [["C1"]], d["atoms_lost"]
    assert d["atoms_gained"] == [], d["atoms_gained"]
    assert d["atoms_lost"][0].get("altlocs") == {"C1": ["B"]}, d["atoms_lost"]
    assert [(r["from"], r["to"], r.get("altloc")) for r in d["atoms_renamed"]
            ] == [("C1", "C9", "A")], d["atoms_renamed"]


def test_a_conformer_renamed_beside_one_that_keeps_the_name_is_no_gain():
    """C1 in conformers A and B: A is renamed C9 and B keeps C1."""
    before = _lig(["C1", "C1", "C2"], xs=[0.0, 0.0, 1.5],
                  ys=[0.0, 0.8, 0.0], altlocs=["A", "B", ""])
    after = _lig(["C9", "C1", "C2"], xs=[0.0, 0.0, 1.5],
                 ys=[0.0, 0.8, 0.0], altlocs=["A", "B", ""])
    d = inv.diff([before], [after])
    assert d["changed"] == ["atoms_renamed"], d["changed"]
    assert d["atoms_lost"] == [] and d["atoms_gained"] == [], d


def _model(path: pathlib.Path) -> pathlib.Path:
    """A serine and a four-atom ligand, written as mmCIF."""
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")

    def residue(name, num, atoms, het):
        res = gemmi.Residue()
        res.name, res.seqid = name, gemmi.SeqId(str(num))
        res.het_flag = "H" if het else "A"
        for an, el, xyz in atoms:
            a = gemmi.Atom()
            a.name, a.element = an, gemmi.Element(el)
            a.pos = gemmi.Position(*xyz)
            a.occ, a.b_iso = 1.0, 20.0
            res.add_atom(a)
        chain.add_residue(res)

    residue("SER", 10, [("N", "N", (0.0, 0.0, 0.0)),
                        ("CA", "C", (1.45, 0.0, 0.0)),
                        ("CB", "C", (2.0, 1.4, 0.0)),
                        ("OG", "O", (3.4, 1.5, 0.0)),
                        ("C", "C", (2.0, -1.2, 0.8)),
                        ("O", "O", (1.4, -2.2, 1.2))], het=False)
    residue("LIG", 301, [("C2", "C", (6.3, 2.5, 0.0)),
                         ("O4", "O", (6.0, 3.7, 0.0)),
                         ("C3", "C", (7.8, 2.2, 0.0)),
                         ("C7", "C", (9.3, 2.2, 0.0))], het=True)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))
    return path


RENAME = [{"op": "rename_atoms", "chain": "A", "seqid": 301, "code": "LIG",
           "mapping": {"C2": "C1", "O4": "O1", "C7": "C9"}}]


def test_a_requested_renaming_is_a_change_that_was_asked_for(tmp_path):
    src = _model(tmp_path / "in" / "m.cif")
    rec = edit.apply(str(src), RENAME, str(tmp_path / "out"))
    d = rec["ligand_diff"]
    assert sorted((r["from"], r["to"]) for r in d["atoms_renamed"]) == [
        ("C2", "C1"), ("C7", "C9"), ("O4", "O1")], d["atoms_renamed"]
    assert d["atoms_lost"] == [] and d["atoms_gained"] == [], d["changed"]
    assert d["unexpected_atom_losses"] == [], d["unexpected_atom_losses"]
    assert d["losses_were_requested"] is True, d
    assert d["unexpected_renames"] == [], d["unexpected_renames"]
    assert d["renames_were_requested"] is True, d


def test_renamings_composed_across_operations_are_requested(tmp_path):
    """C2 renamed C1 and then C1 renamed C5: the diff finds C2 to C5."""
    src = _model(tmp_path / "in" / "m.cif")
    ops = [dict(RENAME[0], mapping={"C2": "C1"}),
           dict(RENAME[0], mapping={"C1": "C5"})]
    rec = edit.apply(str(src), ops, str(tmp_path / "out"))
    d = rec["ligand_diff"]
    assert [(r["from"], r["to"]) for r in d["atoms_renamed"]] == [
        ("C2", "C5")], d["atoms_renamed"]
    assert d["renames_were_requested"] is True, d["unexpected_renames"]


def test_a_requested_removal_beside_a_renaming_is_the_only_loss(tmp_path):
    src = _model(tmp_path / "in" / "m.cif")
    ops = RENAME + [{"op": "remove_atoms", "chain": "A", "seqid": 301,
                     "code": "LIG", "atoms": ["C3"]}]
    rec = edit.apply(str(src), ops, str(tmp_path / "out"))
    d = rec["ligand_diff"]
    assert _names(d["atoms_lost"]) == [["C3"]], d["atoms_lost"]
    assert d["atoms_gained"] == [], d["atoms_gained"]
    assert d["losses_were_requested"] is True, d


def test_the_command_line_exits_0_on_a_requested_renaming(tmp_path, capsys):
    src = _model(tmp_path / "in" / "m.cif")
    ops = tmp_path / "ops.json"
    ops.write_text(json.dumps(RENAME))
    rc = cli.main([str(src), "--fix-ligands", str(ops),
                   "--out-dir", str(tmp_path / "out")])
    out = capsys.readouterr()
    assert "UNEXPECTED LIGAND LOSS" not in out.out, out.out
    assert rc == 0, (rc, out.out[-800:], out.err[-800:])


def _two_ligands(path: pathlib.Path) -> pathlib.Path:
    """LIG 301 with C3 in conformers A and B, and LIG 302 with none."""
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    model, chain = gemmi.Model("1"), gemmi.Chain("A")
    for num, x0, conformers in ((301, 6.0, True), (302, 16.0, False)):
        res = gemmi.Residue()
        res.name, res.seqid, res.het_flag = "LIG", gemmi.SeqId(str(num)), "H"
        atoms = [("C2", (x0 + 0.3, 2.5, 0.0), "\0", 1.0),
                 ("O4", (x0, 3.7, 0.0), "\0", 1.0),
                 ("C7", (x0 + 3.3, 2.2, 0.0), "\0", 1.0)]
        atoms += ([("C3", (x0 + 1.8, 2.2, 0.0), "A", 0.5),
                   ("C3", (x0 + 1.8, 2.2, 0.9), "B", 0.5)] if conformers
                  else [("C3", (x0 + 1.8, 2.2, 0.0), "\0", 1.0)])
        for an, xyz, alt, occ in atoms:
            a = gemmi.Atom()
            a.name, a.element = an, gemmi.Element(an[0])
            a.pos = gemmi.Position(*xyz)
            a.occ, a.b_iso, a.altloc = occ, 20.0, alt
            res.add_atom(a)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))
    return path


RENAME_A = [{"op": "rename_atoms", "chain": "A", "seqid": 301, "code": "LIG",
             "altloc": "A", "mapping": {"C3": "C9"}}]


def _cli(tmp_path, capsys, ops, src):
    f = tmp_path / "ops.json"
    f.write_text(json.dumps(ops))
    rc = cli.main([str(src), "--fix-ligands", str(f),
                   "--out-dir", str(tmp_path / "out")])
    out = capsys.readouterr()
    rec = json.loads((tmp_path / "out" / "ligand_edits.json").read_text())
    return rc, out, rec["ligand_diff"]


def test_a_requested_renaming_of_one_conformer_is_the_only_change(
        tmp_path, capsys):
    src = _two_ligands(tmp_path / "in" / "m.cif")
    rc, out, d = _cli(tmp_path, capsys, RENAME_A, src)
    assert d["changed"] == ["atoms_renamed"], d["changed"]
    assert d["renames_were_requested"] is True, d["unexpected_renames"]
    assert rc == 0, (rc, out.out[-800:], out.err[-800:])


def test_an_operation_that_also_drops_a_conformer_is_refused(
        tmp_path, capsys, monkeypatch):
    real = edit._ROW_DISPATCH["rename_atoms"]

    def renames_and_drops_conformer_b(ed, op, notes):
        n = real(ed, op, notes)
        rows = ed.select("A", 301, "LIG", altloc="B")
        ed.delete([r for r in rows if ed.atom_names([r])[0] == "C3"])
        return n
    monkeypatch.setitem(edit._ROW_DISPATCH, "rename_atoms",
                        renames_and_drops_conformer_b)
    src = _two_ligands(tmp_path / "in" / "m.cif")
    rc, out, d = _cli(tmp_path, capsys, RENAME_A, src)
    assert rc == 1, (rc, out.out[-800:])
    assert "UNEXPECTED LIGAND LOSS" in out.out, out.out
    assert [(x["ligand"], x["atoms"], x["altlocs"])
            for x in d["unexpected_atom_losses"]] == [
        ("A/LIG301", ["C3"], {"C3": ["B"]})], d["atoms_lost"]


def test_an_operation_that_also_renames_another_ligand_is_refused(
        tmp_path, capsys, monkeypatch):
    real = edit._ROW_DISPATCH["set_b_iso"]

    def sets_b_and_renames_elsewhere(ed, op, notes):
        n = real(ed, op, notes)
        for r in ed.select("A", 301, "LIG"):
            if ed.atom_names([r])[0] == "C7":
                ed.set_pair(r, "label_atom_id", "auth_atom_id", "C8")
        return n
    monkeypatch.setitem(edit._ROW_DISPATCH, "set_b_iso",
                        sets_b_and_renames_elsewhere)
    src = _two_ligands(tmp_path / "in" / "m.cif")
    rc, out, d = _cli(tmp_path, capsys, [
        {"op": "set_b_iso", "chain": "A", "seqid": 302, "code": "LIG",
         "to": 30.0}], src)
    assert rc == 1, (rc, out.out[-800:])
    assert "UNEXPECTED LIGAND RENAMING" in out.out, out.out
    assert "every loss and renaming was one you asked for" not in out.out
    assert d["losses_were_requested"] is True, d
    assert [(r["ligand"], r["from"], r["to"]) for r in
            d["unexpected_renames"]] == [("A/LIG301", "C7", "C8")], d
    assert d["renames_were_requested"] is False


def test_a_renaming_derived_from_the_dictionary_is_not_a_loss(tmp_path):
    """A component built from the dictionary's ideal coordinates under
    atom names that are not the dictionary's, renamed to them by code."""
    from depverdict.ligand import ccd as ccdmod
    try:
        comp = ccdmod.shared().get("PNM")
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"no local Chemical Component Dictionary ({exc}). NOT "
                    f"A PASS: the renaming derived from a code did not run")
    if comp is None:
        pytest.skip("PNM is not in the local Chemical Component Dictionary. "
                    "NOT A PASS: the renaming derived from a code did not run")
    ideal = comp.ideal_coords()
    heavy = [a.name for a in comp.atoms if a.element != "H"]
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(60, 60, 60, 90, 90, 90)
    model, chain = gemmi.Model("1"), gemmi.Chain("A")
    res = gemmi.Residue()
    res.name, res.seqid, res.het_flag = "PNM", gemmi.SeqId("1"), "H"
    for k, n in enumerate(heavy):
        a = gemmi.Atom()
        a.name = f"X{k + 1}"
        a.element = gemmi.Element(comp.element_of(n))
        x, y, z = ideal[n]
        a.pos = gemmi.Position(x + 30.0, y + 30.0, z + 30.0)
        a.occ, a.b_iso = 1.0, 20.0
        res.add_atom(a)
    chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    src = tmp_path / "in" / "pnm.cif"
    src.parent.mkdir(parents=True)
    st.make_mmcif_document().write_file(str(src))
    assert not set(heavy) & {f"X{k + 1}" for k in range(len(heavy))}
    rec = edit.apply(str(src), [{"op": "rename_atoms", "chain": "A",
                                 "seqid": 1, "code": "PNM"}],
                     str(tmp_path / "out"))
    d = rec["ligand_diff"]
    assert len(d["atoms_renamed"]) == len(heavy), d["atoms_renamed"]
    assert d["atoms_lost"] == [] and d["atoms_gained"] == [], d["changed"]
    assert d["losses_were_requested"] is True, d
    assert d["renames_were_requested"] is True, d["unexpected_renames"]
