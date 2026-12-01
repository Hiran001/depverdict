# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""An atom rename reaches the link record that names the atom.

A covalent link is declared in `_struct_conn`, by atom name. If a
ligand's atoms are renamed in the coordinates and that record is not,
the record names whichever atom now carries the old name, and a
refinement restrains two unbonded atoms to one bond length. The editor
therefore applies a rename to the link records as well.

The editor asserts one invariant, tested here both ways: an edit that
moves no atom leaves the distance between the two atoms each link names
exactly as it was.

The model is written here, so the control names no file on this machine
and runs anywhere.
"""
from __future__ import annotations

import pathlib

import gemmi
import pytest

from depverdict.ligand import edit


def _model(path: pathlib.Path) -> pathlib.Path:
    """A serine and a four-atom ligand bonded to its OG through `C2`.

    The ligand's atoms are named so that the rename below is a
    permutation: `C2` takes the name `C7` and `C7` takes `C2`. A
    replacement applied one name after another would send both to the
    same place, so the fixture exercises the single lookup.
    """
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
    # OG to C2 is 1.35 A. C7 is 5 A from OG.
    residue("LIG", 301, [("C2", "C", (4.3, 2.5, 0.0)),
                         ("O4", "O", (4.0, 3.7, 0.0)),
                         ("C3", "C", (5.8, 2.2, 0.0)),
                         ("C7", "C", (8.3, 2.2, 0.0))], het=True)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    st.assign_label_seq_id()
    con = gemmi.Connection()
    con.name = "covale1"
    con.type = gemmi.ConnectionType.Covale
    con.partner1 = gemmi.AtomAddress("A", gemmi.SeqId("301"), "LIG", "C2")
    con.partner2 = gemmi.AtomAddress("A", gemmi.SeqId("10"), "SER", "OG")
    st.connections.append(con)
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))
    return path


def _covalent(path) -> list:
    st = gemmi.read_structure(str(path))
    out = []
    for c in st.connections:
        if c.type != gemmi.ConnectionType.Covale:
            continue
        a1 = st[0].find_cra(c.partner1).atom
        a2 = st[0].find_cra(c.partner2).atom
        out.append((c.partner1.atom_name, c.partner2.atom_name,
                    round(a1.pos.dist(a2.pos), 3) if a1 and a2 else None))
    return out


RENAME = [{"op": "rename_atoms", "chain": "A", "seqid": 301, "code": "LIG",
           "mapping": {"C2": "C7", "C7": "C2"}}]


def test_the_fixture_declares_a_real_bond(tmp_path):
    """The premise: a link whose named atoms are bonded, and a decoy 5 A off."""
    src = _model(tmp_path / "in" / "m.cif")
    assert _covalent(src) == [("C2", "OG", 1.345)], _covalent(src)
    geo = edit._link_geometry(gemmi.cif.read(str(src)).sole_block())
    assert len(geo) == 1
    (only,) = geo.values()
    assert only["resolved"] == (True, True)
    assert round(only["distance"], 3) == 1.345


def test_the_link_names_the_atom_the_rename_moved_the_name_to(tmp_path):
    src = _model(tmp_path / "in" / "m.cif")
    res = edit.apply(str(src), RENAME, str(tmp_path / "out"))
    out = next((tmp_path / "out").glob("*.cif"))
    # The same bond, under its new name. A record left unchanged would
    # read C2 to OG at 5 A, which is the decoy.
    assert _covalent(out) == [("C7", "OG", 1.345)], _covalent(out)
    assert any("_struct_conn" in n and "C2 -> C7" in n
               for n in res["notes"]), res["notes"]
    # No atom moved and none was lost.
    a = gemmi.read_structure(str(src))
    b = gemmi.read_structure(str(out))
    assert ([x.pos.tolist() for r in a[0]["A"] for x in r]
            == [x.pos.tolist() for r in b[0]["A"] for x in r])


def test_an_edit_that_leaves_the_record_behind_is_refused(tmp_path,
                                                          monkeypatch):
    """The invariant, with the step that satisfies it disabled.

    This arm shows that the invariant refuses when the record is not
    updated.
    """
    src = _model(tmp_path / "in" / "m.cif")
    monkeypatch.setattr(edit, "_sync_struct_conn_atoms",
                        lambda block, renames: [])
    with pytest.raises(edit.EditError) as refused:
        edit.apply(str(src), RENAME, str(tmp_path / "out"))
    msg = str(refused.value)
    assert "1.345 A apart before" in msg, msg
    assert "although no atom moved" in msg, msg
    assert "Nothing was written" in msg
    out = tmp_path / "out"
    assert (not out.exists()) or not list(out.glob("*.cif"))


def test_a_rename_elsewhere_leaves_the_link_alone(tmp_path):
    """Only rows at the renamed residue, and only names in the mapping."""
    src = _model(tmp_path / "in" / "m.cif")
    ops = [{"op": "rename_atoms", "chain": "A", "seqid": 301, "code": "LIG",
            "mapping": {"O4": "O9"}}]
    edit.apply(str(src), ops, str(tmp_path / "out"))
    out = next((tmp_path / "out").glob("*.cif"))
    assert _covalent(out) == [("C2", "OG", 1.345)], _covalent(out)


def test_the_invariant_reads_what_changed_and_nothing_else():
    """The comparison itself, on stated geometry."""
    before = {"covale1": {"type": "covale", "atoms": ("C2", "OG"),
                          "resolved": (True, True), "by_symmetry": False,
                          "distance": 1.334}}
    same = {"covale1": dict(before["covale1"], atoms=("C7", "OG"))}
    assert edit._assert_links_name_the_same_atoms(before, same, False) == []
    moved = {"covale1": dict(before["covale1"], distance=5.151)}
    got = edit._assert_links_name_the_same_atoms(before, moved, False)
    assert len(got) == 1 and "5.151" in got[0] and "1.334" in got[0], got
    gone = {"covale1": dict(before["covale1"], resolved=(False, True),
                            distance=None)}
    got = edit._assert_links_name_the_same_atoms(before, gone, False)
    assert len(got) == 1 and "no longer an atom" in got[0], got
    # Not asserted where the edit removed or added atoms, and a link
    # that could not be measured before is not judged after.
    assert edit._assert_links_name_the_same_atoms(before, moved, True) == []
    unmeasured = {"covale1": dict(before["covale1"], distance=None)}
    assert edit._assert_links_name_the_same_atoms(unmeasured, moved,
                                                  False) == []
