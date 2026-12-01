# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A link declared for one copy of a ligand does not stand for another.

`ligand.undeclared_link` compares a contact with the declared links on
the full address of both partners (chain, residue number, insertion
code, component, atom) and on the symmetry relation the record states.
Two copies of a covalent ligand with a link declared for one of them
therefore leave the other reported, which is the common way a missing
link reaches an annotator.

The bonded fixtures are written here and need no Chemical Component
Dictionary. The arms on the reactive-group note need one and skip,
saying they did not run, where it is absent.
"""
from __future__ import annotations

import importlib.util
import pathlib

import gemmi
import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent


def _suite():
    spec = importlib.util.spec_from_file_location(
        "dl", HERE / "test_declared_link.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _copy(chain, shift):
    """The serine and the ligand of `test_declared_link` on `chain`,
    moved by `shift`: OG to C2 is 1.345 A."""
    D = _suite()
    out = []
    for ch, code, num, atoms, het in (D.SER, D.LIG):
        out.append((chain, code, num,
                    [(n, el, tuple(np.add(xyz, shift)), alt)
                     for n, el, xyz, alt in atoms], het))
    return out


def _link(chain, lig_sym="1_555", ser_sym="1_555", lid=None):
    return (lid or f"covale_{chain}", "covale",
            ("A" if chain is None else chain, "LIG", 301, "C2", lig_sym),
            ("A" if chain is None else chain, "SER", 10, "OG", ser_sym))


def _warnings(path):
    from depverdict import run
    from depverdict.checks import ligand as L
    return [f.summary for f in L.undeclared_link(run.build_context(str(path)))
            if f.severity == "WARNING"]


def _two_copies(tmp_path, links, name):
    D = _suite()
    residues = _copy("A", (0.0, 0.0, 0.0)) + _copy("B", (0.0, 0.0, 15.0))
    return D._write(tmp_path, residues, links, name=name)


def test_a_link_declared_for_one_copy_leaves_the_other_reported(tmp_path):
    got = _warnings(_two_copies(tmp_path, [_link("A")], "one.cif"))
    assert [w for w in got if w.startswith("B/LIG301/C2 ")], got
    assert not [w for w in got if w.startswith("A/LIG301/C2 ")], got


def test_both_copies_declared_and_neither_declared(tmp_path):
    both = _warnings(_two_copies(tmp_path, [_link("A"), _link("B")],
                                 "both.cif"))
    assert not [w for w in both if "/LIG301/C2 " in w], both
    none = _warnings(_two_copies(tmp_path, [], "none.cif"))
    assert {w.split(" ")[0] for w in none if "/LIG301/C2 " in w} == {
        "A/LIG301/C2", "B/LIG301/C2"}, none


def test_a_link_to_a_symmetry_mate_is_matched_on_its_operator(tmp_path):
    """The ligand sits one cell along a from its serine, so the bond is
    to the image 1_655. A record stating that image declares it, from
    either end; a record stating the same asymmetric unit does not."""
    D = _suite()
    ser = _copy("A", (0.0, 0.0, 0.0))[0]
    lig = _copy("A", (40.0, 0.0, 0.0))[1]

    def run(links, name):
        return [w for w in _warnings(D._write(tmp_path, [ser, lig], links,
                                              name=name))
                if w.startswith("A/LIG301/C2 ")]

    assert run([_link("A", ser_sym="1_655")], "mate.cif") == []
    assert run([_link("A", lig_sym="1_455")], "mate_inverse.cif") == []
    same = run([_link("A")], "same.cif")
    assert len(same) == 1 and "symmetry 1_655" in same[0], same
    other = run([_link("A", ser_sym="1_455")], "other_mate.cif")
    assert len(other) == 1, other


def test_label_and_author_numbering_that_differ_still_match(tmp_path):
    """An archive-style file: the ligand's label asym and both residues'
    label numbers differ from the author ones, and `_struct_conn` carries
    both. The declared link is found under the author numbering the
    coordinates use, so no finding is raised for it."""
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    m = gemmi.Model("1")
    chains = {}
    for ch_name, code, num, atoms, het in (_copy("A", (0, 0, 0))
                                           + _copy("B", (0, 0, 15))):
        r = gemmi.Residue()
        r.name, r.seqid = code, gemmi.SeqId(num, " ")
        r.het_flag = "H" if het else "A"
        for an, el, xyz, _alt in atoms:
            a = gemmi.Atom()
            a.name, a.element = an, gemmi.Element(el)
            a.pos = gemmi.Position(*xyz)
            a.occ, a.b_iso = 1.0, 20.0
            r.add_atom(a)
        chains.setdefault(ch_name, gemmi.Chain(ch_name)).add_residue(r)
    for ch in chains.values():
        m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    for ch in st[0]:
        for r in ch:
            if r.name == "SER":
                r.label_seq = 1
            r.subchain = ("X" if r.name == "SER" else "Y") + ch.name
    for chain in ("A", "B"):
        c = gemmi.Connection()
        c.name, c.type = f"covale_{chain}", gemmi.ConnectionType.Covale
        c.asu = gemmi.Asu.Same
        res = {r.name: r for r in st[0][chain]}
        c.partner1 = gemmi.make_address(st[0][chain], res["LIG"],
                                        res["LIG"].find_atom("C2", "*"))
        c.partner2 = gemmi.make_address(st[0][chain], res["SER"],
                                        res["SER"].find_atom("OG", "*"))
        st.connections.append(c)
    p = tmp_path / "label_author.cif"
    st.make_mmcif_document().write_file(str(p))
    text = p.read_text()
    assert "_struct_conn.ptnr1_label_asym_id" in text
    assert "_struct_conn.ptnr1_auth_asym_id" in text
    assert "YA" in text and "XA" in text
    assert not [w for w in _warnings(p) if "/LIG301/C2 " in w], _warnings(p)


# ------------------------------------------- the reactive-group note per copy

def _ccd_or_skip():
    pytest.importorskip("rdkit")
    from depverdict.ligand import ccd
    try:
        c = ccd.shared()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no CCD here ({exc})")
    if "NDV" not in c:
        pytest.skip("NOT RUN, not a pass: the CCD here has no NDV")
    return c


def _ndv_two_copies(tmp_path, declared_chains, name):
    """Two copies of NDV, each with its aldehyde carbon 3.0 A from its own
    serine OG, and a link record for the copies in `declared_chains`."""
    spec = importlib.util.spec_from_file_location(
        "wb", HERE / "test_warhead_beside_link.py")
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    c = _ccd_or_skip()
    ser = W._ideal(c, "SER")
    lig = W._ideal(c, "NDV")
    og = next(x for n, _, x in ser if n == "OG")
    ca = W._aldehyde_carbon(c)
    cpos = next(x for n, _, x in lig if n == ca)
    lig_shift = og + np.array([3.0, 0.0, 0.0]) - cpos
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(90, 90, 90, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    for chn, copy_shift in (("A", np.zeros(3)), ("B", np.array([0, 0, 30.0]))):
        ch = gemmi.Chain(chn)
        for code, atoms, delta, num, het in (
                ("SER", ser, copy_shift, 70, "A"),
                ("NDV", lig, lig_shift + copy_shift, 701, "H")):
            r = gemmi.Residue()
            r.name, r.seqid, r.het_flag = code, gemmi.SeqId(num, " "), het
            for n, el, x in atoms:
                if code == "SER" and n == "OXT":
                    continue
                a = gemmi.Atom()
                a.name, a.element = n, gemmi.Element(el)
                a.pos = gemmi.Position(*(x + delta))
                a.occ, a.b_iso = 1.0, 30.0
                r.add_atom(a)
            ch.add_residue(r)
        m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    for chn in declared_chains:
        res = {r.name: r for r in st[0][chn]}
        con = gemmi.Connection()
        con.name, con.type = f"covale_{chn}", gemmi.ConnectionType.Covale
        con.partner1 = gemmi.make_address(st[0][chn], res["SER"],
                                          res["SER"].find_atom("OG", "*"))
        con.partner2 = gemmi.make_address(st[0][chn], res["NDV"],
                                          res["NDV"].find_atom(ca, "*"))
        st.connections.append(con)
    p = tmp_path / name
    st.make_mmcif_document().write_file(str(p))
    return str(p)


def _notes(path):
    from depverdict import run
    from depverdict.checks import ligand as L
    return [f.summary for f in L.undeclared_link(run.build_context(path))
            if "nucleophile that group reacts with" in f.summary]


def test_the_reactive_group_note_is_kept_for_the_undeclared_copy(tmp_path):
    got = _notes(_ndv_two_copies(tmp_path, ["A"], "ndv_one.cif"))
    assert [n for n in got if n.startswith("B/NDV701:")], got
    assert not [n for n in got if n.startswith("A/NDV701:")], got


def test_the_reactive_group_note_with_no_link_and_with_both(tmp_path):
    none = _notes(_ndv_two_copies(tmp_path, [], "ndv_none.cif"))
    assert {n.split(":")[0] for n in none} == {"A/NDV701", "B/NDV701"}, none
    assert _notes(_ndv_two_copies(tmp_path, ["A", "B"], "ndv_both.cif")) == []
