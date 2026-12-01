# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The local contact count counts contacts, once each, and not bonds.

This count is a criterion a cycle is judged on, with no tolerance, so
what it counts decides what is kept. Three properties are asserted:

  - a contact between two residues is found from each end and entered
    once;
  - a bond the model declares between two residues (a ligand bonded to
    a side chain, or a metal and the atoms coordinating it) is not
    counted, and neither are the atoms either side of it;
  - pairs fewer than four bonds apart across a peptide bond through a
    CB, or through a proline's ring carbon, are not counted, because the
    ordinary geometry of the chain puts them inside the threshold.

Every model here is written by this file.
"""
from __future__ import annotations

import pathlib

import gemmi
import pytest

from depverdict.geometry import fix
from depverdict.refine import cycle


def _write(path: pathlib.Path, residues, links=()) -> str:
    """`residues` is `[(name, number, het, [(atom, element, xyz)])]`."""
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(80, 80, 80, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for name, num, het, atoms in residues:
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
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    st.assign_label_seq_id()
    for i, (kind, p1, p2) in enumerate(links):
        con = gemmi.Connection()
        con.name = f"link{i + 1}"
        con.type = kind
        con.partner1 = gemmi.AtomAddress("A", gemmi.SeqId(str(p1[1])),
                                         p1[0], p1[2])
        con.partner2 = gemmi.AtomAddress("A", gemmi.SeqId(str(p2[1])),
                                         p2[0], p2[2])
        st.connections.append(con)
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))
    return str(path)


#: Two residues far apart in sequence with the CB of each 2.9 A from
#: the other's: a van der Waals overlap of 0.5 A, past the 0.4 A
#: threshold, which is one contact.
def _one_contact(tmp_path, gap=2.9):
    return _write(tmp_path / "one.cif", [
        ("ALA", 10, False, [("N", "N", (0.0, 0.0, 0.0)),
                            ("CA", "C", (1.45, 0.0, 0.0)),
                            ("CB", "C", (2.0, 1.45, 0.0)),
                            ("C", "C", (2.0, -1.2, 0.8))]),
        ("ALA", 50, False, [("N", "N", (2.0, 1.45 + gap + 2.4, 0.0)),
                            ("CA", "C", (2.0, 1.45 + gap + 1.45, 0.0)),
                            ("CB", "C", (2.0, 1.45 + gap, 0.0)),
                            ("C", "C", (3.2, 1.45 + gap + 2.2, 0.9))]),
    ])


def test_a_contact_between_two_residues_is_counted_once(tmp_path):
    c = cycle.clashing_pairs(_one_contact(tmp_path))
    assert c["n"] == 1, c
    assert c["worst"] > cycle.CLASH
    assert "each contact counted once" in c["measure"]


def test_and_with_the_atoms_apart_there_is_none(tmp_path):
    """The premise of the arm above: the count follows the distance."""
    c = cycle.clashing_pairs(_one_contact(tmp_path, gap=4.2))
    assert c["n"] == 0, c


#: A serine and a ligand bonded to its OG. `C2` is the bonded atom,
#: `O4` and `C3` are bonded to `C2`, and `C5` is bonded to `C3`.
_SER = ("SER", 10, False, [("N", "N", (0.0, 0.0, 0.0)),
                           ("CA", "C", (1.45, 0.0, 0.0)),
                           ("CB", "C", (2.0, 1.4, 0.0)),
                           ("OG", "O", (3.4, 1.5, 0.0)),
                           ("C", "C", (2.0, -1.2, 0.8))])
_LIG = ("LIG", 301, True, [("C2", "C", (4.3, 2.5, 0.0)),
                           ("O4", "O", (4.0, 3.7, 0.0)),
                           ("C3", "C", (5.8, 2.2, 0.0)),
                           ("C5", "C", (6.6, 3.4, 0.0)),
                           ("C9", "C", (12.0, 9.0, 0.0))])
_BOND = (gemmi.ConnectionType.Covale, ("LIG", 301, "C2"), ("SER", 10, "OG"))
_WRONG = (gemmi.ConnectionType.Covale, ("LIG", 301, "C9"), ("SER", 10, "OG"))


def test_a_bond_the_model_does_not_declare_reads_as_a_clash(tmp_path):
    """The premise: without the record the bond is the deepest overlap."""
    c = cycle.clashing_pairs(_write(tmp_path / "bare.cif", [_SER, _LIG]))
    assert c["n"] >= 1 and c["worst"] > 1.5, c


def test_a_declared_bond_and_its_neighbours_are_not_contacts(tmp_path):
    path = _write(tmp_path / "linked.cif", [_SER, _LIG], links=[_BOND])
    c = cycle.clashing_pairs(path)
    assert c["n"] == 0, c
    assert c["n_pairs_bonded_through_a_declared_link_and_not_counted"] > 0

    st = gemmi.read_structure(path)
    pairs = fix.linked_pairs(st)
    names = {tuple(sorted(i[3] for i in pr)) for pr in pairs}
    # The bond itself, then each atom one bond from an end and each atom
    # two bonds from an end, paired with the other end: all fewer than
    # four bonds apart.
    assert ("C2", "OG") in names
    assert ("O4", "OG") in names and ("C3", "OG") in names
    assert ("C2", "CB") in names
    assert ("C5", "OG") in names and ("C2", "CA") in names
    # A pair four bonds apart is not excluded: it is a contact if close.
    assert ("C5", "CB") not in names, names
    assert ("C3", "CA") not in names, names


def test_a_record_naming_atoms_that_are_not_bonded_excludes_nothing(
        tmp_path):
    """A link whose atoms are far apart is not a bond, whatever it declares.

    Excluding that pair and its neighbours would hide the contacts a
    wrong record produces, and the real bond beside it would still read
    as a clash, which is what should be seen.
    """
    path = _write(tmp_path / "wrong.cif", [_SER, _LIG], links=[_WRONG])
    st = gemmi.read_structure(path)
    assert fix.linked_pairs(st) == set()
    c = cycle.clashing_pairs(path)
    assert c["n"] >= 1 and c["worst"] > 1.5, c


@pytest.mark.parametrize("first,second,expected", [
    (("CB", "ALA"), ("N", "ALA"), True),      # CB-CA-C-N
    (("C", "ALA"), ("CB", "ALA"), True),      # C-N-CA-CB
    (("O", "ALA"), ("CD", "PRO"), True),      # O=C-N-CD
    (("C", "ALA"), ("CD", "PRO"), True),      # C-N-CD
    (("CA", "ALA"), ("CD", "PRO"), True),     # CA-C-N-CD
    (("N", "ALA"), ("CD", "PRO"), False),     # four bonds
    (("CB", "ALA"), ("CA", "ALA"), False),    # four bonds
    (("O", "ALA"), ("CD", "LYS"), False),     # a lysine CD is not the ring
    (("CG", "LEU"), ("N", "ALA"), False),     # not within reach at all
])
def test_the_peptide_rule_follows_the_bond_graph(first, second, expected):
    class R:
        def __init__(self, name):
            self.name = name
    got = fix._fewer_than_four_bonds_across_the_peptide(
        R(first[1]), first[0], R(second[1]), second[0])
    assert got is expected, (first, second, got)


def test_the_partner_recorded_is_the_one_whose_overlap_is_kept(tmp_path):
    """One atom near two residues' atoms of one name: the deeper one wins.

    The key names a partner by atom name alone, so both produce one key
    and the larger overlap is kept. The residue recorded beside it has
    to be the one that overlap belongs to.
    """
    path = _write(tmp_path / "two.cif", [
        ("ALA", 10, False, [("N", "N", (0.0, 0.0, 0.0)),
                            ("CA", "C", (1.45, 0.0, 0.0)),
                            ("CB", "C", (2.0, 1.45, 0.0))]),
        # deeper: 2.7 A from residue 10's CB
        ("ALA", 50, False, [("CA", "C", (2.0, 5.6, 0.0)),
                            ("CB", "C", (2.0, 4.15, 0.0))]),
        # shallower: 3.2 A, on the other side, and found later
        ("ALA", 90, False, [("CA", "C", (6.65, 1.45, 0.0)),
                            ("CB", "C", (5.2, 1.45, 0.0))]),
    ])
    st = gemmi.read_structure(path)
    st.setup_entities()
    res = st[0]["A"]["10"][0]
    who: dict = {}
    ov = fix._overlaps(st, list(res), res, chain_name="A", partners=who)
    key = next(k for k in ov if k[0] == "CB" and k[2] == "CB")
    assert ov[key] == pytest.approx(3.4 - 2.7, abs=0.02), ov
    assert who[key][1] == 50, who
