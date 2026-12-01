# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The warhead scan reads atom names as the dictionary writes them.

A CIF value that ends in a prime is written quoted (`"C5'"`). The scan
removes the quoting and keeps the prime, so a nucleotide, a sugar or a
cephalosporin, each of which carries both `C3` and `C3'` or `C5` and
`C5'`, is built as its own molecule. A component the scan cannot read,
or one the dictionary here does not hold, is counted and named in one
INFO finding rather than passed over.

The dictionaries of the first two arms are written here and need no
Chemical Component Dictionary. The arms on released components need one
and skip, saying they did not run, where it is absent.
"""
from __future__ import annotations

import pathlib
import tempfile

import gemmi
import numpy as np
import pytest

pytest.importorskip("rdkit")

from depverdict.ligand import warhead                       # noqa: E402

#: A monomer-library dictionary whose primed and unprimed names collide
#: once the prime is lost: C4/C4' and C5/C5'. C5' carries an aldehyde.
PRIMED = """data_comp_list
loop_
_chem_comp.id
_chem_comp.three_letter_code
_chem_comp.name
_chem_comp.group
_chem_comp.number_atoms_all
_chem_comp.number_atoms_nh
_chem_comp.desc_level
PRM PRM 'primed names' non-polymer 5 5 .
#
data_comp_PRM
#
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.type_energy
_chem_comp_atom.charge
PRM C4 C CH3 0
PRM C5 C CH3 0
PRM "C4'" C CH2 0
PRM "C5'" C C 0
PRM "O5'" O O 0
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.type
_chem_comp_bond.aromatic
PRM C4 C5 SINGLE n
PRM C4 "C4'" SINGLE n
PRM "C4'" "C5'" SINGLE n
PRM "C5'" "O5'" DOUBLE n
"""


def test_a_primed_atom_name_keeps_its_prime(tmp_path):
    p = tmp_path / "PRM.cif"
    p.write_text(PRIMED)
    got = warhead.scan(str(p), "PRM")
    assert got["heavy_atoms"] == 5
    ald = [h for h in got["warheads"] if h["warhead"] == "aldehyde"]
    assert len(ald) == 1, got["warheads"]
    assert ald[0]["atoms"] == ["C5'", "O5'", "C4'"], ald[0]["atoms"]


def test_two_atoms_of_one_name_are_refused(tmp_path):
    """A repeated name would join a bond to whichever atom was read last,
    so the scan refuses rather than build that molecule."""
    text = PRIMED.replace('PRM "O5\'" O O 0', "PRM C4 O O 0")
    assert text != PRIMED
    p = tmp_path / "DUP.cif"
    p.write_text(text)
    with pytest.raises(warhead.WarheadScanUnavailable) as e:
        warhead.scan(str(p), "PRM")
    assert "two atoms carry the name 'C4'" in str(e.value)


def _ccd_or_skip(*codes):
    from depverdict.ligand import ccd
    try:
        c = ccd.shared()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no CCD here ({exc})")
    for code in codes:
        if code not in c:
            pytest.skip(f"NOT RUN, not a pass: the CCD here has no {code}")
    return c


def _scan_released(c, code):
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / f"{code}.cif"
        p.write_text(c.block_text(code))
        return warhead.scan(str(p), code)


def test_a_nucleotide_is_read_as_its_own_molecule():
    """ATP carries C1' to C5' beside C2, C4, C5 and C8 of the base."""
    c = _ccd_or_skip("ATP")
    got = _scan_released(c, "ATP")
    assert got["heavy_atoms"] == 31
    named = {a for h in got["warheads"] for a in h["atoms"]}
    assert named <= {a.name for a in c.get("ATP").atoms}, named


def _heavy_ideal(c, code):
    b = gemmi.cif.read_string(c.block_text(code)).sole_block()
    t = b.find("_chem_comp_atom.", ["atom_id", "type_symbol",
                                    "pdbx_model_Cartn_x_ideal",
                                    "pdbx_model_Cartn_y_ideal",
                                    "pdbx_model_Cartn_z_ideal"])
    return [(gemmi.cif.as_string(r[0]), r[1].capitalize(),
             np.array([float(r[k]) for k in (2, 3, 4)]))
            for r in t if r[1].upper() != "H"]


def _beside_a_serine(tmp_path, c, code, atom, distance=3.0, name=None):
    """`code` at its CCD ideal coordinates with a serine OG `distance`
    from `atom`, on the side away from the component, and no link. The
    residue is named `name` where given, `code` otherwise."""
    lig = _heavy_ideal(c, code)
    xyz = {n: x for n, _, x in lig}
    centre = np.mean([x for _, _, x in lig], axis=0)
    u = xyz[atom] - centre
    u /= np.linalg.norm(u)
    og = xyz[atom] + distance * u
    side = np.cross(u, [0.0, 0.0, 1.0])
    if np.linalg.norm(side) < 0.1:
        side = np.cross(u, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side)
    ser = [("N", "N", og + 3.2 * u + side), ("CA", "C", og + 2.5 * u),
           ("C", "C", og + 3.2 * u - side),
           ("O", "O", og + 4.0 * u - side), ("CB", "C", og + 1.43 * u),
           ("OG", "O", og)]
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(120, 120, 120, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    for rname, num, het, atoms in (("SER", 70, "A", ser),
                                   (name or code, 701, "H",
                                    [(n, el, x) for n, el, x in lig])):
        r = gemmi.Residue()
        r.name, r.seqid, r.het_flag = rname, gemmi.SeqId(num, " "), het
        for n, el, x in atoms:
            a = gemmi.Atom()
            a.name, a.element = n, gemmi.Element(el)
            a.pos = gemmi.Position(*x)
            a.occ, a.b_iso = 1.0, 20.0
            r.add_atom(a)
        ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    p = tmp_path / f"{name or code}_beside_ser.cif"
    st.make_mmcif_document().write_file(str(p))
    return str(p)


def _undeclared(path):
    from depverdict import run
    from depverdict.checks import ligand as L
    return L.undeclared_link(run.build_context(path))


def test_a_cephalosporin_beside_a_serine_is_reported(tmp_path):
    """Cephalothin's lactam carbonyl carbon 3.0 A from a serine OG with no
    link declared: the beta-lactam is found and the site reported."""
    c = _ccd_or_skip("CLS")
    hit = next(h for h in _scan_released(c, "CLS")["warheads"]
               if h["warhead"] == "beta_lactam")
    got = _undeclared(_beside_a_serine(tmp_path, c, "CLS", hit["atoms"][0]))
    notes = [f for f in got
             if "nucleophile that group reacts with" in f.summary]
    assert len(notes) == 1, [(f.severity, f.summary) for f in got]
    assert notes[0].severity == "INFO"
    assert "beta lactam" in notes[0].summary
    assert "A/SER70/OG" in notes[0].summary


def test_a_component_the_dictionary_does_not_hold_is_counted(tmp_path):
    """A four-atom component absent from the CCD here is named, with its
    reason, at INFO and as not measured; it is not passed over."""
    c = _ccd_or_skip("CLS")
    code = "ZQX9"
    if code in c:
        pytest.skip(f"NOT RUN, not a pass: the CCD here defines {code}")
    p = _beside_a_serine(tmp_path, c, "CLS", "C8", name=code)
    got = [f for f in _undeclared(p) if "were not scanned" in f.summary]
    assert len(got) == 1, [f.summary for f in _undeclared(p)]
    assert got[0].severity == "INFO" and got[0].measured is False
    assert f"not in the CCD here: {code}" in got[0].evidence


def test_a_component_the_scan_cannot_read_is_counted(tmp_path, monkeypatch):
    c = _ccd_or_skip("CLS")
    path = _beside_a_serine(tmp_path, c, "CLS", "C8")

    def refuse(*_a, **_k):
        raise RuntimeError("planted refusal")
    monkeypatch.setattr(warhead, "scan", refuse)
    got = [f for f in _undeclared(path) if "were not scanned" in f.summary]
    assert len(got) == 1
    assert "the scan could not read it (RuntimeError: planted refusal)" \
        in got[0].evidence and "CLS" in got[0].evidence


def test_no_dictionary_at_all_is_counted(tmp_path, monkeypatch):
    """Without a CCD the arm reads nothing, and says so."""
    from depverdict.checks import ligand as L
    from depverdict.ligand import ccd
    c = _ccd_or_skip("CLS")
    path = _beside_a_serine(tmp_path, c, "CLS", "C8")

    def absent():
        raise ccd.CCDNotFound("planted absence")
    monkeypatch.setattr(L.ccdmod, "shared", absent)
    got = [f for f in _undeclared(path) if "were not scanned" in f.summary]
    assert len(got) == 1 and got[0].measured is False
    assert "no local Chemical Component Dictionary" in got[0].evidence
