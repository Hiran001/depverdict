# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A map is not stale because the refinement program put an atom on the
special position it sits near.

REFMAC writes an atom that starts close to its own symmetry image exactly
onto the special position, even at zero cycles. Compared with the model at
0.001 A, those written coordinates would read the run's own map as stale.
The rule (`currency.SPECIAL_POSITION_RULE`): a displaced
atom is the same atom where it started within 0.8 A of one of its images
and now lies within 0.002 A of its own image and of the centroid of its
orbit.

Both directions are asserted on a structure built here: a water 0.1 A from
a two-fold axis, written onto the axis, is CURRENT; the same model with a
general-position atom moved by 0.01 A is NOT CURRENT; a water moved off the
axis by the same amount is NOT CURRENT. The first arm fails where the
projection is read as a change of conformation.

Nothing here needs CCP4 or a network.
"""
from __future__ import annotations

import pathlib

import gemmi
import numpy as np

from depverdict.diagnose import currency


def _structure(water_x: float):
    """P 1 2 1, cell 30 x 30 x 30, one alanine-like residue at a general
    position and one water at (water_x, 10, 15): the two-fold runs along
    b through x = 0, z = 0 and x = 0, z = 15 (fractional z = 1/2)."""
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(30, 30, 30, 90, 90, 90)
    st.spacegroup_hm = "P 1 2 1"
    m = gemmi.Model("1")
    ch = gemmi.Chain("A")
    r = gemmi.Residue()
    r.name, r.seqid = "ALA", gemmi.SeqId(1, " ")
    r.entity_type = gemmi.EntityType.Polymer
    for name, el, xyz in (("N", "N", (8.0, 8.0, 8.0)),
                          ("CA", "C", (9.4, 8.0, 8.0)),
                          ("C", "C", (10.0, 9.4, 8.0)),
                          ("O", "O", (11.2, 9.6, 8.0)),
                          ("CB", "C", (9.9, 7.2, 6.8))):
        a = gemmi.Atom()
        a.name, a.element = name, gemmi.Element(el)
        a.pos, a.occ, a.b_iso = gemmi.Position(*xyz), 1.0, 20.0
        r.add_atom(a)
    ch.add_residue(r)
    w = gemmi.Chain("W")
    h = gemmi.Residue()
    h.name, h.seqid = "HOH", gemmi.SeqId(101, " ")
    h.entity_type = gemmi.EntityType.Water
    o = gemmi.Atom()
    o.name, o.element = "O", gemmi.Element("O")
    o.pos, o.occ, o.b_iso = gemmi.Position(water_x, 10.0, 15.0), 0.5, 30.0
    h.add_atom(o)
    w.add_residue(h)
    m.add_chain(ch)
    m.add_chain(w)
    st.add_model(m)
    st.setup_entities()
    return st


def _write(st, path):
    st.make_mmcif_document().write_file(str(path))
    return path


def _map(st, path):
    """Map coefficients FWT/PHWT computed from `st`, so the file is a map of
    this crystal."""
    dc = gemmi.DensityCalculatorX()
    dc.d_min = 2.0
    dc.grid.setup_from(st)
    dc.put_model_density_on_grid(st[0])
    data = gemmi.transform_map_to_f_phi(dc.grid).prepare_asu_data(dmin=2.0)
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = st.find_spacegroup()
    mtz.set_cell_for_all(st.cell)
    mtz.add_dataset("x")
    mtz.add_column("FWT", "F")
    mtz.add_column("PHWT", "P")
    mtz.set_data(np.column_stack([data.miller_array.astype(float),
                                  np.abs(data.value_array),
                                  np.degrees(np.angle(data.value_array))]))
    mtz.write_to_file(str(path))
    return path


def _case(tmp_path, map_water_x: float, move_ca: float = 0.0):
    model = _write(_structure(0.1), tmp_path / "model.cif")
    st = _structure(map_water_x)
    if move_ca:
        ca = st[0]["A"][0].find_atom("CA", "*")
        ca.pos = gemmi.Position(ca.pos.x + move_ca, ca.pos.y, ca.pos.z)
    map_model = _write(st, tmp_path / "map_model.cif")
    maps = _map(st, tmp_path / "maps.mtz")
    return currency.map_currency(str(model), str(maps), str(map_model))


def test_an_atom_written_onto_its_special_position_is_current(tmp_path):
    rec = _case(tmp_path, map_water_x=0.0)
    assert rec["current"]["value"] is True, rec["verdict"]
    named = rec["atoms_projected_onto_special_positions"]["value"]
    assert len(named) == 1 and "HOH" in named[0]["where"], named
    assert named[0]["points_in_the_orbit"] == 2


def test_a_general_position_atom_that_moves_is_still_a_difference(
        tmp_path):
    rec = _case(tmp_path, map_water_x=0.0, move_ca=0.01)
    assert rec["current"]["value"] is False, rec["verdict"]
    assert rec["atoms_differing"]["value"] == 1


def test_an_atom_moved_but_not_onto_the_axis_is_a_difference(tmp_path):
    rec = _case(tmp_path, map_water_x=0.09)
    assert rec["current"]["value"] is False, rec["verdict"]
    assert rec["atoms_projected_onto_special_positions"]["value"] == []
