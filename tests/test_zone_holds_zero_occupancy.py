# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A zone refinement keeps every atom at occupancy zero where it was.

An atom at occupancy zero is one the depositor declared unobserved, and
the decision loop holds it fixed: a write that moves one is not kept
(`driver.zero_occupancy_held`). The zone engine refines with every atom
free, so `fix.op_zone` does not take up the engine's position for such an
atom, and every measurement of the zone is made with it held. The atom is
listed under the refinement's `zero_occupancy_atoms_held`.

The engine is replaced by one that rotates the tyrosine's side chain to
correct N-CA-CB, which moves CB, and also moves the residue's carbonyl O by
0.1 A. With O at occupancy zero, the written model has O where it was and
CB where the engine put it, and the driver's hold check passes. Needs
CCP4's monomer library, not the engine.
"""
from __future__ import annotations

import importlib.util
import pathlib

import gemmi

from depverdict.geometry import fix

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "_zone_fixture", HERE / "test_standard_geometry_zone_refinement.py")
Z = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(Z)


def _with_zero_occupancy_o(tmp_path):
    model, maps, n = Z._synthetic(tmp_path)
    st = gemmi.read_structure(str(model))
    tyr = next(r for r in st[0]["A"] if r.seqid.num == n)
    tyr["O"][0].occ = 0.0
    out = tmp_path / "in" / "zero_o.cif"
    st.make_mmcif_document().write_file(str(out))
    return out, maps, n


def _engine_edit(n):
    def edit(st):
        Z._correct_the_target(st, n)
        o = next(r for r in st[0]["A"] if r.seqid.num == n)["O"][0]
        o.pos = gemmi.Position(o.pos.x + 0.1, o.pos.y, o.pos.z)
    return edit


def _o_and_cb(path, n):
    # Copies: a position read from a structure is a view into it, and the
    # structure is freed when this returns.
    st = gemmi.read_structure(str(path))
    r = next(r for r in st[0]["A"] if r.seqid.num == n)
    o, cb = r["O"][0].pos, r["CB"][0].pos
    return (gemmi.Position(o.x, o.y, o.z), gemmi.Position(cb.x, cb.y, cb.z),
            r["O"][0].occ)


def test_the_zone_holds_an_atom_at_occupancy_zero(tmp_path, monkeypatch):
    Z._library_or_skip({"TYR"})
    model, maps, n = _with_zero_occupancy_o(tmp_path)
    Z._planted_engine(monkeypatch, _engine_edit(n))
    rec = fix.apply(str(model), [Z._op("A", n, ("N", "CA", "CB"))],
                    str(tmp_path / "out"), sf=str(maps), judged=True)
    (row,) = rec["operations_applied"]
    o0, cb0, _ = _o_and_cb(model, n)
    o1, cb1, occ1 = _o_and_cb(rec["output"], n)
    # The engine moved both: CB is taken up, O is not.
    assert cb1.dist(cb0) > 0.05, cb1.dist(cb0)
    assert o1.dist(o0) <= 0.0015, o1.dist(o0)
    assert occ1 == 0.0
    held = row["refinement"]["zero_occupancy_atoms_held"]
    assert [h["atom"].split()[-1] for h in held] == ["O"], held
    assert held[0]["engine_shift_A"] > 0.05


def test_the_driver_s_hold_check_passes_on_the_zone_write(tmp_path,
                                                          monkeypatch):
    Z._library_or_skip({"TYR"})
    model, maps, n = _with_zero_occupancy_o(tmp_path)
    Z._planted_engine(monkeypatch, _engine_edit(n))
    row = Z._drive(tmp_path, monkeypatch, model, maps,
                   [Z._op("A", n, ("N", "CA", "CB"))], f"A/{n}")
    zo = row.get("zero_occupancy_held") or {}
    assert zo.get("zero_occupancy_atoms_in_input") == 1, zo
    assert zo.get("held") is True, (row["outcome"], zo)
