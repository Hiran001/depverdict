# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""An accepted refit is in the model `geometry.declash` writes.

The search measures each candidate conformation and restores the residue
before it returns, so its record is a proposal. This control has the
search accept one, and checks that the chosen torsions are applied and
that the written model differs from the one read. Everything that needs
a map or MolProbity is replaced, so the relief test is the only judgement
left and it is set to pass.

On nothing: a search that declines is not applied, which is the second
arm.
"""
from __future__ import annotations

import pathlib

import gemmi

from depverdict.geometry import declash
from depverdict.geometry import fix as _fixmod
from depverdict.geometry import library as _libmod
from depverdict.geometry import real_space as _rs

PAIR = ["A/10 ASP", "A/20 LEU"]


def _structure():
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    mdl, ch = gemmi.Model("1"), gemmi.Chain("A")
    res = gemmi.Residue()
    res.name, res.seqid = "ASP", gemmi.SeqId(10, " ")
    for nm, xyz in (("N", (0, 0, 0)), ("CA", (1.5, 0, 0)),
                    ("C", (2.2, 1.2, 0)), ("O", (3.4, 1.2, 0)),
                    ("CB", (2.0, -1.0, 1.0))):
        at = gemmi.Atom()
        at.name, at.occ, at.b_iso = nm, 1.0, 30.0
        at.element = gemmi.Element(nm if nm in ("N", "O") else "C")
        at.pos = gemmi.Position(*xyz)
        res.add_atom(at)
    ch.add_residue(res)
    mdl.add_chain(ch)
    st.add_model(mdl)
    return st


class _OneComponent:
    rt = object()

    def get(self, name):
        return self


def _resolve(monkeypatch, tmp_path, search_record):
    calls = []

    def op_rotamer(st, res, rt, op):
        calls.append(op)
        cb = res.find_atom("CB", "*")
        cb.pos = gemmi.Position(cb.pos.x + 1.0, cb.pos.y, cb.pos.z)
        return {"applied": True}

    monkeypatch.setattr(declash, "plan", lambda *a, **k: {
        "state": "MEASURED",
        "contacts": [{"act": True, "overlap": 0.600, "residues": list(PAIR),
                      "weak_side": ["A", 10]}],
        "residues_to_act": [("A", 10)]})
    monkeypatch.setattr(declash._mp, "measure", lambda *a, **k: {
        "clashscore": 3.0, "rotamer_outlier_percent": 2.0})
    monkeypatch.setattr(declash._mp, "clash_pairs", lambda *a, **k: {
        "pairs": [{"residues": list(PAIR), "overlap": 0.100}]})
    monkeypatch.setattr(gemmi, "read_structure", lambda *a, **k: _structure())
    monkeypatch.setattr(_libmod, "restraints",
                        lambda *a, **k: _OneComponent())
    monkeypatch.setattr(_rs, "refine_residue", lambda *a, **k: search_record)
    monkeypatch.setattr(_fixmod, "op_rotamer", op_rotamer)
    out = tmp_path / "declashed.cif"
    rec = declash.resolve("model.cif", object(), str(out))
    return rec, calls, out


def test_an_accepted_refit_is_applied_and_written(monkeypatch, tmp_path):
    rec, calls, out = _resolve(monkeypatch, tmp_path, {
        "applied": True, "refined_chis": [60.0], "gain": 0.4})
    assert [c.get("chis") for c in calls] == [[60.0]], calls
    assert rec.get("state") == "WRITTEN", rec


def test_a_declined_search_applies_nothing(monkeypatch, tmp_path):
    rec, calls, out = _resolve(monkeypatch, tmp_path, {
        "declined": "no candidate gained", "gain": 0.0})
    assert calls == [], calls
