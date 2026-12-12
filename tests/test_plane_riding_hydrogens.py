# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A plane correction carries the riding hydrogens of the atoms it moves,
and a final-pass refusal confined to the edited residue declines that site.

The plane operation projects heavy atoms onto their best-fit plane and is
accepted on heavy-atom restraints. In a model that carries hydrogens, a
hydrogen left where it was when its parent moves stretches its bond and
bends its angles, and the writer's final pass, which reads every restraint
the library defines, refuses the file. The operation now moves each
hydrogen with its parent's local frame (`fix._carry_riding_hydrogens`).
Where the final pass does refuse and every restraint it names lies in a
residue an applied operation edited, the refusal carries SITE scope, so the
decision loop declines that site rather than closing the operation.

Built from the monomer library's own arginine, hydrogens included, with
NH1 and its two hydrogens moved 0.8 A off the guanidinium plane together,
so every hydrogen restraint is satisfied before the edit; the correction
then moves the guanidinium and its neighbours far enough that hydrogens
left behind take restraints past the final pass's bar. Needs the CCP4
monomer library.
"""
from __future__ import annotations

import gemmi
import numpy as np
import pytest

from depverdict.geometry import fix, library, measure

GUANIDINIUM = ("CZ", "NE", "NH1", "NH2")
SKIP = {"OXT", "HXT", "H2"}


def _comp():
    try:
        return library.restraints({"ARG"})["ARG"]
    except library.LibraryUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: no CCP4 monomer library here "
                    f"({exc})")


def _arg_with_hydrogens(tmp_path, shift=0.8):
    comp = _comp()
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(150, 150, 150, 90, 90, 90)
    model, chain, res = gemmi.Model("1"), gemmi.Chain("A"), gemmi.Residue()
    res.name, res.seqid, res.entity_type = ("ARG", gemmi.SeqId("1"),
                                            gemmi.EntityType.Polymer)
    for x in comp.atoms:
        if x.id in SKIP:
            continue
        a = gemmi.Atom()
        a.name, a.element = x.id, x.el
        a.pos = gemmi.Position(x.xyz.x, x.xyz.y, x.xyz.z)
        a.occ, a.b_iso = 1.0, 20.0
        res.add_atom(a)
    chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    r = st[0]["A"][0]
    pts = np.array([[r.find_atom(n, "*").pos.x, r.find_atom(n, "*").pos.y,
                     r.find_atom(n, "*").pos.z] for n in GUANIDINIUM])
    v = np.linalg.svd(pts - pts.mean(axis=0))[2][-1] * shift
    for n in ("NH1", "HH11", "HH12"):
        a = r.find_atom(n, "*")
        a.pos = gemmi.Position(a.pos.x + v[0], a.pos.y + v[1], a.pos.z + v[2])
    (tmp_path / "in").mkdir()
    out = tmp_path / "in" / "model.cif"
    st.make_mmcif_document().write_file(str(out))
    return out


def _bonds_to_hydrogens(path):
    r = gemmi.read_structure(str(path))[0]["A"][0]
    out = {}
    for b in _comp().rt.bonds:
        n1, n2 = b.id1.atom, b.id2.atom
        a1, a2 = r.find_atom(n1, "*"), r.find_atom(n2, "*")
        if a1 and a2 and (a1.element.is_hydrogen or a2.element.is_hydrogen):
            out[(n1, n2)] = a1.pos.dist(a2.pos)
    return out


OP = [{"op": "plane", "chain": "A", "seqid": 1, "icode": "", "altloc": ""}]


def test_the_hydrogens_follow_their_parents(tmp_path):
    model = _arg_with_hydrogens(tmp_path)
    before = _bonds_to_hydrogens(model)
    assert len(before) >= 10, before
    rec = fix.apply(str(model), OP, str(tmp_path / "out"),
                    geometry_only=True)
    applied = rec.get("operations_applied") or []
    assert len(applied) == 1, rec
    carried = {h["parent"] for h in applied[0]["hydrogens_carried"]}
    assert {"NH1", "NH2"} & carried, applied[0]["hydrogens_carried"]
    after = _bonds_to_hydrogens(rec["output"])
    for k, d in before.items():
        assert abs(after[k] - d) < 0.005, (k, d, after[k])
    r = gemmi.read_structure(rec["output"])[0]["A"][0]
    assert measure.plane_rms([r.find_atom(n, "*").pos
                              for n in GUANIDINIUM]) < 0.01


def test_a_final_pass_refusal_at_the_edited_residue_declines_the_site(
        tmp_path, monkeypatch):
    """With the hydrogens left behind, the final pass refuses on restraints
    at the arginine the operation edited, and the refusal is SITE."""
    model = _arg_with_hydrogens(tmp_path)
    monkeypatch.setattr(fix, "_carry_riding_hydrogens",
                        lambda *a, **k: [])
    with pytest.raises(fix.GeometryError) as got:
        fix.apply(str(model), OP, str(tmp_path / "out"), geometry_only=True)
    exc = got.value
    assert "satisfied before the edit" in str(exc)
    assert getattr(exc, "scope", None) == "SITE"
    assert exc.record["scope_because"]
    from depverdict import refusal
    assert refusal.scope_of(exc) == refusal.SITE
