# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The identity surface reports what the component is.

`ligand.identity` returns a `resolved` block: for each modelled
component, the code that `identify.resolve_component` resolves from the
modelled atoms, beside the code the file declares. A user asking what a
ligand is therefore receives the resolver's answer on the surface they
call. The controls assert it there rather than on the helper, so that
the surface is shown to reach the resolver.
"""
from __future__ import annotations

import gemmi
import pytest

from depverdict import ligand as L
from depverdict.ligand import ccd, identify


def _needs_the_dictionary():
    """Skip, with the reason, where no local dictionary exists.

    The identity surface compares the modelled atoms against the
    Chemical Component Dictionary. Without a local copy it returns its
    own "no dictionary" answer before any component is resolved, so
    there is nothing for these controls to examine.
    """
    try:
        ccd.shared()
    except ccd.CCDNotFound:
        pytest.skip("no local Chemical Component Dictionary, so no "
                    "component can be resolved against it")


@pytest.fixture
def a_model_with_a_misdeclared_component(tmp_path):
    """A residue whose declared code is not what its atoms are.

    The model is built here rather than read from a deposition, so the
    control names no local path and runs on any machine.

    The declared code is one that no Chemical Component Dictionary
    entry defines. A code that exists would be settled by a lookup, and
    the resolver is for a code that is not.
    """
    _needs_the_dictionary()
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    res = gemmi.Residue()
    res.name, res.seqid = "ZZZ", gemmi.SeqId("1")
    # A glycerol skeleton under a code no dictionary defines.
    for nm, el, (x, y, z) in (
            ("C1", "C", (10.0, 10.0, 10.0)),
            ("O1", "O", (11.4, 10.0, 10.0)),
            ("C2", "C", (9.5, 11.4, 10.0)),
            ("O2", "O", (10.0, 12.0, 11.2)),
            ("C3", "C", (8.0, 11.4, 10.0)),
            ("O3", "O", (7.4, 12.6, 10.2))):
        a = gemmi.Atom()
        a.name, a.element = nm, gemmi.Element(el)
        a.pos = gemmi.Position(x, y, z)
        a.b_iso, a.occ = 30.0, 1.0
        res.add_atom(a)
    res.het_flag = "H"
    chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    out = tmp_path / "m.cif"
    st.make_mmcif_document().write_file(str(out))
    return str(out)


def test_the_identity_surface_carries_a_resolved_block(
        a_model_with_a_misdeclared_component):
    """The wiring, asserted on the surface rather than on the helper.

    A direct call to `resolve_component` would pass whether or not the
    surface reaches it.
    """
    out = L.identity(a_model_with_a_misdeclared_component)
    assert "resolved" in out, sorted(out)
    assert isinstance(out["resolved"], list), out["resolved"]
    assert out["resolved"], (
        "the surface returned no resolved row for a modelled "
        "component, so the resolver was not reached")
    row = out["resolved"][0]
    for k in ("ligand", "declared", "decided", "what_this_settles"):
        assert k in row, (k, sorted(row))
    # The limit is stated on the row with the answer: a skeleton match
    # is a statement about connectivity and elements and not about bond
    # order, protonation or tautomer.
    assert "bond order" in row["what_this_settles"], row


def test_a_resolver_failure_is_REPORTED_not_omitted(
        a_model_with_a_misdeclared_component, monkeypatch):
    """An absent row and a failed resolution are different states.

    Only one of them is about the structure, and a surface that
    omitted the row on an exception would make a broken resolver look
    like a component nobody asked about.
    """
    def boom(*a, **k):
        raise RuntimeError("the resolver is broken in this test")
    monkeypatch.setattr(identify, "resolve_component", boom)
    out = L.identity(a_model_with_a_misdeclared_component)
    assert out["resolved"], out
    row = out["resolved"][0]
    assert "error" in row, row
    assert "broken in this test" in row["error"], row
    assert "does not say" in " ".join(row).lower() or \
        "what_this_does_not_say" in row, row


def test_a_disagreement_with_the_declared_code_is_NAMED(monkeypatch,
                                                        tmp_path):
    """A disagreement with the declared code is a field of its own.

    A resolved code that differs from the declared one is the finding a
    depositor needs, so it is named in `declared_code_disagrees` rather
    than left to be read out of the match.
    """
    _needs_the_dictionary()
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    m = gemmi.Model("1")
    ch = gemmi.Chain("A")
    r = gemmi.Residue()
    r.name, r.seqid, r.het_flag = "AAA", gemmi.SeqId("1"), "H"
    for nm in ("C1", "C2", "C3", "C4"):
        a = gemmi.Atom()
        a.name, a.element = nm, gemmi.Element("C")
        a.pos = gemmi.Position(10.0 + len(nm), 10.0, 10.0)
        r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    p = tmp_path / "m.cif"
    st.make_mmcif_document().write_file(str(p))

    def resolved(*a, **k):
        return {"decided": True, "found": True, "code": "BBB",
                "separated_by": "a test", "basis": "a test"}
    monkeypatch.setattr(identify, "resolve_component", resolved)
    out = L.identity(str(p))
    row = out["resolved"][0]
    assert row["declared_code_disagrees"], row
    assert "AAA" in row["declared_code_disagrees"], row
    assert "BBB" in row["declared_code_disagrees"], row

    # An agreement is not flagged, so the field is present only where
    # the two codes differ.
    def same(*a, **k):
        return {"decided": True, "found": True, "code": "AAA",
                "separated_by": "a test", "basis": "a test"}
    monkeypatch.setattr(identify, "resolve_component", same)
    row2 = L.identity(str(p))["resolved"][0]
    assert "declared_code_disagrees" not in row2, row2
