# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The atom mapping is an isomorphism whatever order the atoms come in.

Renaming a ligand's atoms onto a component's names rests on a mapping
between two descriptions of one molecule. Atoms the molecule's own
connectivity cannot tell apart are interchangeable one class at a
time, and not independently across classes: each ortho carbon of a
phenyl is bonded to one particular meta carbon. A rule that takes the
first free candidate in each class pairs them wrongly about half the
time, depending only on the order the atoms were written in.

No chemical library is needed. The molecule is a graph written here,
so the control runs on a machine with no dictionary installed. The
naive rule is carried beside the real one, to show that the fixture
separates the two.
"""
from __future__ import annotations

import random

from depverdict.ligand import identify

#: A benzene ring carrying one substituent: the ipso carbon, two ortho,
#: two meta, one para, and the substituent's carbon. The ortho pair is
#: one class and the meta pair another.
LIB_ATOMS = {"C1": "C", "C2": "C", "C3": "C", "C4": "C", "C5": "C",
             "C6": "C", "C7": "C", "O8": "O"}
LIB_BONDS = [("C1", "C2"), ("C2", "C3"), ("C3", "C4"), ("C4", "C5"),
             ("C5", "C6"), ("C6", "C1"), ("C1", "C7"), ("C7", "O8")]


def _scrambled(seed: int):
    """The same molecule under meaningless names, in a seeded order."""
    rng = random.Random(seed)
    names = sorted(LIB_ATOMS)
    rng.shuffle(names)
    alias = {n: f"X{i + 1}" for i, n in enumerate(names)}
    atoms = {alias[n]: LIB_ATOMS[n] for n in names}
    bonds = [(alias[a], alias[b]) for a, b in LIB_BONDS]
    rng.shuffle(bonds)
    return atoms, bonds, alias


def _keeps_every_bond(mapping, model_bonds) -> bool:
    lib = {frozenset(b) for b in LIB_BONDS}
    return {frozenset((mapping[a], mapping[b]))
            for a, b in model_bonds} == lib


def _first_free_candidate(ml, ll):
    """The naive rule: each atom takes the first unused name of its class."""
    by_lab: dict = {}
    for name, lab in ll.items():
        by_lab.setdefault(lab, []).append(name)
    out = {}
    for name, lab in ml.items():
        out[name] = by_lab[lab].pop(0)
    return out


def test_the_fixture_has_two_coupled_classes():
    """The premise: an ortho pair and a meta pair the labels cannot split."""
    ll = identify._connectivity_labels(LIB_ATOMS, LIB_BONDS)
    assert ll["C2"] == ll["C6"] and ll["C3"] == ll["C5"]
    assert ll["C2"] != ll["C3"]
    assert len(set(ll.values())) == len(LIB_ATOMS) - 2


def test_the_naive_rule_breaks_a_bond_on_some_orders():
    """The naive rule breaks a bond on more than 20 and fewer than 180 of
    the 200 orderings, so the arm below is able to fail on this fixture."""
    ll = identify._connectivity_labels(LIB_ATOMS, LIB_BONDS)
    broken = 0
    for seed in range(200):
        atoms, bonds, _ = _scrambled(seed)
        ml = identify._connectivity_labels(atoms, bonds)
        if not _keeps_every_bond(_first_free_candidate(ml, ll), bonds):
            broken += 1
    assert 20 < broken < 180, broken


def test_the_search_keeps_every_bond_on_every_order():
    ll = identify._connectivity_labels(LIB_ATOMS, LIB_BONDS)
    for seed in range(200):
        atoms, bonds, alias = _scrambled(seed)
        ml = identify._connectivity_labels(atoms, bonds)
        mapping, why = identify._bond_consistent_assignment(
            ml, ll, bonds, LIB_BONDS)
        assert mapping is not None, (seed, why)
        assert sorted(mapping.values()) == sorted(LIB_ATOMS), seed
        assert _keeps_every_bond(mapping, bonds), (seed, mapping)
        # The atoms the molecule does distinguish map onto their own
        # library names.
        back = {v: k for k, v in alias.items()}
        for fixed in ("C1", "C4", "C7", "O8"):
            assert mapping[alias[fixed]] == fixed, (seed, back)


def test_moving_the_substituent_round_the_ring_is_the_same_molecule():
    """Moving the substituent to another ring carbon is a rename.

    A substituent on a different carbon of an otherwise bare ring is the
    same molecule, so the search finds the mapping and does not refuse.
    """
    moved = [b for b in LIB_BONDS if b != ("C1", "C7")] + [("C2", "C7")]
    ml = identify._connectivity_labels(LIB_ATOMS, moved)
    ll = identify._connectivity_labels(LIB_ATOMS, LIB_BONDS)
    mapping, why = identify._bond_consistent_assignment(
        ml, ll, moved, LIB_BONDS)
    assert mapping is not None, why
    assert {frozenset((mapping[a], mapping[b])) for a, b in moved} == {
        frozenset(b) for b in LIB_BONDS}


def test_a_different_molecule_is_refused_with_a_reason():
    """The oxygen moved from the substituent onto the ring: not a rename.

    The same atoms and the same number of bonds, and a different
    molecule: a ring carrying two substituents where the library's
    carries one of two atoms.
    """
    other_bonds = [b for b in LIB_BONDS if b != ("C7", "O8")] + [("C4", "O8")]
    ml = identify._connectivity_labels(LIB_ATOMS, other_bonds)
    ll = identify._connectivity_labels(LIB_ATOMS, LIB_BONDS)
    mapping, why = identify._bond_consistent_assignment(
        ml, ll, other_bonds, LIB_BONDS)
    assert mapping is None
    assert why and "not a rename" in why, why


def test_a_search_that_runs_out_says_so_and_returns_nothing(monkeypatch):
    monkeypatch.setattr(identify, "MAPPING_SEARCH_LIMIT", 2)
    atoms, bonds, _ = _scrambled(3)
    ml = identify._connectivity_labels(atoms, bonds)
    ll = identify._connectivity_labels(LIB_ATOMS, LIB_BONDS)
    mapping, why = identify._bond_consistent_assignment(
        ml, ll, bonds, LIB_BONDS)
    assert mapping is None
    assert "limit" in why, why
