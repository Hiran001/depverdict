#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A restraint is one restraint whichever order its atoms are named in.

A restraint library stores a backbone angle as C-CA-CB and a wwPDB
validation report prints the same angle as CB-CA-C. The acceptance test
looks its result up by `restraint_key`, which folds the order, so a
report-sourced target finds the restraint the operation corrected. Keyed on
the order as supplied, the lookup would miss, and the operation would be
declined as "could not be measured after the operation" for a property of
the key rather than of the model.

The key folds only the symmetries a restraint has. Folding one it does not
have would give two distinct restraints one key, and one would be read as
the other. The tests below cover both directions.

Run: ./.venv/bin/python -I -m pytest tests/test_restraint_key.py -q
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suites run under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from library_guard import need_library                      # noqa: E402

import pytest

from depverdict.geometry.fix import restraint_key as K


# ------------------------------------------- the symmetries that exist

def test_a_bond_is_the_same_restraint_either_way_round():
    assert K("bond", ("CA", "CB")) == K("bond", ("CB", "CA"))


def test_an_angle_is_the_same_restraint_reversed():
    """The library's order and the report's order give one key."""
    assert K("angle", ("C", "CA", "CB")) == K("angle", ("CB", "CA", "C"))
    assert K("angle", ("N", "CA", "CB")) == K("angle", ("CB", "CA", "N"))


def test_a_plane_is_the_same_restraint_under_any_permutation():
    a = K("plane", ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"))
    b = K("plane", ("CZ", "CE2", "CE1", "CD2", "CD1", "CG"))
    c = K("plane", ("CD1", "CZ", "CG", "CE1", "CD2", "CE2"))
    assert a == b == c


# -------------------------------- the symmetries that do not exist, and
# -------------------------------- which a looser fold would invent

def test_moving_an_angles_apex_is_a_DIFFERENT_restraint():
    """A-B-C and B-A-C share three atoms and are not one restraint. A fold
    that sorted all three would make them one, and the apex is what the
    angle is measured at."""
    assert K("angle", ("N", "CA", "CB")) != K("angle", ("CA", "N", "CB"))
    assert K("angle", ("N", "CA", "CB")) != K("angle", ("N", "CB", "CA"))


def test_two_bonds_sharing_one_atom_stay_distinct():
    assert K("bond", ("CA", "CB")) != K("bond", ("CA", "CG"))


def test_a_different_kind_over_the_same_atoms_stays_distinct():
    assert K("bond", ("CA", "CB")) != K("angle", ("CA", "CB"))


def test_an_unrecognised_kind_is_keyed_exactly_as_given():
    """A restraint whose symmetry this function does not know is keyed
    exactly as given, atom order included."""
    assert K("chir", ("CA", "N", "C", "CB")) == ("chir", ("CA", "N", "C",
                                                          "CB"))
    assert K("chir", ("CA", "N", "C", "CB")) != K("chir", ("CA", "N", "CB",
                                                           "C"))


def test_a_malformed_atom_count_is_keyed_as_given_rather_than_folded():
    """A two-atom "angle" is not an angle. Folding it would key it as
    something it is not, so it is keyed as given and does not match."""
    assert K("angle", ("CA", "CB")) == ("angle", ("CA", "CB"))
    assert K("bond", ("CA", "CB", "CG")) == ("bond", ("CA", "CB", "CG"))


# ------------------------------------------------ over a real residue

def test_no_real_residue_collapses_two_restraints_onto_one_key():
    """The collision control, over the 20 standard amino acids and water.

    `_residue_restraints` raises on a collision. No bond, angle or plane
    of these components shares a key with another, so the raise does not
    fire on ordinary input.
    """
    need_library()
    import gemmi

    from depverdict.geometry import library, measure

    codes = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS",
             "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP",
             "TYR", "VAL", "HOH"]
    lib = library.restraints(set(codes))
    if not lib:
        pytest.skip("NOT A PASS: the monomer library is not available here, "
                    "so no component was checked")
    checked = collided = 0
    for comp, entry in lib.items():
        rt = entry.rt
        rows: list = []
        at = {}
        # Every atom the component defines, placed anywhere: the key does
        # not depend on coordinates, only on names.
        for b in rt.bonds:
            for n in (b.id1.atom, b.id2.atom):
                at.setdefault(n, None)
        for a in rt.angles:
            for n in (a.id1.atom, a.id2.atom, a.id3.atom):
                at.setdefault(n, None)
        for p in rt.planes:
            for i in p.ids:
                at.setdefault(i.atom, None)
        keys = [K("bond", (b.id1.atom, b.id2.atom)) for b in rt.bonds]
        keys += [K("angle", (a.id1.atom, a.id2.atom, a.id3.atom))
                 for a in rt.angles]
        keys += [K("plane", tuple(i.atom for i in p.ids))
                 for p in rt.planes]
        checked += 1
        if len(set(keys)) != len(keys):
            collided += 1
            dupes = [k for k in set(keys) if keys.count(k) > 1]
            print(f"  {comp}: {dupes}")
    print(f"  {checked} component(s) checked, {collided} with a collision")
    assert checked, ("NOT A PASS: no component was checked, so the "
                     "comparison passed over an empty set")
    assert not collided, (f"{collided} of {checked} component(s) have two "
                          f"restraints sharing one canonical key")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
