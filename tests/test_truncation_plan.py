#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for planning where a side chain is cut when its density stops.

Each control covers a case in which a wrong plan would be a plausible
answer rather than an error.

The connectivity field is required. Read under a wrong name it would
yield None for every atom, every atom would read as unsupported, and the
plan would stub every residue in the model with a count that is
internally consistent. `plan_truncations` therefore raises on a missing
field, and a control removes the field to show it.

A cut removes a subtree, not a linear suffix. On a branched side chain,
THR cut at OG1 takes away no atom, since CG2 is bonded to CB and is not
beyond OG1. The plan for a weak THR is cut at CB and removes OG1 and CG2.

The coordinate block is found among several. A deposited file routinely
carries the coordinates in one data block and the refinement record, the
restraint dictionaries and the link definitions in others. A file with
no coordinate block, or with two, is refused.

An empty plan states how many residues were examined, so it can be told
from a run that examined none.

Usage: ./.venv/bin/python -m pytest tests/test_truncation_plan.py
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suites run under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from library_guard import need_library                      # noqa: E402

import gemmi
import pytest

from depverdict.geometry import sidechain as S


def _doc(blocks):
    """A cif document with the named blocks; those marked carry atoms."""
    d = gemmi.cif.Document()
    for name, with_atoms in blocks:
        b = d.add_new_block(name)
        if with_atoms:
            loop = b.init_loop("_atom_site.", ["id", "label_atom_id"])
            loop.add_row(["1", "CA"])
        else:
            b.set_pair("_chem_comp.id", "EDO")
    return d


def test_the_coordinate_block_is_found_among_several():
    """A deposited file holds several blocks, and only one carries atoms."""
    d = _doc([("entry", True), ("comp_list", False), ("comp_EDO", False)])
    b = S._coordinate_block(d, "fixture.cif")
    assert b.name == "entry"


def test_a_single_block_file_still_works():
    d = _doc([("entry", True)])
    assert S._coordinate_block(d, "fixture.cif").name == "entry"


def test_no_coordinate_block_is_refused_and_says_so():
    d = _doc([("comp_list", False), ("comp_EDO", False)])
    with pytest.raises(S.TruncationRefused) as e:
        S._coordinate_block(d, "fixture.cif")
    # The message names what was found, because "expected one block" on a
    # file with six of them tells the reader nothing about which to use.
    assert "0 of them" in str(e.value)
    assert "comp_list" in str(e.value)


def test_two_coordinate_blocks_are_refused_rather_than_chosen_between():
    """A coordinate edit does not guess which copy was meant."""
    d = _doc([("entryA", True), ("entryB", True)])
    with pytest.raises(S.TruncationRefused) as e:
        S._coordinate_block(d, "fixture.cif")
    assert "2 of them" in str(e.value)


class _Maps:
    """A map that answers every point with one value.

    Used only to drive `sidechain_support` through `plan_truncations`.
    The planning is under test, not the density.
    """

    def __init__(self, sigma):
        self._s = sigma
        self.resolution = 2.0

    def at(self, pos):
        return self._s, 0.0


def _one_residue(name, atoms):
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(50, 50, 50, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    ch = gemmi.Chain("A")
    res = gemmi.Residue()
    res.name = name
    res.seqid = gemmi.SeqId(1, " ")
    for i, a in enumerate(atoms):
        at = gemmi.Atom()
        at.name = a
        at.element = gemmi.Element("S" if a.startswith("S") else
                                   "O" if a.startswith("O") else
                                   "N" if a.startswith("N") else "C")
        at.pos = gemmi.Position(i * 1.5, 0, 0)
        at.occ = 1.0
        at.b_iso = 20.0
        res.add_atom(at)
    ch.add_residue(res)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    return st


def test_everything_supported_gives_an_empty_plan_that_says_what_it_means():
    """An empty plan is a measurement, not a failure to run."""
    st = _one_residue("THR", ["N", "CA", "C", "O", "CB", "OG1", "CG2"])
    out = S.plan_truncations(st, _Maps(5.0), threshold=1.0)
    assert out["plan"] == []
    assert out["examined"] == 1
    assert out["atoms_to_remove"] == 0
    # The caller is told how many residues were examined to reach the
    # empty answer, so it cannot be read as nothing having run.
    assert "1 residue" in out["what_an_empty_plan_means"]


def test_a_weak_side_chain_is_cut_at_CB_and_CB_is_kept():
    need_library()
    st = _one_residue("THR", ["N", "CA", "C", "O", "CB", "OG1", "CG2"])
    out = S.plan_truncations(st, _Maps(0.1), threshold=1.0)
    assert len(out["plan"]) == 1
    row = out["plan"][0]
    assert row["keep_through"] == "CB"
    assert "CB" not in row["removed"]
    assert set(row["removed"]) == {"OG1", "CG2"}


def test_the_connectivity_field_is_required_rather_than_defaulted(
        monkeypatch):
    """A renamed field must raise, not yield a plan over every residue."""
    need_library()
    st = _one_residue("THR", ["N", "CA", "C", "O", "CB", "OG1", "CG2"])
    import depverdict.diagnose.density as D
    real = D.sidechain_support

    def stripped(res, maps, threshold=0.6):
        out = real(res, maps, threshold=threshold)
        for conf in out.get("conformers", {}).values():
            for a in conf.get("atoms", []):
                a.pop(S._JOINED, None)
        return out

    monkeypatch.setattr(D, "sidechain_support", stripped)
    with pytest.raises(KeyError) as e:
        S.plan_truncations(st, _Maps(0.1), threshold=1.0)
    assert S._JOINED in str(e.value)


def test_a_residue_with_no_CB_is_not_examined():
    """Glycine has no side chain to cut and is not a skip either."""
    st = _one_residue("GLY", ["N", "CA", "C", "O"])
    out = S.plan_truncations(st, _Maps(0.1), threshold=1.0)
    assert out["examined"] == 0
    assert out["plan"] == []
    assert out["skipped"] == []


def test_proline_is_skipped_with_its_reason_and_not_cut():
    """Its side chain closes on the main chain, so 'beyond' is undefined."""
    need_library()
    st = _one_residue("PRO", ["N", "CA", "C", "O", "CB", "CG", "CD"])
    out = S.plan_truncations(st, _Maps(0.1), threshold=1.0)
    assert out["plan"] == []
    assert len(out["skipped"]) == 1
    # The reason is the library's own, which names the bonds.
    assert "cycle" in out["skipped"][0]["why"]
    assert "CA-CB" in out["skipped"][0]["why"]
