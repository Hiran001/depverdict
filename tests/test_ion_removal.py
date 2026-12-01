# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""An ion may be removed, and only on a stated authority.

The depositor's list of structural ions decides for the ions it names:
an ion on it is never removable. For every other ion, whether or not a
list was supplied, the difference map decides, and only a refutation
licenses a removal. A statistic never decides, because removing a
coordinated metal can improve a clash count while destroying the site.

Whether an ion is structural or crystallographic is therefore asked of
the depositor, through `structural_ions`, rather than inferred.
"""
from __future__ import annotations

import gemmi
import pytest

from depverdict.orchestrate import phases as PH
from depverdict.refine import waters


def _structure():
    """TRP, a ZN, an NA and a water, one atom each."""
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(50, 50, 50, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for seq, name, el in (("126", "TRP", "C"), ("301", "ZN", "ZN"),
                          ("302", "NA", "NA"), ("901", "HOH", "O")):
        res = gemmi.Residue()
        res.name, res.seqid = name, gemmi.SeqId(seq)
        a = gemmi.Atom()
        a.name = "CA" if el == "C" else name
        a.element = gemmi.Element(el)
        a.pos = gemmi.Position(float(seq[0]), 1.0, 1.0)
        res.add_atom(a)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    return st


def _names(st):
    return [r.name for r in st[0]["A"]]


def test_the_four_states_and_their_authorities():
    """Four states, because two booleans cannot express them.

    A refusal has two causes that a caller must tell apart, and so does
    a permission.
    """
    # Declared structural: never removable, whatever the map says. The
    # map argument is passed as refuting here to show that it is not
    # consulted.
    v = PH.ion_is_removable("A/301", structural_ions=["A/301"],
                            density_refutes=True)
    assert v["removable"] is False, v
    assert v["authority"] == "the depositor", v

    # A list exists and this ion is not on it. An undeclared ion is
    # removed only where its own difference density refutes it, so the
    # list alone does not license a removal: leaving an ion off the
    # list says it is not part of the structure, not that it is absent
    # from the crystal.
    v2 = PH.ion_is_removable("A/302", structural_ions=["A/301"])
    assert v2["removable"] is False, v2
    assert v2["authority"] is None, v2
    v2r = PH.ion_is_removable("A/302", structural_ions=["A/301"],
                              density_refutes=True)
    assert v2r["removable"] is True, v2r
    assert v2r["authority"] == "the difference map", v2r

    # No list, and the map refutes the ion: removable, on the authority
    # of the difference map.
    v3 = PH.ion_is_removable("A/302", density_refutes=True)
    assert v3["removable"] is True, v3
    assert v3["authority"] == "the difference map", v3

    # No list, and the map does not refute the ion: protected. This arm
    # withholds a removal that would only improve a statistic.
    v4 = PH.ion_is_removable("A/301", density_refutes=False)
    assert v4["removable"] is False, v4
    assert v4["authority"] is None, v4

    # No list, and the map was not measured: protected, and the reason
    # says it was not measured, which is distinct from measured and
    # negative.
    v5 = PH.ion_is_removable("A/301")
    assert v5["removable"] is False, v5
    assert "not measured" in v5["because"], v5


def test_an_unmeasured_map_does_not_license_a_deletion():
    """An unmeasured map (`None`) is not a refutation (`True`).

    Only a measured refutation licenses a removal, so a caller that did
    not measure does not receive the answer of one that measured and
    found the ion refuted. An absence of evidence is not evidence of
    absence.
    """
    assert PH.ion_is_removable(
        "A/301", density_refutes=None)["removable"] is False
    assert PH.ion_is_removable(
        "A/301", density_refutes=False)["removable"] is False
    assert PH.ion_is_removable(
        "A/301", density_refutes=True)["removable"] is True


def test_a_named_ion_is_removed_and_nothing_else_is():
    """The mechanism, and its scope.

    Removal by verdict in `prune` applies to residues with a water name,
    so a zinc or a chloride is outside that path. `also_remove` is an
    explicit instruction that bypasses the water test, and it is the
    only way a non-water residue leaves the function.
    """
    st = _structure()
    assert _names(st) == ["TRP", "ZN", "NA", "HOH"]
    new, n_water, n_ion = waters.prune(st, [], also_remove=[("A", 302)])
    assert n_water == 0, n_water
    assert n_ion == 1, n_ion
    assert _names(new) == ["TRP", "ZN", "HOH"], _names(new)
    # The input is untouched, because `prune` returns a copy.
    assert _names(st) == ["TRP", "ZN", "NA", "HOH"]


def test_naming_a_residue_that_does_not_exist_RAISES():
    """A named residue that is not in the model is an error, not a skip.

    The count postcondition alone is satisfied when a named residue is
    absent: nothing removed, nothing asked for, difference zero. `prune`
    therefore also requires every named residue to have been found, so
    that naming `A/9999` raises rather than returning a copy from which
    a caller would conclude an ion had gone.
    """
    st = _structure()
    with pytest.raises(RuntimeError) as exc:
        waters.prune(st, [], also_remove=[("A", 9999)])
    assert "Not found in the model" in str(exc.value), str(exc.value)
    assert "A/9999" in str(exc.value), str(exc.value)


def test_prune_without_an_instruction_touches_no_ion():
    """The negative half: `also_remove` bounds what leaves.

    With no instruction the function removes waters on their verdicts
    and nothing else.
    """
    st = _structure()
    new, n_water, n_ion = waters.prune(st, [])
    assert (n_water, n_ion) == (0, 0)
    assert _names(new) == ["TRP", "ZN", "NA", "HOH"], _names(new)
