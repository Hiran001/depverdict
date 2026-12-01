# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the per-flag decision and the addition check.

Each of the four states has a case that reaches it and a negative
control, a case the state refuses.

The thresholds are `density`'s own and are not restated here. A test that
hardcoded its own copy would pass while the module drifted.
"""
import gemmi
import pytest

from depverdict.diagnose import flag_evidence as fe
from depverdict.diagnose.density import ORDERED, WEAK


class FakeMaps:
    """A map whose values are supplied per position, so every branch is reachable."""

    def __init__(self, values, resolution=1.95):
        self._v = values
        self.resolution = resolution

    def at(self, pos):
        key = (round(pos.x, 2), round(pos.y, 2), round(pos.z, 2))
        assert key in self._v, f"no value planted at {key}"
        return self._v[key]


def _structure(atoms):
    """atoms: list of (chain, seqid, resname, atomname, x, b)."""
    st = gemmi.Structure()
    model = gemmi.Model("1")
    chains = {}
    for ch_name, seqid, resname, atom, x, b in atoms:
        if ch_name not in chains:
            chains[ch_name] = gemmi.Chain(ch_name)
        ch = chains[ch_name]
        res = None
        for r in ch:
            if r.seqid.num == seqid:
                res = r
                break
        if res is None:
            res = gemmi.Residue()
            res.name = resname
            res.seqid = gemmi.SeqId(str(seqid))
            res.het_flag = "H" if resname in ("PO4", "GOL", "LIG") else "A"
            ch.add_residue(res)
            res = ch[-1]
        a = gemmi.Atom()
        a.name = atom
        a.element = gemmi.Element("C" if atom[0] not in "ONPS" else atom[0])
        a.pos = gemmi.Position(x, 0.0, 0.0)
        a.b_iso = b
        a.occ = 1.0
        res.add_atom(a)
    for ch in chains.values():
        model.add_chain(ch)
    st.add_model(model)
    return st


def _maps(values, resolution=1.95):
    return FakeMaps({(round(x, 2), 0.0, 0.0): v for x, v in values.items()},
                    resolution)


# ---------------------------------------------------------------- actionable

def test_strong_negative_difference_is_actionable():
    st = _structure([("A", 1, "LIG", "C08", 0.0, 40.0),
                     ("A", 1, "LIG", "C14", 2.0, 15.0)])
    maps = _maps({0.0: (-0.06, -4.48), 2.0: (4.21, 5.87)})
    g = fe.decide_flag(dict(kind="clash", atoms_at=[("A", 1, "C08"), ("A", 1, "C14")],
                            separation_a=2.88), st, maps, mean_b=30.0)
    assert g["state"] == "actionable", g["reason"]
    assert "rejects" in g["reason"]


def test_actionable_refuses_when_the_difference_is_mild():
    """Negative control. A mild negative peak is not the map rejecting an atom."""
    st = _structure([("A", 1, "LIG", "C08", 0.0, 40.0),
                     ("A", 1, "LIG", "C14", 2.0, 40.0)])
    maps = _maps({0.0: (1.5, -1.0), 2.0: (1.5, -1.0)})
    g = fe.decide_flag(dict(kind="clash", atoms_at=[("A", 1, "C08"), ("A", 1, "C14")],
                            separation_a=2.88), st, maps, mean_b=30.0)
    assert g["state"] != "actionable", g["reason"]


# ------------------------------------------------------------------ accurate

def test_a_disordered_weak_atom_is_accurate_not_actionable():
    st = _structure([("B", 360, "LEU", "O", 0.0, 49.6),
                     ("B", 361, "GLN", "O", 2.0, 95.0)])
    maps = _maps({0.0: (2.01, -0.46), 2.0: (0.42, -0.81)})
    g = fe.decide_flag(dict(kind="clash", atoms_at=[("B", 360, "O"), ("B", 361, "O")],
                            separation_a=2.08), st, maps, mean_b=38.8)
    assert g["state"] == "accurate", g["reason"]
    assert g["weakest_atom"] == "O" and g["weakest_atom_b"] == pytest.approx(95.0)


def test_the_disorder_test_uses_the_WEAK_ATOM_not_the_group_mean():
    """Negative control. The disorder bar applies to the weak atom's own B.

    Averaging a weak atom at B 95 with an ordered one at B 50 gives 72,
    which falls under a bar of 77.6, so a rule on the group mean would
    report a disordered residue as a defect. The question is whether the
    atom the map does not hold is disordered, so that atom's own B is what
    the bar applies to.
    """
    st = _structure([("B", 360, "LEU", "O", 0.0, 49.6),
                     ("B", 361, "GLN", "O", 2.0, 95.0)])
    maps = _maps({0.0: (2.01, -0.46), 2.0: (0.42, -0.81)})
    g = fe.decide_flag(dict(kind="clash", atoms_at=[("B", 360, "O"), ("B", 361, "O")],
                            separation_a=2.08), st, maps, mean_b=38.8)
    group = g["group_mean_b"]
    bar = fe.DISORDER_B_MULTIPLE * 38.8
    assert group < bar, "the fixture must have a group mean UNDER the bar"
    assert g["weakest_atom_b"] > bar, "and a weak atom OVER it"
    assert g["state"] == "accurate", (
        "decided on the group mean, which is the defect this guards")


# --------------------------------------------------------------- unsupported

def test_an_unresolvable_contact_between_supported_atoms_is_unsupported():
    """The separation is below the resolution, so the branch applies."""
    st = _structure([("A", 64, "SER", "OG", 0.0, 48.5),
                     ("A", 401, "LIG", "O26", 1.80, 55.5)])
    maps = _maps({0.0: (2.19, 0.09), 1.80: (2.20, 1.78)}, resolution=1.95)
    g = fe.decide_flag(dict(kind="clash", atoms_at=[("A", 64, "OG"), ("A", 401, "O26")],
                            separation_a=1.80), st, maps, mean_b=38.8)
    assert g["state"] == "unsupported", g["reason"]
    assert "merge into one density feature" in g["reason"]


def test_a_contact_WIDER_than_the_resolution_does_not_get_that_reason():
    """Negative control. The merge argument needs a separation below the
    resolution.

    A contact of 2.05 A in 1.95 A data is wider than the resolution, so
    the merge argument does not apply to it. The contact still reaches
    `unsupported`, on the grounds that every atom is supported and no
    difference density contradicts the model, and the reason does not
    cite the merge.
    """
    st = _structure([("A", 64, "SER", "OG", 0.0, 48.5),
                     ("A", 401, "LIG", "O26", 2.05, 55.5)])
    maps = _maps({0.0: (2.19, 0.09), 2.05: (2.20, 1.78)}, resolution=1.95)
    g = fe.decide_flag(dict(kind="clash", atoms_at=[("A", 64, "OG"), ("A", 401, "O26")],
                            separation_a=2.05), st, maps, mean_b=38.8)
    assert g["state"] == "unsupported", g["reason"]
    assert "merge into one density feature" not in g["reason"]


def test_the_unresolvable_branch_does_not_apply_to_a_BOND():
    """Negative control. Every covalent bond is shorter than the resolution.

    Applying the branch to a bond would make it unresolvable by
    construction and would say nothing about the bond, so the branch is
    limited to non-bonded contacts.
    """
    st = _structure([("C", 2, "PO4", "P", 0.0, 85.8),
                     ("C", 2, "PO4", "O1", 1.56, 77.5)])
    maps = _maps({0.0: (2.59, -1.17), 1.56: (1.20, 0.06)}, resolution=1.95)
    g = fe.decide_flag(dict(kind="bond", atoms_at=[("C", 2, "P"), ("C", 2, "O1")],
                            separation_a=1.56), st, maps, mean_b=38.8)
    assert "merge into one density feature" not in g["reason"], (
        "the unresolvable branch fired on a bond")


# -------------------------------------------------------------- not_assessed

def test_a_contact_missing_one_atom_is_not_assessed():
    st = _structure([("B", 325, "TYR", "CD1", 0.0, 30.0)])
    maps = _maps({0.0: (2.86, 0.68)})
    g = fe.decide_flag(dict(kind="clash",
                            atoms_at=[("B", 316, "HG22"), ("B", 325, "CD1")],
                            separation_a=2.16), st, maps, mean_b=38.8)
    assert g["state"] == "not_assessed", g["reason"]
    assert "cannot be decided from the one atom" in g["reason"]


def test_no_map_is_not_assessed_and_says_it_is_not_a_pass():
    st = _structure([("A", 1, "LIG", "C08", 0.0, 40.0)])
    g = fe.decide_flag(dict(kind="clash", atoms_at=[("A", 1, "C08")]), st, None)
    assert g["state"] == "not_assessed"
    assert "not a pass" in g["reason"]


def test_a_flag_naming_no_atom_is_not_assessed():
    st = _structure([("A", 1, "LIG", "C08", 0.0, 40.0)])
    g = fe.decide_flag(dict(kind="clash", atoms_at=[]), st, _maps({0.0: (1.0, 0.0)}))
    assert g["state"] == "not_assessed"


# ---------------------------------------------------- the arithmetic is raw

def test_the_comparison_uses_raw_values_not_rounded_ones():
    """A decision does not turn on the second decimal of a printed figure."""
    st = _structure([("A", 1, "LIG", "C1", 0.0, 40.0)])
    # 0.599 rounds to 0.6, which is not below WEAK. The raw 0.599 is.
    maps = _maps({0.0: (WEAK - 0.001, 0.0)})
    g = fe.decide_flag(dict(kind="bond", atoms_at=[("A", 1, "C1")]),
                       st, maps, mean_b=38.8)
    assert g["state"] == "actionable", (
        "the raw value is below WEAK; a rounded comparison would miss it")
    assert g["evidence"][0]["map_2fofc_sigma"] == pytest.approx(round(WEAK - 0.001, 2))


# ----------------------------------------------------- the addition check

def test_a_component_with_a_weak_atom_is_partially_unsupported():
    st = _structure([("B", 401, "GOL", "O1", 0.0, 49.8),
                     ("B", 401, "GOL", "O3", 2.0, 70.2)])
    maps = _maps({0.0: (1.48, -0.18), 2.0: (0.33, -1.84)})
    a = fe.assess_additions(st, maps, mean_b=23.8)
    comp = [c for c in a["components"] if c["comp"] == "GOL"][0]
    assert comp["state"] == "partially_unsupported"
    assert comp["atoms_below_weak"] == ["O3"]


def test_a_weakly_ordered_component_is_NOT_called_spurious():
    """Negative control. Weakly ordered is not spurious.

    A check that recommended removing everything with a high B would strip
    correct models, so a component with density present and a high B is
    reported as supported.
    """
    st = _structure([("C", 2, "PO4", "P", 0.0, 85.8),
                     ("C", 2, "PO4", "O1", 1.56, 77.5)])
    maps = _maps({0.0: (2.59, -1.17), 1.56: (1.20, 0.06)})
    a = fe.assess_additions(st, maps, mean_b=38.8)
    comp = [c for c in a["components"] if c["comp"] == "PO4"][0]
    assert comp["state"] == "supported", (
        "a high B with density present is a real group loosely held")
    assert comp["b_ratio"] > 2.0, "the fixture must have a high B ratio"


def test_waters_are_left_to_the_water_triage_with_NO_option_to_override():
    """Waters are not assessed here, and no argument enables it.

    The absolute threshold this check uses is a rule the water module does
    not apply to waters. A fixed EDIAm bar, measured over 26 entries and
    8,980 waters, removed a median 22 per cent and fired hardest on the
    best data. This check therefore offers no second rule for waters. A
    water is counted as not assessed, so that the number skipped is
    visible beside the number judged.
    """
    st = _structure([("D", 341, "HOH", "O", 0.0, 60.0)])
    maps = _maps({0.0: (0.2, -1.0)})
    a = fe.assess_additions(st, maps, mean_b=38.8)
    assert a["n_assessed"] == 0
    assert a["n_not_assessed"] == 1, "the water was dropped, not counted"
    assert "refine.waters.triage" in a["not_assessed"][0]["reason"]
    with pytest.raises(TypeError):
        fe.assess_additions(st, maps, mean_b=38.8, include_waters=True)


def test_no_map_assesses_nothing_and_says_so():
    st = _structure([("B", 401, "GOL", "O1", 0.0, 49.8)])
    a = fe.assess_additions(st, None)
    assert a["verdict"] == "not_assessed"
    assert "not a pass" in a["reason"]
    assert a["n_assessed"] == 0


def test_a_model_with_no_additions_says_nothing_to_assess():
    """On an empty input: SILENT. No additions is not a finding."""
    st = _structure([("A", 1, "ALA", "CA", 0.0, 30.0)])
    a = fe.assess_additions(st, _maps({0.0: (2.0, 0.0)}), mean_b=30.0)
    assert a["verdict"] == "nothing_to_assess"
    assert a["n_assessed"] == 0
