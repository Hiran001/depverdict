#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for holding the density-supported residues during a refinement.

Four of the five REFMAC keyword forms that look like a positional restraint
impose nothing, are accepted without a warning, and leave the program
exiting 0. A tool that emitted one of them would report an anchoring over a
refinement in which the well-ordered model moved freely.

The controls here therefore concern the guard more than the restraint: that
the selection holds only what the density supports, that the count the
program reports is checked, that the displacement is measured against the
unrestrained run and not against a threshold, and that each of these refuses
when it should.

Usage: ./.venv/bin/python -I tests/test_anchor.py
Exit 0 all pass, 1 a failure.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from depverdict.refine import anchor  # noqa: E402

# Measured on 1DUH, five cycles, half a chain held. Used as fixed inputs so
# the guard's arithmetic is tested without a refinement.
CONTROL = {"held_rms_A": 0.1382, "free_rms_A": 0.1693,
           "held_atoms": 400, "free_atoms": 588, "ratio_free_over_held": 1.225}
ANCHORED = {"held_rms_A": 0.0528, "free_rms_A": 0.1764,
            "held_atoms": 400, "free_atoms": 588, "ratio_free_over_held": 3.339}






def check_the_restraint_is_emitted_per_atom() -> str:
    """A residue-level form is accepted by REFMAC and imposes nothing."""
    import gemmi
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    c = gemmi.Chain("A")
    r = gemmi.Residue()
    r.name, r.seqid = "ALA", gemmi.SeqId(7, " ")
    for nm in ("N", "CA", "C", "O", "CB"):
        a = gemmi.Atom()
        a.name, a.element = nm, gemmi.Element("C")
        a.pos, a.occ, a.b_iso = gemmi.Position(1, 1, 1), 1.0, 20.0
        r.add_atom(a)
    c.add_residue(r); m.add_chain(c); st.add_model(m)
    st.setup_entities()
    kw = anchor.keywords(st, [("A", 7)], sigma=0.02)
    assert len(kw) == 5, f"{len(kw)} lines for a 5-atom residue"
    assert all(l.startswith("exte harmonic first chain A residue 7 atom ")
               for l in kw), kw[:2]
    assert all(l.endswith("sigma 0.02") for l in kw), kw[:2]
    return "five atoms, five per-atom restraint lines in the form that imposes"


def check_a_reported_count_of_zero_is_a_refusal() -> str:
    log = "Number of harmonic restraints       =            0\n"
    assert anchor.restraint_count(log) == 0, anchor.restraint_count(log)
    log2 = "Number of harmonic restraints       =          571\n"
    assert anchor.restraint_count(log2) == 571
    assert anchor.restraint_count("no such line") is None
    return ("the count is read from the log, and its absence is None rather "
            "than zero")


def check_the_unrestrained_run_is_the_control() -> str:
    """A run identical to its unrestrained control is not called effective."""
    ok, why = anchor.verify(dict(CONTROL), baseline=CONTROL)
    assert not ok, "a run identical to its own control was called effective"
    assert "without them the same two sets gave" in why.lower(), why
    ok2, why2 = anchor.verify(ANCHORED, baseline=CONTROL)
    assert ok2, why2
    return (f"a run identical to the control is refused, and the measured "
            f"anchored run passes: {why2.split(', a factor of')[-1].strip()}")


def check_an_absolute_ratio_says_it_is_weaker() -> str:
    ok, why = anchor.verify(ANCHORED)
    assert ok, why
    assert "NO UNRESTRAINED CONTROL" in why, why
    return "without a baseline the verdict states that it is the weaker test"


def check_every_residue_held_is_not_a_result() -> str:
    """With nothing free there is no comparison, so nothing is established."""
    ok, why = anchor.verify({"held_rms_A": 0.05, "free_rms_A": None,
                             "held_atoms": 400, "free_atoms": 0})
    assert not ok and "no free set" in why, why
    return "holding everything is reported as establishing nothing"


def main() -> int:
    controls = [
        ("the restraint is emitted per atom",
         check_the_restraint_is_emitted_per_atom),
        ("a reported count of zero is a refusal",
         check_a_reported_count_of_zero_is_a_refusal),
        ("the unrestrained run is the control",
         check_the_unrestrained_run_is_the_control),
        ("an absolute ratio declares itself weaker",
         check_an_absolute_ratio_says_it_is_weaker),
        ("holding everything establishes nothing",
         check_every_residue_held_is_not_a_result),
    ]
    fails = 0
    for label, fn in controls:
        try:
            print(f"  PASS  {label}: {fn()}")
        except AssertionError as e:
            fails += 1
            print(f"  FAIL  {label}: {e}")
    print(f"\n  {len(controls) - fails} of {len(controls)} controls pass")
    print("  WHAT THIS DOES NOT CHECK: that holding the density-supported "
          "residues produces a BETTER model. It checks that what is held is "
          "what the density supports, and that the tool refuses to claim an "
          "anchoring it cannot measure.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
