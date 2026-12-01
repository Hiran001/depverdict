# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Explanations that more than one surface has to give, held in one place.

An explanation that several outputs give has to read the same in each, so
the sentence is defined once here and each module that serves it imports it.
`tests/test_guidance_claims.py` asserts that the three ligand modules
reference `PARTIAL_LIGAND_IDENTITY`, that the ligand density recommendation
carries it for a partially observed ligand and omits it for a fully
supported one, and that none of the three texts makes a claim the test
forbids.

These are explanations, not verdicts. Nothing here decides anything.
"""
from __future__ import annotations

# What missing coordinates do and do not assert.
#
# wwPDB, Processing Procedures and Policies, "Portions of ligands that are
# missing": a partially observed ligand keeps the code of the fully defined
# component. Unmodelled atoms record what the density showed. They are not by
# themselves a statement that a different chemical species was in the drop.
PARTIAL_LIGAND_IDENTITY = (
    "Missing coordinates do not by themselves make this a different "
    "compound. A partially observed ligand keeps the code of the fully "
    "defined component, which is the archive's rule, so unmodelled atoms "
    "record what the density showed rather than asserting a different "
    "species. Change the component code only where independent chemical "
    "evidence supports a different compound, a fragment or a degradation "
    "product established from the chemistry of the experiment rather than "
    "from the map alone. Either way, state which atoms are unmodelled and "
    "why in the deposition remarks.")

# What an R factor establishes.
#
# R-free is computed on reflections withheld from refinement (Brunger, 1992,
# Nature 355, 472-475), so it is not the quantity being minimised and it is
# not guaranteed to move in either direction when parameters are added.
R_FACTOR_LIMITS = (
    "R-work is the fitted objective, so added parameters can lower it "
    "without the model being closer to the truth. R-free is computed on "
    "reflections withheld from refinement, so it can move either way: a "
    "rise is consistent with overfitting and does not on its own identify "
    "it, and a fall is consistent with a real improvement and does not on "
    "its own establish one. Keep the free set intact across every cycle, "
    "and read a global statistic together with the local evidence at the "
    "atoms that changed.")

# What a fit statistic does when atoms or occupancy change. Both effects
# are properties of the arithmetic rather than claims about a model.
FIT_STATISTIC_LIMITS = (
    "Deleting ligand atoms raises the correlation of the atoms that remain, "
    "because the deleted ones no longer contribute to it. Lowering "
    "occupancy scales the calculated density at the atom and can improve a "
    "fit statistic whether or not the lower occupancy is right. Neither "
    "movement is evidence about the model, so no change is recommended here "
    "on the strength of one.")
