# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Diagnosis: deciding whether a flagged outlier should be acted on.

This layer answers a different question from the checks in `depverdict.checks`.
Those ask whether the deposition paperwork is consistent. These ask whether a
geometric outlier is a modelling error worth fixing, or a real feature of the
structure that refinement will keep re-flagging.

It proposes and explains. It does not modify the model it is given: a
diagnosis that needs an altered model writes a copy.
"""
