# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Validation programs run against a model, and the gates built on them.

The package's coordinate writers decide whether to move atoms from their
own measurements: a restraint against its library ideal, a density value
at a new position, a contact distance. Those decide what an operation
claims. They do not decide what the archive will say about the model that
comes out, and the two can disagree: on one structure, a run that
improved every quantity it selected on raised the clashscore by 1.84
and the rotamer outliers by 0.82 percentage points.

What is here runs the standard programs locally, on the model about to
be written, and compares them against the same programs on the model it
came from. It is an independent instrument: nothing in it takes part in
selecting the operation.
"""
from . import molprobity                                     # noqa: F401

__all__ = ["molprobity"]
