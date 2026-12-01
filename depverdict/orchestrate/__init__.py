# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The orchestration surface: what an agent driving this package reads.

The package supplies measurements, operations and gates. What decides the
next step is a language model, not a decision tree, so the surface it reads
is built to be complete enough to decide from and explicit enough that an
absence cannot be mistaken for a good number.

`state` answers "what is the state of this structure right now", for one
model, and every field it returns carries its own provenance and its own
failure.

Submodules are imported by their own callers rather than here, so that a
module added to this package later cannot break an import of one that is
already in use.
"""
