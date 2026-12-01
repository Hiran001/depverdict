# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The experimental data a deposition rests on: reading it, and writing it.

A deposition states its data-collection statistics in the coordinate file.
Where it does not, the numbers are usually still on the depositor's disk, in
the unmerged observations and in the log the scaling program wrote. A reader
here answers from those files, and every value it returns names the file and
the line it came from.

Nothing here writes into a model. A value read from the experiment is
carried into a coordinate file by a separate operation, which records its
provenance. An operation that writes a reflection file asserts that the
observations it wrote are the observations it was given.
"""
