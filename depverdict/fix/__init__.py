# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Repairs that write a corrected copy of a deposition file.

Every repair here writes into a caller-chosen directory outside the input
tree, asserts what it did not change, and returns a record naming the
evidence it acted on. A repair that cannot establish that evidence raises
rather than writing a file, because a corrected model whose justification
is absent is indistinguishable from a guess. Where the caller takes the
decision instead, with `accept_undecided=True`, the record says so.
"""
