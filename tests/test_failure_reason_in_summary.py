# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A run that carried on past a failed operation says why it failed.

The record lists each failed operation with the first line of its
exception; the execution summary a reader meets first carries that reason
too, not only the exception's type.
"""
from __future__ import annotations

from depverdict import endtoend


def test_the_summary_states_the_reason():
    loop = {"ran": True, "stop_reason": "routes_exhausted",
            "cycles_run": 4, "cycles_accepted": 1, "model_changed": True,
            "operations_failed": [{
                "iteration": 1, "operation_id": "refine.refmac", "where": "",
                "raised": "TLSRepairRefused",
                "reason": "the _atom_site loop and the parsed atom list are "
                          "not in the same order"}]}
    got = endtoend.loop_status(loop)
    assert got["execution"] == "completed_with_failures", got
    assert "TLSRepairRefused" in got["execution_why"], got
    assert "not in the same order" in got["execution_why"], got
