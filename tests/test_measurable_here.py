# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The state record states what this machine could and could not measure.

On nothing: where the statement cannot be built, the record says so as
NOT MEASURED rather than omitting it.
"""
from __future__ import annotations

import pathlib

from depverdict.orchestrate import state

HERE = pathlib.Path(__file__).resolve().parent
SYNTH = HERE / "synthetic" / "synthetic.cif"


def test_the_record_states_its_coverage():
    rec = state.state_brief(str(SYNTH), recalculate=False)
    m = rec["measurable_here"]
    assert set(m) >= {"can", "cannot", "not_wired", "preconditions"}
    assert m["preconditions"]["model"] is True
    assert m["preconditions"]["map_coefficients"] is False
    names = [x["measurement"] for x in m["cannot"]]
    assert "density-fitness" in names, names
