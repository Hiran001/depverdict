# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The registered R-free policy states the interval the driver computes.

`register()` writes `cycle.CRITERIA` into every run's
`cycle_registration.json`, which is the record of what was decided before
any cycle ran. `driver.iterate` computes an R-free interval for every
cycle from that cycle's own free set (`paired.free_set_interval`), so the
registration names that source and does not state that R-free is
undecided in every run.

Read from the file `register()` writes, so the control checks the
artefact a reader of a run directory sees.

Not established: that the interval is right. `tests/test_paired_refinement.py`
and `tests/test_depositor_protocol_and_rfree_bar.py` cover its
computation and its call site.
"""
from __future__ import annotations

import json

from depverdict.refine import cycle


def test_the_registration_names_the_interval_the_driver_computes(tmp_path):
    cycle.register(str(tmp_path), model="m.cif", mtz="d.mtz")
    reg = json.loads((tmp_path / "cycle_registration.json").read_text())
    policy = reg["criteria"]["r_free_policy"]
    assert "free_set_interval" in policy, policy
    assert "UNDECIDED in every run" not in policy, policy
    assert "NOTHING IN THIS PACKAGE COMPUTES" not in policy, policy
    accept = reg["criteria"]["accept_a_cycle_when"]["r_free"]
    assert "free_set_interval" in accept, accept


def test_no_measure_row_says_r_free_is_undecided_in_every_run():
    for m in cycle.MEASURES:
        text = " ".join(m.get("checked_after_for_operations") or ())
        assert "UNDECIDED in every run" not in text, m["key"]
        assert "only where a caller supplies" not in text, m["key"]


def test_the_module_does_not_say_nothing_computes_the_interval():
    doc = " ".join((cycle.__doc__ or "").split())
    assert "nothing here computes" not in doc, doc[:400]
    assert "free_set_interval" in doc
