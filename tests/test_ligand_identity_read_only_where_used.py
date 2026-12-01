# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""`--ligand-identity` is read by --identify and --end-to-end and refused by
every other action, as `--ligand-name` is, so a stated identity given to
the decision loop (`--improve`) is refused before anything runs rather than
accepted and unused. The end-to-end chain still receives it.

The loop and the chain are stubs that record their call; the model is the
synthetic fixture and nothing is written.
"""
from __future__ import annotations

import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"
MTZ = ROOT / "tests" / "synthetic" / "synthetic.mtz"


def test_the_decision_loop_refuses_a_stated_identity(tmp_path, monkeypatch,
                                                      capsys):
    from depverdict import cli
    from depverdict.orchestrate import driver
    called = []
    monkeypatch.setattr(driver, "run",
                        lambda *a, **k: called.append((a, k)) or {})
    rc = cli.main([str(SYNTH), "--improve", "--sf", str(MTZ),
                   "--ligand-identity", "A/10=ATP",
                   "--out-dir", str(tmp_path / "run")])
    err = capsys.readouterr().err
    assert rc == 2, (rc, err)
    assert "--ligand-identity is read by --identify and --end-to-end" in \
        err, err
    assert called == [], "the loop ran with the identity unused"
    assert not (tmp_path / "run").exists()


def test_the_end_to_end_chain_still_receives_it(tmp_path, monkeypatch,
                                                capsys):
    from depverdict import cli
    from depverdict import endtoend
    got = {}

    def chain(*a, **k):
        got.update(k)
        raise endtoend.ChainRefused("stopped by the test")
    monkeypatch.setattr(endtoend, "chain", chain)
    rc = cli.main([str(SYNTH), "--end-to-end", "--sf", str(MTZ),
                   "--ligand-identity", "A/10=ATP",
                   "--out-dir", str(tmp_path / "run")])
    err = capsys.readouterr().err
    assert got.get("ligand_identity") == {"A/10": "ATP"}, (got, err)
    assert "stopped by the test" in err and rc == 1, (rc, err)
