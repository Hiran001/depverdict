# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Nothing is sent before the checks that can stop the chain.

`chain()` runs the deposition check, and establishes that structure
factors were supplied, before it fetches a baseline validation report.
A model carrying a blocker, or a package with no structure factors, is
therefore not transferred to the wwPDB validation service by a run
that stops without editing anything, and neither of the two permitted
fetches is spent on a comparison that cannot happen.

Consent is the literal `True`. `bool("no")`, `bool("false")` and
`bool("0")` are all true in Python, so a truthiness test would let a
configuration-driven caller that passes the string "false" authorise a
transfer of unpublished data. Every value other than `True` is refused.

ON NOTHING: these arms construct their own inputs, so there is no
empty case. A model the checker cannot read is covered too, because an
unreadable model must not be sent either.

Not assessed: whether a permitted transfer is correct. The controls
establish that a run which stops locally performs none.
"""

from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from depverdict import endtoend as e           # noqa: E402
from depverdict import fetch_report as fr      # noqa: E402


def _spy():
    """Record every call to `fetch` and never perform one."""
    sent = []

    def spy(model, out_dir, **kw):
        sent.append(model)
        raise AssertionError(
            "a transfer was attempted; this arm exists to prove none is")
    return sent, spy


def _model(tmp: pathlib.Path, body: str) -> str:
    p = tmp / "in.cif"
    p.write_text(body)
    return str(p)


def test_a_blocked_model_is_never_sent() -> None:
    sent, spy = _spy()
    orig = fr.fetch
    e.fetch_report.fetch = spy
    try:
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            m = _model(tmp, "data_x\n_atom_site.id 1\n")
            out = e.chain(m, str(tmp / "out"),
                          **{fr.CONSENT_ARG: True})
    finally:
        e.fetch_report.fetch = orig
    assert sent == [], f"a blocked model was transferred: {sent}"
    assert out.get("fetches_performed") == 0, out.get("fetches_performed")
    assert out.get("verdict") in (e.BLOCKED, e.NOT_JUDGED,
                                  e.NOT_RUN_NO_DATA), out.get("verdict")
    assert out.get("exit") is not None, "the four fields were not attached"
    print(f"  ok   a {out['verdict']} run transferred nothing, "
          f"fetches {out['fetches_performed']}")


def test_no_structure_factors_means_no_transfer() -> None:
    """The loop cannot judge anything, so nothing is sent either."""
    sent, spy = _spy()
    orig = fr.fetch
    e.fetch_report.fetch = spy
    try:
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            m = _model(tmp, "data_x\n_atom_site.id 1\n")
            out = e.chain(m, str(tmp / "out"), structure_factors="",
                          **{fr.CONSENT_ARG: True})
    finally:
        e.fetch_report.fetch = orig
    assert sent == [], f"a no-data run transferred: {sent}"
    assert out.get("fetches_performed") == 0
    print(f"  ok   a no-data run transferred nothing, "
          f"verdict {out.get('verdict')}")


def test_the_no_data_verdict_has_an_exit_status() -> None:
    assert e.NOT_RUN_NO_DATA in e.EXIT_FOR, (
        "a verdict with no exit status cannot be chained to")
    assert e.EXIT_FOR[e.NOT_RUN_NO_DATA] == 3, (
        "nothing ran, so this is incomplete rather than clean or failed")
    print(f"  ok   NOT_RUN_NO_DATA exits "
          f"{e.EXIT_FOR[e.NOT_RUN_NO_DATA]}")


def test_consent_is_the_literal_true() -> None:
    """The negative control. Every value other than the literal `True`
    is refused, the truthy ones included."""
    refused, accepted = [], []
    with tempfile.TemporaryDirectory() as td:
        for v in ("no", "false", "0", "yes", 0, 1, [1], "True"):
            try:
                fr.fetch(str(pathlib.Path(td) / "absent.cif"), td,
                         **{fr.CONSENT_ARG: v})
                accepted.append(v)
            except fr.UploadRefused:
                refused.append(v)
            except Exception:                              # noqa: BLE001
                # Past the consent gate, which is the failure here.
                accepted.append(v)
    assert accepted == [], (
        f"these were taken as consent and must not be: {accepted}")
    assert len(refused) == 8, refused
    print(f"  ok   {len(refused)} truthy near-miss value(s) all refused")


def test_consent_true_does_reach_the_work() -> None:
    """The positive control for the arm above.

    A gate that refuses everything would pass the negative arm. This
    requires the literal True to get past consent, which it shows by
    failing on the absent input instead.
    """
    with tempfile.TemporaryDirectory() as td:
        try:
            fr.fetch(str(pathlib.Path(td) / "absent.cif"), td,
                     **{fr.CONSENT_ARG: True})
        except fr.UploadRefused as exc:
            raise AssertionError(
                f"True was refused as consent, so the gate refuses "
                f"everything and the negative arm proves nothing: {exc}")
        except Exception as exc:                           # noqa: BLE001
            print(f"  ok   True passes consent and stops on the input: "
                  f"{type(exc).__name__}")
            return
    raise AssertionError("the absent input raised nothing at all")


def test_the_no_data_branch_is_reachable() -> None:
    """The NOT_RUN_NO_DATA verdict is shown to occur.

    The first two arms return BLOCKED, because a minimal synthetic model
    fails the deposition check before the data question is asked. The
    only state from which NOT_RUN_NO_DATA is reachable is a model that
    passes the check and carries no structure factors, so the check is
    stubbed clean here. This arm therefore concerns reachability and
    the transfer count, not the checker.
    """
    import depverdict.report as rep
    orig_run, orig_verdict = e.run_mod.run, rep.verdict
    orig_fetch = e.fetch_report.fetch
    sent = []
    e.run_mod.run = lambda model, sf, notes, maps=None, **k: {
        "findings": [], "counts": {}, "inputs_intact": True}
    rep.verdict = lambda c: {
        "state": "READY", "ready": True, "model_state": "ok",
        "coverage_complete": True, "checks_that_could_not_run": []}
    e.fetch_report.fetch = lambda m, o, **k: (sent.append(m), {})[1]
    try:
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            m = _model(tmp, "data_x\n_atom_site.id 1\n")
            out = e.chain(m, str(tmp / "out"), structure_factors="",
                          **{fr.CONSENT_ARG: True})
    finally:
        e.run_mod.run, rep.verdict = orig_run, orig_verdict
        e.fetch_report.fetch = orig_fetch
    assert out.get("verdict") == e.NOT_RUN_NO_DATA, out.get("verdict")
    assert out.get("exit") == 3, out.get("exit")
    assert sent == [], f"a no-data run transferred: {sent}"
    assert out.get("fetches_performed") == 0
    print(f"  ok   NOT_RUN_NO_DATA is reachable, exit "
          f"{out['exit']}, nothing sent")


if __name__ == "__main__":
    test_a_blocked_model_is_never_sent()
    test_no_structure_factors_means_no_transfer()
    test_the_no_data_verdict_has_an_exit_status()
    test_consent_is_the_literal_true()
    test_consent_true_does_reach_the_work()
    test_the_no_data_branch_is_reachable()
    print("a run that stops locally performs no transfer")
