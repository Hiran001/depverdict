# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The chain's joins, exercised through `endtoend.chain` itself.

The properties asserted here are joins between parts and not properties
of one part: which model the second request is given, whether the chain
reads the fields the loop and the checker return, and what it reports
when a step did not happen. Arms that cover each part alone do not
exercise them, because a join runs only when the pieces run together.

These arms call `endtoend.chain` and replace its three boundaries with
fixed results: the transfer to the wwPDB validation service, which must
not run in a test, the deposition check (`run_mod.run`) and the
correction loop (`orchestrate.driver.run`). What the chain does with
those results, the digest binding and the comparison are the shipped
code.

Not established: that a live run succeeds. The service is replaced, so
nothing here shows that the archive accepts the files or that its
report parses, and the fixed results stand in for the checker and the
loop without showing that those return the same fields. Established:
the chain binds the model it judged, gives the edited model to the
second request, transfers nothing for a model carrying a BLOCKER, and
refuses rather than reporting a verdict about the wrong model.

On nothing: NOT APPLICABLE does not arise. Every arm builds its input.
"""

from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from depverdict import endtoend as E                        # noqa: E402
from depverdict import fetch_report as FR                   # noqa: E402

REPORT_XML = """<?xml version="1.0" ?>
<wwPDB-validation-information>
  <Entry pdbid="test" PDB-resolution="{res}" clashscore="{clash}"
         percent-rota-outliers="{rota}" percent-RSRZ-outliers="{rsrz}"
         percent-rama-outliers="0.00" DCC_R="{r}" DCC_Rfree="{rfree}"
         DataCompleteness="99.0" WilsonBestimate="35.000"/>
</wwPDB-validation-information>
"""


class _Stub:
    """Stand in for the transfer, and record what it was handed.

    The recorded bytes show which model each request was given, which
    the returned report alone does not.
    """

    def __init__(self, reports):
        self.reports = list(reports)
        self.models_sent = []
        self.calls = 0

    def __call__(self, model, out_dir, structure_factors="", maps="",
                 timeout=900, **kw):
        assert kw.get(FR.CONSENT_ARG) is True, (
            "the chain called the transfer without declaring consent")
        self.calls += 1
        self.models_sent.append(pathlib.Path(model).read_bytes())
        od = pathlib.Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        if not self.reports:
            raise FR.FetchUnavailable("the stub has no report left to give")
        xml = od / "report.xml"
        xml.write_text(self.reports.pop(0))
        return {"report_xml": str(xml), "report_pdf": None,
                "sent": {"model": str(model), "file_count": 1},
                "program": "stub", "how": "stub", "returncode": 0,
                "phenix_version": None, "consent": True, "note": "stub"}


def _fixture(d: pathlib.Path):
    """A model and a loop result, built here rather than read from disk."""
    model = d / "in.cif"
    model.write_text("data_in\n_entry.id IN\n")
    changed = d / "out.cif"
    changed.write_text("data_out\n_entry.id OUT\n#  edited\n")
    return model, changed


def _patch(monkeyish, stub, loop_result, check_result):
    """Replace the three boundaries and leave the chain as shipped."""
    saved = (FR.fetch, E.run_mod.run)
    FR.fetch = stub
    E.run_mod.run = lambda *a, **k: check_result
    import depverdict.orchestrate.driver as D
    saved_drv = D.run
    D.run = lambda *a, **k: loop_result
    monkeyish.append((saved, saved_drv))


def _unpatch(monkeyish):
    (fetch, run), drv = monkeyish.pop()
    FR.fetch = fetch
    E.run_mod.run = run
    import depverdict.orchestrate.driver as D
    D.run = drv


CLEAN_CHECK = {"findings": [], "counts": {}, "inputs_intact": True,
               "model": "in.cif", "structure_factors": "", "notes": [],
               "integrity": {"intact": True}}


def test_an_accepted_edit_sends_the_EDITED_model_second() -> None:
    """The second request is given the edited model's bytes."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        model, changed = _fixture(d)
        stub = _Stub([REPORT_XML.format(res="1.80", clash="5.00",
                                        rota="2.00", rsrz="9.00",
                                        r="0.2000", rfree="0.2500"),
                      REPORT_XML.format(res="1.80", clash="3.00",
                                        rota="1.00", rsrz="7.00",
                                        r="0.1900", rfree="0.2400")])
        loop = {"stop_reason": "converged", "stop_detail": "",
                "cycles_run": 1, "cycles_accepted": 1,
                "model_changed": True, "model_out": str(changed)}
        saved = []
        _patch(saved, stub, loop, CLEAN_CHECK)
        try:
            out = E.chain(str(model), str(d / "run"),
                          structure_factors=str(d / "sf.cif"),
                          **{FR.CONSENT_ARG: True})
        finally:
            _unpatch(saved)

        assert stub.calls == 2, stub.calls
        assert stub.models_sent[0] == model.read_bytes()
        assert stub.models_sent[1] == changed.read_bytes(), (
            "the SECOND request was handed the input model again")
        assert out["verdict"] == E.IMPROVED, out["verdict"]
        assert out["model_in_digest"] != out["model_out_digest"]
    print("  ok   an accepted edit sends the EDITED model to the second "
          "request, and the verdict is IMPROVED")


def test_a_promoted_model_equal_to_the_input_is_refused() -> None:
    """The digest binding fires when the field resolves wrongly."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        model, _ = _fixture(d)
        twin = d / "twin.cif"
        shutil.copyfile(model, twin)
        stub = _Stub([REPORT_XML.format(res="1.80", clash="5.00",
                                        rota="2.00", rsrz="9.00",
                                        r="0.2000", rfree="0.2500")])
        loop = {"stop_reason": "converged", "cycles_run": 1,
                "cycles_accepted": 1, "model_changed": True,
                "model_out": str(twin)}
        saved = []
        _patch(saved, stub, loop, CLEAN_CHECK)
        try:
            out = E.chain(str(model), str(d / "run"),
                          structure_factors=str(d / "sf.cif"),
                          **{FR.CONSENT_ARG: True})
        finally:
            _unpatch(saved)
        assert out["verdict"] == E.NOT_JUDGED, out["verdict"]
        assert stub.calls == 1, (
            f"a second report was requested for a model identical to the "
            f"input ({stub.calls} calls)")
        assert "byte-identical" in out["why"]
    print("  ok   a promoted model identical to the input is refused, and "
          "no second report is requested")


def test_a_blocker_stops_before_any_edit() -> None:
    """A BLOCKER halts the chain before any edit or transfer."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        model, _ = _fixture(d)
        stub = _Stub([REPORT_XML.format(res="1.80", clash="5.00",
                                        rota="2.00", rsrz="9.00",
                                        r="0.2000", rfree="0.2500")])
        blocked = dict(CLEAN_CHECK)
        blocked["counts"] = {"BLOCKER": 1, "UNCHECKED": 10}
        blocked["findings"] = [{"name": "x", "severity": "BLOCKER"}]
        saved = []
        _patch(saved, stub, blocked, blocked)
        try:
            out = E.chain(str(model), str(d / "run"),
                          structure_factors=str(d / "sf.cif"),
                          **{FR.CONSENT_ARG: True})
        finally:
            _unpatch(saved)
        assert out["verdict"] == E.BLOCKED, out["verdict"]
        assert out["deposition_check"]["blockers"] == 1, (
            out["deposition_check"])
        assert out["deposition_check"]["unchecked"] == 10, (
            "the UNCHECKED count was lost")
        # The file verdict as well as the counts. A key that
        # report.verdict() does not return would read as None here, so
        # the verdict is asserted to be a non-empty string.
        fv = out["deposition_check"]["verdict"]
        assert fv is not None, (
            "the chain recorded a null file verdict, so it is reading a "
            "key report.verdict() does not return")
        assert isinstance(fv, str) and fv, fv
        assert out["deposition_check"]["ready"] is False, (
            "a file carrying a BLOCKER must not report ready")
        # Zero transfers. The local checks run before the baseline
        # request, so a model carrying a BLOCKER is not sent to the
        # wwPDB validation service at all. One transfer here would be
        # a depositor's unreleased coordinates leaving the machine for
        # a comparison that never happens.
        assert stub.calls == 0, (
            f"a blocked model was transferred before the check that "
            f"stopped the chain ({stub.calls} call(s))")
        assert out["fetches_performed"] == 0, out["fetches_performed"]
    print("  ok   a BLOCKER stops the chain with its counts intact, and "
          "nothing was transferred at all")


def test_a_failed_second_fetch_is_not_judged() -> None:
    """An edited model whose result was never judged must say so."""
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        model, changed = _fixture(d)
        stub = _Stub([REPORT_XML.format(res="1.80", clash="5.00",
                                        rota="2.00", rsrz="9.00",
                                        r="0.2000", rfree="0.2500")])
        loop = {"stop_reason": "converged", "cycles_run": 1,
                "cycles_accepted": 1, "model_changed": True,
                "model_out": str(changed)}
        saved = []
        _patch(saved, stub, loop, CLEAN_CHECK)
        try:
            out = E.chain(str(model), str(d / "run"),
                          structure_factors=str(d / "sf.cif"),
                          **{FR.CONSENT_ARG: True})
        finally:
            _unpatch(saved)
        assert out["verdict"] == E.NOT_JUDGED, out["verdict"]
        assert "must not be deposited" in out["why"], out["why"]
    print("  ok   a changed model whose second report failed is "
          "NOT_JUDGED, and the text says not to deposit it")


def test_an_unchanged_model_requests_no_second_report() -> None:
    """A loop that changed nothing has nothing for the archive to judge.

    The stop reason is `converged`, a stop condition the loop reaches
    on its own. A caller-imposed stop is not an evidenced abstention
    and is not reported as a completed run with no change, so that a
    failure cannot enter a tally as one. That case has its own arm in
    tests/test_outcome_is_not_one_word.py.
    """
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        model, _ = _fixture(d)
        stub = _Stub([REPORT_XML.format(res="1.80", clash="5.00",
                                        rota="2.00", rsrz="9.00",
                                        r="0.2000", rfree="0.2500")])
        loop = {"stop_reason": "converged", "cycles_run": 1,
                "cycles_accepted": 0, "model_changed": False,
                "model_out": str(model)}
        saved = []
        _patch(saved, stub, loop, CLEAN_CHECK)
        try:
            out = E.chain(str(model), str(d / "run"),
                          structure_factors=str(d / "sf.cif"),
                          **{FR.CONSENT_ARG: True})
        finally:
            _unpatch(saved)
        assert out["verdict"] == E.UNCHANGED, out["verdict"]
        assert stub.calls == 1, stub.calls
        assert out["fetches_performed"] == 1
        # One cycle ran and none was kept, so the reason says that.
        # "None was attempted" is said only of a run in which no cycle
        # ran (`endtoend._unchanged_why`).
        assert "none was attempted" not in out["why"], out["why"]
        assert "1 cycle(s) ran and none was kept" in out["why"], out["why"]
        assert out["execution"] == "completed", out["execution"]
        assert out["exit"] == 0, out["exit"]
    print("  ok   an unchanged model requests one report and claims no "
          "improvement")


def test_the_fetch_bound_holds_on_every_path() -> None:
    """No path may exceed two transfers."""
    assert E.MAX_ARCHIVE_FETCHES == 2
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "depverdict" / "endtoend.py").read_text()
    assert 'assert out["fetches_performed"] <= MAX_ARCHIVE_FETCHES' in src, (
        "the bound is not asserted at the end of the run")
    assert src.count("fetch_report.fetch(") == 2, (
        f"there are {src.count('fetch_report.fetch(')} transfer call "
        f"sites; two is the design and a third would let the archive "
        f"become the selector")
    print("  ok   two transfer call sites, and the bound is asserted at "
          "the end of the run")


if __name__ == "__main__":
    test_an_accepted_edit_sends_the_EDITED_model_second()
    test_a_promoted_model_equal_to_the_input_is_refused()
    test_a_blocker_stops_before_any_edit()
    test_a_failed_second_fetch_is_not_judged()
    test_an_unchanged_model_requests_no_second_report()
    test_the_fetch_bound_holds_on_every_path()
    print("all arms pass: the chain's joins hold with its three "
          "boundaries replaced")
