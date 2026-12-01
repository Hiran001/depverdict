# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A failure, an unjudged run and an abstention are different outcomes.

The chain reports each stop reason as what it is. A run whose operation
failed, a run whose proposals nothing judged, a run a caller stopped and
a run that abstained on evidence each have their own verdict and exit
status. Only the abstention is MODEL_UNCHANGED at exit 0, so a failure
cannot enter a prospective tally as a completed no-change case.

Four questions have four fields: did it run, did the coordinates change,
did anything judge it, and were reports obtained. One headline cannot
answer all four.

ON NOTHING: a loop that never ran reports `not started`, a fact about
the run and not about the model.

Not established: that each stop reason is raised when it should be. The
controls establish that each is reported as what it is.
"""

from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from depverdict import endtoend as E                        # noqa: E402
from depverdict import fetch_report as FR                   # noqa: E402

REPORT = """<?xml version="1.0" ?>
<wwPDB-validation-information>
  <Entry pdbid="t" PDB-resolution="1.80" clashscore="3.00"
         percent-rota-outliers="1.00" percent-RSRZ-outliers="5.00"
         percent-rama-outliers="0.00" DCC_R="0.2000" DCC_Rfree="0.2500"/>
</wwPDB-validation-information>
"""

CLEAN = {"findings": [], "counts": {}, "inputs_intact": True,
         "model": "in.cif", "structure_factors": "", "notes": [],
         "integrity": {"intact": True}}


class _Stub:
    def __init__(self):
        self.calls = 0

    def __call__(self, model, out_dir, **kw):
        self.calls += 1
        d = pathlib.Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        x = d / "r.xml"
        x.write_text(REPORT)
        return {"report_xml": str(x), "report_pdf": None,
                "sent": {"model": str(model), "file_count": 1},
                "program": "stub", "how": "stub", "returncode": 0,
                "phenix_version": None, "consent": True, "note": ""}


def _run(stop_reason, ran=True):
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        m = d / "in.cif"
        m.write_text("data_in\n_entry.id IN\n")
        stub = _Stub()
        saved = (FR.fetch, E.run_mod.run)
        import depverdict.orchestrate.driver as D
        saved_d = D.run
        FR.fetch = stub
        E.run_mod.run = lambda *a, **k: CLEAN
        D.run = lambda *a, **k: {
            "stop_reason": stop_reason, "cycles_run": 1,
            "cycles_accepted": 0, "model_changed": False,
            "model_out": str(m)}
        try:
            out = E.chain(str(m), str(d / "run"),
                          structure_factors=str(d / "sf.cif"),
                          **{FR.CONSENT_ARG: True})
        finally:
            FR.fetch, E.run_mod.run = saved
            D.run = saved_d
        return out, stub.calls


def test_an_operation_failure_is_not_a_no_change_run() -> None:
    """An operation failure is reported as a failed run with a non-zero
    exit, and its reason says it must not be counted as completed."""
    out, _ = _run("operation_failed")
    assert out["verdict"] == E.EXECUTION_FAILED, out["verdict"]
    assert out["execution"] == "failed", out["execution"]
    assert out["exit"] != 0, (
        "an operational failure exits 0, so a caller chaining on the "
        "exit code records it as a completed run")
    assert "must not be counted" in out["why"], out["why"]
    print(f"  ok   operation_failed gives {out['verdict']}, exit "
          f"{out['exit']}")


def test_an_unjudged_run_says_nothing_judged_it() -> None:
    out, _ = _run("not_judged")
    assert out["verdict"] == E.UNJUDGED, out["verdict"]
    assert out["adjudicated"] == "nothing judged a change", out
    assert out["exit"] != 0
    print(f"  ok   not_judged gives {out['verdict']}, exit {out['exit']}")


def test_a_caller_stop_is_not_a_verdict() -> None:
    out, _ = _run("caller_stopped")
    assert out["verdict"] == E.STOPPED, out["verdict"]
    assert out["execution"] == "stopped"
    assert out["exit"] != 0
    print(f"  ok   caller_stopped gives {out['verdict']}, exit "
          f"{out['exit']}")


def test_an_evidenced_abstention_is_a_completed_run() -> None:
    """An abstention on evidence is the outcome that counts as a
    completed no-change run."""
    for reason in ("converged", "declined_on_evidence", "rejected"):
        out, _ = _run(reason)
        assert out["verdict"] == E.UNCHANGED, (reason, out["verdict"])
        assert out["execution"] == "completed", (reason, out["execution"])
        assert out["exit"] == 0, (reason, out["exit"])
    print("  ok   converged, declined_on_evidence and rejected are "
          "completed runs at exit 0")


def test_every_registered_stop_reason_is_mapped() -> None:
    """Every registered stop reason is mapped, and an unmapped reason is
    reported as a failure and not as an abstention."""
    from depverdict.refine.cycle import CRITERIA
    reg = set(CRITERIA["stop_when"])
    missing = sorted(reg - set(E.STOP_MEANS))
    assert not missing, (
        f"these registered stop reasons are not mapped, so they would "
        f"be reported as failures by default: {missing}")
    assert E.STOP_MEANS.get("a reason nobody registered",
                            E.EXECUTION_FAILED) == E.EXECUTION_FAILED
    for v in set(E.STOP_MEANS.values()):
        assert v in E.EXIT_FOR, f"{v} has no declared exit code"
    print(f"  ok   all {len(reg)} registered reasons mapped, each with "
          f"an exit code")


def test_the_four_fields_are_separate() -> None:
    out, calls = _run("converged")
    for k in ("execution", "coordinates_changed", "adjudicated",
              "reports_obtained"):
        assert k in out, f"{k} is not reported"
    assert out["reports_obtained"] == calls == 1, (out, calls)
    assert out["coordinates_changed"] is False
    print("  ok   execution, coordinates_changed, adjudicated and "
          "reports_obtained are all present")


def test_only_the_baseline_report_is_requested() -> None:
    """A run that changed nothing must not spend a second request."""
    for reason in ("operation_failed", "not_judged", "converged"):
        _, calls = _run(reason)
        assert calls == 1, (reason, calls)
    print("  ok   one report requested when nothing changed")


if __name__ == "__main__":
    test_an_operation_failure_is_not_a_no_change_run()
    test_an_unjudged_run_says_nothing_judged_it()
    test_a_caller_stop_is_not_a_verdict()
    test_an_evidenced_abstention_is_a_completed_run()
    test_every_registered_stop_reason_is_mapped()
    test_the_four_fields_are_separate()
    test_only_the_baseline_report_is_requested()
    print("a failure, an unjudged run and an abstention are reported as "
          "what they are")


def test_a_write_that_changed_NOTHING_is_not_a_cycle(tmp_path):
    """A written model identical in content to its input is not a change.

    An operation can write a copy of its input, for example a water
    prune that removes no water. Measured on one structure: none
    added, none removed, none moved, no occupancy or B factor
    different, and R-free identical before and after.

    The discriminator is whether the files differ, not whether the
    judging quantities moved. Those are the quantities an operation
    does not optimise, so a clean targeted correction moves none of
    them: one replayed case moved neither MolProbity quantity and
    cleared 7 of 7 of the angle outliers it targeted. The driver
    therefore defines no outcome keyed on the judging quantities.
    """
    import gemmi

    from depverdict.orchestrate import driver

    assert not hasattr(driver, "APPLIED_UNJUDGED"), (
        "the driver defines APPLIED_UNJUDGED, which labels a clean "
        "targeted correction as unjudged")

    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(30, 30, 30, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for i in range(1, 4):
        res = gemmi.Residue()
        res.name, res.seqid = "ALA", gemmi.SeqId(str(i))
        a = gemmi.Atom()
        a.name, a.element = "CA", gemmi.Element("C")
        a.pos = gemmi.Position(1.0 * i, 2.0, 3.0)
        a.occ, a.b_iso = 1.0, 20.0
        res.add_atom(a)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    before = tmp_path / "in.cif"
    st.make_mmcif_document().write_file(str(before))

    # A rewrite of the same content.
    same = tmp_path / "same.cif"
    gemmi.read_structure(str(before)).make_mmcif_document().write_file(
        str(same))
    u = driver._content_unchanged(
        str(before), str(same), driver.moved(str(before), str(same)))
    assert u["unchanged"] is True, u

    # A moved atom is a change.
    st2 = gemmi.read_structure(str(before))
    st2[0]["A"][0][0].pos = gemmi.Position(9.0, 2.0, 3.0)
    mv = tmp_path / "moved.cif"
    st2.make_mmcif_document().write_file(str(mv))
    assert driver._content_unchanged(
        str(before), str(mv),
        driver.moved(str(before), str(mv)))["unchanged"] is False

    # A B factor alone is a change. `moved` compares positions and does
    # not see it, so occupancy and B are read separately. Otherwise an
    # operation that reset B factors would be discarded as having done
    # nothing.
    st3 = gemmi.read_structure(str(before))
    st3[0]["A"][0][0].b_iso = 55.0
    bf = tmp_path / "b.cif"
    st3.make_mmcif_document().write_file(str(bf))
    r = driver._content_unchanged(
        str(before), str(bf), driver.moved(str(before), str(bf)))
    assert r["unchanged"] is False, r
    assert r["occupancy_or_b_differences"] == 1, r

    # A removed residue is a change.
    st4 = gemmi.read_structure(str(before))
    del st4[0]["A"][2]
    rm = tmp_path / "removed.cif"
    st4.make_mmcif_document().write_file(str(rm))
    assert driver._content_unchanged(
        str(before), str(rm),
        driver.moved(str(before), str(rm)))["unchanged"] is False

    # A comparison that could not be made is not "unchanged": the cycle
    # goes on to be judged.
    n = driver._content_unchanged(
        str(before), str(same),
        {"comparable": False, "because": "a test"})
    assert n["unchanged"] is False, n
    assert "could not be compared" in n["why_not_decided"], n


def test_a_declination_is_not_a_failure():
    """A declination on evidence is a per-cycle outcome of its own.

    An operation that refuses because the evidence does not license the
    move has done what it is for, so a structure whose density refuses
    a correction is not reported as a failed run. `DECLINED_ON_EVIDENCE`
    is one of the driver's outcomes and is distinct from
    `OPERATION_FAILED`, so a run that continues past a declination
    records it as one. An example is the geometry route declining an
    outlier whose atoms CD2 and NE2 lie in a ring.
    """
    from depverdict.orchestrate import driver

    assert driver.DECLINED_ON_EVIDENCE in driver.OUTCOMES
    assert driver.DECLINED_ON_EVIDENCE != driver.OPERATION_FAILED
    # It is registered as a stop reason too, so the two layers agree
    # about what a declination is.
    from depverdict.refine import cycle
    assert "declined_on_evidence" in cycle.CRITERIA["stop_when"]
