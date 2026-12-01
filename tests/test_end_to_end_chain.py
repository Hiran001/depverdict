# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The chain is judged by the archive's own validation metrics.

What this establishes: the chain refuses without consent before
anything runs, and its fetch count is bounded at two. The verdict is
computed from the archive's numbers with worse metrics reported first:
a gain confined to target-selected metrics is not `IMPROVED`, a gain on
a held-out metric is, a regression is `WORSE`, a trade is `MIXED`, and
a pair with no readable metric is `NOT_JUDGED` rather than a pass.
Resolution is context and is never scored, and a pair whose resolution
differs beyond the comparability tolerance is `NOT_JUDGED`.

Not established here: that a real run improves anything. No arm
contacts the service. The comparison is exercised on report attribute
dictionaries built by the arm. The verdict function's input is a pair
of parsed reports, so constructed pairs exercise the function that
runs in production.

On nothing: NOT APPLICABLE does not arise. Every arm builds its own
input.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from depverdict import endtoend as E                       # noqa: E402
from depverdict import fetch_report as FR                  # noqa: E402


def _report(**over) -> dict:
    base = {"clashscore": "3.00", "percent-rota-outliers": "1.00",
            "percent-RSRZ-outliers": "5.00",
            "percent-rama-outliers": "0.00",
            "DCC_R": "0.2000", "DCC_Rfree": "0.2500",
            "PDB-resolution": "1.80", "DataCompleteness": "99.0"}
    # A value computed from the reflections, as every report of the
    # service carries, so the pair is established to be on one data
    # set. Without one the data identity is untested and a verdict
    # that would exit 0 is barred.
    base["WilsonBestimate"] = "35.000"
    base.update({k: str(v) for k, v in over.items()})
    return base


def test_the_chain_refuses_without_consent() -> None:
    """It transfers, so it carries the same refusal as a single fetch."""
    # The path is built from the platform's temporary directory rather
    # than hard-coded, so the arm runs on Windows as well as on POSIX.
    # The refusal happens before any filesystem work, so the path need
    # not exist.
    import tempfile
    nowhere = str(pathlib.Path(tempfile.gettempdir()) / "depverdict_no_such")
    try:
        E.chain("m.cif", nowhere)
    except FR.UploadRefused as exc:
        msg = str(exc)
        assert FR.CONSENT_ARG in msg
        assert "nothing has run" in msg.lower(), (
            "the refusal must say the chain did not run, not only that "
            "nothing was sent")
        assert "--improve" in msg, (
            "the refusal must name the transfer-free alternative, or a "
            "caller who cannot consent is left with nothing")
    else:
        raise AssertionError("the chain ran without consent")
    print("  ok   refuses without consent, names the argument and the "
          "transfer-free alternative")


def test_the_fetch_bound_is_two() -> None:
    """The archive is consulted at the ends, never in a loop.

    A bound of two is the design: more would mean the archive is being
    read between operations, which makes it the selector.
    """
    assert E.MAX_ARCHIVE_FETCHES == 2, E.MAX_ARCHIVE_FETCHES
    print(f"  ok   the bound is {E.MAX_ARCHIVE_FETCHES}, so the archive "
          f"cannot be iterated against")


def test_a_better_result_reads_as_improved() -> None:
    """A gain confined to the target-selected metrics is not a gain
    on the archive, and a gain on a held-out one is.

    The first fixture moves `clashscore` and `percent-RSRZ-outliers`,
    and both are target-selected: the first validation report is passed
    into the decision loop and the policy reads those rows to choose
    which sites to act on, so the instrument that picks the work also
    scores it. A gain there alone is
    `IMPROVED_ON_TARGETED_METRICS_ONLY` at a non-zero exit status, and
    `IMPROVED_ON_THE_ARCHIVE` requires a gain on a held-out metric.

    Both halves are here, because a rule that refuses everything would
    satisfy the first alone.
    """
    before = _report(clashscore=5.0, **{"percent-RSRZ-outliers": 9.0})
    after = _report(clashscore=3.0, **{"percent-RSRZ-outliers": 7.0})
    c = E.compare_archive(before, after)
    assert c["verdict"] == E.IMPROVED_TARGETED_ONLY, c
    assert not c["worse"], c["worse"]
    assert len(c["better"]) == 2, c["better"]
    assert E.EXIT_FOR[c["verdict"]] != 0, (
        "a gain only on the metrics the selection targeted must not "
        "exit 0, or a caller chained to the status reads it as a clean "
        "improvement")

    # The held-out half. Without it the assertion above would be
    # satisfied by a rule that never returns IMPROVED.
    b2 = _report(**{"DCC_Rfree": "0.2500"})
    a2 = _report(**{"DCC_Rfree": "0.2400"})
    c2 = E.compare_archive(b2, a2)
    assert c2["verdict"] == E.IMPROVED, c2
    assert E.EXIT_FOR[c2["verdict"]] == 0, c2
    print(f"  ok   a targeted-only gain is {c['verdict']} at exit "
          f"{E.EXIT_FOR[c['verdict']]}; a held-out gain is "
          f"{c2['verdict']} at exit {E.EXIT_FOR[c2['verdict']]}")


def test_a_worse_result_cannot_read_as_improved() -> None:
    """A regression is not reported as a gain.

    The fixture has the shape of a refit accepted on a local score that
    adds clashes and rotamer outliers: both archive metrics rise, the
    verdict is `WORSE`, and the worse metrics sort first.
    """
    before = _report(clashscore=3.0, **{"percent-rota-outliers": 2.0})
    after = _report(clashscore=5.0, **{"percent-rota-outliers": 4.0})
    c = E.compare_archive(before, after)
    assert c["verdict"] == E.WORSE, c
    assert len(c["worse"]) == 2, c["worse"]
    assert c["metrics"][0]["direction"] == "WORSE", (
        "worse metrics must sort first, or a reader scrolls past them")
    print("  ok   two metrics up: WORSE, and sorted first")


def test_a_trade_is_a_trade_and_not_an_improvement() -> None:
    before = _report(clashscore=5.0, **{"percent-rota-outliers": 1.0})
    after = _report(clashscore=3.0, **{"percent-rota-outliers": 4.0})
    c = E.compare_archive(before, after)
    assert c["verdict"] == E.MIXED, c
    assert c["worse"] and c["better"], c
    print("  ok   one better and one worse: MIXED, not IMPROVED")


def test_nothing_readable_is_not_a_pass() -> None:
    """An empty comparison establishes nothing and is `NOT_JUDGED`."""
    c = E.compare_archive({"PDB-resolution": "2.0"},
                          {"PDB-resolution": "2.0"})
    assert c["verdict"] == E.NOT_JUDGED, c
    assert c["unreadable"], (
        "the metrics that could not be read must be named, or a caller "
        "cannot tell an empty comparison from an equal one")
    print("  ok   no readable metric: NOT_JUDGED, with the names")


def test_resolution_is_context_and_is_never_a_judged_metric() -> None:
    """Resolution is never scored, and a large move makes the pair void.

    Two reports whose resolution differs by more than the comparability
    tolerance (0.05 Angstrom) do not describe the same experiment, so
    their metrics are not comparable and the outcome is `NOT_JUDGED`.
    Inside the tolerance, resolution is reported as context: it is not
    one of the judged metrics and never earns a direction.
    """
    # A move inside the comparability tolerance is still not scored.
    before = _report(**{"PDB-resolution": 1.80})
    after = _report(**{"PDB-resolution": 1.82})
    c = E.compare_archive(before, after)
    assert "PDB-resolution" not in {m["metric"] for m in c["metrics"]}, (
        "resolution became a judged metric")
    assert "PDB-resolution" in c["context"], (
        "context must still be REPORTED, just not judged")
    assert c["verdict"] == E.NO_ARCHIVE_CHANGE, c["verdict"]

    # A move outside it: the pair is not comparable.
    far = _report(**{"PDB-resolution": 2.40, "clashscore": 0.10})
    c2 = E.compare_archive(before, far)
    assert c2["verdict"] == E.NOT_JUDGED, c2["verdict"]
    assert c2["incomparable"], "the incomparability was not recorded"
    print("  ok   resolution is never scored; a small move is context and "
          "a large one voids the comparison")


def test_every_judged_metric_is_lower_is_better() -> None:
    """The direction table is explicit, so no metric is judged by guess."""
    assert set(E.ARCHIVE_METRICS) == {
        "clashscore", "percent-rota-outliers", "percent-RSRZ-outliers",
        "percent-rama-outliers", "DCC_Rfree", "DCC_R"}, E.ARCHIVE_METRICS
    assert all(v == -1 for v in E.ARCHIVE_METRICS.values())
    assert not set(E.ARCHIVE_METRICS) & set(E.ARCHIVE_CONTEXT), (
        "a quantity cannot be both judged and context")
    print(f"  ok   {len(E.ARCHIVE_METRICS)} judged metrics, "
          f"{len(E.ARCHIVE_CONTEXT)} context fields, disjoint")


def test_the_consent_argument_is_declared_on_both_transports() -> None:
    """The parameter is read from the parsed signature, because a text
    search for the name would also match its uses."""
    import ast
    mod = pathlib.Path(__file__).resolve().parents[1] / "depverdict"
    tree = ast.parse((mod / "server.py").read_text())
    found = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node.name == "end_to_end":
            a = node.args
            found = {x.arg for x in
                     a.posonlyargs + a.args + a.kwonlyargs}
    assert found is not None, "end_to_end is not defined in server.py"
    assert FR.CONSENT_ARG in found, sorted(found)
    cli = (mod / "cli.py").read_text()
    assert '"--end-to-end"' in cli
    assert 'dest="end_to_end"' in cli
    print("  ok   both transports declare the chain and its consent")


if __name__ == "__main__":
    test_the_chain_refuses_without_consent()
    test_the_fetch_bound_is_two()
    test_a_better_result_reads_as_improved()
    test_a_worse_result_cannot_read_as_improved()
    test_a_trade_is_a_trade_and_not_an_improvement()
    test_nothing_readable_is_not_a_pass()
    test_resolution_is_context_and_is_never_a_judged_metric()
    test_every_judged_metric_is_lower_is_better()
    test_the_consent_argument_is_declared_on_both_transports()
    print("all arms pass: the archive judges, and a regression cannot "
          "read as a gain")
