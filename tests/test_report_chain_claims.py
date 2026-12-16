# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What the report chain reads, judges and refuses to claim.

Each arm pins one property of the path that decides which coordinates
were judged and what may be said about them:

  - the chain reads the field its producer writes, and binds the
    promoted model by digest so a verdict names the bytes it is about;
  - a blocking finding stops the chain before any edit;
  - a failed request cannot return a report left by an earlier one;
  - a comparison states its denominator, applies tolerances declared
    before use, and refuses a pair describing different experiments;
  - a Friedel-mate intensity correlation is reported as what it is and
    does not enter the resolution decision;
  - overfitting is read from the fitted objective falling, not from
    the cross-validated one rising alone.

Where a property rests on a numerical demonstration, the arm runs that
demonstration rather than asserting its conclusion.

Scope: each arm pins one named property. A property that is not listed
is not covered.

On nothing: the documentation arm reports itself as not run when none
of the documents is present, and the counterexample arm does the same
without numpy. Every other arm builds its own input or reads the
package source.
"""

from __future__ import annotations

import ast
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from depverdict import endtoend as E                        # noqa: E402
from depverdict import fetch_report as FR                   # noqa: E402


class NotRunHere(Exception):
    """This file's signal that an arm could not run. Never a failure."""


def _rep(**over) -> dict:
    base = {"clashscore": "3.00", "percent-rota-outliers": "1.00",
            "percent-RSRZ-outliers": "5.00",
            "percent-rama-outliers": "0.00",
            "DCC_R": "0.2000", "DCC_Rfree": "0.2500",
            "PDB-resolution": "1.80"}
    # A value computed from the reflections, as every report of the
    # service carries, so the pair is established to be on one data
    # set. Without one the data identity is untested and a verdict
    # that would exit 0 is barred.
    base["WilsonBestimate"] = "35.000"
    base.update({k: str(v) for k, v in over.items()})
    return base


# ----------------------------------------------------------
def test_chain_the_chain_reads_the_drivers_own_field() -> None:
    """The chain reads `model_out`, the field the driver writes.

    Reading a name the driver does not set resolves to None and falls
    back to the input, so the archive would be asked to judge the file
    it has already judged.
    """
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "depverdict" / "endtoend.py").read_text()
    assert 'loop.get("model_out")' in src, (
        "the chain does not read model_out, so it cannot see the "
        "driver's promoted model")
    drv = (pathlib.Path(__file__).resolve().parents[1]
           / "depverdict" / "orchestrate" / "driver.py").read_text()
    assert '"model_out": current' in drv, (
        "the driver does not write model_out, so the chain's reader and "
        "the producer disagree")
    assert 'loop.get("final_model")' not in src, (
        "the chain reads final_model, which the driver does not set")
    print("  ok   the chain reads model_out, the field the driver writes")


def test_digest_a_promoted_model_identical_to_the_input_is_refused() -> None:
    """Digest binding: the verdict names the bytes it is about.

    The comparison is on content, so it holds whatever field the model
    path was read from. A promoted file byte-identical to the input is
    refused, so the archive is not asked to judge a model it has
    already judged.
    """
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "depverdict" / "endtoend.py").read_text()
    assert "_digest(" in src and "model_out_digest" in src, (
        "the promoted model is not bound by digest")
    assert 'out["model_out_digest"] == out.get("model_in_digest")' in src, (
        "nothing compares the promoted digest against the input's")
    tree = ast.parse(src)
    names = {n.name for n in ast.walk(tree)
             if isinstance(n, ast.FunctionDef)}
    assert "_digest" in names, "the digest helper is not defined"
    print("  ok   a promoted model equal to the input is refused by "
          "digest")


# ----------------------------------------------------------
def test_verdict_the_chain_reads_findings_and_the_real_verdict() -> None:
    """`run()` returns findings keyed on severity and no verdict key.

    A consumer reading `results` or `level` gets zero of everything and
    a null verdict, so a NOT_READY carrying a BLOCKER reads as nothing
    wrong. The chain reads `findings` and takes the verdict from
    `report.verdict()`.
    """
    root = pathlib.Path(__file__).resolve().parents[1]
    src = (root / "depverdict" / "endtoend.py").read_text()
    run_src = (root / "depverdict" / "run.py").read_text()

    assert '"findings": [f.as_dict() for f in findings]' in run_src, (
        "run() does not return findings in the form this control "
        "reads")
    assert '"verdict"' not in run_src.split("return {")[-1], (
        "run() now returns a verdict key, so the chain should read it "
        "directly rather than calling report.verdict()")

    assert 'checked.get("results"' not in src, (
        "the chain reads `results`, a key run() does not return")
    assert 'r.get("level")' not in src, (
        "the chain reads `level`, a key the findings do not carry")
    assert "_rep.verdict(checked)" in src, (
        "the chain does not use report.verdict(), so it computes a "
        "verdict of its own that can disagree with the checker's")
    print("  ok   the chain reads findings/counts and report.verdict()")


def test_blocker_a_blocker_stops_the_chain() -> None:
    """A blocking finding stops the chain before any edit.

    Coordinates edited past a blocker are not a model to deposit, so
    the chain ends in its own state, distinct from an unjudged result.
    """
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "depverdict" / "endtoend.py").read_text()
    assert "BLOCKED" in src and 'out["verdict"] = BLOCKED' in src, (
        "there is no state for stopping on a blocker")
    # The branch counts the blockers that make editing unsafe; a
    # zero-occupancy finding is a readiness item and is not among them
    # (`endtoend.READINESS_BLOCKERS`).
    assert 'if out["deposition_check"]["blockers_that_stop_editing"]:' \
        in src, "nothing branches on the blocker count"
    assert E.BLOCKED != E.NOT_JUDGED, (
        "a blocker and an unjudged result must be distinguishable")
    print("  ok   a blocking finding stops the chain with its own state")


# ----------------------------------------------------------
def test_stale_a_stale_report_cannot_be_returned() -> None:
    """Only files written by this request are eligible, and a non-zero
    exit is a failure whatever is on disk."""
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "depverdict" / "fetch_report.py").read_text()
    assert "def _find_output(out_dir: pathlib.Path, after: float)" in src, (
        "_find_output does not take a start time, so it cannot tell this "
        "run's output from a previous run's")
    assert "st_mtime >= after" in src, (
        "nothing filters output by when it was written")
    assert "if proc.returncode != 0:" in src, (
        "a non-zero exit is not treated as a failure")
    i_rc = src.index("if proc.returncode != 0:")
    i_find = src.index("xml, pdf = _find_output(")
    assert i_rc < i_find, (
        "the exit status must be checked BEFORE looking for output, or a "
        "failed run can still report a file")
    assert "tempfile.mkdtemp(prefix=\"report_\"" in src, (
        "each request does not run in a fresh directory")
    print("  ok   fresh directory, only this run's files, non-zero exit "
          "fails first")


def test_consent_consent_precedes_any_filesystem_work() -> None:
    """A refused call creates no directory.

    Consent is checked before any filesystem work, so a call without it
    ends in the refusal whether or not its output path can be written.
    """
    for mod in ("endtoend.py", "fetch_report.py"):
        src = (pathlib.Path(__file__).resolve().parents[1]
               / "depverdict" / mod).read_text()
        # The chain's check also admits a baseline the caller holds, so it
        # reads `if not consent and not report_before:`; the first
        # consent check of either form is the one that must come first.
        import re as _re
        i_consent = _re.search(r"if not consent( and not report_before)?:",
                               src).start()
        i_mkdir = src.index("mkdir(")
        assert i_consent < i_mkdir, (
            f"{mod} creates a directory before checking consent")
    with tempfile.TemporaryDirectory() as td:
        nowhere = str(pathlib.Path(td) / "a" / "b" / "c" / "never")
        try:
            E.chain("m.cif", nowhere)
        except FR.UploadRefused:
            pass
        else:
            raise AssertionError("the chain ran without consent")
        assert not pathlib.Path(nowhere).exists(), (
            "the refused call created its output directory")
    print("  ok   a refused call touches no filesystem")


# ----------------------------------------------------------
def test_partial_a_partial_comparison_is_not_an_improvement() -> None:
    """One readable metric out of six is PARTIAL, not IMPROVED.

    The clashscore falls 10.00 to 9.00 while five of the six judged
    metrics are missing from both reports.
    """
    before = {"clashscore": "10.00", "PDB-resolution": "1.80"}
    after = {"clashscore": "9.00", "PDB-resolution": "1.80"}
    c = E.compare_archive(before, after)
    assert c["verdict"] == E.PARTIAL, c["verdict"]
    assert c["judged"] == 1 and c["declared"] == 6, (c["judged"],
                                                     c["declared"])
    assert len(c["unreadable"]) == 5, c["unreadable"]
    print(f"  ok   {c['judged']} of {c['declared']} readable reports "
          f"PARTIAL, not IMPROVED")


def test_tolerance_a_movement_inside_the_tolerance_is_not_a_direction() -> None:
    """clashscore 10.00 to 9.99 is 0.01, below the declared 0.10."""
    before = _rep(clashscore=10.00)
    after = _rep(clashscore=9.99)
    c = E.compare_archive(before, after)
    assert c["verdict"] == E.NO_ARCHIVE_CHANGE, c["verdict"]
    assert "clashscore" in c["inside_tolerance"], c["inside_tolerance"]
    row = next(m for m in c["metrics"] if m["metric"] == "clashscore")
    assert row["direction"] == "unchanged", row
    assert row["delta"] == -0.01, row
    print("  ok   a 0.01 movement under a 0.10 tolerance is unchanged, "
          "and the raw delta is still reported")


def test_comparable_a_different_experiment_is_not_comparable() -> None:
    """Resolution 1.5 to 2.8 Angstrom means the reports are not a pair."""
    before = _rep(**{"PDB-resolution": 1.5})
    after = _rep(**{"PDB-resolution": 2.8, "clashscore": 1.00})
    c = E.compare_archive(before, after)
    assert c["verdict"] == E.NOT_JUDGED, c["verdict"]
    assert c["incomparable"], "the incomparability was not recorded"
    assert c["incomparable"][0]["field"] == "PDB-resolution"
    print("  ok   a resolution change makes the pair NOT_JUDGED, with "
          "the field named")


def test_allequal_all_equal_is_about_the_archive_not_the_model() -> None:
    """An all-equal comparison is a statement about the archive's metrics.

    The model is known by digest to have changed before the comparison
    is reached.
    """
    c = E.compare_archive(_rep(), _rep())
    assert c["verdict"] == E.NO_ARCHIVE_CHANGE, c["verdict"]
    assert "NOT a statement that the model is unchanged" in c["why"], c["why"]
    print("  ok   an all-equal comparison states the ARCHIVE measured "
          "no difference")


# ----------------------------------------------------------
def test_friedel_the_friedel_bound_is_retracted() -> None:
    """The Friedel-mate correlation is not recorded as a bound on CC-half.

    The producer marks it as not a lower bound and carries the reason,
    and the consumer keeps it out of the CC-half route.
    """
    root = pathlib.Path(__file__).resolve().parents[1]
    prod = (root / "depverdict" / "data" / "unmerged.py").read_text()
    cons = (root / "depverdict" / "checks" / "data.py").read_text()

    assert '"is_lower_bound": False' in prod, (
        "the producer claims a lower bound")
    assert "bound_retracted" in prod, (
        "the record does not carry the reason the figure is not a bound")
    assert "LOWER BOUND on a random-halves" not in prod, (
        "the docstring asserts the bound")

    i = cons.index("cc_half_from_friedel")
    tail = cons[i:i + 3000]
    assert "_from_cc_half(" not in tail, (
        "the Friedel figure is fed to the CC-half route, which "
        "applies the threshold and the CC* conversion")
    assert "not a CC-half" in tail or "FRIEDEL-MATE INTENSITY" in tail, (
        "the finding does not say what the figure is")
    print("  ok   the figure is not recorded as a bound and is kept out "
          "of the resolution decision")


def test_counterexample_the_constructed_counterexample_reproduces() -> None:
    """A construction on which the correlation exceeds a random-halves CC-half.

    seed 872, 3000 HKLs, s ~ N(100,10^2), e and f ~ N(0,14^2),
    u ~ N(0,0.2^2), mate observations (s+e,s-e) and (s+u+f,s+u-f).
    """
    try:
        import numpy as np
    except ImportError:
        from cannot_run import not_run
        not_run("numpy is unavailable, so the counterexample cannot be "
                "reproduced", NotRunHere)
        return
    rng = np.random.default_rng(872)
    n = 3000
    s = rng.normal(100.0, 10.0, n)
    e = rng.normal(0.0, 14.0, n)
    f = rng.normal(0.0, 14.0, n)
    u = rng.normal(0.0, 0.2, n)
    pa = np.stack([s + e, s - e], axis=1)
    pb = np.stack([s + u + f, s + u - f], axis=1)
    friedel = np.corrcoef(pa.mean(axis=1), pb.mean(axis=1))[0, 1]

    obs = np.concatenate([pa, pb], axis=1)
    vals = []
    for t in range(50):
        r2 = np.random.default_rng(872 + t)
        idx = np.argsort(r2.random((n, 4)), axis=1)
        h1 = np.take_along_axis(obs, idx[:, :2], axis=1).mean(axis=1)
        h2 = np.take_along_axis(obs, idx[:, 2:], axis=1).mean(axis=1)
        vals.append(np.corrcoef(h1, h2)[0, 1])

    assert friedel > 0.99, friedel
    assert max(vals) < 0.30, max(vals)
    assert friedel > max(vals), (
        "the counterexample did not reproduce, so it does not show "
        "that the correlation can exceed a random-halves CC-half")
    print(f"  ok   the counterexample reproduces: Friedel "
          f"{friedel:.4f} against random halves "
          f"{min(vals):.3f} to {max(vals):.3f}")


# ----------------------------------------------------------
def test_overfit_both_rising_is_not_overfitting() -> None:
    """Overfitting requires the fitted objective to fall.

    The first case is taken from a one-cycle REFMAC run in which R-work
    rose 0.8283 to 0.8617 and R-free rose 0.8271 to 0.8669. The reading
    says that both rose and that this is not overfitting, and it does
    not say the fitted objective improved.

    The arm calls the function rather than searching its source for a
    phrase, because an unreachable branch would satisfy a search.
    """
    from depverdict.refine.refmac import _free_set_verdict

    both_rose = _free_set_verdict(
        {"r_initial": 0.8283, "r_final": 0.8617,
         "rfree_initial": 0.8271, "rfree_final": 0.8669})
    txt = both_rose["reading"].lower()
    assert both_rose["decided"] is True, both_rose
    assert both_rose["accept"] is False, both_rose
    assert "both rose" in txt, both_rose["reading"]
    assert "not overfitting" in txt, (
        "the reading must say this is NOT overfitting: "
        + both_rose["reading"])
    assert "fitted objective improved" not in txt, (
        "the reading claims the fitted objective improved while "
        "R-work rose: " + both_rose["reading"])

    # The second case is the overfitting one, R-work falling while
    # R-free rises, and its reading says so.
    classic = _free_set_verdict(
        {"r_initial": 0.2200, "r_final": 0.1800,
         "rfree_initial": 0.2600, "rfree_final": 0.3100})
    ctxt = classic["reading"].lower()
    assert "overfitting" in ctxt and "not overfitting" not in ctxt, (
        "R-work falling while R-free rises must still read as "
        "overfitting: " + classic["reading"])
    assert classic["accept"] is False

    print("  ok   both rising is NOT overfitting, and R-work falling "
          "while R-free rises still is")


def test_doc_no_network_claim_is_gone_everywhere() -> None:
    """The package documents one sending surface, not none.

    Four top-level documents are searched rather than one (`README.md`,
    `CAPABILITIES.md`, `AGENT_BRIEF.md`, `INSTRUCTIONS.md`), because the
    statement is repeated across them. A line that says nothing is sent
    passes only where it is qualified by "unless" or "only", and the
    README names the consent flag.
    """
    import re
    root = pathlib.Path(__file__).resolve().parents[1]
    docs = [root / "README.md", root / "GUIDE.md", root / "CAPABILITIES.md",
            root / "AGENT_BRIEF.md", root / "INSTRUCTIONS.md"]
    # These live outside the coverage scan's input set and are absent
    # from its sandbox. An arm that fails there fails on an unmutated
    # copy and voids the measurement, so an absent document is counted
    # as unexamined.
    docs = [d for d in docs if d.is_file()]
    if not docs:
        from cannot_run import not_run
        not_run("none of the documents is present in this checkout, so "
                "no claim was compared. Not a pass.", NotRunHere)
        return
    pattern = re.compile(
        r"no network code|nothing is uploaded\b|nothing is sent\b",
        re.I)
    bad = []
    for d in docs:
        if not d.is_file():
            continue
        for n, ln in enumerate(d.read_text(errors="replace").splitlines(), 1):
            low = ln.lower()
            if pattern.search(low) and "unless" not in low \
                    and "only" not in low:
                bad.append(f"{d.name}:{n}: {ln.strip()[:70]}")
    assert not bad, (
        "a document claims the package sends nothing, which is "
        "false while --fetch-report exists:\n  " + "\n  ".join(bad))
    readme = root / "README.md"
    if not readme.is_file():
        print(f"  ok   {len(docs)} document(s) carry no unqualified "
              f"no-network claim; README.md is absent here so the "
              f"consent flag was not checked")
        return
    present = readme.read_text()
    assert "--i-am-sending-this-to-wwpdb" in present, (
        "the README must name the consent flag where it describes the "
        "transfer")
    print(f"  ok   DOC no unqualified no-network claim survives in "
          f"{len([d for d in docs if d.is_file()])} document(s)")


ARMS = (
    test_chain_the_chain_reads_the_drivers_own_field,
    test_digest_a_promoted_model_identical_to_the_input_is_refused,
    test_verdict_the_chain_reads_findings_and_the_real_verdict,
    test_blocker_a_blocker_stops_the_chain,
    test_stale_a_stale_report_cannot_be_returned,
    test_consent_consent_precedes_any_filesystem_work,
    test_partial_a_partial_comparison_is_not_an_improvement,
    test_tolerance_a_movement_inside_the_tolerance_is_not_a_direction,
    test_comparable_a_different_experiment_is_not_comparable,
    test_allequal_all_equal_is_about_the_archive_not_the_model,
    test_friedel_the_friedel_bound_is_retracted,
    test_counterexample_the_constructed_counterexample_reproduces,
    test_overfit_both_rising_is_not_overfitting,
    test_doc_no_network_claim_is_gone_everywhere,
)


if __name__ == "__main__":
    # An arm that could not run is reported NOT RUN and does not make a
    # direct run fail; a failed arm exits 1, which is how the coverage
    # scan reads a suite that detected a mutation.
    from cannot_run import run_script_arms
    raise SystemExit(run_script_arms(
        ARMS, NotRunHere,
        "every claim the report chain makes has an arm that pins it"))
