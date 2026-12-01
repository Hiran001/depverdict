#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A coordinate write is refused when MolProbity says the model got worse.

The package's torsion writers decide from the same measurements that
chose the operation: a density value at the new position, a contact
distance, a restraint against its library ideal. Those say whether the
operation did what it claimed. They do not say whether the model that
comes out is worse. `molprobity.clashscore` and `molprobity.rotalyze`
ship with CCP4, take a few seconds, and have no part in selecting an
operation, so the written model is judged on those two quantities.

The controls:

  The positive control is a known regression: a real structure before
  and after a side-chain refitting run that improved every quantity it
  selected on. MolProbity gives a higher clashscore and a higher
  rotamer-outlier percentage after than before, with every new clash
  and every new rotamer outlier in a residue the run moved. The gate is
  given the two real models and must refuse, reporting both rises
  against the figures the local fixture map holds for the two models.
  Those coordinates are unpublished,
  are read in place by absolute path and are never copied; where they
  are absent the arm declares that it could not run, which is not a
  pass.

  The negative controls are three, because `before == after` alone
  shows only that an unchanged model is not refused. Beside it: the
  same two real models in the other order, where both quantities fall
  and the gate must accept; and a real forward operation, the covalent
  geometry route that cleared `7` of `7` targeted outliers on this
  structure, which must also be accepted.

  The could-not-run arm removes the tool as a machine without CCP4
  presents it: `shutil.which` is made to answer None and the CCP4
  search is emptied. The verdict must be COULD_NOT_RUN and never
  ACCEPT, and `require=True` must raise instead.

  The parse arms raise on no number, two numbers, a non-finite number
  and a non-zero exit, so that a missing measurement is not read as a
  good one.

  The writer arms check that the verdict reaches the file system: a
  refusal leaves no model and no staged file behind, an acceptance
  promotes one, and the declared ungated run is recorded as NOT_RUN
  rather than as an absent field.

  The source arm reads the writers rather than running them, and prints
  which coordinate writers it covers and which it does not.

Exit status: 0 every control passed, 1 one or more failed, 2 could not
run.

Run: ./.venv/bin/python -I tests/test_molprobity_gate.py
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suites run both under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path, so the
# directory is added here to make the sibling module importable.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import case_fixtures                                        # noqa: E402
import ast
import inspect
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict import ccp4                                    # noqa: E402
from depverdict.geometry import coot_rsr, real_space           # noqa: E402
from depverdict.validate import molprobity as MP               # noqa: E402

# --------------------------------------------------------------------------
# The unpublished case models. They are read in place by absolute path
# and never copied, so that no copy exists outside the paths .gitignore
# protects. Where they are absent the arms that need them declare
# could-not-run.
# --------------------------------------------------------------------------
BEFORE = pathlib.Path(
    case_fixtures.path("full_round5_model"))
AFTER = pathlib.Path(
    case_fixtures.path("full_real_space_model"))
CASE_MAPS = pathlib.Path(
    case_fixtures.path("full_maps"))

#: The covalent geometry route on the same structure, round 1 to round 2.
#: A real forward operation, independently judged to clear 7 of 7 of the
#: outliers it targeted and to introduce none.
GEOM_BEFORE = pathlib.Path(
    case_fixtures.path("full_prepared_model"))
GEOM_AFTER = pathlib.Path(
    case_fixtures.path("full_round2_model"))

#: What MolProbity gives for the two models on this machine, from the
#: local fixture map. The wwPDB standalone validation service's
#: clashscore for the first model differs from this machine's by 0.11,
#: so this gate answers "did MolProbity's two quantities get worse"
#: and not "what will the report say". None where the map does not
#: hold the figures, and then the arms reading the case declare that
#: they could not run.
E = case_fixtures.expected("molprobity_gate")
EXPECT = E["figures"] if E else None

#: A residue the refit moves on this structure, used by the end-to-end
#: writer arm so that a model is produced to judge, from the local
#: fixture map. Its rank among the other residues is not asserted
#: here, because this control does not read the record that holds it.
APPLYING_TARGET = tuple(E["applying_target"]) if E else None

SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"

results = []


def check(name: str, ok, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail else ""))


def _case_present() -> bool:
    return BEFORE.is_file() and AFTER.is_file() and bool(E)


def _skip_without_the_case(what: str = "the case models"):
    import pytest
    pytest.skip(f"{what} are not on this machine, so nothing was "
                f"compared and nothing is established by their absence. "
                f"NOT A PASS.")


def _tools_present() -> bool:
    return MP.available()["can_measure"]


def _skip_without_molprobity():
    import pytest
    pytest.skip("MolProbity is not reachable here, so the gate could not "
                "be exercised. NOT A PASS.")


# ======================================================================
# 1. The positive control: a known regression
# ======================================================================

def check_the_regression_is_refused() -> list:
    """The real pair of models, and the four numbers MolProbity gives."""
    g = MP.gate(str(BEFORE), str(AFTER))
    assert g["verdict"] == MP.REFUSE, g
    for side in ("before", "after"):
        for key, want in EXPECT[side].items():
            got = g[side][key]
            assert abs(got - want) < 1e-9, (
                f"{side} {key}: {got} against the {want} the wwPDB "
                f"report and this machine both give")
    assert len(g["risen"]) == 2, g["risen"]
    return [f"    {g['why']}",
            f"    both quantities rose, and the gate refuses the write"]


# ======================================================================
# 2. The negative controls
# ======================================================================

def check_an_identical_model_is_accepted() -> list:
    """The identical-model arm, which is not sufficient alone.

    `before == after` makes every delta exactly zero, so it establishes
    that the comparison does not refuse a model it has no reason to
    refuse. It cannot distinguish a working gate from one that accepts
    everything. The two arms below do.
    """
    g = MP.gate(str(BEFORE), str(BEFORE))
    assert g["verdict"] == MP.ACCEPT, g
    assert all(v == 0.0 for v in g["deltas"].values()), g["deltas"]
    return [f"    identical model: deltas {g['deltas']}, accepted",
            f"    THIS ARM ALONE IS NOT SUFFICIENT and is labelled so"]


def check_a_genuine_improvement_is_accepted() -> list:
    """The same two real models in the other order.

    Both quantities fall, by `1.84` and `0.82`, and these are
    measurements on real coordinates rather than constructed numbers.
    It does not establish that any operation produced that fall: it is
    the same pair read in the other order, which is the largest real
    improvement available on this structure.
    """
    g = MP.gate(str(AFTER), str(BEFORE))
    assert g["verdict"] == MP.ACCEPT, g
    for key, d in g["deltas"].items():
        assert d < -0.5, (key, d)
    return [f"    clashscore {g['before']['clashscore']} -> "
            f"{g['after']['clashscore']}, rotamers "
            f"{g['before']['rotamer_outlier_percent']} -> "
            f"{g['after']['rotamer_outlier_percent']}, accepted"]


def check_a_real_forward_operation_is_accepted() -> list:
    """The covalent geometry route, round 1 to round 2 of this structure.

    A real operation, applied in that direction, whose 7 applied edits
    were each independently judged to clear the outlier they targeted.
    Neither MolProbity quantity moves, so the gate accepts this
    validated route unchanged.
    """
    g = MP.gate(str(GEOM_BEFORE), str(GEOM_AFTER))
    assert g["verdict"] == MP.ACCEPT, g
    return [f"    deltas {g['deltas']}: neither quantity moved, accepted",
            f"    clashscore {g['after']['clashscore']}, rotamers "
            f"{g['after']['rotamer_outlier_percent']}%"]


# ======================================================================
# 3. The tolerance, on constructed numbers so both branches fire
# ======================================================================

def check_the_tolerance_branches_both_fire() -> list:
    """A rise of exactly the tolerance passes; twice it does not.

    No model would land on the boundary to order, so it is constructed.
    `compare` runs no program, which is why it can be exercised on a
    machine with no CCP4 at all.
    """
    base = {"clashscore": 4.10, "rotamer_outlier_percent": 1.85}
    at = dict(base, clashscore=base["clashscore"] + MP.TOLERANCE)
    over = dict(base, clashscore=base["clashscore"] + 2 * MP.TOLERANCE)
    rot = dict(base, rotamer_outlier_percent=(
        base["rotamer_outlier_percent"] + 2 * MP.TOLERANCE))
    down = dict(base, clashscore=base["clashscore"] - 1.0)

    a = MP.compare(base, at)
    b = MP.compare(base, over)
    c = MP.compare(base, rot)
    d = MP.compare(base, down)
    assert a["verdict"] == MP.ACCEPT, a
    assert b["verdict"] == MP.REFUSE, b
    assert c["verdict"] == MP.REFUSE, c
    assert d["verdict"] == MP.ACCEPT, d
    assert "clashscore" in b["why"], b["why"]
    assert "rotamer" in c["why"], c["why"]
    return [f"    +{MP.TOLERANCE} accepted, +{2 * MP.TOLERANCE} refused "
            f"on each quantity separately, and a fall accepted"]


def check_a_missing_quantity_raises() -> list:
    """An absent measurement is an error, not a quantity that did not rise."""
    try:
        MP.compare({"clashscore": 1.0, "rotamer_outlier_percent": None},
                   {"clashscore": 1.0, "rotamer_outlier_percent": 1.0})
    except MP.MolprobityFailed as exc:
        assert "NOTHING was established" in str(exc), str(exc)
        return ["    a None on either side raises rather than comparing"]
    raise AssertionError("a missing quantity was compared as though "
                         "it were a measurement")


# ======================================================================
# 4. Could not run: the tool is made unfindable
# ======================================================================

class NoMolprobity:
    """The tool made unfindable the way a runner without CCP4 sees it.

    `shutil.which` answers None for everything, which is what a PATH
    without CCP4 gives, and the installation search is emptied, because
    this package's own locator carries absolute candidate paths compiled
    into it and no environment variable can hide an installed copy from
    them. Patching only the environment would still find an installed
    copy, and the control would pass without the tool being removed.
    """

    def __enter__(self):
        import os
        self._which = shutil.which
        self._cands = ccp4._candidates
        self._env = {k: os.environ.pop(k) for k in ("CCP4", "CINCL", "CBIN")
                     if k in os.environ}
        shutil.which = lambda *a, **k: None
        ccp4._candidates = lambda: []
        return self

    def __exit__(self, *exc):
        import os
        shutil.which = self._which
        ccp4._candidates = self._cands
        os.environ.update(self._env)
        return False


def check_an_absent_tool_is_not_a_pass() -> list:
    model = str(BEFORE if BEFORE.is_file() else SYNTH)
    with NoMolprobity():
        av = MP.available()
        assert av["can_measure"] is False, av
        try:
            MP.find(MP.CLASHSCORE_PROG)
        except MP.MolprobityUnavailable as exc:
            assert "NOTHING was measured" in str(exc), str(exc)
        else:
            raise AssertionError("find() returned a path with the tool "
                                 "made unfindable")
        g = MP.gate(model, model)
        assert g["verdict"] == MP.COULD_NOT_RUN, g
        assert g["verdict"] != MP.ACCEPT
        assert "NOT a pass" in g["why"], g["why"]
        try:
            MP.gate(model, model, require=True)
        except MP.MolprobityUnavailable:
            pass
        else:
            raise AssertionError("require=True returned a verdict "
                                 "instead of raising")
    assert MP.available()["can_measure"] or not _tools_present(), (
        "the patch did not restore")
    return ["    unfindable: verdict COULD_NOT_RUN, distinct from ACCEPT",
            "    require=True raises MolprobityUnavailable instead"]


# ======================================================================
# 5. Parsing raises on an unreadable output
# ======================================================================

class FakeRun:
    """`ccp4.run` replaced, so an output shape can be chosen."""

    def __init__(self, stdout: str, rc: int = 0, stderr: str = ""):
        self.cp = subprocess.CompletedProcess(
            args=["fake"], returncode=rc, stdout=stdout, stderr=stderr)

    def __enter__(self):
        self._run, self._find = ccp4.run, MP.find
        ccp4.run = lambda *a, **k: (self.cp, "subshell")
        MP.find = lambda prog: f"/nowhere/{prog}"
        return self

    def __exit__(self, *exc):
        ccp4.run, MP.find = self._run, self._find
        return False


def _must_raise(stdout: str, rc: int, what: str) -> str:
    model = str(SYNTH)
    with FakeRun(stdout, rc=rc):
        try:
            MP.clashscore(model)
        except MP.MolprobityFailed as exc:
            return str(exc)
    raise AssertionError(f"{what} did not raise: a missing measurement "
                         f"was read as a measurement")


def check_an_unreadable_output_raises() -> list:
    out = []
    msg = _must_raise("Starting molprobity.clashscore\nJob complete\n", 0,
                      "no number at all")
    assert "NOTHING was measured" in msg, msg
    out.append("    no number: raises")

    msg = _must_raise("clashscore = 4.10\nclashscore = 6.20\n", 0,
                      "two numbers")
    assert "2 values" in msg, msg
    out.append("    two numbers: raises, naming both")

    msg = _must_raise("clashscore = nan\n", 0, "a non-finite number")
    assert "finite" in msg, msg
    out.append("    a non-finite number: raises as non-finite, not as "
               "an absent line")

    msg = _must_raise("clashscore = many\n", 0, "a non-numeric token")
    assert "not a number" in msg, msg
    out.append("    a non-numeric token: raises")

    msg = _must_raise("Starting molprobity.clashscore\n", 1,
                      "a non-zero exit")
    assert "exited 1" in msg and "KeyError" in msg, msg
    out.append("    a non-zero exit: raises, naming the KeyError trap")

    # The readable shape is still read, so the arms above refuse a
    # defect rather than refusing everything.
    with FakeRun("Bad Clashes >= 0.4 Angstrom:\n"
                 " A  44  GLU  HA   A  44  GLU  OE1 :0.601\n"
                 "clashscore = 4.10\n"):
        rec = MP.clashscore(str(SYNTH))
    assert rec["clashscore"] == 4.10, rec
    assert rec["contact_lines_printed"] == 1, rec
    out.append("    and the ordinary shape still parses: 4.10, 1 contact")
    return out


def check_the_rotamer_summary_is_read_strictly() -> list:
    with FakeRun("SUMMARY: 1.85% outliers (Goal: < 0.3%)\n"):
        rec = MP.rotamer_outliers(str(SYNTH))
    assert rec["rotamer_outlier_percent"] == 1.85, rec
    with FakeRun("SUMMARY: outliers\n"):
        try:
            MP.rotamer_outliers(str(SYNTH))
        except MP.MolprobityFailed as exc:
            assert "NOTHING was measured" in str(exc), str(exc)
        else:
            raise AssertionError("a summary line with no percentage was "
                                 "read as a measurement")
    return ["    SUMMARY parsed to 1.85; a summary with no number raises"]


# ======================================================================
# 6. The verdict reaches the file system
# ======================================================================

class Verdict:
    """`verdict_for_write` replaced, to exercise the writer's branches.

    The gate itself is measured by the arms above on real models. This
    separates the question "does the writer act on the verdict" from
    "is the verdict right", so the writer's refusal path can be fired
    on demand instead of depending on which residues a refit moves.
    """

    def __init__(self, verdict: str):
        self.verdict = verdict
        self.calls = []

    def __enter__(self):
        self._real = MP.verdict_for_write

        def fake(before, after, *, run=True, require=False, **kw):
            self.calls.append((before, after, run, require))
            return {"verdict": self.verdict, "why": "a controlled verdict",
                    "before_model": str(before), "after_model": str(after)}

        MP.verdict_for_write = fake
        return self

    def __exit__(self, *exc):
        MP.verdict_for_write = self._real
        return False


def _apply_one(out: pathlib.Path, **kw) -> dict:
    return real_space.apply_fits(str(BEFORE), str(CASE_MAPS), str(out),
                                 targets={APPLYING_TARGET}, **kw)


def check_staging_does_not_change_the_bytes() -> list:
    """Staging is equivalent to a direct write.

    The writers write to a dotted staging name and rename. That is
    equivalent to writing straight to the destination only if the file
    name does not reach the bytes gemmi emits. This asserts that it does
    not: a staged file promoted by rename is byte-identical to a direct
    write.
    """
    import gemmi
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_mpgate_bytes_"))
    try:
        doc = gemmi.cif.read(str(SYNTH))
        direct = out / "model_real_space.cif"
        staged = out / ".candidate.model_real_space.cif"
        doc.write_file(str(direct))
        doc.write_file(str(staged))
        a = direct.read_bytes()
        b = staged.read_bytes()
        assert a == b, ("the staging name changes the bytes written, so "
                        "a promoted file is not what a direct write "
                        "would have produced")
        staged.replace(direct)
        assert direct.read_bytes() == b, "the rename changed the file"
        return [f"    a staged write and a direct write are byte-"
                f"identical ({len(a)} bytes), and the rename preserves it"]
    finally:
        shutil.rmtree(out, ignore_errors=True)


def check_a_refusal_leaves_no_model() -> list:
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_mpgate_refuse_"))
    try:
        with Verdict(MP.REFUSE) as v:
            rec = _apply_one(out)
        assert rec["n_applied"] == 1, rec["n_applied"]
        assert rec["output"] is None, rec["output"]
        assert rec["written"] is False, rec
        assert rec["molprobity"]["verdict"] == MP.REFUSE, rec["molprobity"]
        assert "REFUSED" in rec["state"], rec["state"]
        left = sorted(p.name for p in out.iterdir() if p.suffix == ".cif")
        assert left == [], f"a model was left behind: {left}"
        assert not any(p.name.startswith(".candidate.")
                       for p in out.iterdir()), (
            "a staged file was left behind")
        assert v.calls and v.calls[0][0] == str(BEFORE), v.calls
        assert (out / "real_space_edits.json").is_file()
        return [f"    1 operation applied in memory, 0 files written, "
                f"no staged file left, and the record says REFUSED"]
    finally:
        shutil.rmtree(out, ignore_errors=True)


def check_an_acceptance_promotes_the_model() -> list:
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_mpgate_accept_"))
    try:
        with Verdict(MP.ACCEPT):
            rec = _apply_one(out)
        assert rec["written"] is True, rec
        dest = pathlib.Path(rec["output"])
        assert dest.is_file(), rec["output"]
        assert dest.name == BEFORE.stem + "_real_space.cif", dest.name
        assert not any(p.name.startswith(".candidate.")
                       for p in out.iterdir()), (
            "a staged file was left beside the promoted model")
        assert rec["inputs_unchanged"]["intact"] is True, rec
        return [f"    the model is promoted to {dest.name} and no staged "
                f"file remains"]
    finally:
        shutil.rmtree(out, ignore_errors=True)


def check_an_ungated_write_is_recorded_as_such() -> list:
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_mpgate_ungated_"))
    try:
        rec = _apply_one(out, molprobity_gate=False)
        assert rec["written"] is True, rec
        assert rec["molprobity"]["verdict"] == MP.NOT_RUN, rec["molprobity"]
        assert "not a pass" in rec["molprobity"]["why"], rec["molprobity"]
        assert rec["molprobity_gate_requested"] is False, rec
        return ["    the declared ungated write is NOT_RUN in the record, "
                "not an absent field"]
    finally:
        shutil.rmtree(out, ignore_errors=True)


def check_off_and_required_is_a_contradiction() -> list:
    try:
        MP.verdict_for_write("a.cif", "b.cif", run=False, require=True)
    except ValueError as exc:
        assert "Nothing was written" in str(exc), str(exc)
        return ["    switched off and required in one call raises"]
    raise AssertionError("the contradiction returned a verdict")


def check_the_writer_runs_the_real_gate_end_to_end() -> list:
    """The real programs, through the real writer, on a real model.

    One residue is refitted and the model that comes out is judged.

    The direction is not asserted, because that is a measurement and
    asserting it here would be writing the answer into the control. What
    is asserted is that the gate ran, that the model it measured first is
    the input, with the two numbers this structure is independently known
    to give, and that a file exists if and only if the verdict allows it.
    """
    out = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_mpgate_e2e_"))
    try:
        rec = _apply_one(out, require_molprobity=True)
        v = rec["molprobity"]
        assert v["verdict"] in (MP.ACCEPT, MP.REFUSE), v
        b = v["before_measurement"]
        assert b["clashscore"] == EXPECT["before"]["clashscore"], b
        assert (b["rotamer_outlier_percent"]
                == EXPECT["before"]["rotamer_outlier_percent"]), b
        if v["verdict"] == MP.ACCEPT:
            assert rec["written"] is True and pathlib.Path(
                rec["output"]).is_file(), rec
        else:
            assert rec["written"] is False and rec["output"] is None, rec
        assert not any(p.name.startswith(".candidate.")
                       for p in out.iterdir())
        return [f"    {APPLYING_TARGET[0]}/{APPLYING_TARGET[1]} refitted "
                f"and judged end to end: {v['verdict']}, "
                f"{v['why']}",
                f"    the 'before' it measured is the input, at "
                f"{b['clashscore']} and {b['rotamer_outlier_percent']}%"]
    finally:
        shutil.rmtree(out, ignore_errors=True)


# ======================================================================
# 7. The source arm: every coordinate writer here is gated
# ======================================================================

#: The modules whose writers this gate covers. Every other coordinate
#: writer in `depverdict/geometry` is found by the same scan and reported
#: rather than failed, so a writer added elsewhere is listed in the
#: output. `geometry/fix.py` is among them: it writes coordinates, is
#: gated on density evidence by `tests/test_density_gate_on_edits.py`,
#: and its route was independently judged to clear 7 of 7 and then 6 of
#: 6 of the outliers it targeted without introducing one.
COVERED = ("real_space.py", "coot_rsr.py", "density_fit.py")
GATED = {"real_space.py": "apply_fits", "coot_rsr.py": "refine_flagged"}

#: The two call forms by which this package writes a model.
#: `doc.write_file(path)` is one; `staged.write_text(doc.as_string())`
#: is the other, and it is what the covalent writer uses. The scan
#: matches both, so its coverage is of the writers rather than of one
#: call form.
WRITE_CALLS = ("write_file", "write_text")


def _writers(path: pathlib.Path):
    """(function, gated, n writes) for every coordinate write found."""
    src = path.read_text()
    tree = ast.parse(src, str(path))
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = ast.get_source_segment(src, fn) or ""
        writes = []
        for n in ast.walk(fn):
            if not (isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr in WRITE_CALLS):
                continue
            if n.func.attr == "write_file":
                writes.append(n)
                continue
            # `write_text` writes records as well as models. It counts as
            # a coordinate write only where what it writes is a document,
            # which in this package is `doc.as_string()`.
            arg = ast.get_source_segment(src, n) or ""
            if "as_string()" in arg:
                writes.append(n)
        if writes:
            out.append((fn.name, "verdict_for_write" in body, len(writes)))
    return out


def check_every_covered_writer_is_gated() -> list:
    lines, found, ungated, elsewhere = [], 0, [], []
    for p in sorted((ROOT / "depverdict" / "geometry").glob("*.py")):
        ws = _writers(p)
        if p.name in COVERED:
            if not ws:
                lines.append(f"    {p.name}: writes no coordinate file")
                continue
            for fn, gated, n in ws:
                found += 1
                lines.append(f"    {p.name}:{fn} writes {n} file(s), "
                             f"{'gated' if gated else 'NOT GATED'}")
                if not gated:
                    ungated.append(f"{p.name}:{fn}")
        else:
            for fn, gated, n in ws:
                elsewhere.append(f"{p.name}:{fn}"
                                 + (" (gated)" if gated else ""))
    if not found:
        raise AssertionError(
            "no coordinate write was found in " + ", ".join(COVERED)
            + ", so the pattern matched nothing rather than finding "
              "every writer gated. NOT A PASS.")
    assert not ungated, (
        f"these write coordinates without the gate: {ungated}. A writer "
        f"added here must stage, judge and promote, or declare "
        f"molprobity_gate=False at its caller.")
    for name, fn in GATED.items():
        assert any(w[0] == fn for w in _writers(ROOT / "depverdict"
                                                / "geometry" / name)), (
            f"{name}:{fn} no longer writes a coordinate file, so this "
            f"control is checking something that moved. NOT A PASS.")
    lines.append(f"    WHAT THIS DOES NOT COVER: {len(elsewhere)} further "
                 f"coordinate writer(s) in depverdict/geometry, "
                 + (", ".join(elsewhere) if elsewhere else "none")
                 + ". They are reported, not failed: fix.py is gated on "
                   "density evidence instead, and a writer added here "
                   "shows up in this line rather than nowhere.")
    return lines


def check_both_writers_expose_the_switches() -> list:
    out = []
    for fn in (real_space.apply_fits, coot_rsr.refine_flagged):
        sig = inspect.signature(fn)
        for arg, want in (("molprobity_gate", True),
                          ("require_molprobity", False)):
            assert arg in sig.parameters, (fn.__qualname__, arg)
            p = sig.parameters[arg]
            assert p.kind is inspect.Parameter.KEYWORD_ONLY, (fn, arg)
            assert p.default is want, (fn.__qualname__, arg, p.default)
        out.append(f"    {fn.__module__.split('.')[-1]}.{fn.__name__}: "
                   f"gate on by default, not required by default")
    return out


# ======================================================================
# pytest wiring
# ======================================================================

def test_the_tolerance_branches_both_fire():
    for line in check_the_tolerance_branches_both_fire():
        print(line)


def test_a_missing_quantity_raises():
    for line in check_a_missing_quantity_raises():
        print(line)


def test_an_unreadable_output_raises():
    for line in check_an_unreadable_output_raises():
        print(line)


def test_the_rotamer_summary_is_read_strictly():
    for line in check_the_rotamer_summary_is_read_strictly():
        print(line)


def test_an_absent_tool_is_not_a_pass():
    for line in check_an_absent_tool_is_not_a_pass():
        print(line)


def test_off_and_required_is_a_contradiction():
    for line in check_off_and_required_is_a_contradiction():
        print(line)


def test_every_covered_writer_is_gated():
    for line in check_every_covered_writer_is_gated():
        print(line)


def test_both_writers_expose_the_switches():
    for line in check_both_writers_expose_the_switches():
        print(line)


def test_the_regression_is_refused():
    if not _case_present():
        _skip_without_the_case()
    if not _tools_present():
        _skip_without_molprobity()
    for line in check_the_regression_is_refused():
        print(line)


def test_an_identical_model_is_accepted():
    if not _case_present():
        _skip_without_the_case()
    if not _tools_present():
        _skip_without_molprobity()
    for line in check_an_identical_model_is_accepted():
        print(line)


def test_a_genuine_improvement_is_accepted():
    if not _case_present():
        _skip_without_the_case()
    if not _tools_present():
        _skip_without_molprobity()
    for line in check_a_genuine_improvement_is_accepted():
        print(line)


def test_a_real_forward_operation_is_accepted():
    if not (GEOM_BEFORE.is_file() and GEOM_AFTER.is_file()):
        _skip_without_the_case("the round 1 and round 2 models")
    if not _tools_present():
        _skip_without_molprobity()
    for line in check_a_real_forward_operation_is_accepted():
        print(line)


def test_staging_does_not_change_the_bytes():
    for line in check_staging_does_not_change_the_bytes():
        print(line)


def test_a_refusal_leaves_no_model():
    if not (_case_present() and CASE_MAPS.is_file()):
        _skip_without_the_case("the case model and its map")
    for line in check_a_refusal_leaves_no_model():
        print(line)


def test_an_acceptance_promotes_the_model():
    if not (_case_present() and CASE_MAPS.is_file()):
        _skip_without_the_case("the case model and its map")
    for line in check_an_acceptance_promotes_the_model():
        print(line)


def test_an_ungated_write_is_recorded_as_such():
    if not (_case_present() and CASE_MAPS.is_file()):
        _skip_without_the_case("the case model and its map")
    for line in check_an_ungated_write_is_recorded_as_such():
        print(line)


def test_the_writer_runs_the_real_gate_end_to_end():
    if not (_case_present() and CASE_MAPS.is_file()):
        _skip_without_the_case("the case model and its map")
    if not _tools_present():
        _skip_without_molprobity()
    for line in check_the_writer_runs_the_real_gate_end_to_end():
        print(line)


PORTABLE = (
    ("the tolerance branches both fire",
     check_the_tolerance_branches_both_fire),
    ("a missing quantity raises", check_a_missing_quantity_raises),
    ("an unreadable output raises", check_an_unreadable_output_raises),
    ("the rotamer summary is read strictly",
     check_the_rotamer_summary_is_read_strictly),
    ("an absent tool is not a pass", check_an_absent_tool_is_not_a_pass),
    ("off and required is a contradiction",
     check_off_and_required_is_a_contradiction),
    ("every covered writer is gated", check_every_covered_writer_is_gated),
    ("both writers expose the switches",
     check_both_writers_expose_the_switches),
    ("staging does not change the bytes",
     check_staging_does_not_change_the_bytes),
)

NEEDS_THE_CASE = (
    ("THE POSITIVE CONTROL: the regression is refused",
     check_the_regression_is_refused),
    ("an identical model is accepted (cheap, not sufficient)",
     check_an_identical_model_is_accepted),
    ("a genuine improvement is accepted",
     check_a_genuine_improvement_is_accepted),
    ("a real forward operation is accepted",
     check_a_real_forward_operation_is_accepted),
    ("a refusal leaves no model", check_a_refusal_leaves_no_model),
    ("an acceptance promotes the model",
     check_an_acceptance_promotes_the_model),
    ("an ungated write is recorded as such",
     check_an_ungated_write_is_recorded_as_such),
    ("the writer runs the real gate end to end",
     check_the_writer_runs_the_real_gate_end_to_end),
)


def _run(groups) -> int:
    bad = 0
    for name, fn in groups:
        try:
            lines = fn()
        except AssertionError as exc:
            bad += 1
            check(name, False, str(exc)[:400])
        else:
            check(name, True)
            for line in lines:
                print(line)
    return bad


def main() -> int:
    print("MOLPROBITY WRITE GATE\n")
    print("Arms that need nothing but the source and this package:")
    bad = _run(PORTABLE)

    print("\nArms that need the unpublished case models and CCP4:")
    if not _case_present():
        print("  NOT A PASS: the case models are not on this machine, so "
              "the regression could not be re-run and nothing is "
              "established by its absence.")
        return 2 if not bad else 1
    if not _tools_present():
        print("  NOT A PASS: MolProbity is not reachable here, so the "
              "gate could not be exercised against real models.")
        return 2 if not bad else 1
    bad += _run(NEEDS_THE_CASE)

    print(f"\n{len(results) - bad} of {len(results)} control(s) passed")
    print("WHAT THIS DOES NOT ESTABLISH: that a model the gate accepts "
          "is correct, nor that the wwPDB report will agree. The "
          "service's clashscore for the round 5 model differs from the "
          "one computed here by 0.11. This answers whether MolProbity's "
          "two quantities "
          "got worse, which is what the regression was.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
