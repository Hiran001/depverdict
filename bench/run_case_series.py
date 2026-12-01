#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""One case from its original input, round after round, until the series
ends.

Each round is the end-to-end chain on the current model, with the
depositor's refinement script where one is given, the previous round's
report as its baseline, `--compare-to` the original input from round 2
on, and one authorised wwPDB request for its final model. After a round
whose model changed and whose second report was obtained, the reports so
far are compared with `--compare-reports`.

A round is read from its own record, never from the absence of an error:

  BLOCKED          the chain stopped before editing (`execution` is
                   `not started`)
  FAILED           no record, `execution` `failed` or `unknown`, exit 2,
                   or any entry in `operations_failed`: an operation
                   raised and the loop carried on
  SATURATED        a completed round that changed nothing (`verdict`
                   `MODEL_UNCHANGED`, exit 0, `operations_failed` empty),
                   or `--compare-reports` reporting `saturated` true
  NOT COMPARABLE   `--compare-reports` could not compare the reports
  INCOMPLETE       every other record: the round stopped, was not judged,
                   or does not say whether an operation failed; the verdict,
                   execution and exit are named

A round's model becomes the next round's input only when the comparison
reads IMPROVED against the previous report. The series ends at the first
round that is not followed by another, and at `--max-rounds`.

Writes, in `--out`: `round<N>.json` and `round<N>.err` for each round,
`series_after_round<N>.json` for each comparison, and `series.json`, the
series verdict with every round's reading, the code tree's commit where it
is the top of its own git checkout, the version and recorded origin of the
package the rounds import, and this runner's own digest. `series.json` is
rewritten after every round, so an interrupted series leaves a record of
the rounds that finished, with `series_verdict` null.

`--ligand-name CHAIN/SEQID=NAME`, repeatable, passes each name to every
round's chain unchanged, which resolves it against the local dictionary
before the first report (`depverdict.ligand.by_name`). The names are
written to `series.json` as given, beside the refinement script's path
and digest, the observation and the round limit.

Every round sends its model and reflections to the wwPDB validation
service, so the runner requires `--i-consent-to-send-to-wwpdb` (also
accepted as `--i-am-sending-this-to-wwpdb`, the package's own consent
flag, which each round passes on). Without it the runner refuses before
anything runs or is written, and exits 4.

Exit: 0 when the series ends SATURATED, 1 FAILED or BLOCKED, 3 any other
ending, 2 when the code tree does not import as given, 4 when the
transfer was not consented to.

Usage:
  python bench/run_case_series.py --label L --model M --sf SF
      [--report R] [--script S] [--ligand-name CHAIN/SEQID=NAME ...]
      --code TREE --out DIR --i-consent-to-send-to-wwpdb
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys

BLOCKED = "BLOCKED"
FAILED = "FAILED"
SATURATED = "SATURATED"
NOT_COMPARABLE = "NOT COMPARABLE"
INCOMPLETE = "INCOMPLETE"
#: Not an ending: the round changed the model and was judged, so the
#: reports are compared before the series decides.
COMPARE = "COMPARE"
#: The round limit was reached while rounds still improved.
UNFINISHED = "UNFINISHED"
#: The round changed the model and the archive judged it worse: the
#: model is not kept and the series stops on the previous one.
ARCHIVE_WORSE = "WORSE ON THE ARCHIVE"
#: The archive judged the round mixed: not kept automatically; the
#: depositor decides from the recorded measurements.
ARCHIVE_MIXED = "MIXED ON THE ARCHIVE: DEPOSITOR DECIDES"
#: The archive verdicts under which a round whose flags improved is kept:
#: improved, improved on the targeted metrics only (the intended change
#: reached its target and nothing worsened), and no change.
KEPT_ON_THE_ARCHIVE = ("IMPROVED_ON_THE_ARCHIVE",
                       "IMPROVED_ON_TARGETED_METRICS_ONLY",
                       "NO_ARCHIVE_CHANGE")

EXIT = {SATURATED: 0, FAILED: 1, BLOCKED: 1}

#: The exit status of a series refused for want of consent to send.
EXIT_NO_CONSENT = 4

#: The consent argument, and the package's own consent flag, which is
#: accepted as its alias and is what each round passes to the chain.
CONSENT_FLAG = "--i-consent-to-send-to-wwpdb"
PACKAGE_CONSENT_FLAG = "--i-am-sending-this-to-wwpdb"

#: The end-to-end chain's verdict for a round whose model did not change.
UNCHANGED = "MODEL_UNCHANGED"


def failed_operations(record: dict):
    """The record's `operations_failed` list, or None where it has none.

    The chain carries the list at the top level, in `local_loop`, or in
    both. None means the record does not say whether an operation failed,
    which is a different statement from an empty list.
    """
    lists = [x for x in (record.get("operations_failed"),
                         (record.get("local_loop") or {}).get(
                             "operations_failed"))
             if isinstance(x, list)]
    if not lists:
        return None
    out = []
    for x in lists:
        for f in x:
            if f not in out:
                out.append(f)
    return out


def round_row(n: int, model_in: str, process_exit, reading: str,
              why: str, record) -> dict:
    """The series record's row for one round, read from its chain record.

    `r_free_not_measured` is the local loop's list of the R-free owed and
    not measured, with the reason; None where the record does not carry
    one, which is a different statement from an empty list.
    """
    row = {"round": n, "model_in": model_in, "process_exit": process_exit,
           "reading": reading, "why": why}
    if isinstance(record, dict):
        row.update({k: record.get(k) for k in (
            "verdict", "execution", "exit", "local_stop_reason",
            "coordinates_changed", "report_before", "report_after",
            "final_model", "fetches_performed")})
        row["operations_failed"] = failed_operations(record)
        row["r_free_not_measured"] = (record.get("local_loop") or {}).get(
            "r_free_not_measured")
    return row


def _named(record: dict) -> str:
    return (f"verdict {record.get('verdict')}, execution "
            f"{record.get('execution')}, exit {record.get('exit')}")


def round_outcome(record, process_exit=None) -> tuple:
    """(reading, why) for one round, from its end-to-end record.

    `process_exit` is the chain's process status. The record's own
    `exit` field is the status the chain computed, and either being 2
    reads as FAILED.
    """
    if not isinstance(record, dict):
        return FAILED, (f"the chain wrote no record (process exit "
                        f"{process_exit})")
    execution = record.get("execution")
    if execution == "not started":
        return BLOCKED, (f"the chain stopped before editing: "
                         f"{_named(record)}; {str(record.get('why'))[:200]}")
    if (execution in ("failed", "unknown") or record.get("exit") == 2
            or process_exit == 2):
        return FAILED, (f"the round did not complete: {_named(record)}, "
                        f"stop {record.get('local_stop_reason')!r}")
    failures = failed_operations(record)
    if failures:
        first = failures[0] if isinstance(failures[0], dict) else {}
        return FAILED, (
            f"{len(failures)} operation(s) raised and the loop carried "
            f"on, so the round is not a measurement of what the loop "
            f"would do: first {first.get('operation_id')!r} "
            f"{first.get('raised')!r}; {_named(record)}")
    unchanged = (record.get("verdict") == UNCHANGED
                 and record.get("exit") == 0 and execution == "completed"
                 and not record.get("coordinates_changed"))
    judged = (execution == "completed" and record.get("coordinates_changed")
              and record.get("report_after"))
    if not (unchanged or judged):
        return INCOMPLETE, (f"the round neither completed a judged change "
                            f"nor completed without one: {_named(record)}, "
                            f"changed {record.get('coordinates_changed')}, "
                            f"second report {record.get('report_after')!r}")
    if failures is None:
        return INCOMPLETE, (
            f"the record carries no `operations_failed`, so whether an "
            f"operation failed is not established: {_named(record)}")
    unmeasured = (record.get("local_loop") or {}).get("r_free_not_measured")
    if unchanged and unmeasured:
        return INCOMPLETE, (
            "the round changed nothing while R-free was not measured for "
            + ", ".join(str(u.get("model")) for u in unmeasured
                        if isinstance(u, dict))
            + ", so the loop could not judge the routes that need it: an "
            "unmeasured required measurement is incomplete, not "
            "saturation: " + _named(record))
    if unchanged:
        return SATURATED, ("the round completed and changed nothing: "
                           + _named(record))
    return COMPARE, ("the round changed the model and the archive judged "
                     "it: " + _named(record))


def series_outcome(compared) -> tuple:
    """(reading, why) from `--compare-reports --json`, or COMPARE to go on.

    The model of the round is kept only when the latest round reads
    IMPROVED against the previous report, which the third element says.
    """
    if not isinstance(compared, dict):
        return NOT_COMPARABLE, "the comparison wrote no record", False
    last = compared.get("latest_against_previous") or {}
    improved = last.get("round") == "IMPROVED"
    sat = compared.get("saturated")
    if sat is None:
        return (NOT_COMPARABLE,
                f"{last.get('round')}: {str(last.get('why'))[:300]}",
                False)
    if sat is True:
        return (SATURATED, str(compared.get("saturation_why"))[:300],
                improved)
    if sat is False and improved:
        return COMPARE, "the latest round still improved", True
    return (NOT_COMPARABLE,
            f"saturated {sat!r} with the latest round {last.get('round')}, "
            f"which the comparison does not produce together", False)


def _partial(stem, e) -> None:
    """Keep what a timed-out child wrote, which may be bytes or text."""
    for ext, val in ((".json", e.stdout), (".err", e.stderr)):
        if isinstance(val, bytes):
            val = val.decode(errors="replace")
        pathlib.Path(str(stem) + ext + ".partial").write_text(val or "")


def _digest(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


#: What a child started in the code directory reports about the package it
#: imports: the module's own version, and the installed distribution's
#: version and `direct_url.json` (PEP 610) where that distribution is the
#: one whose files the child imported.
_DISTRIBUTION_PROBE = r"""
import importlib.metadata as md, json, pathlib
import depverdict as pkg
out = {"module_version": getattr(pkg, "__version__", None),
       "version": None, "direct_url": None}
try:
    d = md.distribution("depverdict")
except md.PackageNotFoundError:
    out["why_no_version"] = "no installed distribution of the package"
else:
    here = pathlib.Path(pkg.__file__).resolve()
    there = pathlib.Path(str(d.locate_file("depverdict/__init__.py")))
    if there.exists() and there.resolve() == here:
        out["version"] = d.version
        raw = d.read_text("direct_url.json")
        out["direct_url"] = json.loads(raw) if raw else None
    else:
        out["why_no_version"] = (
            "the installed distribution found is not the one imported "
            "(an editable install or a second copy), so its version and "
            "origin would describe other files")
print(json.dumps(out))
"""


def distribution_identity(code: pathlib.Path) -> dict:
    """The version and recorded origin of the package a child started in
    `code` imports (`_DISTRIBUTION_PROBE`).

    `direct_url` is the installer's own record: for a wheel, its archive
    digest, which the build record of that wheel maps to the commit it was
    built from; for a VCS install, the commit. Nothing here infers a commit
    the installer did not record.
    """
    try:
        r = subprocess.run([sys.executable, "-c", _DISTRIBUTION_PROBE],
                           cwd=str(code), capture_output=True, text=True,
                           timeout=120)
        lines = (r.stdout or "").strip().splitlines()
        return json.loads(lines[-1]) if lines else {
            "why_not_read": (r.stderr or "")[-300:]}
    except (OSError, subprocess.TimeoutExpired, ValueError) as e:
        return {"why_not_read": f"{type(e).__name__}: {e}"}


def code_identity(code: pathlib.Path) -> dict:
    """Which tree ran: its commit and whether it differed from it, and the
    version and recorded origin of the package it carries.

    The commit is git's answer only where `code` is the top of its own
    checkout (`git rev-parse --show-toplevel` is `code`). A directory
    inside some other repository, such as an installed package's
    site-packages under a case directory, would otherwise be given that
    repository's commit, which is not this code's; it records no commit
    and names the enclosing repository. `distribution` is
    `distribution_identity(code)`.
    """
    out = {"tree": str(code), "distribution": distribution_identity(code)}
    try:
        top = subprocess.run(
            ["git", "-C", str(code), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=60)
        head = subprocess.run(["git", "-C", str(code), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=60)
        dirty = subprocess.run(
            ["git", "-C", str(code), "status", "--porcelain",
             "--untracked-files=no"],
            capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        out["commit"] = None
        out["why_no_commit"] = f"git could not be run: {e}"
        return out
    if top.returncode != 0 or head.returncode != 0:
        out["commit"] = None
        out["why_no_commit"] = "the code tree is not a git checkout"
        return out
    toplevel = pathlib.Path(top.stdout.strip())
    if toplevel.resolve() != pathlib.Path(code).resolve():
        out["commit"] = None
        out["why_no_commit"] = (
            f"the code tree is not the top of a git checkout: it lies "
            f"inside the repository at {toplevel}, whose commit is not "
            f"this code's")
        return out
    out["commit"] = head.stdout.strip()
    out["modified_tracked_files"] = bool(dirty.stdout.strip())
    return out


def imports_from(code: pathlib.Path) -> str:
    """Where a child started in `code` imports `depverdict` from."""
    r = subprocess.run([sys.executable, "-c",
                        "import depverdict; print(depverdict.__file__)"],
                       cwd=str(code), capture_output=True, text=True,
                       timeout=120)
    lines = (r.stdout or "").strip().splitlines()
    return lines[-1] if lines else ""


def _write(path: pathlib.Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(payload, indent=1, default=str))
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True,
                    help="a name for this series, written to series.json")
    ap.add_argument("--model", required=True, help="the original input")
    ap.add_argument("--sf", required=True, help="its structure factors")
    ap.add_argument("--report", default="",
                    help="a baseline report for the input; without one, "
                         "round 1 fetches one")
    ap.add_argument("--script", default="",
                    help="the depositor's refinement script")
    ap.add_argument("--code", required=True,
                    help="the package tree to run, as a working directory")
    ap.add_argument("--out", required=True,
                    help="a new directory for this series")
    ap.add_argument("--observation", default="amplitude")
    ap.add_argument("--ligand-name", action="append", default=[],
                    metavar="CHAIN/SEQID=NAME",
                    help="the name a ligand is known by, passed to every "
                         "round; repeatable")
    ap.add_argument("--libin", default="",
                    help="a restraint dictionary passed to every round, "
                         "as the single-round --libin")
    ap.add_argument("--max-rounds", type=int, default=5)
    ap.add_argument("--timeout", type=int, default=9000,
                    help="seconds one round may take")
    ap.add_argument(CONSENT_FLAG, PACKAGE_CONSENT_FLAG, dest="consent",
                    action="store_true",
                    help="permit every round to send its model and "
                         "reflections to the wwPDB validation service; "
                         "without it nothing runs and the exit is 4")
    a = ap.parse_args(argv)

    # Refused before anything is started or written: every round sends.
    if not a.consent:
        print(f"REFUSED: every round of a series sends its model and "
              f"reflections to the wwPDB validation service. Pass "
              f"{CONSENT_FLAG} to permit it. Nothing was run or written.")
        return EXIT_NO_CONSENT

    # Every path is resolved against the caller's directory before a
    # child is started in the code directory, so a relative path names
    # the file the caller meant.
    for k in ("model", "sf", "report", "script", "out", "libin"):
        if getattr(a, k):
            setattr(a, k, str(pathlib.Path(getattr(a, k)).resolve()))
    code = pathlib.Path(a.code).resolve()
    out_dir = pathlib.Path(a.out)
    if (out_dir / "round1.json").exists():
        print(f"{out_dir} already holds a series; a new one needs a new "
              f"directory")
        return 2
    where = imports_from(code)
    try:
        rooted = pathlib.Path(where).resolve().is_relative_to(code)
    except (OSError, ValueError):
        rooted = False
    if not rooted:
        print(f"a child started in {code} imports depverdict from "
              f"{where!r}, so the rounds would not run the tree given. "
              f"Nothing was run.")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    record = {"label": a.label, "input": str(pathlib.Path(a.model)),
              "input_sha256": _digest(a.model),
              "structure_factors": a.sf,
              "structure_factors_sha256": _digest(a.sf),
              "code": {**code_identity(code), "imports_from": where},
              "runner_sha256": _digest(__file__),
              "ligand_names": list(a.ligand_name),
              # The depositor's refinement script changes every
              # refinement the series judges, so it is named with its
              # digest, beside what else each round is given.
              "script": a.script or None,
              "script_sha256": _digest(a.script) if a.script else None,
              "observation": a.observation,
              "libin": a.libin or None,
              "libin_sha256": _digest(a.libin) if a.libin else None,
              "max_rounds": a.max_rounds,
              "consent_to_send": True,
              "rounds": [], "series_verdict": None, "why": None,
              "final_model": str(pathlib.Path(a.model))}
    series_path = out_dir / "series.json"
    _write(series_path, record)

    reports = [a.report] if a.report else []
    model = str(pathlib.Path(a.model))
    verdict = why = None
    for n in range(1, a.max_rounds + 1):
        rdir = out_dir / f"round{n}"
        argv_n = [sys.executable, "-B", "-m", "depverdict", model,
                  "--end-to-end", "--sf", a.sf,
                  "--observation", a.observation,
                  *(["--validation-report", reports[-1]] if reports else []),
                  *(["--refinement-script", a.script] if a.script else []),
                  *(["--libin", a.libin] if a.libin else []),
                  *[x for nm in a.ligand_name
                    for x in ("--ligand-name", nm)],
                  *([PACKAGE_CONSENT_FLAG] if a.consent else []),
                  "--out-dir", str(rdir), "--json"]
        if n > 1:
            argv_n += ["--compare-to", str(pathlib.Path(a.model))]
        try:
            p = subprocess.run(argv_n, cwd=str(code), capture_output=True,
                               text=True, timeout=a.timeout)
        except subprocess.TimeoutExpired as e:
            _partial(out_dir / f"round{n}", e)
            why = (f"round {n}: the chain did not finish within "
                   f"{a.timeout} s; its partial output is kept")
            record["rounds"].append(round_row(n, model, None, INCOMPLETE,
                                              why, None))
            verdict = INCOMPLETE
            _write(series_path, record)
            break
        (out_dir / f"round{n}.json").write_text(p.stdout)
        (out_dir / f"round{n}.err").write_text(p.stderr)
        try:
            d = json.loads(p.stdout)
        except ValueError:
            d = None
        reading, rwhy = round_outcome(d, p.returncode)
        row = round_row(n, model, p.returncode, reading, rwhy, d)
        print(f"round {n}: {reading}. {rwhy}")
        for u in row.get("r_free_not_measured") or []:
            print(f"   R-free NOT MEASURED for {u.get('model')} "
                  f"({', '.join(u.get('roles') or [])}): "
                  f"{str(u.get('reason') or '').split(chr(10))[0][:200]}")
        for m in ((d or {}).get("archive") or {}).get("metrics", []):
            print(f"   {str(m.get('direction')):9s} "
                  f"{str(m.get('metric')):24s} "
                  f"{m.get('before')} -> {m.get('after')}")
        record["rounds"].append(row)
        _write(series_path, record)
        if reading != COMPARE:
            verdict, why = reading, f"round {n}: {rwhy}"
            break

        if not reports:
            if not d.get("report_before"):
                verdict, why = INCOMPLETE, (
                    f"round {n}: no baseline report was obtained, so "
                    f"the rounds cannot be compared")
                break
            reports.append(d["report_before"])
        reports.append(d["report_after"])
        try:
            s = subprocess.run([sys.executable, "-B", "-m", "depverdict",
                                "--compare-reports", *reports, "--json"],
                               cwd=str(code), capture_output=True,
                               text=True, timeout=a.timeout)
        except subprocess.TimeoutExpired as e:
            _partial(out_dir / f"series_after_round{n}", e)
            row["comparison"] = {"reading": INCOMPLETE, "model_kept": False,
                                 "why": f"the comparison did not finish "
                                        f"within {a.timeout} s"}
            verdict, why = INCOMPLETE, (f"round {n}: the report "
                                        f"comparison timed out")
            _write(series_path, record)
            break
        (out_dir / f"series_after_round{n}.json").write_text(s.stdout)
        try:
            ser = json.loads(s.stdout)
        except ValueError:
            ser = None
        sreading, swhy, keep = series_outcome(ser)
        # Promotion follows the held-out endpoint: a model is kept only
        # where the archive judged the round improved, whatever the net
        # change in flagged issues.
        archive = (d or {}).get("verdict")
        if archive == "WORSE_ON_THE_ARCHIVE":
            sreading, keep = ARCHIVE_WORSE, False
            swhy = ("the archive judged the round worse, so its model is "
                    "not kept and the series stops on the previous one")
        elif archive == "MIXED_ON_THE_ARCHIVE":
            sreading, keep = ARCHIVE_MIXED, False
            swhy = ("the archive judged the round mixed, so its model is "
                    "not kept automatically; the measurements are "
                    "recorded for the depositor to decide")
        elif keep and archive not in KEPT_ON_THE_ARCHIVE:
            sreading, keep = NOT_COMPARABLE, False
            swhy = (f"the archive gave no measured verdict on the round "
                    f"({archive}), so its model is not kept")
        row["comparison"] = {"reading": sreading, "why": swhy,
                             "model_kept": keep}
        if keep:
            model = d["final_model"]
            record["final_model"] = model
        last = (ser or {}).get("latest_against_previous") or {}
        first = (ser or {}).get("latest_against_input") or {}
        print(f"   compared: latest {last.get('round')} "
              f"{last.get('totals')}; against input {first.get('round')} "
              f"{first.get('totals')}; model "
              f"{'kept' if keep else 'not kept'}")
        _write(series_path, record)
        if sreading != COMPARE:
            verdict, why = sreading, f"round {n}: {swhy}"
            break
    else:
        verdict, why = UNFINISHED, (
            f"{a.max_rounds} round(s) ran and the last still improved, so "
            f"the series did not reach saturation")

    record["series_verdict"] = verdict
    record["why"] = why
    _write(series_path, record)
    print(f"series verdict: {verdict}. {why}")
    print(f"final model: {record['final_model']}")
    return EXIT.get(verdict, 3)


if __name__ == "__main__":
    raise SystemExit(main())
