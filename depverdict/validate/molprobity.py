# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""MolProbity's verdict on a model, read before a coordinate edit is kept.

The gate runs `molprobity.clashscore` and `molprobity.rotalyze` on the
model about to be written and on the model it came from, and refuses the
write when either quantity rose by more than `TOLERANCE`. The two
programs take no part in selecting any operation, so the acceptance
condition is independent of the measurements that chose the edit: a
side-chain refit can improve every quantity it selects on while adding
clashes and rotamer outliers in the residues it moved.

Both programs ship with CCP4 and run locally, so the comparison is
available before the write. On one structure, measured before and after
a side-chain refit, they run in seconds and reproduce the two
corresponding numbers of the wwPDB validation report to within `0.11`
clashscore and `0.01` percentage points, before the refit and after it.

Scope. This is not the wwPDB report: the service runs more checks and
counts clashing pairs its own way. The gate answers whether the two
quantities MolProbity computes got worse, and nothing else.

The programs are run through `depverdict.ccp4.run`, which sources the
suite's setup script in a subshell. `molprobity.clashscore` shells out
to `reduce` to add hydrogens, and without the CCP4 environment it raises
`KeyError: 'CCP4'` after printing its banner, leaving output that
carries no score. `molprobity.rotalyze` does not shell out and succeeds
in the same conditions, so without the environment the pair would
disagree for a reason unrelated to the model.

Parsing. `clashscore` prints `clashscore = N.NN` and `rotalyze` prints
`SUMMARY: N.NN% outliers`. A run that exits non-zero, prints no such
line, prints more than one, or prints a value that is not a finite
number raises `MolprobityFailed`. There is no default and no fallback,
so a missing measurement is never read as a value.

Verdicts, and which one permits a write.

  ACCEPT          both quantities were measured on both models and
                  neither rose by more than `TOLERANCE`. The write is
                  permitted.
  REFUSE          both quantities were measured and at least one rose
                  by more than `TOLERANCE`. The write is refused and
                  the record names which.
  COULD_NOT_RUN   the programs are not reachable here. Nothing was
                  measured, so this is not a pass. A caller that needs
                  the gate passes `require=True` and gets
                  `MolprobityUnavailable` instead of a verdict.
  NOT_RUN         the caller declared the write ungated. Nothing was
                  measured.
  NOT_APPLICABLE  no model was written, so there is no second model to
                  measure. Set by callers. No function here returns it.
  NOT_JUDGED      the two measurements were made by different copies
                  of MolProbity, or one names its copy and the other
                  does not. Nothing was compared. `compare` returns it
                  for measurements made separately; `gate` measures
                  both models with one copy.

An absent program gives COULD_NOT_RUN, never ACCEPT. MolProbity ships
with CCP4 and a continuous-integration runner has no CCP4, so the absent
case is the ordinary case on some machines and stays distinguishable
from a measurement.

Which copy measures. A machine can carry more than one installation of
these programs, for example one inside CCP4 and one inside Phenix, and
the copies are different builds that need not give one model the same
number. A wwPDB validation report states the build behind its own
numbers: the version of its `program` element named `molprobity`
(`4-5-2 with Phenix2.2`), or the `MolProbity` line of a PDF report's
front matter. `select` reads that version with the package's own report
readers and takes the installed copy whose suite release agrees with it
on every component the report states: Phenix `2.2.1-6174` agrees with
`Phenix2.2`, CCP4 `9.0.015` does not. Where no report is supplied, the
version cannot be read or names no suite release, or no installed copy
agrees, the copy is the fallback in `FALLBACK_RULE`, which is the copy
`find` resolves. Every measurement record carries the copy under
`molprobity_copy`: its suite, root, version, the path of each program,
and why it was chosen. `same_copy` compares the copies of two records,
and `compare` returns NOT_JUDGED rather than a verdict when they differ.

Inside the decision loop one cycle measures with one copy. The state
record's judge chooses it with `select(report)` and names it under
`independent_quality.molprobity_copy`, and the driver passes that record
to every writer that takes `molprobity_copy`, so a writer's own
pre-write gate and the judge measure with one copy and both records name
it. `gate` and `verdict_for_write` take the copy as `copy`; given one,
they run it and do not select. A writer called outside the loop with no
copy selects as `select()` does, which with no report is the fallback.

A copy's version is its suite's release as the installation states it
on disk: `lib/ccp4/MAJOR_MINOR` for CCP4 and the `PHENIX_VERSION` line
of `phenix_env.sh` for Phenix. Neither installation states a MolProbity
release of its own, so a report naming only a MolProbity release
(`4.02b-467`) agrees with no copy and the fallback applies. A copy on
PATH outside both installations carries no version and agrees with no
report.

Tolerance. Both programs print their answer rounded to two decimals and
neither offers more, so the quantity available here has a printed
precision of `0.01`. Two values each rounded to `0.01` can differ by
`0.01` when the underlying values are equal, so a bar at zero would
refuse a write for rounding alone. `TOLERANCE` is therefore `0.01`, one
unit in the last printed place, and a rise is acted on when
`after - before` exceeds it. The difference is taken between the parsed
floating-point values. A printed rise of two units or more is always
acted on. A printed rise of exactly one unit falls on either side of
the bar according to the binary representation of the two values:
`4.01 - 4.00` evaluates below `0.01` and is accepted, and `2.31 - 2.30`
evaluates above it and is refused. A rise that does not change the
printed value is not detected, because the programs do not report it.
The rise on the structure above, `1.84` clashscore and `0.82` percentage
points, is `184` and `82` times the tolerance.
"""
from __future__ import annotations

import math
import pathlib
import re
import shutil

from .. import ccp4
from .. import phenix as _phenix

#: The two programs, and the quantity each is read for.
CLASHSCORE_PROG = "molprobity.clashscore"
ROTALYZE_PROG = "molprobity.rotalyze"

#: One unit in the last place the programs print. See the module
#: docstring: a smaller bar measures rounding, not the model.
TOLERANCE = 0.01

#: Clashes per 1000 atoms, as `molprobity.clashscore` prints it on its
#: own line. Anchored at both ends so a residue line that happens to
#: contain the word cannot match.
#: The token is captured loosely and validated as a finite number
#: afterwards, so that `clashscore = nan`, which the program can print,
#: raises as a non-finite measurement rather than falling through the
#: "no line at all" branch and reporting the wrong cause.
CLASHSCORE_RE = re.compile(r"^[ \t]*clashscore[ \t]*=[ \t]*(\S+)[ \t]*$",
                           re.MULTILINE)

#: Per cent of residues whose side chain is a rotamer outlier, as
#: `molprobity.rotalyze` prints it in its summary line.
ROTAMER_RE = re.compile(
    r"^[ \t]*SUMMARY:[ \t]*(\S+?)[ \t]*%[ \t]*outliers", re.MULTILINE)

#: The quantities the gate compares, as (record key, printed name). Both
#: are "lower is better", which is why one comparison serves both.
QUANTITIES = (("clashscore", "clashscore"),
              ("rotamer_outlier_percent", "rotamer outliers (%)"))

ACCEPT = "ACCEPT"
REFUSE = "REFUSE"
COULD_NOT_RUN = "COULD_NOT_RUN"
#: The caller declared an ungated write. Nothing was measured, and the
#: record says so where a consumer reads the verdict.
NOT_RUN = "NOT_RUN"
#: No model was written, so there was no "after" to measure.
NOT_APPLICABLE = "NOT_APPLICABLE"
#: The two measurements were made by different copies of MolProbity, so
#: they were not compared.
NOT_JUDGED = "NOT_JUDGED"


class MolprobityUnavailable(RuntimeError):
    """The programs are not reachable here, so nothing was measured."""
    #: The program the judge measures with is absent (`depverdict.refusal`).
    scope = "ENVIRONMENT"


class MolprobityFailed(RuntimeError):
    """A program ran and its number could not be read. An error."""


def find(prog: str) -> str:
    """Locate a program, or raise `MolprobityUnavailable`.

    An installation that cannot be entered raises before any lookup.
    Otherwise `shutil.which` is consulted first, because a site that put
    MolProbity on PATH means that copy, and then the `bin` directory of
    the CCP4 installation this package locates. With neither, the
    function raises, and the message states that nothing was measured,
    which is a different claim from a clean result.
    """
    # An installation that cannot be entered cannot measure, wherever the
    # program file is found. `ccp4.run` is the only runner here and it
    # refuses a batch-only installation with `Ccp4NotEnterable`, a
    # RuntimeError that `gate()` does not catch. Raising
    # `MolprobityUnavailable` at this point keeps
    # `available()["can_measure"]` and `toolchain.molprobity` in agreement
    # with `ccp4.describe()["can_run_ccp4_programs"]`, and gives such an
    # installation the COULD_NOT_RUN verdict under `require=False` and
    # `MolprobityUnavailable` under `require=True`.
    if (ccp4.setup_script() is None and not ccp4.already_sourced()
            and ccp4.unsourceable_setup_script() is not None):
        raise MolprobityUnavailable(
            f"{prog} cannot be run here: "
            f"{ccp4.describe()['cannot_run_reason']}. NOTHING was measured, "
            f"which is not a pass.")
    # Repeats the check above.
    if (ccp4.setup_script() is None and not ccp4.already_sourced()
            and ccp4.unsourceable_setup_script() is not None):
        raise MolprobityUnavailable(
            f"{prog} cannot be run here: "
            f"{ccp4.describe()['cannot_run_reason']}. NOTHING was measured, "
            f"which is not a pass.")
    w = shutil.which(prog)
    if w:
        return w
    try:
        r = ccp4.root()
    except Exception as exc:                                  # noqa: BLE001
        raise MolprobityUnavailable(
            f"{prog} is not on PATH and the CCP4 installation could not "
            f"be located ({type(exc).__name__}: {exc}), so NOTHING was "
            f"measured. This is not a pass.") from exc
    if r is not None:
        cand = pathlib.Path(r) / "bin" / prog
        if cand.is_file():
            return str(cand)
    raise MolprobityUnavailable(
        f"{prog} is not on PATH and is not in the bin directory of the "
        f"CCP4 installation found here ({r}). MolProbity ships with "
        f"CCP4. NOTHING was measured, which is not a pass: the model "
        f"about to be written has not been compared with anything.")


def available() -> dict:
    """Which of the two programs can be run here, and the reason if not."""
    out = {"can_measure": True, "programs": {}, "reason": None}
    for prog in (CLASHSCORE_PROG, ROTALYZE_PROG):
        try:
            out["programs"][prog] = find(prog)
        except MolprobityUnavailable as exc:
            out["programs"][prog] = None
            out["can_measure"] = False
            out["reason"] = str(exc)
    return out


# ------------------------------------------------------ which copy runs

#: The programs a copy is located by. `molprobity.clashscore` and
#: `molprobity.rotalyze` must both be present for an installation to
#: count as a copy; `molprobity.ramalyze` is recorded where present.
COPY_PROGRAMS = (CLASHSCORE_PROG, ROTALYZE_PROG, "molprobity.ramalyze")

#: Where each suite keeps the programs, under its root, in search order.
SUITE_BIN_DIRS = {"ccp4": ("bin",), "phenix": ("phenix_bin", "bin")}

#: A suite release named inside a MolProbity version string, as in the
#: archive's `4-5-2 with Phenix2.2`.
SUITE_IN_VERSION_RE = re.compile(
    r"(phenix|ccp4)[ \t_-]*v?(\d+(?:\.\d+)*)", re.IGNORECASE)

#: The fields that identify a copy, together with the paths of the two
#: programs the gate runs. Two records whose copies agree on all of them
#: were measured by one copy.
IDENTITY_FIELDS = ("suite", "root", "version")

#: How the copy is chosen when a report does not decide it.
FALLBACK_RULE = (
    "the copy `find` resolves for each program: a copy on PATH first, "
    "because a site that put MolProbity on PATH means that copy, then "
    "the copy in the bin directory of the CCP4 installation this package "
    "locates. It applies when no report is supplied, when the report's "
    "MolProbity version cannot be read or names no suite release, and "
    "when no installed copy agrees with it. A Phenix copy that is not on "
    "PATH is chosen only by agreeing with a report")

#: What `same_copy` reports.
SAME = "SAME"
DIFFERENT = "DIFFERENT"
ONE_SIDED = "ONE_SIDED"
NOT_RECORDED = "NOT_RECORDED"


def _ccp4_unenterable() -> bool:
    """The condition under which `find` refuses a CCP4 installation."""
    return (ccp4.setup_script() is None and not ccp4.already_sourced()
            and ccp4.unsourceable_setup_script() is not None)


def _version_tuple(text) -> tuple:
    """The leading dotted number of a version string, as integers.

    `2.2.1-6174` gives `(2, 2, 1)` and `9.0.015` gives `(9, 0, 15)`. A
    string that does not start with a digit gives an empty tuple, which
    agrees with nothing.
    """
    m = re.match(r"\s*(\d+(?:\.\d+)*)", str(text or ""))
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def _suite_version(suite: str, root) -> tuple:
    """`(version, source)` of an installation, read from its own files.

    CCP4 states its release in `lib/ccp4/MAJOR_MINOR` and Phenix in the
    `PHENIX_VERSION` line of its setup script. No program is run. Where
    the file is absent or states nothing, the version is None and the
    source says why.
    """
    root = pathlib.Path(str(root))
    if suite == "ccp4":
        f = root / "lib" / "ccp4" / "MAJOR_MINOR"
        try:
            v = f.read_text(errors="replace").strip()
        except OSError:
            return None, f"{f} could not be read"
        return (v or None), str(f)
    if suite == "phenix":
        for name in ("phenix_env.sh", "phenix_env"):
            f = root / name
            try:
                text = f.read_text(errors="replace")
            except OSError:
                continue
            m = re.search(r"PHENIX_VERSION=[\"']?([^\s\"';]+)", text)
            if m:
                return m.group(1), str(f)
        return None, (f"no PHENIX_VERSION line in a setup script under "
                      f"{root}")
    return None, ("the programs are not inside a CCP4 or Phenix "
                  "installation this package recognises, so no version "
                  "is read")


def _make_copy(suite: str, root, programs: dict) -> dict:
    """One copy, as `copies` and `select` return it."""
    version, source = _suite_version(suite, root)
    name = {"ccp4": "CCP4", "phenix": "Phenix"}.get(suite)
    if name and version:
        label = f"{name} {version}"
    elif name:
        label = f"{name} at {root}, version not read"
    else:
        label = f"MolProbity on PATH at {root}, version not read"
    return {"suite": suite, "root": str(root), "version": version,
            "version_source": source, "label": label,
            "programs": {p: (str(q) if q else None)
                         for p, q in programs.items()}}


def _copy_under(suite: str, root) -> dict | None:
    """The copy inside one installation, or None where it has none."""
    progs = {}
    for prog in COPY_PROGRAMS:
        progs[prog] = None
        for sub in SUITE_BIN_DIRS[suite]:
            cand = pathlib.Path(str(root)) / sub / prog
            if cand.is_file():
                progs[prog] = str(cand)
                break
    if not (progs[CLASHSCORE_PROG] and progs[ROTALYZE_PROG]):
        return None
    return _make_copy(suite, root, progs)


def _same_file(a, b) -> bool:
    if not a or not b:
        return False
    try:
        return (pathlib.Path(str(a)).resolve()
                == pathlib.Path(str(b)).resolve())
    except OSError:
        return str(a) == str(b)


def _owner(path, found: list) -> dict | None:
    """The copy in `found` that holds the program at `path`, or None."""
    for c in found:
        if any(_same_file(path, q) for q in c["programs"].values()):
            return c
    return None


def copies() -> list:
    """Every installed copy of the programs this module runs.

    In a fixed order: the copy inside the located CCP4 installation,
    then the copy inside the located Phenix installation, then a copy
    on PATH that sits in neither. An installation counts only where
    both `molprobity.clashscore` and `molprobity.rotalyze` are present
    and its suite can be entered from here. Nothing is run: each
    version is read from the installation's own files.
    """
    out = []
    try:
        r = ccp4.root()
    except Exception:                                         # noqa: BLE001
        r = None
    if r is not None and not _ccp4_unenterable():
        c = _copy_under("ccp4", r)
        if c is not None:
            out.append(c)
    try:
        pr = _phenix.root()
    except Exception:                                         # noqa: BLE001
        pr = None
    if pr is not None and (_phenix.setup_script() is not None
                           or _phenix.already_sourced()):
        c = _copy_under("phenix", pr)
        if c is not None:
            out.append(c)
    on_path = {p: shutil.which(p) for p in COPY_PROGRAMS}
    if on_path[CLASHSCORE_PROG] and on_path[ROTALYZE_PROG] \
            and _owner(on_path[CLASHSCORE_PROG], out) is None:
        out.append(_make_copy(
            "path", pathlib.Path(on_path[CLASHSCORE_PROG]).parent, on_path))
    return out


def _default_copy() -> dict:
    """The copy `find` resolves, which is the fallback.

    Raises `MolprobityUnavailable` wherever `find` does, so a machine
    with no reachable copy measures nothing.
    """
    ramalyze = COPY_PROGRAMS[2]
    progs = {CLASHSCORE_PROG: find(CLASHSCORE_PROG),
             ROTALYZE_PROG: find(ROTALYZE_PROG)}
    try:
        progs[ramalyze] = find(ramalyze)
    except MolprobityUnavailable:
        progs[ramalyze] = None
    for c in copies():
        if all(_same_file(progs[p], c["programs"].get(p))
               for p in (CLASHSCORE_PROG, ROTALYZE_PROG)):
            return dict(c)
    return _make_copy("path", pathlib.Path(progs[CLASHSCORE_PROG]).parent,
                      progs)


def report_molprobity_version(report) -> dict:
    """The MolProbity version a wwPDB validation report states, or why not.

    An XML report is read with `depverdict.diagnose.valreport`: the
    version of its `program` element named `molprobity`. A PDF report is
    read with `depverdict.diagnose.declared_standards`: the `MolProbity`
    line of its front matter, which needs `pdftotext`. `state` is READ,
    NOT SUPPLIED or NOT READ, and only READ carries a `version`.
    """
    if not report:
        return {"state": "NOT SUPPLIED", "version": None, "source": None,
                "why": ("no validation report was supplied, so there is no "
                        "MolProbity version to match a copy against")}
    p = pathlib.Path(str(report))
    base = {"state": "NOT READ", "version": None, "source": str(report)}
    try:
        with open(p, "rb") as fh:
            head = fh.read(5)
    except OSError as exc:
        return {**base, "why": (f"the report could not be opened: "
                                f"{type(exc).__name__}: {exc}")}
    if head.startswith(b"%PDF"):
        from ..diagnose import declared_standards as _ds
        got = _ds.read(str(p))
        if got.get("state") != "read":
            return {**base, "why": (f"the PDF's front matter was not read: "
                                    f"{got.get('why')}")}
        v = ((got.get("declared") or {}).get("MolProbity") or "").strip()
        if not v:
            return {**base, "why": ("the PDF's front matter declares no "
                                    "MolProbity line")}
        return {"state": "READ", "version": v, "source": str(p),
                "read_by": ("depverdict.diagnose.declared_standards.read, "
                            "the PDF's front matter")}
    try:
        from ..diagnose.valreport import ValidationReport
        progs = ValidationReport(str(p)).programs()
    except Exception as exc:                                  # noqa: BLE001
        return {**base, "why": (f"the report did not parse as validation "
                                f"report XML: {type(exc).__name__}: "
                                f"{str(exc)[:200]}")}
    found = sorted({(x.get("version") or "").strip() for x in progs
                    if (x.get("name") or "").strip().lower() == "molprobity"}
                   - {""})
    if not found:
        return {**base, "why": ("the report declares no `program` element "
                                "named molprobity with a version")}
    if len(found) > 1:
        return {**base, "why": (f"the report declares {len(found)} "
                                f"different MolProbity versions "
                                f"({', '.join(found)}), so which one "
                                f"produced its numbers is not established")}
    return {"state": "READ", "version": found[0], "source": str(p),
            "read_by": ("depverdict.diagnose.valreport.ValidationReport."
                        "programs, the `program` element named molprobity")}


def _declared_suites(version) -> list:
    """`[(suite, version tuple)]` for each suite release a version names."""
    return [(s.lower(), _version_tuple(v))
            for s, v in SUITE_IN_VERSION_RE.findall(str(version or ""))]


def _matches(declared: list, copy: dict) -> tuple:
    """`(agrees, why)`: a copy against the suite releases a report names.

    A copy agrees when it belongs to a suite the report names and its
    version equals that release on every component the report states,
    compared as integers: `2.2.1` agrees with `2.2`, and `2.20` does not.
    """
    if not declared:
        return False, ("the report's MolProbity version names no Phenix or "
                       "CCP4 release to compare an installation with")
    if not copy.get("version"):
        return False, (f"the version of this copy was not read "
                       f"({copy.get('version_source')})")
    mine = _version_tuple(copy["version"])
    for suite, want in declared:
        if suite != copy.get("suite"):
            continue
        shown = ".".join(str(x) for x in want)
        if want and mine[:len(want)] == want:
            return True, (f"{copy['label']} agrees with the report's "
                          f"{suite} release {shown} on every component "
                          f"the report states")
        return False, (f"{copy['label']} differs from the report's {suite} "
                       f"release {shown}")
    named = ", ".join(f"{s} {'.'.join(str(x) for x in w)}"
                      for s, w in declared)
    return False, (f"the report names {named}, and this copy belongs to "
                   f"{copy.get('suite')}")


def select(report: str | None = None) -> dict:
    """The copy that measures, with why it was chosen.

    Where `report` is supplied and its MolProbity version names a suite
    release, the first copy in `copies()` order that agrees with it is
    taken. Otherwise the copy is the fallback in `FALLBACK_RULE`. The
    result is a copy as `copies` returns it, with `selected_because`,
    `matches_report` (True, False, or None where there was no version to
    compare with), the version read from the report, and every
    candidate with its own reason.

    Raises `MolprobityUnavailable` where no copy agrees and the fallback
    finds none, because then nothing can be measured.
    """
    rv = report_molprobity_version(report)
    declared = _declared_suites(rv.get("version"))
    found = copies()
    candidates, chosen, chosen_why = [], None, None
    for c in found:
        if rv.get("version") is None:
            ok, why = None, rv["why"]
        else:
            ok, why = _matches(declared, c)
        candidates.append({"label": c["label"], "suite": c["suite"],
                           "root": c["root"], "version": c["version"],
                           "matches_report": ok, "why": why})
        if ok and chosen is None:
            chosen, chosen_why = dict(c), why
    if chosen is not None:
        matched = True
        because = (f"its suite release agrees with the report's MolProbity "
                   f"version {rv['version']!r}: {chosen_why}")
    else:
        try:
            chosen = _default_copy()
        except MolprobityUnavailable as exc:
            if rv.get("version") is not None:
                raise MolprobityUnavailable(
                    f"no installed copy of MolProbity agrees with the "
                    f"report's version {rv['version']!r} ({len(found)} "
                    f"examined), and the fallback found none: {exc}") from exc
            raise
        if rv.get("version") is None:
            matched = None
            because = f"the fallback, because {rv['why']}: {FALLBACK_RULE}"
        else:
            matched = False
            because = (f"the fallback, because no installed copy agrees with "
                       f"the report's MolProbity version {rv['version']!r} "
                       f"({len(found)} examined, each with its reason under "
                       f"`candidates`), so this copy's numbers come from a "
                       f"different build from the report's: {FALLBACK_RULE}")
    chosen.update({"selected_because": because,
                   "matches_report": matched,
                   "report_molprobity_version": rv,
                   "candidates": candidates})
    return chosen


def copy_record(copy) -> dict | None:
    """A copy as a record carries it: a plain, independent copy."""
    import json
    return None if copy is None else json.loads(json.dumps(copy, default=str))


def copy_identity(copy) -> tuple | None:
    """What two copies must share to be one copy, or None for no copy."""
    if not isinstance(copy, dict) or not copy:
        return None
    progs = copy.get("programs") or {}
    return tuple(copy.get(k) for k in IDENTITY_FIELDS) + (
        progs.get(CLASHSCORE_PROG), progs.get(ROTALYZE_PROG))


def _copy_of(record):
    if not isinstance(record, dict):
        return None
    c = record.get("molprobity_copy")
    return c if isinstance(c, dict) and c else None


def _named(c) -> dict | None:
    if c is None:
        return None
    progs = c.get("programs") or {}
    return {"label": c.get("label"), "suite": c.get("suite"),
            "root": c.get("root"), "version": c.get("version"),
            "programs": {p: progs.get(p)
                         for p in (CLASHSCORE_PROG, ROTALYZE_PROG)}}


def same_copy(before, after, quantities=None) -> dict:
    """Whether two measurement records were made by one copy.

    Each record is read for `molprobity_copy`. `comparable` is False
    where the two copies differ, and where one record names a copy and
    the other names none while carrying one of `quantities` (by default
    the two quantities `compare` reads), because then whether one copy
    made both is unknown. Where neither record names a copy the state
    is NOT_RECORDED and `comparable` is True: nothing here establishes
    it either way, and the state says so rather than reading as SAME.
    """
    keys = (tuple(quantities) if quantities is not None
            else tuple(k for k, _ in QUANTITIES))
    cb, ca = _copy_of(before), _copy_of(after)
    out = {"before": _named(cb), "after": _named(ca)}
    if cb is None and ca is None:
        out.update(state=NOT_RECORDED, comparable=True, why=(
            "neither measurement names the MolProbity copy that made it, "
            "so whether one copy made both is not established here"))
        return out
    if cb is None or ca is None:
        side, bare = ("before", before) if cb is None else ("after", after)
        carried = [k for k in keys
                   if isinstance(bare, dict) and bare.get(k) is not None]
        out.update(state=ONE_SIDED, comparable=not carried, why=(
            f"the {side} measurement names no MolProbity copy and carries "
            f"{', '.join(carried)}, so whether one copy made both is "
            f"unknown" if carried else
            f"the {side} measurement names no MolProbity copy and carries "
            f"no MolProbity quantity, so nothing of MolProbity's is "
            f"compared on that side"))
        return out
    if copy_identity(cb) != copy_identity(ca):
        pb, pa = cb.get("programs") or {}, ca.get("programs") or {}
        fields = [k for k in IDENTITY_FIELDS if cb.get(k) != ca.get(k)]
        fields += [p for p in (CLASHSCORE_PROG, ROTALYZE_PROG)
                   if pb.get(p) != pa.get(p)]
        out.update(state=DIFFERENT, comparable=False, differ_in=fields, why=(
            f"the before measurement was made by {cb.get('label')} and the "
            f"after measurement by {ca.get('label')}, which differ in "
            f"{', '.join(fields)}. Two builds of MolProbity need not give "
            f"one model the same number, so a difference between them is "
            f"not a change in the model"))
        return out
    out.update(state=SAME, comparable=True,
               why=f"both measurements were made by {cb.get('label')}")
    return out


def run_program(copy: dict, prog: str, args: list, *, timeout: int,
                cwd: str | None = None) -> tuple:
    """Run one program of `copy` in its own suite. `(CompletedProcess, how)`.

    A CCP4 copy, and a copy on PATH, is run through `depverdict.ccp4.run`,
    which sources CCP4's setup script. A Phenix copy is run through
    `depverdict.phenix.run`, which sources Phenix's, because a build's
    programs read their own suite's environment: `molprobity.clashscore`
    runs that suite's `reduce`.
    """
    exe = (copy.get("programs") or {}).get(prog)
    if not exe:
        raise MolprobityUnavailable(
            f"{prog} is not in the selected MolProbity copy "
            f"({copy.get('label')}), so it was not run and NOTHING was "
            f"measured, which is not a pass.")
    argv = [str(exe), *[str(a) for a in args]]
    if copy.get("suite") == "phenix":
        got = _phenix.run(argv, timeout=timeout, cwd=cwd)
        if got is None:
            raise MolprobityUnavailable(
                f"the Phenix installation holding {exe} could not be "
                f"entered: no setup script was found and Phenix is not on "
                f"PATH. NOTHING was measured, which is not a pass.")
        return got
    return ccp4.run(argv, timeout=timeout, cwd=cwd)


def _one_number(pattern, text: str, prog: str, what: str,
                stderr: str) -> float:
    """Exactly one match, or raise. No default and no fallback."""
    hits = pattern.findall(text or "")
    if not hits:
        raise MolprobityFailed(
            f"{prog} ran and printed no line this could read {what} "
            f"from. Expected a line matching {pattern.pattern!r}. "
            f"NOTHING was measured and nothing may be concluded from "
            f"that. Last of its output:\n"
            f"  stdout: {(text or '')[-400:]!r}\n"
            f"  stderr: {(stderr or '')[-400:]!r}")
    if len(hits) > 1:
        raise MolprobityFailed(
            f"{prog} printed {len(hits)} values for {what} ({hits}), so "
            f"which one describes the model is a question this cannot "
            f"answer. A file carrying more than one model is the usual "
            f"cause. NOTHING was measured.")
    try:
        v = float(hits[0])
    except ValueError as exc:
        raise MolprobityFailed(
            f"{prog} printed {hits[0]!r} for {what}, which is not a "
            f"number. NOTHING was measured.") from exc
    if not math.isfinite(v):
        raise MolprobityFailed(
            f"{prog} printed {hits[0]!r} for {what}, which is not "
            f"finite. NOTHING was measured.")
    return v


def _run(prog: str, model: str, timeout: int, copy: dict | None = None):
    """Run one program of one copy, or say which step failed.

    `copy` is a copy as `select` returns it. Without one, `select()`
    chooses, which with no report is the copy `find` resolves.
    """
    if copy is None:
        copy = select()
    exe = (copy.get("programs") or {}).get(prog) or prog
    p = pathlib.Path(model)
    if not p.is_file():
        raise MolprobityFailed(
            f"{model} is not a file, so {prog} was not run and NOTHING "
            f"was measured.")
    # A multi-block mmCIF is reduced to its coordinate block first. These
    # programs read no model from a multi-block file and exit 1 with
    # "0 model(s) found", while gemmi reads the same file correctly, so
    # the failure would read as a broken model rather than an unsupported
    # container. REFMAC's output carries its restraint dictionary
    # alongside the coordinates, so a `refmacat` model is a typical case.
    import tempfile

    from ..geometry.rotamer import single_block_copy
    # One scratch directory serves as the copy's home and as the
    # program's working directory, and is removed afterwards. The copy is
    # a full set of coordinates, so none is left behind under the
    # temporary directory. `molprobity.clashscore` writes
    # `reduce_fail.pdb` to its working directory when reduce cannot be
    # run, so that file goes to the scratch directory rather than to the
    # directory depverdict was started in. `ligand/restraints.py` passes its
    # own output directory for the same reason.
    scratch = tempfile.mkdtemp(prefix="mp_single_")
    try:
        use, note = single_block_copy(str(p), scratch=scratch)
        # The path is made absolute because the program runs with
        # `cwd=scratch`. `single_block_copy` returns its copy where it
        # made one and the input path unchanged where the file is already
        # single block, which is the common case. A relative input would
        # then resolve against the scratch directory, where the file is
        # not, and the program would exit 1 having read no model.
        use = str(pathlib.Path(use).resolve())
        try:
            cp, how = run_program(copy, prog, [use], timeout=timeout,
                                  cwd=scratch)
        except FileNotFoundError as exc:
            raise MolprobityUnavailable(
                f"{exe} was found and could not be executed ({exc}). "
                f"NOTHING was measured.") from exc
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if cp.returncode != 0 and note:
        raise MolprobityFailed(
            f"{prog} exited {cp.returncode} on {use}, which was {note}. "
            f"NOTHING was measured. stderr: "
            f"{(cp.stderr or '').strip()[-300:]}")
    if cp.returncode != 0:
        raise MolprobityFailed(
            f"{prog} exited {cp.returncode} on {p.name} after being "
            f"entered {how}. NOTHING was measured, and an output "
            f"carrying no number is not a good number. "
            f"KeyError: 'CCP4' here means the suite environment did not "
            f"reach the program, not that the model is clean.\n"
            f"  stdout: {(cp.stdout or '')[-600:]}\n"
            f"  stderr: {(cp.stderr or '')[-600:]}")
    return cp, how


def _heavy_parent(atom: str) -> str | None:
    """The stem of the heavy atom a hydrogen rides on, or the atom itself.

    PDB naming gives a hydrogen its parent's branch letters with the
    element replaced, so `HG2` rides on `CG`, `HH11` on `NH1`, `HB3` on
    `CB`, `HA` on `CA`. The parent's element is not recoverable from the
    name alone (`HG` could ride on `CG`, `NG`, `OG` or `SG`), so what is
    returned is the stem without an element (`G`, `H1`, `B`, `A`), and
    `resolve_parents` matches it against the heavy atoms of the residue.
    A name is read as a hydrogen when it begins with `H` or `D`. Any
    other name is returned stripped and in upper case.

    One trailing digit is read as the hydrogen's own index and dropped.
    Where that digit belongs to the parent (`HD1` on `CD1` of a
    phenylalanine), the stem matches no atom and `resolve_parents`
    reports the parent as unresolved.

    None is returned for a hydrogen whose name carries no branch
    letters, such as a backbone `H`, so that the contact stays
    unmeasured rather than being attributed to another atom.
    """
    a = atom.strip().upper()
    if not a or a[0] not in ("H", "D"):
        return a                      # already heavy
    stem = a[1:]
    if not stem:
        return None
    # Trailing numerals distinguish the hydrogens on one parent (HB2,
    # HB3) and are not part of the parent's name, unless the parent is
    # itself numbered (HH11 -> NH1). One trailing digit is dropped. Of
    # two, the first is kept as the parent's own index.
    if len(stem) >= 2 and stem[-1].isdigit() and stem[-2].isdigit():
        stem = stem[:-1]
    elif stem[-1].isdigit():
        stem = stem[:-1]
    return stem or None


def resolve_parents(pair: dict, st) -> dict:
    """Resolve a contact's parent stems against the model's own atoms.

    A hydrogen's name gives its parent's branch letters but not the
    parent's element: `HG` could ride on `CG`, `OG`, `NG` or `SG`. So
    the stem is matched against the heavy atoms the residue carries. A
    single match is taken. Of several, the shortest is taken when it is
    the stem plus one element letter. Otherwise, when nothing matches,
    and for a hydrogen that has no stem, the parent is left unresolved
    and the reason is recorded in `parent_unresolved`.

    An unresolved parent marks a contact whose evidence cannot be
    located. The caller reports it as such rather than judging another
    atom.
    """
    out = dict(pair)
    resolved, why = [], []
    for (ch, num, _a), stem in zip(pair.get("atoms_at", ()),
                                   pair.get("parent_stems", ())):
        if stem is None:
            resolved.append(None)
            why.append("the hydrogen's name carries no parent stem")
            continue
        names = []
        for chain in st[0]:
            if chain.name != ch:
                continue
            for res in chain:
                if res.seqid.num != num:
                    continue
                names = [a.name.strip() for a in res
                         if not a.name.strip().upper().startswith(("H", "D"))]
        hits = [n for n in names if n.upper().endswith(stem.upper())]
        # A single match is taken. Of several, the shortest is taken when
        # it is the stem plus one element letter: for stem `A`, `CA` is
        # taken over `C2A`.
        hits.sort(key=len)
        if len(hits) == 1 or (hits and len(hits[0]) == len(stem) + 1):
            resolved.append((ch, num, hits[0]))
            why.append("")
        elif not hits:
            resolved.append(None)
            why.append(f"no heavy atom in {ch}/{num} ends with {stem!r}")
        else:
            resolved.append(None)
            why.append(f"{len(hits)} heavy atoms in {ch}/{num} end with "
                       f"{stem!r} ({', '.join(hits[:4])}), so the parent "
                       f"is ambiguous and was not guessed")
    out["parents_at"] = resolved
    out["parent_unresolved"] = [w for w in why if w]
    return out


#: The widths of one atom in a row of MolProbity's contact list, as the
#: program prints it (`mmtbx.validation.atom_info.id_str`): chain 2,
#: residue number 4, insertion code 1, alternate location 1, residue name
#: 3, a space, atom name 4. A row is two such atoms, a space, then
#: ` :` and the overlap.
CLASH_ATOM_WIDTH = 16


def _clash_atom(field: str):
    """`(chain, number, insertion code, altloc, residue name, atom name)`
    of one atom printed at `CLASH_ATOM_WIDTH`, or None where the field
    does not read at those widths."""
    if len(field) != CLASH_ATOM_WIDTH or field[11] != " ":
        return None
    chain, num = field[0:2].strip(), field[2:6].strip()
    icode, alt = field[6].strip(), field[7].strip()
    name, atom = field[8:11].strip(), field[12:16].strip()
    try:
        num = int(num)
    except ValueError:
        return None
    if not chain or not name or not atom or " " in atom or " " in name:
        return None
    return chain, str(num), icode, alt, name, atom


def clash_row(line: str):
    """One row of MolProbity's contact list read at the widths the
    program prints, as `(atom, atom, overlap)` with each atom as
    `_clash_atom` returns it, or None where the row does not read at those
    widths. A residue name of one to three characters of any kind (SO4,
    ZN, K), a two-character chain and an insertion code are read; the
    pattern `clash_pairs` falls back to reads none of them."""
    s = line.rstrip("\n")
    w = CLASH_ATOM_WIDTH
    if len(s) < 2 * w + 3 or s[w] != " ":
        return None
    a, b = _clash_atom(s[:w]), _clash_atom(s[w + 1:2 * w + 1])
    rest = s[2 * w + 1:].strip()
    if a is None or b is None or not rest.startswith(":"):
        return None
    try:
        ov = float(rest[1:].strip())
    except ValueError:
        return None
    return a, b, ov


def clash_pairs(model: str, timeout: int = 1800, *,
                copy: dict | None = None) -> dict:
    """The individual contacts, not the score.

    The clashscore is one figure over a whole structure, and a rule
    written on it cannot say which contact moved or whether a contact is
    one the data can adjudicate at all. The pairs are what a judgement
    layer needs: each carries its two atoms, so the evidence under each
    can be measured.

    Returns `pairs` as dicts with `atoms_at` in the shape
    `diagnose.flag_evidence.decide_flag` expects, so the two compose
    without a translation step that could mis-map a residue.

    The state is `NOT MEASURED` when the run raises for any reason or
    its output carries no 'Bad Clashes' section, because an empty `pairs`
    list from a failed run is indistinguishable from a model with no
    clashes. Rows of that section that cannot be parsed are counted in
    `rows_unparsed`.

    `copy` is the MolProbity copy to run, as `select` returns it; without
    one `select()` chooses. A MEASURED result names it under
    `molprobity_copy`.
    """
    import re as _re
    try:
        if copy is None:
            copy = select()
        out = _run("molprobity.clashscore", model, timeout, copy=copy)
    except Exception as exc:                                  # noqa: BLE001
        return {"state": "NOT MEASURED",
                "why": f"{type(exc).__name__}: {exc}", "pairs": []}
    # `_run` returns (CompletedProcess, how), not a string.
    cp = out[0] if isinstance(out, tuple) else out
    text = getattr(cp, "stdout", "") or ""
    if "Bad Clashes" not in text:
        return {"state": "NOT MEASURED",
                "why": ("the output carries no 'Bad Clashes' section, so "
                        "the contacts could not be read. An empty list "
                        "here would be indistinguishable from a clean "
                        "model."),
                "pairs": []}

    # ' A 217 AARG  HG2  A 217 AARG HH11 :0.661'. Read at the widths the
    # program prints (`clash_row`); a row that does not fit them is tried
    # against this pattern, and a row neither reads is counted unparsed.
    row = _re.compile(
        r"^\s*(\S)\s*(\d+)\s*(\S{0,1}[A-Z]{3})\s+(\S+)\s+"
        r"(\S)\s*(\d+)\s*(\S{0,1}[A-Z]{3})\s+(\S+)\s*:\s*([0-9.]+)\s*$")
    pairs, unparsed = [], 0
    started = False
    for line in text.splitlines():
        if "Bad Clashes" in line:
            started = True
            continue
        if not started or not line.strip():
            continue
        got = clash_row(line)
        if got is None:
            m = row.match(line)
            if m:
                c1, n1, r1, a1, c2, n2, r2, a2, ov = m.groups()
                got = ((c1, n1, "", r1[:-3], r1[-3:], a1),
                       (c2, n2, "", r2[:-3], r2[-3:], a2), ov)
        if got is None:
            if line.lstrip().startswith(("clashscore", "Using", "Adding")):
                continue
            unparsed += 1
            continue
        (c1, n1, i1, l1, r1, a1), (c2, n2, i2, l2, r2, a2), ov = got

        # Each contact carries the stem of the heavy atom a hydrogen
        # rides on, because a riding hydrogen has no density of its own.
        # MolProbity adds hydrogens itself to find contacts, and a model
        # deposited without hydrogens holds no atom at those positions,
        # so evidence at the hydrogen cannot be assessed (22 of 24
        # contacts on one structure examined). The heavy atom the
        # hydrogen rides on is in the file, and the naming convention
        # gives it: a hydrogen is named for its parent with the element
        # letter replaced, so HG2 rides on CG, HH11 on NH1, HB3 on CB.
        # Where the parent cannot be named the contact stays unmeasured
        # and is reported as such.
        pairs.append({
            "kind": "clash",
            "overlap": float(ov),
            "atoms_at": [(c1, int(n1), a1), (c2, int(n2), a2)],
            # The residue name and the alternate location are separate
            # fields of the row (`clash_row`). A slice of a joined field
            # is not used, because `lstrip("AB")` removes every leading A
            # or B and would turn `ASP` into `SP` and `ALA` into `LA`.
            "residues": [f"{c1}/{r1}{n1}{i1}", f"{c2}/{r2}{n2}{i2}"],
            "resnames": [r1, r2],
            "icodes": [i1, i2],
            "altloc": [l1, l2],
            # The stem, not an atom name. `HG2` rides on `CG`, and the
            # element is not in the hydrogen's name, so the stem is
            # resolved against the residue that exists rather than
            # guessed here. `resolve_parents` does that.
            "parent_stems": [_heavy_parent(a1), _heavy_parent(a2)],
            "intra_residue": (c1 == c2 and int(n1) == int(n2)
                              and i1 == i2),
            "has_hydrogen": a1.startswith(("H", "D")) or
                            a2.startswith(("H", "D")),
        })
    return {"state": "MEASURED", "pairs": pairs,
            "n_pairs": len(pairs), "rows_unparsed": unparsed,
            "molprobity_copy": copy_record(copy),
            "what_this_is": (
                "individual contacts at or above MolProbity's bad-clash "
                "bar, with each atom named so the evidence under it can "
                "be measured. `rows_unparsed` is reported because a row "
                "this reader does not understand is a contact missing "
                "from the list, not a contact that does not exist.")}


def clashscore(model: str, timeout: int = 1800, *,
               copy: dict | None = None) -> dict:
    """All-atom clashscore, with the contact lines the program printed.

    `copy` is the MolProbity copy to run, as `select` returns it; without
    one `select()` chooses. The record names it under `molprobity_copy`.
    """
    if copy is None:
        copy = select()
    cp, how = _run(CLASHSCORE_PROG, model, timeout, copy=copy)
    value = _one_number(CLASHSCORE_RE, cp.stdout, CLASHSCORE_PROG,
                        "the clashscore", cp.stderr)
    # The contact lines are context, not a gate term. They are what the
    # program lists above its score, and they are recorded because they
    # name the residues. The wwPDB report's "clashing pairs" is a
    # separate count, and no correspondence with it is asserted here.
    contacts = []
    for line in (cp.stdout or "").splitlines():
        if ":" in line and CLASHSCORE_RE.match(line) is None \
                and line.startswith(" "):
            contacts.append(line.rstrip())
    return {"program": CLASHSCORE_PROG, "entered": how,
            "molprobity_copy": copy_record(copy),
            "model": str(model), "clashscore": value,
            "contact_lines_printed": len(contacts),
            "contact_lines": contacts}


def rotamer_outliers(model: str, timeout: int = 1800, *,
                     copy: dict | None = None) -> dict:
    """Per cent of side chains rotalyze calls outliers.

    `copy` is the MolProbity copy to run, as `select` returns it; without
    one `select()` chooses. The record names it under `molprobity_copy`.
    """
    if copy is None:
        copy = select()
    cp, how = _run(ROTALYZE_PROG, model, timeout, copy=copy)
    value = _one_number(ROTAMER_RE, cp.stdout, ROTALYZE_PROG,
                        "the rotamer outlier percentage", cp.stderr)
    return {"program": ROTALYZE_PROG, "entered": how,
            "molprobity_copy": copy_record(copy),
            "model": str(model), "rotamer_outlier_percent": value}


RAMALYZE_PROG = "molprobity.ramalyze"
#: The program's own summary line, which states the three counts and
#: the number of residues evaluated.
RAMALYZE_RE = re.compile(
    r"^\s*SUMMARY:\s*(\d+)\s+Favored,\s*(\d+)\s+Allowed,\s*(\d+)\s+"
    r"Outlier\s+out of\s+(\d+)\s+residues", re.M)


#: The alternate locations ramalyze's summary counts a residue from: the
#: blank one, or `A` where the residue has conformers. Its rows list every
#: conformer, so the rows compared with the summary are these alone.
RAMALYZE_COUNTED_ALTLOCS = ("", "A")


def ramachandran_outliers(model: str, timeout: int = 1800, *,
                          copy: dict | None = None) -> dict:
    """How many residues ramalyze calls Ramachandran outliers, and which.

    The count is read from the program's own summary line and the
    residues from its own rows. Exactly one summary line is required: a
    file carrying more than one model prints several, and this raises
    `MolprobityFailed` rather than choose among them. It also raises
    when the number of rows marked as outliers differs from the count
    in the summary, counted by the summary's own rule.

    THE SUMMARY'S RULE. ramalyze counts each residue once, from its
    blank or `A` conformer ("altloc A where applicable"), while its rows
    list every conformer. The rows compared with the summary are
    therefore the outlier rows of distinct residues whose alternate
    location is blank or `A` (`RAMALYZE_COUNTED_ALTLOCS`). Every outlier
    row, `B` and later conformers included, is kept in `outliers` with
    its `altloc`, and `n_outlier_rows` says how many there were.

    `copy` is the MolProbity copy to run, as `select` returns it; without
    one `select()` chooses. The record names it under `molprobity_copy`.
    """
    if copy is None:
        copy = select()
    cp, how = _run(RAMALYZE_PROG, model, timeout, copy=copy)
    hits = RAMALYZE_RE.findall(cp.stdout or "")
    if len(hits) != 1:
        raise MolprobityFailed(
            f"{RAMALYZE_PROG} printed {len(hits)} summary line(s) of "
            f"the form 'N Favored, N Allowed, N Outlier out of N "
            f"residues', and exactly one was expected. NOTHING was "
            f"measured. Last of its output: "
            f"{(cp.stdout or '')[-300:]!r}")
    favored, allowed, outliers, residues = (int(x) for x in hits[0])
    rows, counted = [], set()
    for line in (cp.stdout or "").splitlines():
        parts = line.split(":")
        if len(parts) >= 6 and parts[4].strip().upper() == "OUTLIER":
            rid = parts[0]
            # The residue field ends in the alternate location and the
            # three-letter name (`%2s%4s%1s%1s%3s`, chain, number,
            # insertion code, altloc, name), so both are read from the
            # right, whatever the chain name's length.
            alt = rid[-4].strip() if len(rid) >= 4 else ""
            rows.append({"residue": " ".join(rid.split()),
                         "altloc": alt,
                         "phi": parts[2].strip(), "psi": parts[3].strip(),
                         "type": parts[5].strip()})
            if alt in RAMALYZE_COUNTED_ALTLOCS:
                counted.add(rid[:-4])
    if len(counted) != outliers:
        raise MolprobityFailed(
            f"{RAMALYZE_PROG} states {outliers} outlier(s) in its "
            f"summary and {len(counted)} distinct residue(s) of its rows "
            f"with a blank or A conformer are marked as one "
            f"({len(rows)} outlier row(s) in all), so its output was not "
            f"read correctly. NOTHING was measured.")
    return {"program": RAMALYZE_PROG, "entered": how, "model": str(model),
            "molprobity_copy": copy_record(copy),
            "n_outliers": outliers, "n_allowed": allowed,
            "n_favored": favored, "n_residues": residues,
            "n_outlier_rows": len(rows),
            "outliers": rows}


def measure(model: str, timeout: int = 1800, *, copy: dict | None = None,
            report: str | None = None) -> dict:
    """Both quantities on one model, by one copy. Raises rather than
    returning a gap.

    `copy` is the MolProbity copy to run, as `select` returns it. Without
    one, `select(report)` chooses: the copy whose version agrees with the
    MolProbity version `report` states, or the fallback. Both programs
    run from that copy, and the record carries it under
    `molprobity_copy`, with its version and why it was chosen.
    """
    if copy is None:
        copy = select(report)
    c = clashscore(model, timeout=timeout, copy=copy)
    r = rotamer_outliers(model, timeout=timeout, copy=copy)
    return {"model": str(model),
            "clashscore": c["clashscore"],
            "rotamer_outlier_percent": r["rotamer_outlier_percent"],
            "contact_lines_printed": c["contact_lines_printed"],
            # The resolved path of each program, not its name, taken from
            # the copy that ran them. `molprobity_copy` names that copy:
            # its suite, root and version, and why it was chosen.
            "programs": {CLASHSCORE_PROG:
                         copy["programs"].get(CLASHSCORE_PROG),
                         ROTALYZE_PROG: copy["programs"].get(ROTALYZE_PROG)},
            "molprobity_copy": copy_record(copy),
            "entered": {CLASHSCORE_PROG: c["entered"],
                        ROTALYZE_PROG: r["entered"]},
            "clashscore_detail": c}


def compare(before: dict, after: dict, tolerance: float = TOLERANCE) -> dict:
    """ACCEPT or REFUSE two measurements. No program is run here.

    Separated from `measure` so that both branches can be exercised on
    constructed numbers, including a rise of exactly `tolerance`, which
    is the boundary and which a real pair of models cannot be made to
    land on. A quantity missing from either measurement raises
    `MolprobityFailed`.

    Two measurements made by different copies of MolProbity are not
    compared: the verdict is NOT_JUDGED and `copy_check` names the two
    copies. See `same_copy`.
    """
    copy_check = same_copy(before, after)
    if not copy_check["comparable"]:
        return {
            "verdict": NOT_JUDGED,
            "tolerance": tolerance,
            "before": {k: before.get(k) for k, _ in QUANTITIES},
            "after": {k: after.get(k) for k, _ in QUANTITIES},
            "deltas": {},
            "risen": [],
            "copy_check": copy_check,
            "why": ("the two measurements were not made by one copy of "
                    "MolProbity, so they were not compared and this is "
                    "NOT a pass: " + copy_check["why"]),
            "what_this_does_not_establish": (
                "anything about either model relative to the other. "
                "Measure both models with one copy to compare them."),
        }
    deltas, risen = {}, []
    for key, name in QUANTITIES:
        if before.get(key) is None or after.get(key) is None:
            which = "before" if before.get(key) is None else "after"
            raise MolprobityFailed(
                f"{name} is missing from the {which} measurement, so the "
                f"two models were not compared on it. NOTHING was "
                f"established.")
        d = float(after[key]) - float(before[key])
        deltas[key] = d
        if d > tolerance:
            risen.append(
                f"{name} {float(before[key]):.2f} -> {float(after[key]):.2f} "
                f"({d:+.2f})")
    verdict = REFUSE if risen else ACCEPT
    return {
        "verdict": verdict,
        "tolerance": tolerance,
        "tolerance_means": (
            f"both programs print two decimals, so a difference of "
            f"{tolerance} can come from rounding alone and is not acted "
            f"on. A genuine rise of {tolerance} or less is invisible "
            f"here because the programs do not report it."),
        "before": {k: before.get(k) for k, _ in QUANTITIES},
        "after": {k: after.get(k) for k, _ in QUANTITIES},
        "deltas": deltas,
        "risen": risen,
        "copy_check": copy_check,
        "why": ("; ".join(risen) if risen else
                "neither quantity rose by more than the tolerance"),
        "what_this_does_not_establish": (
            "that the model is correct, that the archive will agree, or "
            "that anything the operation targeted improved. These are "
            "two of MolProbity's quantities and nothing else."),
    }


def gate(before_model: str, after_model: str, *, require: bool = False,
         tolerance: float = TOLERANCE, timeout: int = 1800,
         report: str | None = None, copy: dict | None = None) -> dict:
    """Measure both models and say whether the write may be kept.

    `require=True` turns an absent toolchain into `MolprobityUnavailable`
    rather than a `COULD_NOT_RUN` verdict, which is how a caller that
    needs the gate says so. With `require` false the caller gets
    `COULD_NOT_RUN`, which is not a pass: nothing was measured.

    A program that is present and fails raises `MolprobityFailed`
    whatever `require` says, so that a broken toolchain is not reported
    as an absent one.

    One copy measures both models. It is `copy` where the caller passes
    one, which inside the loop is the copy the cycle's judge selected,
    and otherwise it is chosen once by `select(report)`. Either way it is
    named in the result under `molprobity_copy`.
    """
    try:
        if copy is None:
            copy = select(report)
        b = measure(before_model, timeout=timeout, copy=copy)
        a = measure(after_model, timeout=timeout, copy=copy)
    except MolprobityUnavailable as exc:
        if require:
            raise
        return {
            "verdict": COULD_NOT_RUN,
            "tolerance": tolerance,
            "before_model": str(before_model),
            "after_model": str(after_model),
            "reason": str(exc),
            "why": ("the MolProbity programs are not reachable here, so "
                    "the two models were not compared. This is NOT a "
                    "pass: nothing was measured, and the write it was "
                    "asked about has not been judged by anything."),
            "what_this_does_not_establish": (
                "anything at all about either model."),
        }
    out = compare(b, a, tolerance=tolerance)
    out.update({"before_model": str(before_model),
                "after_model": str(after_model),
                "before_measurement": b, "after_measurement": a,
                "programs": b["programs"],
                "molprobity_copy": b["molprobity_copy"]})
    return out


def verdict_for_write(before_model: str, after_model: str, *,
                      run: bool = True, require: bool = False,
                      tolerance: float = TOLERANCE,
                      timeout: int = 1800,
                      report: str | None = None,
                      copy: dict | None = None) -> dict:
    """The verdict a coordinate writer records, ungated case included.

    One function so that every writer's record carries the same shape
    and the declared-ungated case cannot be written as an absence. A
    consumer reading `verdict` gets one of ACCEPT, REFUSE,
    COULD_NOT_RUN or NOT_RUN, and only the first permits the write.
    `copy` is the MolProbity copy to measure with, as `gate` takes it.
    """
    if not run:
        if require:
            raise ValueError(
                "the gate was switched off and required in the same "
                "call. One says the model will not be compared with the "
                "model it came from and the other says the comparison "
                "must happen. Nothing was written.")
        return {
            "verdict": NOT_RUN,
            "before_model": str(before_model),
            "after_model": str(after_model),
            "why": ("the caller declared that this write would not be "
                    "gated, so the model was not compared with the one "
                    "it came from. NOTHING was measured, which is not a "
                    "pass: neither the clashscore nor the rotamer "
                    "outliers of the written model are known here."),
            "what_this_does_not_establish": (
                "anything at all about either model."),
        }
    return gate(before_model, after_model, require=require,
                tolerance=tolerance, timeout=timeout, report=report,
                copy=copy)
