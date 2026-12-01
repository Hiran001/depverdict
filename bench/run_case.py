#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Process one deposition package as a case in the evaluation series.

One deposition can show that the cross-file comparison finds something. It
cannot show how often there is something to find, nor what the check does on
a package where the documents agree. A series of independently prepared
packages answers both, provided every case is processed the same way and
recorded before its outcome is examined.

Written per case, into `bench/cases/<name>.json`:

  * the digest of every file in the package, taken before the run, so the
    inputs a result rests on are identifiable later;
  * which file was used as which input, with the digest of the model and of
    the reflection file that reached the checker, and how each role was
    arrived at: named on the command line, or the only candidate;
  * which files were not used at all, and separately which were supplied
    and not resolved, because a package carrying no reflection data and one
    carrying a reflection file this could not classify are different facts;
  * the full depverdict result and the computed verdict;
  * the stage history: enrolment, every stop with its reason, the selection
    and the processing;
  * the provenance stamp: command, platform, versions, source digests;
  * an `adjudication` block, left empty, for the depositor's own judgement
    of each finding. That block is filled in afterwards and by a person,
    and its fields are separate from the program's output so that nothing
    the program produced can be taken for a human verdict.

The record only grows. The case is enrolled before any file is selected,
and every run after that appends: a stop appends its reason, and a success
appends the selection and the processing. Resolving an ambiguous selection
with `--model` therefore keeps the enrolment time and the stage that
recorded the stop, which show how the series was assembled. A record that
the completion rule in `summarise_cases.is_processed` reads as processed is
refused rather than replaced, and one name holds one package.

Scope. No judgement is made about whether a finding is correct. A finding
on a package is a candidate, and the value of the series comes from the
adjudication, not from the count.

    ./.venv/bin/python -I bench/run_case.py PACKAGE_DIR --name CASE_NAME
        [--model FILE] [--sf FILE] [--report FILE] [--out DIR]

The package directory is read only. Nothing is written inside it.
"""
from __future__ import annotations

import argparse
import json
import gemmi
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

OUT = ROOT / "bench" / "cases"

# How a file in a package is assigned to an input role. Extension first,
# then content, and anything unmatched is listed as unused rather than
# guessed at. A file the case did not read is coverage the case does not
# have, so it is named.
MODEL_EXT = {".cif", ".mmcif", ".pdb", ".ent"}
CIF_EXT = {".cif", ".mmcif"}
PDB_EXT = {".pdb", ".ent"}
SF_EXT = {".mtz", ".sf", ".hkl"}
TEXT_EXT = {".md", ".txt", ".rst"}
REPORT_HINT = ("valid", "report", "wwpdb")

#: The categories that decide an mmCIF's role, as a parser reports them.
#: `get_mmcif_category_names` returns them with the trailing dot.
REFLN_CATEGORIES = ("_refln.", "_diffrn_refln.")
ATOM_CATEGORY = "_atom_site."


def _cif_role(path) -> tuple[str, str]:
    """The role an mmCIF declares, as (role, why).

    Role is "model", "sf", "both", "unknown" or "unreadable". `why`
    names the evidence and is written into the record, so that a file
    this did not resolve says what it looked like rather than only that
    it was not used.

    The categories are taken from a CIF parser rather than from a text
    search, so a comment that names a category is not read as one and a
    long header cannot hide one. The whole file is parsed, which takes
    about 7 ms for a 697 kB reflection file.

    ON NOTHING: an empty file, or one declaring no category, returns
    "unknown" with the count of categories found, which is not a role.
    The caller lists such a file as supplied and unresolved rather than
    giving it a role or passing over it, so that a package is not
    recorded as having been run without data it was given.
    """
    try:
        doc = gemmi.cif.read(str(path))
    except Exception as e:                                 # noqa: BLE001
        # A file the parser refuses is reported as "unreadable", apart
        # from "unknown", which is a file that parsed and declared
        # neither category.
        return "unreadable", f"{type(e).__name__}: {e}"
    # Category names are case-folded before they are compared. The IUCr
    # syntax declares a data name case-insensitive, so `_REFLN.INDEX_H`
    # is the same name as `_refln.index_h`, and a reflection file written
    # in upper case declares the same categories as one in lower case.
    #
    # Only the names are folded. A data value is case-sensitive: an atom
    # name, an element symbol, a chain id and a space-group symbol all
    # depend on their case, so nothing here touches values.
    cats = set()
    for block in doc:
        cats.update(c.lower() for c in block.get_mmcif_category_names())
    refln = sorted(c for c in cats
                   if c in {q.lower() for q in REFLN_CATEGORIES})
    atoms = ATOM_CATEGORY.lower() in cats
    if refln and not atoms:
        return "sf", f"declares {', '.join(refln)}"
    if atoms and not refln:
        return "model", f"declares {ATOM_CATEGORY}"
    if atoms and refln:
        # A file carrying both categories is ambiguous and is reported
        # as "both". It is not decided here: naming it with --model or
        # --sf resolves it as a recorded decision.
        return "both", (f"declares {ATOM_CATEGORY} and "
                        f"{', '.join(refln)}")
    return "unknown", (f"declares neither {ATOM_CATEGORY} nor "
                       f"{' nor '.join(REFLN_CATEGORIES)} "
                       f"({len(cats)} categories)")


def _pdb_role(path) -> tuple[str, str]:
    """The role a PDB-format file declares, as (role, why).

    A PDB-format file carries no mmCIF category, so it has a test of
    its own: it is a model if it carries an ATOM or HETATM record. The
    role is read from the records and not from the suffix.
    """
    try:
        with path.open(errors="ignore") as fh:
            for n, line in enumerate(fh):
                if line.startswith(("ATOM  ", "HETATM")):
                    return "model", f"carries ATOM/HETATM records (line {n})"
    except OSError as e:
        return "unreadable", f"{type(e).__name__}: {e}"
    return "unknown", "carries no ATOM or HETATM record"


def _xml_role(path, probe: int = 4_000) -> tuple[str, str]:
    """Whether a file is XML, as (role, why), for the report role.

    The report is not parsed by this driver, which records only whether
    one is present, so the content test is that the file is XML. A name
    hint decides which XML files are candidates. This decides whether a
    file named with --report is readable as a report at all.
    """
    try:
        head = path.read_text(errors="ignore")[:probe].lstrip()
    except OSError as e:
        return "unreadable", f"{type(e).__name__}: {e}"
    if head.startswith("<?xml") or head.startswith("<"):
        return "report", "opens with an XML declaration or element"
    return "unknown", "does not open as XML"


def _role_of(path, role: str) -> tuple[str, str]:
    """What `path` looks like when it is named on the command line.

    Dispatches on the file's own format rather than on the role asked
    for, so that `--sf model.cif` is refused on the file's contents. A
    file with a reflection extension (.mtz, .sf, .hkl) is taken as
    reflections on its extension.
    """
    suf = path.suffix.lower()
    if suf in CIF_EXT:
        return _cif_role(path)
    if suf in PDB_EXT:
        return _pdb_role(path)
    if suf in SF_EXT:
        return "sf", f"has the reflection extension {suf}"
    if suf == ".xml":
        return _xml_role(path)
    return "unknown", f"{suf or 'no extension'} is not a kind this reads"


#: Which read roles satisfy a role named on the command line. A file
#: declaring both coordinates and reflections satisfies either, because
#: naming it is the decision that resolves the ambiguity.
HONOURS = {"model": ("model", "both"),
           "sf": ("sf", "both"),
           "report": ("report",)}


def classify(paths) -> dict:
    """Every file of a package, sorted into candidate roles.

    Returns lists under "model", "sf", "report", "notes" and "unused". An
    .xml file whose name carries one of REPORT_HINT is a report candidate,
    a file with a reflection extension is a reflection candidate, and a
    text file is a note. A file with a coordinate extension is read, and
    its contents decide whether it is a model, reflections or unused.
    Every candidate for a role is returned; choosing among several is
    left to the caller.

    `role_read` carries (role, why) for every coordinate or reflection
    candidate whose role was read from its contents, so a file that went
    unused because its role could not be decided is distinguishable in
    the record from one that was a second candidate for a filled role.
    """
    model, sf, report = [], [], []
    notes, unused = [], []
    role_read: dict[str, tuple[str, str]] = {}
    for p in paths:
        low, suf = p.name.lower(), p.suffix.lower()
        # Every candidate for a role is collected, not only the first one
        # sorted. Taking the first would make the case rest on filename
        # order: a package holding `model.cif` and `model_final.cif` would
        # be processed against whichever sorts earlier. For a benchmark the
        # ambiguity is itself a result, so the candidates are collected
        # here and the caller refuses rather than choosing.
        #
        # Archive metadata is not a candidate. A zip made on macOS carries
        # `__MACOSX/._name.cif`, which by name alone would be a second
        # model and would make every such package ambiguous.
        if p.name.startswith("._") or "__MACOSX" in p.parts:
            unused.append(p)
            continue
        if suf == ".xml" and any(h in low for h in REPORT_HINT):
            report.append(p)
        elif suf in SF_EXT:
            sf.append(p)
        elif suf in MODEL_EXT:
            # An mmCIF's role is in its categories, not its name. A
            # reflection mmCIF may be called `model_sf.cif`,
            # `reflections.cif` or `x.reflections.cif`, so the file is
            # read and the categories it declares decide.
            role, why = (_pdb_role(p) if suf in PDB_EXT else _cif_role(p))
            role_read[str(p)] = (role, why)
            if role == "sf":
                sf.append(p)
            elif role == "model":
                model.append(p)
            else:
                unused.append(p)
        elif suf in TEXT_EXT:
            notes.append(p)
        else:
            unused.append(p)
    return {"model": model, "sf": sf, "report": report,
            "notes": notes, "unused": unused, "role_read": role_read}


def _model_summary(path) -> dict:
    """Resolution, size and composition counts. No codes, no identifiers."""
    try:
        st = gemmi.read_structure(str(path))
        st.setup_entities()
    except Exception as e:                                  # noqa: BLE001
        return {"read": f"{type(e).__name__}: {e}"}
    m = st[0]
    waters = sum(1 for ch in m for r in ch if r.name == "HOH")
    het = sum(1 for ch in m for r in ch
              if r.het_flag == "H" and r.name != "HOH")
    return {
        "resolution": st.resolution or None,
        "atoms": sum(1 for ch in m for r in ch for a in r),
        "chains": len(m),
        "waters": waters,
        "non_water_het_residues": het,
        "spacegroup": st.spacegroup_hm or None,
    }


def _case_id(pkg: pathlib.Path, name: str) -> str:
    """An identifier fixed at intake and never recomputed.

    Derived from the package path and the name, so re-running the same
    directory addresses the same case. It does not depend on the files
    inside, which are not yet chosen when this is assigned.
    """
    import hashlib
    import os
    # The path is normalised before it is hashed. On Windows one
    # directory has two spellings, the 8.3 short form
    # `C:\Users\RUNNER~1\...` and the long form, and hashing the string
    # as given would give one directory two ids. `realpath` resolves the
    # short form, symlinks and `..` to one spelling, and `normcase` folds
    # the case difference Windows does not distinguish. On POSIX
    # `normcase` is the identity, so nothing changes there.
    canon = os.path.normcase(os.path.realpath(str(pkg)))
    h = hashlib.sha256(f"{canon}|{name}".encode()).hexdigest()[:12]
    return f"case-{h}"


def _write(target: pathlib.Path, rec: dict) -> None:
    """Write the record whole, or not at all.

    Every write here reads the existing record, adds to it and writes it
    back. A process killed inside `write_text` would leave a truncated
    file that neither this script nor the summariser can parse, and the
    enrolment would be lost with it. The record is therefore written to
    a sibling and renamed, which makes the replacement one filesystem
    operation: a reader sees the previous complete record or the new
    complete one.
    """
    import os
    tmp = target.with_name(f".{target.name}.partial")
    try:
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, target)
    except BaseException:
        # The sibling is removed on the way out, so a failed write leaves
        # the directory as it was. Its name is dot-prefixed and does not
        # end `.json`, so a leftover from a killed process is outside the
        # glob the summariser reads.
        tmp.unlink(missing_ok=True)
        raise


def _load(target: pathlib.Path) -> dict:
    """The record on disk, or an empty dict if there is none to read."""
    try:
        rec = json.loads(target.read_text())
    except Exception:                                      # noqa: BLE001
        return {}
    return rec if isinstance(rec, dict) else {}


def _enrol(target: pathlib.Path, case_id: str, pkg: pathlib.Path,
           name: str, carry: dict | None = None) -> dict:
    """Write the enrolled record before anything is selected.

    A set of records written only on success would hold only the
    successes. Enrolling before any file is parsed keeps a directory
    whose selection is unresolved in a result set built from the emitted
    files.
    """
    import json
    import time
    rec = {
        "case_id": case_id,
        "name": name,
        "package": str(pkg),
        "enrolled": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "state": "enrolled",
        "what_this_means": (
            "this case is in the set. Whether it could be processed is "
            "a separate field, and a case that could not be is still "
            "counted."),
        "stages": [],
    }
    if carry:
        # A continued case keeps its history: the earlier stages, with
        # the stop and its reason, and the original enrolment time are
        # carried into the new record.
        rec["stages"] = list(carry.get("stages") or [])
        rec["enrolled"] = carry.get("enrolled") or rec["enrolled"]
        rec["continued_from"] = carry.get("state")
    _write(target, rec)
    # Kept so that a later failure can be written against this case.
    _ENROLLED["target"] = target
    return rec


def _stop(target: pathlib.Path, state: str, reason: str,
          code: int = 2) -> int:
    """Append why this case went no further, and return the status.

    The record is not replaced, so the reason a directory went no further
    stays in the set with it.
    """
    import time
    rec = _load(target) or {"state": "enrolled", "stages": []}
    rec["state"] = state
    rec["stages"] = (rec.get("stages") or []) + [
        {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "state": state,
         "reason": reason}]
    rec["not_processed_because"] = reason
    _write(target, rec)
    print(f"  recorded as {state} in {target.name}")
    return code


#: The record this invocation enrolled, so a failure anywhere after
#: enrolment can be written against it. A dict rather than a global
#: name so `_enrol` can set it without a `global` statement.
_ENROLLED: dict = {}


def main() -> int:
    """Run one case, and record an escaping exception against it.

    Every failure after enrolment is a recorded outcome. The guard sits
    at the outermost point, so that an exception raised while the record
    is being built, and not only one raised inside the checker call, is
    written against the case as `execution_failed`. A failure before
    enrolment has no record to write to and is reported as such.
    """
    try:
        return _main()
    except SystemExit:
        raise
    except BaseException as exc:                           # noqa: BLE001
        import traceback
        traceback.print_exc()
        t = _ENROLLED.get("target")
        if t is None:
            print("  NOT A PASS: this failed before any case was "
                  "enrolled, so there is no record to write it to.")
            return 2
        print("  NOT A PASS: the run raised after enrolment.")
        return _stop(t, "execution_failed",
                     f"{type(exc).__name__}: {exc}")


def _main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("package")
    ap.add_argument("--name", default="",
                    help="the case's identifier in the series. Defaults to "
                         "the package directory's name.")
    ap.add_argument("--out", default=str(OUT))
    # These three name a file where a package offers more than one
    # candidate for a role. Paths are relative to the package directory.
    ap.add_argument("--model", default="",
                    help="the coordinate file this case rests on, relative "
                         "to the package. Required when the package holds "
                         "more than one.")
    ap.add_argument("--sf", default="",
                    help="the reflection file, relative to the package.")
    ap.add_argument("--report", default="",
                    help="the validation report, relative to the package.")
    a = ap.parse_args()

    pkg = pathlib.Path(a.package).resolve()
    if not pkg.is_dir():
        print(f"  {pkg} is not a directory.")
        print("  NOT A PASS: no case was processed.")
        return 2
    name = a.name or pkg.name
    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{name}.json"
    case_id = _case_id(pkg, name)
    _carry = None
    if target.exists():
        # An unprocessed record is continued and a processed one is not.
        # An `ambiguous_selection` stop asks for the file to be named
        # with `--model`, and that second run under the same name has to
        # be accepted, or the enrolment and its stage history would have
        # to be deleted first.
        #
        # Nothing below writes to a record it refuses. Each refusal
        # returns before the enrolment that follows, so that a refused
        # run cannot alter the record of another case.
        _prev = _load(target)
        from summarise_cases import is_processed
        # Completion is decided by the summariser's rule, so that the
        # writer and the summariser agree. Under that rule a record that
        # carries a verdict and no `state` field is processed, and it is
        # refused here like any other. That protects its adjudication,
        # the one part of a record that no program can regenerate.
        done, state_recorded = is_processed(_prev)
        if done:
            how = ("its recorded state" if state_recorded
                   else "a verdict, the record carrying no state field")
            print(f"  {target} holds a PROCESSED case, by {how}.")
            print("  NOT A PASS: a processed case is written once. Move it "
                  "aside deliberately to re-run, so that a second run "
                  "cannot quietly replace a result somebody has already "
                  "read or an adjudication somebody has already written.")
            return 2
        # One name, one package. The case id is derived from the package
        # path and the name, so a record whose stored id differs was
        # enrolled from a different directory. Continuing it would merge
        # two packages into one record under the second package's id, and
        # the first package would then be absent from the set.
        _prev_id = _prev.get("case_id")
        # An absent stored id is not a conflicting one. A record that
        # carries no case id has no stored identity to conflict with, so
        # the identity rule does not apply to it and it is continued.
        if _prev_id and _prev_id != case_id:
            # A replacement field stays on one line. Splitting one across
            # a newline is valid from Python 3.12 and a SyntaxError on
            # 3.11, which this package supports and the
            # continuous-integration matrix tests.
            _stored_pkg = _prev.get("package") or "not recorded"
            print(f"  {target} was enrolled as {_prev_id or 'no case_id'}, "
                  f"and this invocation is {case_id}.")
            print(f"    stored package  {_stored_pkg}")
            print(f"    this package    {pkg}")
            print("  NOT A PASS: a case is not resumed under an identity it "
                  "was not enrolled with, because continuing it would merge "
                  "two packages into one record and lose the first. Use a "
                  "--name of its own, or move the stored record aside.")
            print("  NOTHING WAS ENROLLED for this invocation, and the "
                  "stored record is untouched. This package is not in the "
                  "set until it is given a name no other package holds.")
            return 2
        print(f"  {target} holds an unprocessed case "
              f"({_prev.get('state', 'unknown')}). Continuing it, and the "
              f"earlier stage(s) are kept.")
        _carry = _prev

    # The case is enrolled before anything is chosen. Every refusal
    # below appends to this record, so a directory that could not be
    # processed is still in the set with its reason.
    enrolment = _enrol(target, case_id, pkg, name, carry=_carry)

    from provenance import digest, snapshot, stamp
    files = sorted(p for p in pkg.rglob("*") if p.is_file())
    if not files:
        print(f"  {pkg} holds no files.")
        print("  NOT A PASS: nothing was processed.")
        return _stop(target, "no_files", f"{pkg} holds no files")
    before = {str(p.relative_to(pkg)): digest(p) for p in files}
    roles = classify(files)

    # An ambiguous role is refused, not resolved. Two coordinate files or
    # two reflection files mean the case would rest on which one a sort
    # picked, which for a benchmark is a reason not to produce a number.
    # The file is named on the command line and the choice is then on the
    # record as a decision.
    #
    # The list of candidates is built first and interpolated whole,
    # because a replacement field has to stay on one line under
    # Python 3.11.
    candidates_by_role = {r: list(roles[r]) for r in ("model", "sf", "report")}
    chosen = {}
    #: role -> how the file was arrived at, for the selection stage.
    chosen_by = {}
    for role, flag in (("model", a.model), ("sf", a.sf),
                       ("report", a.report)):
        candidates = candidates_by_role[role]
        shown = ", ".join(str(c.relative_to(pkg)) for c in candidates)
        if flag:
            want = (pkg / flag).resolve()
            if want in candidates:
                chosen[role] = want
                chosen_by[role] = "named by the operator"
                continue
            # A named file is checked on its own contents, not matched
            # against the candidate lists. Those lists are this driver's
            # own classification, so a file it classified wrongly can
            # still be named for its true role. The contents still refuse
            # `--sf` on a coordinates-only file and `--model` on
            # reflections.
            if not want.is_file():
                print(f"  --{role} {flag} is not a file in {pkg}")
                print("  NOT A PASS: no case was processed.")
                return _stop(
                    target, "named_file_missing",
                    f"--{role} {flag} is not a file in the package")
            read_role, why = _role_of(want, role)
            if read_role not in HONOURS[role]:
                print(f"  --{role} {flag} {why}, so it cannot be the "
                      f"{role}. Candidates this package offers for that "
                      f"role: {shown or 'none'}")
                print("  NOT A PASS: no case was processed.")
                return _stop(
                    target, "named_file_is_not_that_role",
                    f"--{role} {flag} {why}, so it cannot be the {role}. "
                    f"Candidates: {shown or 'none'}")
            chosen[role] = want
            chosen_by[role] = (f"named by the operator, outside this "
                               f"driver's candidates for the role; the file "
                               f"{why}")
            print(f"  --{role} {flag} {why}. Honoured, and this driver's "
                  f"own classification of it is overridden by the "
                  f"operator's naming.")
            continue
        if len(candidates) > 1:
            print(f"  {len(candidates)} files in {pkg} could be the "
                  f"{role}: {shown}")
            print(f"  NOT A PASS: no case was processed. Name the one this "
                  f"case rests on with --{role}, so the choice is recorded "
                  f"as a decision rather than as whatever sorted first.")
            return _stop(
                target, "ambiguous_selection",
                f"{len(candidates)} files could be the {role}: {shown}. "
                f"Name one with --{role}.")
        chosen[role] = candidates[0] if candidates else None
        chosen_by[role] = ("the only candidate for the role" if candidates
                           else "no candidate was found")

    # The test is on `chosen`, not `roles`: `classify` always returns a
    # list, so `roles["model"]` is never None. A package with no
    # coordinate file stops here as `no_model`, with the reason recorded.
    if chosen.get("model") is None:
        print(f"  no coordinate file found in {pkg}. Files: "
              f"{', '.join(sorted(before))}")
        print("  NOT A PASS: a case needs a model.")
        return _stop(target, "no_model",
                     f"no coordinate file found in {pkg}")
    # Every candidate not chosen is coverage this case does not have.
    not_chosen = {c for role, cands in candidates_by_role.items()
                  for c in cands if c != chosen[role]}
    unused = sorted(set(roles["unused"]) | not_chosen)
    role_read = roles.get("role_read") or {}
    # A file supplied and not resolved is not a file that is absent. A
    # package carrying no reflection data and one whose reflection file
    # this driver could not classify both have `structure_factors: null`,
    # so the unresolved files are listed separately, each with the role
    # as read and the reason. A case that ran without data it was given
    # is then distinguishable from a package that never had any.
    unresolved = sorted(
        ({"file": str(pathlib.Path(p).relative_to(pkg)),
          "role_as_read": r, "why": why}
         for p, (r, why) in role_read.items()
         if r in ("unknown", "unreadable", "both")
         and pathlib.Path(p) not in set(chosen.values())),
        key=lambda u: u["file"])
    roles = {**roles, **chosen, "unused": unused}

    # The selection is written to the record before the checker runs, so
    # that a checker that raises still leaves which file was named and
    # how each role was arrived at.
    import time as _time
    _sel = "; ".join(
        f"{r}={chosen[r].relative_to(pkg) if chosen.get(r) else 'none'} "
        f"({chosen_by.get(r, 'not recorded')})"
        for r in ("model", "sf", "report"))
    _rec = _load(target)
    _rec["stages"] = (_rec.get("stages") or []) + [{
        "at": _time.strftime("%Y-%m-%dT%H:%M:%S"),
        "state": "selection",
        "reason": _sel,
        "chosen": {r: (str(chosen[r].relative_to(pkg))
                       if chosen.get(r) else None)
                   for r in ("model", "sf", "report")},
        # The digests are on the stage as well as on the result, so a
        # run whose checker raises still records which bytes it selected.
        # They are taken from the pre-run snapshot rather than hashed
        # again, so the stage and `package_files` cannot disagree.
        "chosen_digest": {r: (before.get(str(chosen[r].relative_to(pkg)))
                              if chosen.get(r) else None)
                          for r in ("model", "sf", "report")},
        "chosen_by": dict(chosen_by),
        "supplied_but_unresolved": unresolved,
    }]
    _write(target, _rec)

    sources = snapshot([ROOT / "depverdict" / "run.py",
                        ROOT / "depverdict" / "report.py",
                        ROOT / "depverdict" / "checks" / "consistency.py",
                        ROOT / "depverdict" / "checks" / "registry.py"])

    from depverdict.report import verdict
    from depverdict.run import run as dcrun
    # An exception inside the checker is a recorded outcome: the case is
    # stopped as `execution_failed` with the exception as its reason.
    try:
        result = dcrun(str(chosen["model"]),
                       str(roles["sf"]) if roles["sf"] else "",
                       [str(n) for n in roles["notes"]])
        v = verdict(result)
    except Exception as exc:                               # noqa: BLE001
        import traceback
        traceback.print_exc()
        print("  NOT A PASS: the checker raised.")
        return _stop(target, "execution_failed",
                     f"{type(exc).__name__}: {exc}")

    after = {str(p.relative_to(pkg)): digest(p)
             for p in sorted(pkg.rglob("*")) if p.is_file()}
    moved = sorted(k for k in set(before) | set(after)
                   if before.get(k) != after.get(k))

    record = {
        "case": name,
        "package_files": before,
        "package_unchanged": not moved,
        "package_files_changed": moved,
        "inputs_used": {
            "model": str(roles["model"].relative_to(pkg)),
            "structure_factors": (str(roles["sf"].relative_to(pkg))
                                  if roles["sf"] else None),
            "notes": [str(n.relative_to(pkg)) for n in roles["notes"]],
            "validation_report_present": bool(roles["report"]),
            # The digest of each file that reached the checker, beside
            # its name, because a name alone does not identify the bytes.
            # `package_files` carries the same values, keyed by path;
            # these are the two that decide the result.
            "model_digest": digest(roles["model"]),
            "structure_factors_digest": (digest(roles["sf"])
                                         if roles["sf"] else None),
            "how_each_role_was_chosen": dict(chosen_by),
            # Absent and unresolved are different facts. "absent" means
            # the package offered no reflection data; "undetermined"
            # means it offered a file whose role this driver could not
            # read, so whether the case ran without its data is open.
            "structure_factors_state": (
                "used" if roles["sf"]
                else ("undetermined" if unresolved else "absent")),
        },
        "inputs_supplied_but_unresolved": unresolved,
        "files_not_used": [str(p.relative_to(pkg)) for p in roles["unused"]],
        "verdict": v,
        # What was examined, in numbers: resolution, atom, chain, water
        # and hetero-residue counts and the space group. Anything later
        # derived from the model is read from here. None of these values
        # identifies the structure.
        "model_summary": _model_summary(roles["model"]),
        "counts": result.get("counts", {}),
        # Each finding carries an identifier, so that an adjudication
        # can name it. Check and summary do not identify a finding: two
        # findings of one check differ only in their evidence, and a
        # summary may be reworded between releases. The identifier is the
        # emission index with the check, which is stable within a case
        # record and has no meaning outside it.
        "findings": [{**f, "finding_id": f"{i:03d}:{f.get('check', '?')}"}
                     for i, f in enumerate(result.get("findings", []))],
        "notes_unreadable": result.get("notes_unreadable", []),
        # Left empty by the program. It is filled in by a person,
        # afterwards, one entry per finding. Nothing the program produced
        # is written here, so it is a separate block rather than a field
        # beside each finding.
        "adjudication": {
            "adjudicated_by": "",
            "adjudicated_on": "",
            # Recorded separately from the judgements, because a package
            # that produced no finding still has to be reviewed, and its
            # review yields an empty judgement list. A clean case bears
            # on whether the tool misses things, so "this case was
            # reviewed" is a field of its own and is not derived from a
            # non-empty list.
            "review_complete": False,
            "per_finding": [],
            # The defects the reviewer found, independently of the
            # program. With them a miss is countable. Without them the
            # series could give the proportion of alerts that were real
            # and nothing about what was missed.
            "reference_defects": [],
            "what_this_means": (
                "Each per_finding entry names a finding by its "
                "finding_id and records whether the depositor judged it "
                "a real problem, a false alarm, or undecided, with the "
                "reason. reference_defects lists problems the reviewer "
                "found in the package whether or not the program "
                "reported them, which is what makes a miss countable. "
                "Set review_complete when the package has been reviewed, "
                "including when it produced no finding. Until then the "
                "case contributes a finding count and nothing about "
                "correctness."),
        },
        "provenance": stamp(source_digests=sources,
                            inputs=[str(p) for p in files],
                            extra={"package": pkg.name}),
    }
    # The enrolment is kept on success. The result is merged over the
    # prior record, so a case stopped for an ambiguous selection and then
    # resolved with --model keeps its enrolment time, the stage that
    # recorded the stop and the reason for it. The prior record is read
    # back here, rather than held from the enrolment call, so that the
    # selection stage written above is included.
    prior = _load(target) or enrolment
    record = {**prior, **record}
    record["stages"] = (prior.get("stages") or []) + [{
        "at": _time.strftime("%Y-%m-%dT%H:%M:%S"),
        "state": "processed",
        "reason": (f"the checker ran to a verdict: {v['state']}, coverage "
                   f"complete {v['coverage_complete']}"),
    }]
    record["case_id"] = case_id
    record["state"] = "processed"
    # The stop reason is cleared here and stays in the stage history. A
    # record reading `processed` while carrying `not_processed_because`
    # would contradict itself, and the summariser prints that field for
    # unprocessed cases.
    record["not_processed_because"] = None
    _write(target, record)

    print(f"  case {name}")
    print(f"    enrolled {record.get('enrolled')}, "
          f"{len(record['stages'])} stage(s)")
    print(f"    model   {record['inputs_used']['model']}")
    print(f"    data    {record['inputs_used']['structure_factors']} "
          f"({record['inputs_used']['structure_factors_state']})")
    if unresolved:
        print(f"    SUPPLIED AND UNRESOLVED "
              f"{', '.join(u['file'] for u in unresolved)}")
        for u in unresolved:
            print(f"             {u['file']}: read as {u['role_as_read']}, "
                  f"{u['why']}")
        print(f"             a supplied file whose role this could not "
              f"read is not the same fact as an absent one. Name it with "
              f"--model or --sf to decide it.")
    print(f"    notes   {record['inputs_used']['notes'] or 'none'}")
    if record["files_not_used"]:
        print(f"    NOT USED {', '.join(record['files_not_used'])}")
        print(f"             a second file for a role already filled, or a "
              f"kind this does not read. Named so the case shows which "
              f"inputs it rests on.")
    print(f"    verdict {v['state']}, coverage complete "
          f"{v['coverage_complete']}")
    print(f"    counts  {result.get('counts', {})}")
    print(f"    wrote   {target}")
    if moved:
        print(f"\n  THE PACKAGE CHANGED during the run: {moved}")
        print("  NOT A PASS: this case is void, because the result does not "
              "describe the files it was measured on.")
        return 1
    print(f"    the package is byte-identical before and after "
          f"({len(before)} files)")
    print("\n  The adjudication block is EMPTY. Until a person fills it in, "
          "this case contributes a finding count and says nothing about "
          "whether any finding is correct.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
