#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Control: shipped source names no record only this project can open.

A repository is a deliverable, and the strings a package returns to its
caller are part of it. A section number in an internal log, or a path
inside a different and unpublished project, names something the reader
cannot open. This control runs on every commit, over every tracked
directory a reader meets, and prints what it does not cover.

Swept: every tracked file under the swept directories whose extension
is one a reader meets as text. Generated `.json` artefacts are included,
because a provenance field in a generated record carries an absolute
path as readily as a comment does. The extensions are declared in
`EXTENSIONS`.

The file list comes from the git index, not from the working tree,
because the claim is about tracked files and an untracked local artefact
is not a deliverable. Where git cannot be run the working tree is swept
instead and the output says so, so that the coverage printed is the
coverage obtained.

Not swept, and printed on every run: the tracked extensions that no
pattern is read from. The verdict covers the formats the sweep reads,
not the whole repository.

Refused: the names of this project's internal records and ledgers, an
absolute path into a home directory, the sibling case project by name, a
bare `loop/<script>.py` reference (that directory belongs to the case
project, not to this one), a deposition id, and a collaborator's
unpublished construct by name. A construct name is refused because a
string the package returns that names a construct can carry details of
an unpublished structure to anyone who calls the function.

Not caught: anything no pattern below describes. The sweep is a floor
under one class of disclosure, not a proof that the source is free of
internal material. Register, narrative and first person are assessed by
a separate gate.

Exit status: 0 nothing found over the index, with the private-name
declaration present; 1 a reference found over the index, or a pattern
that does not match its own specimen; 2 could not run, which covers no
swept directory, no file of a swept extension, a listed file that is
absent or unreadable, a finding over the working tree, and an absent
private-name declaration.

    python3 -I tests/test_no_internal_references_in_shipped_source.py
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

#: Extensions whose contents a reader meets as text. A generated `.json`
#: record is as readable as a comment and carries provenance fields that
#: name paths, so it is swept with the source.
EXTENSIONS = (".py", ".md", ".json", ".txt", ".toml", ".sh", ".cfg",
              ".ini", ".yml", ".yaml")

#: Every tracked directory a reader meets, not only the package. The
#: suites are included because they are what a reader of a clone opens
#: first to learn how the package is driven.
SWEPT = ("depverdict", "tests", "bench", "scripts")


#: The untracked declaration of private tokens. Absent in a clone, which
#: is reported rather than passed.
PRIVATE_NAMES = pathlib.Path(__file__).resolve().parent.parent / ".private-names"


def _private_tokens() -> list:
    """Tokens from the untracked declaration, or an empty list.

    An empty list does not mean there is nothing to protect. It means
    no token was declared, and the caller reports that the private-name
    sweep did not run.
    """
    if not PRIVATE_NAMES.is_file():
        return []
    out = []
    for line in PRIVATE_NAMES.read_text().splitlines():
        t = line.strip()
        if t and not t.startswith("#"):
            out.append(t)
    return out


def _private_patterns() -> list:
    """One `(label, pattern)` per declared token."""
    return [(f"an unpublished construct by name ({t[:1]}...)",
             re.compile(r"\b" + re.escape(t) + r"[_A-Za-z0-9-]*"))
            for t in _private_tokens()]


PATTERNS = [
    ("an internal record of this project",
     re.compile(r"\b(?:LIVE|HANDOVER|STATUS|INFLIGHT)\.md\b")),
    ("the claim or findings ledger",
     re.compile(r"\b(?:claims|findings)\.jsonl\b")),
    ("an absolute path into a home directory",
     re.compile(r"/home/[a-z][a-z0-9_-]*/|~/Desktop/")),  # shipped-ok: a pattern contains what it refuses
    ("the sibling case project by name",
     re.compile(r"\b" + "dep" + r"check_cases\b")),
    ("a script in the case project's loop directory",
     re.compile(r"\bloop/[a-z_][a-z0-9_]*\.py")),
    # Unpublished construct names are read from an untracked
    # declaration. A string the package returns that names a construct
    # can carry content about an unpublished structure to anyone who
    # calls the function.
    #
    # The names are what is being protected, so they are not in this
    # file: listing them here would itself disclose them.
    #
    # `.private-names` holds one token per line and is gitignored. A
    # clone without it reports this pattern as NOT RUN, names the absent
    # declaration and counts it as unmeasured, which is not a pass.
    # `_private_patterns()` builds the entries.
    # A deposition id names the entry in the archive as surely as a
    # construct name does, so it has a pattern of its own.
    ("a deposition id", re.compile(r"\bD_9[0-9]{9}\b")),
]

#: A line carrying this marker is allowed, with its reason on the same
#: line, so an exemption is declared where a reader will see it rather
#: than held in this file away from the thing it exempts.
ALLOW = "shipped-ok:"


#: One specimen per pattern, so a pattern that does not match what it
#: refuses is reported instead of reading as a clean tree. Without the
#: specimens, a pattern altered to a near miss gives the same output,
#: line for line, as a run over source carrying none of them. Each
#: specimen carries the allowance marker because this file is itself
#: swept.
SPECIMENS = {
    "an internal record of this project": "see LIVE.md section 3",            # shipped-ok: a specimen the pattern must still match
    "the claim or findings ledger": "appended to claims.jsonl",               # shipped-ok: a specimen the pattern must still match
    "an absolute path into a home directory": "/home/someone/model.cif",      # shipped-ok: a specimen the pattern must still match
    "the sibling case project by name": "beside " + "dep" + "check_cases today",
    "a script in the case project's loop directory": "run loop/driver.py",    # shipped-ok: a specimen the pattern must still match
    "a deposition id": "deposited as D_9000012345",                           # shipped-ok: a specimen the pattern must still match
}


def self_test() -> list:
    """Every pattern matches its own specimen, and not its own label.

    The second half is needed because a pattern bounded on the left
    matches the prose beside a specimen as readily as the specimen, and
    a control satisfied by the label would pass while the pattern
    matched no specimen.
    """
    broken = []
    labels = [label for label, _ in PATTERNS]
    missing = sorted(set(labels) - set(SPECIMENS))
    extra = sorted(set(SPECIMENS) - set(labels))
    if missing:
        broken.append("no specimen for: %s" % ", ".join(missing))
    if extra:
        broken.append("a specimen for no pattern: %s" % ", ".join(extra))
    for label, pat in PATTERNS:
        spec = SPECIMENS.get(label)
        if spec is None:
            continue
        m = pat.search(spec)
        if not m:
            broken.append("%r matches nothing in its own specimen %r, so "
                          "it would report a clean tree whatever the "
                          "source says" % (label, spec))
            continue
        if pat.search(label):
            broken.append("%r matches its own label %r, so the control "
                          "above can pass while the pattern matches no "
                          "specimen" % (label, label))
    return broken


def _candidates() -> tuple:
    """`(paths, where the list came from, what that costs)`.

    Returns the index's view where git answers, because this control
    claims to sweep what is tracked. The fallback is reported in the
    output: over the working tree an untracked local artefact can raise
    a finding against a file nobody ships, and a file deleted from the
    tree but still in the index goes unread.
    """
    try:
        r = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "-z", "--", *SWEPT],
            capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        reason = "git could not be run (%s)" % exc
    else:
        reason = ("git ls-files exited %d" % r.returncode
                  if r.returncode else "")
        if not reason:
            return ([ROOT / x for x in r.stdout.split("\0") if x],
                    "the git index", "")
    out = []
    for q in (ROOT / d for d in SWEPT):
        if q.is_dir():
            out += [x for x in q.rglob("*") if x.is_file()]
    return (out, "the working tree",
            "%s, so the index could not be read. An untracked local "
            "artefact can raise a finding here and a tracked file "
            "deleted from the tree goes unread." % reason)


def main() -> int:
    # The patterns are exercised before the sweep. Nothing the sweep
    # prints can distinguish a pattern that matches nothing from source
    # that carries nothing, so a broken pattern blocks rather than
    # reporting clean.
    broken = self_test()
    if broken:
        print("NOT A PASS: %d pattern(s) no longer match the thing they "
              "refuse, so this sweep establishes nothing:" % len(broken))
        for b in broken:
            print("    %s" % b)
        return 1
    print("patterns exercised: %d, each against its own specimen"
          % len(PATTERNS))

    roots = [ROOT / d for d in SWEPT if (ROOT / d).is_dir()]
    if not roots:
        print("NOT A PASS: none of %s is present, so nothing was swept."
              % ", ".join(SWEPT))
        return 2

    candidates, where, cost = _candidates()
    wanted = [f for f in candidates
              if f.suffix.lower() in EXTENSIONS
              and "__pycache__" not in f.parts]
    # The local fixture map is untracked and holds the paths by design.
    # Sweeping it would refuse the file that exists to keep those paths
    # out of the tracked ones.
    wanted = [f for f in wanted if f.name != "case_fixtures.local.json"]
    # A path in the list and not on disk is named, not skipped. The
    # index can carry a file the working tree does not have, and reading
    # nothing from it is not the same as finding nothing in it.
    absent = sorted(str(f.relative_to(ROOT)) for f in wanted
                    if not f.is_file())
    files = sorted({f for f in wanted if f.is_file()})
    if not files:
        print("NOT A PASS: no source of any swept extension was found "
              "under %s, so nothing was swept. An empty sweep is not a "
              "clean sweep." % ", ".join(SWEPT))
        return 2

    findings, allowed = [], []
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            print("NOT A PASS: could not read %s: %s" % (f, e))
            return 2
        for n, line in enumerate(text.splitlines(), 1):
            for label, pat in PATTERNS + _private_patterns():
                m = pat.search(line)
                if not m:
                    continue
                rel = f.relative_to(ROOT)
                if ALLOW in line:
                    allowed.append("%s:%d %s" % (rel, n, label))
                else:
                    findings.append("%s:%d  %s: %r"
                                    % (rel, n, label, m.group(0)))

    print("directories   : %s" % ", ".join(r.name for r in roots))
    print("file list from: %s" % where)
    if cost:
        print("                %s" % cost)
    _by_ext = {}
    for f in files:
        _by_ext[f.suffix.lower()] = _by_ext.get(f.suffix.lower(), 0) + 1
    print("files swept   : %d (%s)"
          % (len(files), ", ".join("%d %s" % (n, e) for e, n
                                   in sorted(_by_ext.items(),
                                             key=lambda kv: -kv[1]))))
    # The coverage of the formats is printed. A clean verdict over the
    # extensions this reads says nothing about the ones it does not, and
    # a reader cannot tell the two apart from a bare pass.
    _not_swept = sorted({(f.suffix.lower() or "<no extension>")
                         for f in candidates} - set(EXTENSIONS))
    print("NOT SWEPT     : %s. Nothing above is read from these, so this "
          "verdict does not cover them."
          % (", ".join(_not_swept) or "no other extension is present"))
    if absent:
        print("LISTED AND ABSENT: %d file(s) are in the list and not on "
              "disk, so nothing was read from them: %s"
              % (len(absent), ", ".join(absent)))
    # The declared tokens are counted separately, and their absence is
    # printed rather than folded into a total: a clone with no
    # `.private-names` sweeps for everything else and for none of them,
    # and a figure that did not say so would read the same either way.
    _declared = _private_tokens()
    print("patterns      : %d shipped + %d declared"
          % (len(PATTERNS), len(_declared)))
    if not _declared:
        print("NOT RUN       : the private-name sweep did not run. "
              "`%s` is absent, so no unpublished construct name was "
              "searched for. The declaration is untracked because the "
              "names are the thing being protected, and a clone must "
              "supply its own."
              % PRIVATE_NAMES.name)
        print("                This exits 2, the project's COULD NOT RUN "
              "status, rather than 0. A tree whose declaration was "
              "deleted would otherwise sweep for nothing and report the "
              "same as one with nothing to find, and a caller chaining "
              "an action to this check could not tell them apart.")
    print("allowed, declared on the line: %d" % len(allowed))
    for a in allowed:
        print("    %s" % a)
    print()
    if findings:
        print("NOT A PASS: %d reference(s) to something only this project "
              "can open:" % len(findings))
        for x in findings:
            print("    %s" % x)
        print("\nState the property instead of pointing at the record. "
              "Where a reference is genuinely required, put %r and the "
              "reason on the same line." % ALLOW)
        print("A GENERATED RECORD CANNOT CARRY THAT MARKER, JSON having "
              "no comment, so a path in one is fixed at its source: "
              "record it relative to the repository root, as "
              "`pathlib.Path(__file__).resolve().relative_to(ROOT)` "
              "rather than `__file__`, and regenerate the artefact. An "
              "absolute path in a provenance field is a path nobody "
              "else can follow as well as a name nobody else should "
              "read.")
        # A finding over the working tree is undecided, not a failure.
        # When the index cannot be read the file set is the working
        # tree, which includes ignored local artefacts that are never
        # shipped and may legitimately carry a home path. A sandbox
        # with no git is such a case.
        #
        # The status therefore says which question was answered. Over
        # the index a finding is a real disclosure and exits 1. Over the
        # working tree the sweep cannot tell shipped from local, so it
        # exits 2: could not run, which is neither a pass nor a
        # failure, and the findings are printed as unconfirmed.
        if where != "the git index":
            print("\nUNDECIDED: the file set came from %s, not the git "
                  "index, so the sweep cannot tell a shipped file from "
                  "an ignored local one. Every reference above is "
                  "UNCONFIRMED. Re-run where the index is readable to "
                  "get a verdict." % where)
            return 2
        return 1
    if absent:
        # COULD NOT RUN over part of the list, which is not a pass over
        # it. The verdict below is true of the files that were read.
        print("NOT A PASS: %d listed file(s) could not be read, so the "
              "sweep did not cover them." % len(absent))
        return 2
    print("no shipped source names an internal record, a home directory, "
          "the case project, or a script in its loop directory.")
    print("WHAT THIS DOES NOT CATCH: anything no pattern above "
          "describes. It is a floor under one class of disclosure, not a "
          "proof that the source carries nothing internal.")
    if not _declared:
        # COULD NOT RUN, not clean. Nothing above swept for a private
        # name, so the clean line is true of the patterns that ran and
        # says nothing about the ones that did not.
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
