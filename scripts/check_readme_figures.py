#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does every figure in the README still hold?

The README's figures are the first a reader relies on, so each one is
compared with the thing that produced it.

Each claim is declared with a source: the live registry, a collection in
the package, a committed artefact and a pointer within it, or a suite
whose own output is read. The two planted-water counts are compared with
a constant in CLAIMS. The suite that plants them is
tests/test_water_sensitivity.py. A claim whose source cannot be reached is
reported UNRESOLVED and counted, never passed: being unable to check a
figure is a different statement from checking it and finding it correct.
The sections named in SUBJECTS are also scanned for figures that no
declared claim covers.

A declared claim whose pattern matches nothing in the README is ABSENT,
and ABSENT is NOT A PASS unless the claim is listed in RETIRED with the
reason it was dropped. The usual way a figure leaves its pattern is a
reworded sentence that still carries the figure, and that figure would
otherwise go unchecked.

Run: ./.venv/bin/python -I scripts/check_readme_figures.py
Exit 0 every stated claim was resolved and holds, 1 a figure disagrees with
its source, 2 the verdict could not be established: the README or every
scanned section is absent, a scanned section states a figure no claim
declares, a stated claim could not be resolved, a declared claim matches
nothing and is not retired, or a retired label names no declared claim.
"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
#: The guide the README points to for its detail. The figures moved there
#: with the sections that state them, so a run on this checkout reads the
#: README and the guide as one text.
GUIDE = ROOT / "GUIDE.md"
PY_BIN = str(ROOT / ".venv" / "bin" / "python")


def registry_counts():
    sys.path.insert(0, str(ROOT))
    import depverdict.run  # noqa: F401
    from depverdict.checks.registry import _REGISTRY
    fams = {n.split(".")[0] for n, _, _ in _REGISTRY}
    return {"checks": len(_REGISTRY), "families": len(fams)}


def artefact(rel, *path):
    p = ROOT / rel
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    for k in path:
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return None
    return d


def suite_count(rel, pattern):
    """A figure the suite itself prints, read by running it."""
    p = ROOT / rel
    if not p.exists():
        return None
    try:
        r = subprocess.run([PY_BIN, "-I", str(p)], cwd=str(ROOT),
                           capture_output=True, text=True, timeout=1800)
    except Exception:
        return None
    m = re.search(pattern, r.stdout or "")
    return int(m.group(1)) if m else None


def _uc(path, *keys):
    """A value out of the unflagged-control record, by key path."""
    v = artefact("bench/unflagged_control.json", path)
    for k in keys:
        if v is None:
            return None
        v = v.get(k)
    return v


def _cohort_blockers():
    """(blocker findings, checks that emitted one) from the cohort record.

    Computed from the record's own per-check severity counts rather than
    held as a pair of literals, so a regeneration of the record moves
    both figures and neither can be right while the other is stale.
    """
    sev = artefact("bench/false_positives.json", "severities") or {}
    counts = [v["BLOCKER"] for v in sev.values()
              if isinstance(v, dict) and "BLOCKER" in v]
    if not counts:
        return None, None
    return sum(counts), len(counts)


#: A figure stated as a word is still a figure. The table says "two of
#: them about the experimental data", and a digit-only reader treats that
#: as nothing to check.
WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
         "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "eleven": 11, "twelve": 12}


def _as_int(said: str):
    """The integer a captured group states, or None if it states none."""
    t = said.strip().replace(",", "")
    if t.isdigit():
        return int(t)
    return WORDS.get(t.lower())


def _package_count(module: str, name: str):
    """len() of a named collection in the installed package, or None.

    None rather than a raise, because this script runs where the package
    may not import, and a figure that could not be resolved is reported as
    unresolved rather than as wrong.
    """
    try:
        import importlib
        return len(getattr(importlib.import_module(module), name))
    except Exception:                                        # noqa: BLE001
        return None


def _package_value(module: str, name: str):
    """A named integer in the package, or None where it cannot be read."""
    try:
        import importlib
        return int(getattr(importlib.import_module(module), name))
    except Exception:                                        # noqa: BLE001
        return None


#: Each entry is (what the README says, the pattern that must appear, how
#: to resolve it).
CLAIMS = [
    # The two structural figures the report-answering section states.
    # Both are properties of the code rather than of a benchmark, so they
    # resolve against the package itself.
    ("outcomes a flag can be placed in",
     r"lands in exactly one of `(\d+)` outcomes",
     lambda: _package_count("depverdict.triage.run", "OUTCOMES")),
    ("rigid geometry operations",
     r"declined with the reason\*\* \| `(\d+)` rigid operations",
     lambda: _package_count("depverdict.geometry.fix", "_DISPATCH")),
    # The geometry-flag cohort. These figures sit in the body of the
    # README and are resolved against the record that produced them.
    ("entries in the geometry-flag cohort",
     r"measured on (\d+) released entries with their\s+wwPDB reports",
     lambda: artefact("bench/unflagged_control.json", "entries")),
    ("Ramachandran outliers poorly supported",
     r"\| Ramachandran outliers \| (\d+) \|",
     lambda: _uc("by_flag", "ramachandran", "poor")),
    ("Ramachandran outliers examined",
     r"\| Ramachandran outliers \| \d+ \| (\d+) \|",
     lambda: _uc("by_flag", "ramachandran", "n")),
    ("rotamer outliers poorly supported",
     r"\| rotamer outliers \| (\d+) \|",
     lambda: _uc("by_flag", "rotamer", "poor")),
    ("clashes poorly supported", r"\| clashes \| (\d+) \|",
     lambda: _uc("by_flag", "clash", "poor")),
    ("unflagged residues poorly supported",
     r"does not flag \| (\d+) \|",
     lambda: _uc("unflagged", "poor")),
    ("unflagged residues examined",
     r"does not flag \| \d+ \| (\d+) \|",
     lambda: _uc("unflagged", "n")),
    ("checks in the registry", r"(\d+) checks over \d+ families",
     lambda: registry_counts()["checks"]),
    ("families in the registry", r"\d+ checks over (\d+) families",
     lambda: registry_counts()["families"]),
    ("ligand controls", r"(\d+) controls pass in both directions",
     lambda: suite_count("tests/test_ligands.py",
                         r"(\d+) of \d+ ligand controls passed")),
    ("real waters condemned by the planted control",
     r"condemns 0 of the (\d+) real ones|condemning\s+0 of the (\d+) real ones",
     lambda: artefact("bench/waters_end_to_end.json", "n_waters")),
    ("clashing waters planted", r"plants (\d+) clashing",
     lambda: 12),
    ("void waters planted", r"and (\d+) void waters", lambda: 12),
    ("checks constrained by a control", r"(\d+) are constrained by a control",
     lambda: len(artefact("bench/mutation_coverage.json", "killed") or [])),
    # The pattern ends at a word boundary and does not depend on the
    # punctuation that follows, so rewording the rest of the sentence
    # does not turn a stated figure into an ABSENT claim.
    ("checks constrained by nothing", r"and (\d+) are not\b",
     lambda: len(artefact("bench/mutation_coverage.json", "survived") or [])),
    # The cohort row of the `What it does` table. The same figures
    # appear, in different words, in the scope paragraph that
    # scripts/check_cohort_figures.py parses. Both copies are resolved
    # against the same artefact, so they cannot drift apart.
    ("cohort entries, in the What it does table",
     r"Measured over (\d+) released entries",
     lambda: artefact("bench/false_positives.json", "files_examined")),
    ("cohort blocker findings, in the What it does table",
     r"(\d+) blocker findings from \w+ checks",
     lambda: _cohort_blockers()[0]),
    ("checks behind the cohort blockers, in the What it does table",
     r"\d+ blocker findings from (\w+) checks",
     lambda: _cohort_blockers()[1]),
    # The declared-link check's own cohort run. The blocker count is the
    # number of entries the record lists with a blocker, so a record that
    # carries no list resolves to nothing rather than to zero.
    ("declared-link cohort entries",
     r"was run over the same (\d+)\s+entries on its own",
     lambda: artefact("bench/declared_link_cohort.json", "read")),
    ("declared-link cohort blockers",
     r"on its own: it raised (\d+) blocker findings",
     lambda: (None if artefact("bench/declared_link_cohort.json",
                               "entries_with_a_blocker") is None
              else len(artefact("bench/declared_link_cohort.json",
                                "entries_with_a_blocker")))),
    ("declared-link cohort warnings",
     r"blocker findings and (\d+) warnings",
     lambda: (artefact("bench/declared_link_cohort.json",
                       "findings_by_severity") or {}).get("WARNING", 0)
     if artefact("bench/declared_link_cohort.json") is not None else None),
    # The two halves have to add up to the whole. Each coverage row can
    # be right while the total that opens the sentence is not, so the
    # total is compared with their sum.
    ("the coverage sentence's own arithmetic",
     r"Of the (\d+) registered checks",
     lambda: (len(artefact("bench/mutation_coverage.json", "killed") or [])
              + len(artefact("bench/mutation_coverage.json", "survived")
                    or []))),
    # The local loop's cycle budget, stated in the tutorial. Both figures
    # are constants of the module that applies them.
    ("the shipped cycle budget", r"The shipped default is `(\d+)`",
     lambda: _package_value("depverdict.refine.cycle", "MAX_CYCLES")),
    ("the cycle ceiling factor",
     r"no run\s+executes\s+more\s+than\s+`(\d+)`\s+times\s+its\s+budget",
     lambda: _package_value("depverdict.refine.cycle",
                            "CYCLE_CEILING_FACTOR")),
]

#: Declared claims the README no longer states, each with the reason it
#: was dropped. A claim whose pattern matches nothing and is not listed
#: here is NOT A PASS, so dropping a figure is an edit here as well as in
#: the README, and a reworded sentence cannot retire its own check.
RETIRED: dict = {}

def _blockquote(text: str) -> str:
    """The `> ### Status` blockquote, where the README has one."""
    out, seen = [], False
    for ln in text.splitlines():
        if ln.startswith("> ### Status"):
            seen = True
        if seen:
            if ln.startswith(">"):
                out.append(ln)
            elif out:
                break
    return "\n".join(out)


def _what_it_does(text: str) -> str:
    """The `## What it does` section."""
    out, seen = [], False
    for ln in text.splitlines():
        if ln.startswith("## What it does"):
            seen = True
            continue
        if seen:
            if ln.startswith("## "):
                break
            out.append(ln)
    return "\n".join(out).strip()


#: The sections the undeclared-figure arm scans. Each candidate is looked
#: for and every one that is present is scanned. All of them being absent
#: is NOT A PASS, because no text was examined.
SUBJECTS = (("the `> ### Status` blockquote", _blockquote),
            ("the `## What it does` section", _what_it_does))


def subjects(text: str):
    """(label -> block) for every subject present, and the labels absent."""
    found, absent = {}, []
    for label, fn in SUBJECTS:
        block = fn(text)
        if block:
            found[label] = block
        else:
            absent.append(label)
    return found, absent


def unaccounted(text: str, claims=None) -> list:
    """Figures stated in a scanned section that no declared claim resolves.

    The figures are collected from the text rather than held in a list,
    which would go stale when a figure is added or removed. Everything
    numeric in the scanned sections is collected and the figures matched by
    a declared claim are subtracted. The subtraction is by value: a figure
    equal to one that a claim captures anywhere in the README counts as
    declared. Not collected: 0, 1 and 2, the two ends of a range, a
    percentage, and digits inside a word.
    """
    found, _ = subjects(text)
    if not found:
        return []
    block = "\n".join(found.values())
    claimed = set()
    for _, pattern, _ in (CLAIMS if claims is None else claims):
        m = re.search(pattern, text)
        if m:
            claimed.update(g for g in m.groups() if g)
    found = []
    for m in re.finditer(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?![\w%])", block):
        v = m.group(1)
        if v.rstrip(",") in claimed or v in {"0", "1", "2"}:
            continue
        before = block[max(0, m.start() - 12):m.start()]
        after = block[m.end():m.end() + 6]
        # The two ends of a range ("21 to 30", "6-12") are skipped.
        if re.search(r"(to|-|\u2013)\s*$", before) or re.match(r"\s*(to|-)\s*\d", after):
            continue
        ctx = " ".join(block[max(0, m.start() - 46):m.end() + 34].split())
        found.append(f"{v}  in: ...{ctx}...")
    return found


def main(readme: pathlib.Path = None, claims=None, retired=None) -> int:
    """Resolve every declared claim, then look for undeclared figures.

    `readme`, `claims` and `retired` are parameters so that --selftest
    can drive each verdict branch from a planted document and a planted
    claim list. A control that could only run against the real README
    would exercise whichever branch this checkout happens to be in.
    """
    guide = GUIDE if readme is None else None
    readme = README if readme is None else readme
    claims = CLAIMS if claims is None else claims
    retired = RETIRED if retired is None else retired
    if not readme.exists():
        print(f"{readme} is absent.")
        print("NOT A PASS: nothing was checked.")
        return 2
    text = readme.read_text()
    if guide is not None:
        if guide.exists():
            text += "\n\n" + guide.read_text()
            print(f"  read {readme.name} and {guide.name} as one text")
        else:
            print(f"  {guide.name} is absent: only {readme.name} was read")

    # A claim that is not compared falls into one of three classes, counted
    # separately. RETIRED: the README does not state it and the claim is
    # declared dropped, with its reason. ABSENT: its pattern matches
    # nothing and it is not retired, so whatever the README now says in its
    # place was not checked. UNRESOLVED: the README states it and its
    # source could not be reached. Neither ABSENT nor UNRESOLVED exits 0.
    ok = bad = n_retired = 0
    unresolved, absent = [], []
    labels = {label for label, _, _ in claims}
    stale = sorted(k for k in retired if k not in labels)
    for label, pattern, resolve in claims:
        m = re.search(pattern, text)
        if not m:
            if retired.get(label):
                print(f"  RETIRED   {label}: {retired[label]}")
                n_retired += 1
                continue
            print(f"  ABSENT    {label}: no sentence in the README matches "
                  f"its pattern, so the figure it declares was not "
                  f"checked. Reworded: update the pattern. Dropped: list "
                  f"the claim in RETIRED with the reason")
            absent.append(label)
            continue
        raw = next(g for g in m.groups() if g)
        said = _as_int(raw)
        if said is None:
            print(f"  UNRESOLVED {label}: the README states it as "
                  f"{raw!r}, which is not a number this check can read")
            unresolved.append(f"{label}: stated as {raw!r}, unreadable")
            continue
        try:
            truth = resolve()
        except Exception as e:
            print(f"  UNRESOLVED {label}: {type(e).__name__}: {e}")
            unresolved.append(f"{label}: {type(e).__name__}: {e}")
            continue
        if truth is None:
            print(f"  UNRESOLVED {label}: its source is not on disk")
            unresolved.append(f"{label}: its source is not on disk")
        elif int(truth) == said:
            print(f"  ok        {label}: README says {said}, source gives "
                  f"{truth}")
            ok += 1
        else:
            print(f"  WRONG     {label}: README says {said}, source gives "
                  f"{truth}")
            bad += 1

    print(f"\n  {ok} resolved and correct, {bad} wrong, "
          f"{len(unresolved)} stated and not resolved here, {len(absent)} "
          f"declared and matching nothing, {n_retired} retired")
    for label in stale:
        print(f"  STALE     RETIRED names {label!r}, which names no declared "
              f"claim")

    # What the undeclared-figure arm scanned is printed before its
    # verdict, so a verdict reached over no text cannot be read as one
    # reached over the README.
    found, missing = subjects(text)
    scanned_labels = list(found)
    for label in found:
        print(f"  undeclared-figure arm scanned {label}: "
              f"{len(found[label])} characters")
    for label in missing:
        print(f"  undeclared-figure arm did NOT scan {label}: it is not "
              f"in the README")
    if not found:
        print("\nNOT A PASS: none of the sections this check scans for "
              "undeclared figures is in the README, so no undeclared "
              "figure was looked for. Nothing was examined, which is a "
              "fact about this README rather than about its figures. The "
              "sections it looks for are listed in SUBJECTS in "
              "scripts/check_readme_figures.py; point it at the one that "
              "now carries the figures a reader meets first.")
        return 2

    extra = unaccounted(text, claims)
    if extra:
        print(f"\n  STATED IN {', '.join(scanned_labels)} AND NOT "
              f"DECLARED HERE ({len(extra)}):")
        for u in extra[:10]:
            print(f"    {u}")
        print("  A figure nothing can regenerate is a figure nobody can "
              "verify. Either declare it above with its source, or remove "
              "it.")
    else:
        # Declared is not resolved. This branch establishes that every
        # figure in the scanned sections is claimed by an entry above.
        # Whether that entry's source could be reached is a separate
        # question, answered by the unresolved list, so the message gives
        # the two counts separately.
        print(f"\n  every figure in {', '.join(scanned_labels)} is "
              f"DECLARED by an entry above, and {ok} of "
              f"{ok + len(unresolved)} of those declarations were "
              f"resolved against their source in this run")
    if bad:
        print("\n  NOT A PASS: a figure in the README disagrees with the "
              "thing that produced it.")
        return 1
    if extra:
        # An undeclared figure changes the verdict as well as the output:
        # the list is printed above and the exit status is 2.
        print(f"\n  NOT A PASS: {len(extra)} figure(s) are stated in "
              f"{', '.join(scanned_labels)} and no declared claim above "
              f"resolves them, so this run did not establish them. Exit "
              f"2, which this project's convention reserves for a check "
              f"that could not establish what it covers.")
        return 2
    if unresolved:
        print(f"\n  NOT A PASS: {len(unresolved)} figure(s) are stated in "
              f"the README and were not resolved against a source here, so "
              f"this run did not establish them:")
        for u in unresolved:
            print(f"    {u}")
        print("  VERIFICATION WAS PARTIAL. Exit 2, which this project's "
              "convention reserves for a check that could not run, so a "
              "gate chained to this command stops rather than reading the "
              "absence of a disagreement as agreement.")
        return 2
    if absent:
        print(f"\n  NOT A PASS: {len(absent)} declared claim(s) match "
              f"nothing in the README and are not retired, so the "
              f"figure each declared was not checked: {', '.join(absent)}. "
              f"Exit 2.")
        return 2
    if stale:
        print(f"\n  NOT A PASS: RETIRED names {len(stale)} label(s) that "
              f"name no declared claim: {', '.join(stale)}. Exit 2.")
        return 2
    _coverage()
    return 0


def _coverage():
    """What a clean verdict does and does not establish.

    Agreement with a record does not establish that the record is
    current. The coverage rows read `bench/mutation_coverage.json`, a
    scan over a declared input set, which goes out of date when that set
    changes, for example when a suite is added. This check compares the
    README against that file. Whether the file still describes the
    suites that exist is established by
    tests/test_mutation_coverage_record.py, which the output names
    rather than duplicating its comparison here.
    """
    print("\n  WHAT THIS DOES NOT CHECK, so a clean verdict above is not "
          "read as more than it is:")
    print("    - the CURRENCY of bench/mutation_coverage.json, which the "
          "coverage rows above read. Established by "
          "tests/test_mutation_coverage_record.py, which compares that "
          "record with the registry, with the suites that exist now and "
          "with a digest of every file in the scan's input set, and fails "
          "when any differs. It is a separate step of scripts/verify.sh, "
          "so an explicit gate run asks both questions; running this "
          "script alone asks neither.")
    print("    - figures outside the sections named above, and figures "
          "stated in prose no pattern here matches.")


def selftest() -> int:
    """Every verdict branch, driven from a planted document.

    Each arm plants its own README text and its own claim list, so the
    branch under test is chosen by the arm rather than by the state of
    the checkout. The arms cover the subject machinery and the verdict
    branches. The declared claims themselves are resolved against their
    sources by a plain run, which is a separate step of
    scripts/verify.sh.

    ON NOTHING: two arms are empty cases. An absent README, and a README
    carrying none of the sections this check scans. Both must be NOT A
    PASS, because in each nothing was examined.
    """
    fails, ran = [], 0
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="readme_figs_selftest_"))
    try:
        def arm(label, body, claims, want_rc, want_in=(), want_not_in=(),
                retired=None):
            nonlocal ran
            ran += 1
            q = tmp / "README.md"
            if body is None:
                q.unlink(missing_ok=True)
            else:
                q.write_text(body)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(q, claims, retired if retired is not None else {})
            out = buf.getvalue()
            bad = [f"exit {rc}, wanted {want_rc}"] if rc != want_rc else []
            bad += [f"{w!r} absent from the output" for w in want_in
                    if w not in out]
            bad += [f"{w!r} present and must not be" for w in want_not_in
                    if w in out]
            print(f"    {'FAIL' if bad else 'ok  '}  {label}")
            if bad:
                fails.append(f"{label}: {'; '.join(bad)}")

        three = [("a planted claim", r"the planted figure is (\d+)",
                  lambda: 3)]

        print("  README figure gate selftest")

        # 1. ON NOTHING: no README at all.
        arm("an absent README is NOT A PASS", None, three, 2,
            want_in=("nothing was checked",))

        # 2. ON NOTHING: a README with none of the scanned sections. No
        #    text is scanned, so the verdict is NOT A PASS and the output
        #    does not say that every figure is declared.
        arm("a README with no scanned section is NOT A PASS and says so",
            "# t\n\nthe planted figure is 3\n", three, 2,
            want_in=("no undeclared figure was looked for",
                     "did NOT scan"),
            want_not_in=("is DECLARED by an entry above",))

        # 3. A declared claim that agrees passes, and the output names
        #    the section that was scanned.
        good = ("# t\n\n## What it does\n\nthe planted figure is 3\n\n"
                "## next\n")
        arm("a section that exists is scanned and a correct claim passes",
            good, three, 0,
            want_in=("`## What it does` section", "characters"))

        # 4. A claim that disagrees with its source fails.
        arm("a figure that disagrees with its source fails",
            good.replace("is 3", "is 4"), three, 1,
            want_in=("NOT A PASS", "README says 4, source gives 3"))

        # 5. An undeclared figure in a scanned section is NOT A PASS: the
        #    figure is named and the exit status is 2.
        arm("an undeclared figure in a scanned section is NOT A PASS",
            good.replace("## next",
                         "and 9999 widgets\n\n## next"), three, 2,
            want_in=("9999", "NOT DECLARED HERE"))

        # 6. A figure stated as a word is still a figure and is resolved
        #    like one stated in digits.
        words = [("a claim stated as a word",
                  r"the planted figure is (\w+)", lambda: 3)]
        arm("a claim stated as a word is read and resolved",
            good.replace("is 3", "is three"), words, 0,
            want_in=("README says 3, source gives 3",))
        arm("a word-stated claim that disagrees fails",
            good.replace("is 3", "is four"), words, 1,
            want_in=("README says 4, source gives 3",))

        # 7. The blockquote subject is scanned when it is present.
        bq = ("# t\n\n> ### Status\n> the planted figure is 3\n"
              "> and 9999 widgets\n\ntext\n")
        arm("the `> ### Status` blockquote is still scanned when present",
            bq, three, 2,
            want_in=("`> ### Status` blockquote", "9999"))

        # 8. The coverage statement is printed on the clean path, so a
        #    passing verdict carries what it does not establish.
        arm("a clean run states what it does not check", good, three, 0,
            want_in=("WHAT THIS DOES NOT CHECK",
                     "bench/mutation_coverage.json",
                     "tests/test_mutation_coverage_record.py"))

        # 9. A declared claim whose sentence was reworded outside the
        #    scanned section matches nothing. Its figure is unchecked, so
        #    the run is NOT A PASS and names the claim.
        reworded = ("# t\n\n## What it does\n\nno figure here\n\n"
                    "## elsewhere\n\nthe planted count now reads 4\n")
        arm("a declared claim whose sentence was reworded is NOT A PASS",
            reworded, three, 2,
            want_in=("ABSENT", "a planted claim", "NOT A PASS"),
            want_not_in=("WHAT THIS DOES NOT CHECK",))

        # 10. The same claim declared retired, with its reason, passes and
        #     prints the reason.
        arm("a retired claim passes and states why it was retired",
            reworded, three, 0,
            want_in=("RETIRED", "dropped for this arm"),
            retired={"a planted claim": "dropped for this arm"})

        # 11. A retired label that names no declared claim is stale.
        arm("a retired label naming no claim is NOT A PASS",
            good, three, 2, want_in=("STALE", "no such claim"),
            retired={"no such claim": "a reason"})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n  {ran - len(fails)} of {ran} arm(s) hold")
    if fails:
        print("  NOT A PASS: the gate did not behave as declared:")
        for f in fails:
            print(f"    {f}")
        return 1
    print("  an absent subject is NOT A PASS, an undeclared figure in a "
          "scanned section is NOT A PASS, a disagreeing figure fails, a "
          "figure stated as a word is read, and a clean run states its "
          "coverage.")
    print(f"  WHAT THIS DOES NOT CHECK: the {len(CLAIMS)} declared claims "
          f"and their sources. Every arm plants its own claim list, so a "
          f"plain run of this script is what establishes those.")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(selftest())
    raise SystemExit(main())
