#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the premises a mutation-coverage figure rests on.

The scan deletes a check, runs every control suite, and treats a suite that
fails as having detected the deletion. That inference is valid for a suite
which passes on an unmutated copy, and for no other. A baseline at the
start of a run establishes the condition at one moment. A suite that fails
for reasons of its own at any point after it satisfies the scan's test for
every check, and appears in the `killed_by` list of each, without having
detected anything.

The scan therefore carries controls on its own result set, and they are
exercised here:

  1. a suite that kills every check is reported and the figure withheld;
  2. the baseline is re-run at the end, and a suite that passed at the start
     and failed later has every kill it claimed discarded;
  3. every suite executes something under the invocation the scan gives it;
  4. a kill is re-run on the same mutation before it is recorded, and a
     timeout is a verdict of its own.

The first two are exercised on synthetic result sets, with the scan's rule
written out in this file, so each branch is reachable and can be made to
fail on demand. The others call the scan's functions or read its source.

Run: ./.venv/bin/python -I tests/test_scan_premise.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

fails: list = []
n = 0


def check(name: str, cond, detail: str = "") -> None:
    global n
    n += 1
    cond = bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}"
          + (f": {detail}" if detail else ""))
    if not cond:
        fails.append(f"{name}{(': ' + detail) if detail else ''}")


def kills_everything(results: list) -> list:
    """The scan's rule for a suite that killed every check, written out here.

    The scan also applies a minimum scope, `KILLS_EVERYTHING_MIN_SCOPE`,
    below which it reports NO VERDICT. This copy has no such floor.
    """
    from collections import Counter
    c = Counter()
    for r in results:
        for k in r.get("killed_by", []):
            c[pathlib.Path(k).name] += 1
    return sorted(k for k, m in c.items() if results and m == len(results))


def discard(results: list, became_unreliable: list) -> dict:
    """The scan's rule for discarding the kills of a suite that became
    unreliable, written out here."""
    out = {}
    for r in results:
        lost = [k for k in r.get("killed_by", [])
                if pathlib.Path(k).as_posix() in became_unreliable]
        if lost:
            kept = [k for k in r.get("killed_by", []) if k not in lost]
            out[r["check"]] = lost
            r["killed_by"] = kept
            r["status"] = "KILLED" if kept else "SURVIVED"
    return out


def main() -> int:
    # ---- 1. The rule fires where one suite is the sole killer of every
    #         check.
    bad = [{"check": f"fam.c{i}", "status": "KILLED",
            "killed_by": ["tests/test_everything.py"]} for i in range(30)]
    check("a suite that is the sole killer of every check is reported",
          kills_everything(bad) == ["test_everything.py"],
          str(kills_everything(bad)))

    # ---- 2. It does not fire on an ordinary distribution of killers.
    # No suite is common to every row. The spread leaves each suite short
    # of the full set, so the fixture holds no suite that kills everything.
    ok = [{"check": f"fam.c{i}", "status": "KILLED",
           "killed_by": [f"tests/test_{i % 7}.py",
                         f"tests/test_g{i % 3}.py"]}
          for i in range(30)]
    check("a suite that kills most but not all checks is NOT reported",
          kills_everything(ok) == [], str(kills_everything(ok)))

    # With one check in scope every killer kills every check, and the rule
    # as written in this file reports the suite. The scan itself reports
    # NO VERDICT below `KILLS_EVERYTHING_MIN_SCOPE` checks, a floor that is
    # not exercised here.
    single = [{"check": "fam.c0", "status": "KILLED",
               "killed_by": ["tests/test_one.py"]}]
    check("the tell on a single-check scan is reported for what it is",
          kills_everything(single) == ["test_one.py"],
          "with one check every killer kills every check, so the figure "
          "from such a run is withheld, which is correct: it carries no "
          "information about concentration")

    # ---- 3. The discard removes exactly the unreliable suite's kills and
    #         recomputes the status, leaving other killers alone.
    mixed = [{"check": "a", "status": "KILLED",
              "killed_by": ["tests/test_flaky.py"]},
             {"check": "b", "status": "KILLED",
              "killed_by": ["tests/test_flaky.py", "tests/test_real.py"]},
             {"check": "c", "status": "KILLED",
              "killed_by": ["tests/test_real.py"]}]
    lost = discard(mixed, ["tests/test_flaky.py"])
    by = {r["check"]: r for r in mixed}
    check("a check killed only by the unreliable suite becomes SURVIVED",
          by["a"]["status"] == "SURVIVED" and by["a"]["killed_by"] == [],
          f"{by['a']['status']} {by['a']['killed_by']}")
    check("a check with another killer stays KILLED, with that killer kept",
          by["b"]["status"] == "KILLED"
          and by["b"]["killed_by"] == ["tests/test_real.py"],
          f"{by['b']['status']} {by['b']['killed_by']}")
    check("a check the unreliable suite never claimed is untouched",
          by["c"]["status"] == "KILLED"
          and by["c"]["killed_by"] == ["tests/test_real.py"])
    check("and every discard is recorded by check name",
          sorted(lost) == ["a", "b"], str(sorted(lost)))

    # ---- 4. The discard changes nothing when no suite became unreliable,
    #         so it does not lower a figure by itself.
    clean = [{"check": "a", "status": "KILLED",
              "killed_by": ["tests/test_real.py"]}]
    check("with no unreliable suite nothing is discarded",
          discard(clean, []) == {}
          and clean[0]["killed_by"] == ["tests/test_real.py"])

    # ---- 5. The scan declares both in its record. This is read from the
    #         scan's source: a withheld figure is visible to a reader only
    #         if the record says so.
    src = (ROOT / "bench" / "measure_mutation_coverage.py").read_text()
    for key in ("suites_that_killed_every_check", "baseline_rerun_at_end",
                "kills_discarded"):
        check(f"the record declares {key}", f'"{key}"' in src)
    check("and the withheld path exits non-zero rather than writing a "
          "figure", 'return 2' in src and '"withheld": True' in src)

    # ---- 6. The third premise: a suite the scan runs can fail at all.
    #
    # Controls 1 and 2 catch a suite that kills every check. The mirror
    # image is a suite that can kill none, because the invocation it is
    # given executes nothing in it. A file holding only pytest test
    # functions, run as `python -I <file>`, imports, defines them and exits
    # 0, which is also what a suite that ran and caught nothing gives. Such
    # a file would be counted in the figure's denominator, so the scan
    # chooses each suite's invocation from the file's own shape.
    import measure_mutation_coverage as M

    PYTEST_ONLY = (
        "import pytest\n"
        "def test_a():\n"
        "    assert 1 == 1\n"
    )
    MAIN_GUARDED = (
        "def main():\n"
        "    return 0\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"
    )
    GUARD_WITHOUT_CALL = (
        "def main():\n"
        "    return 0\n"
        "if __name__ == '__main__':\n"
        "    pass\n"
    )

    check("a pytest-only file is seen as executing nothing when run bare",
          M.executes_bare(PYTEST_ONLY) is False)
    check("a main-guarded file is seen as executing something",
          M.executes_bare(MAIN_GUARDED) is True)
    check("a guard that calls nothing executes nothing",
          M.executes_bare(GUARD_WITHOUT_CALL) is False,
          "the branch must turn on a CALL, not on the guard being present")
    check("an unparseable file is not claimed to execute",
          M.executes_bare("def (:\n") is False)

    # pytest's 5 is an uncollected file, which is a suite that did not run.
    check("pytest's no-tests-collected is could_not_run, never a kill",
          M.classify_exit(5, M.PYTEST_CANNOT_RUN) == "could_not_run")
    check("and a pytest failure is still a kill",
          M.classify_exit(1, M.PYTEST_CANNOT_RUN) == "killed")
    check("while a script exiting 5 stays a kill, since 5 is not this "
          "project's could-not-run code",
          M.classify_exit(5) == "killed")

    # The coverage check, over the real suite set. A file that neither
    # executes bare nor defines a pytest test cannot be run in a way that
    # exercises it, and is named rather than counted.
    silent = []
    for rel in M.SUITES:
        f = ROOT / rel
        if not f.is_file():
            continue
        src_s = f.read_text(encoding="utf-8")
        how = M.INVOCATION.get(rel, "script")
        if how == "script":
            if not M.executes_bare(src_s):
                silent.append(f"{rel} (run as a script, executes nothing)")
        else:
            import ast as _ast
            try:
                t = _ast.parse(src_s)
            except SyntaxError:
                silent.append(f"{rel} (does not parse)")
                continue
            n_t = sum(
                1 for node in _ast.walk(t)
                if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef))
                and node.name.startswith("test"))
            if not n_t:
                silent.append(f"{rel} (handed to pytest, defines no test)")
    check("every suite the scan runs executes something under the "
          "invocation it is given",
          not silent, "; ".join(silent))

    # A file run as a script, alone or followed by pytest ("both"), must
    # execute something when run bare; a file handed to pytest alone must
    # not need to. "both" is the invocation for a file defining main()
    # and pytest functions, so it falls on the script side of this rule.
    check("and the dispatch agrees with each file's shape",
          all((M.INVOCATION[rel] in ("script", "both"))
              == M.executes_bare((ROOT / rel).read_text(encoding="utf-8"))
              for rel in M.SUITES if (ROOT / rel).is_file()))

    check("the record declares which invocation each suite got",
          '"suite_invocation"' in
          (ROOT / "bench" / "measure_mutation_coverage.py").read_text())

    # ---- 7. The fourth premise: a kill that does not reproduce is not a
    #         kill.
    #
    # Controls 1 and 2 catch a suite that kills every check and a suite
    # that degrades partway through. Control 6 catches a suite that can
    # kill nothing. None of them sees a suite that fails on one mutation
    # and passes on a repeat of that same mutation. Such a kill would
    # inflate the figure, because a spurious kill reads as coverage, so
    # the scan repeats a kill once on the same mutated sandbox before
    # recording it.

    check("the scan re-runs a kill before recording it",
          "_run_suite(suite, d)" in src
          and "kills_that_did_not_reproduce" in src,
          "a kill must be repeated on the same mutated sandbox")

    check("and a kill that does not repeat is discarded, not kept",
          "killed_by = reproduced" in src)

    check("the record declares every discard",
          '"kills_that_did_not_reproduce"' in src
          and '"suites_that_timed_out"' in src,
          "a kill removed silently is the same defect as one added "
          "silently, in the other direction")

    check("and the summary PRINTS the discards rather than only storing "
          "them", "DID NOT REPRODUCE" in src)

    # A timeout is not a kill. subprocess raises on timeout and carries no
    # exit status, so a rule reading "non-zero means detected" would have
    # to invent one. A suite that ran out of time did not finish.
    check("a timeout is its own verdict, not a detection",
          'return ("timeout"' in src and '"suites_that_timed_out"' in src)

    check("and the timeout is bounded by a named constant rather than a "
          "literal in the call", "SUITE_TIMEOUT" in src)

    print(f"\n  {n - len(fails)} of {n} controls pass")
    if fails:
        print("    FAILED: " + "; ".join(fails))
    print("  WHAT THIS DOES NOT ESTABLISH: that a suite failing for its own "
          "reasons is always caught. These controls catch a suite that "
          "kills everything, a suite that changes state during the run, "
          "a suite that can kill nothing because its invocation executes "
          "nothing in it, and a kill that does not reproduce on a repeat "
          "of the same mutation. A suite that fails on a minority of "
          "mutations and REPEATS that failure is caught by none of them, "
          "and no control here looks for it. Nor does the third premise establish that a suite "
          "which DOES execute covers the check it is run against: it "
          "separates a suite that cannot fail from one that did not fail, "
          "which are what the scan's own output could not distinguish.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
