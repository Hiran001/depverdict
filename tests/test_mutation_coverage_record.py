#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Is the recorded mutation-coverage result still a result about this package?

A mutation scan measures which checks the controls constrain. Its answer is
relative to two things that both move: the set of registered checks, and the
set of suites a mutation has to get past. Add a check and the recorded scan
covers a subset while still reporting a total. Add a control and a check the
scan recorded as unconstrained may no longer be.

Neither drift is visible in the artefact, because the artefact's own counts
are internally consistent either way. So the comparison has to come from
outside it, and that is what these controls do.

The registry and the suite list are two of the scan's inputs and not all
of them. A change to a check's body, to a test helper, to a fixture
builder or to any module a suite calls changes what a mutation meets
while both stay the same, so the record's input-set digest is re-derived
from the tree and compared as well, naming the files that moved.

They do not re-run the scan. Re-running is bench/measure_mutation_coverage.py
and takes minutes; this takes milliseconds and says whether the recorded
answer may still be quoted.

Usage: ./.venv/bin/python -I tests/test_mutation_coverage_record.py
Exit 0 all pass, 1 a failure, 3 the artefact is absent so nothing was
established.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RECORD = ROOT / "bench" / "mutation_coverage.json"
GENERATOR = ROOT / "bench" / "measure_mutation_coverage.py"


def _generator():
    """The scan module itself, so its suite list is read and not restated.

    A second copy of SUITES here would diverge from the generator's on the
    first edit to either, and then this control would be checking the
    artefact against a stale idea of the suites rather than the real one.
    """
    spec = importlib.util.spec_from_file_location("_mutscan", GENERATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def live_registry() -> set:
    import depverdict.run  # noqa: F401  importing registers every family
    from depverdict.checks.registry import _REGISTRY
    return {n for n, _, _ in _REGISTRY}


# ------------------------------------------------------------- controls ----

def check_the_record_covers_every_registered_check(rec: dict) -> str:
    live = live_registry()
    scanned = (set(rec["survived"]) | set(rec["killed"])
               | set(rec["not_mutated"]))
    missing = sorted(live - scanned)
    stale = sorted(scanned - live)
    assert not missing, (
        f"{len(missing)} registered check(s) are absent from the recorded "
        f"scan, so its counts are a total over a subset: {missing}. "
        f"Re-run bench/measure_mutation_coverage.py.")
    assert not stale, (
        f"the recorded scan covers {len(stale)} name(s) that are no longer "
        f"registered: {stale}. Re-run bench/measure_mutation_coverage.py.")
    return (f"all {len(live)} registered checks appear in the record, and it "
            f"carries no name the registry has dropped")


def check_the_record_states_the_registry_size(rec: dict) -> str:
    live = live_registry()
    assert "registry_n" in rec, (
        "the record does not state how many checks were registered when it "
        "was written, so a reader cannot tell a complete scan from a subset "
        "without importing the package. Re-run the generator.")
    assert rec["registry_n"] == len(live), (
        f"the record was written against a registry of {rec['registry_n']} "
        f"checks and the registry now holds {len(live)}")
    assert rec["n_checks"] == rec["registry_n"], (
        f"the record scanned {rec['n_checks']} of {rec['registry_n']} "
        f"registered checks, which is a capped scan reported as a total")
    return (f"the record declares a registry of {rec['registry_n']} and "
            f"scanned all {rec['n_checks']} of them")


def check_the_record_ran_every_current_suite(rec: dict) -> str:
    """A check is unconstrained relative to a suite set, not in the abstract.

    A control added after the scan may constrain a check the scan recorded
    as surviving, which would make the recorded figure an overstatement of
    the gap. The figure is quoted, so the record has to be current.
    """
    now = set(_generator().SUITES)
    then = set(rec["suites"])
    added = sorted(now - then)
    gone = sorted(then - now)
    assert not added, (
        f"{len(added)} suite(s) exist now and did not run in the recorded "
        f"scan: {added}. A control added since may constrain a check the "
        f"record calls unconstrained. Re-run the generator.")
    assert not gone, (
        f"the record ran {len(gone)} suite(s) that no longer exist: {gone}")
    # The content of each suite is compared as well as the list. A control
    # added inside an existing suite changes what constrains a check while
    # the list stays identical.
    recorded = rec.get("suite_sha256_16")
    assert recorded, (
        "the record does not carry a hash per suite, so a control added "
        "inside an existing suite cannot be detected. Re-run the generator.")
    changed = []
    for suite, want in sorted(recorded.items()):
        q = ROOT / suite
        if not q.exists():
            changed.append(f"{suite} (absent)")
            continue
        # The generator's own digest function is called, rather than a
        # second implementation of it, so the two cannot diverge. It
        # normalises line endings, so the comparison also holds on a
        # CRLF checkout.
        got = _generator().suite_digest(q)
        if got != want:
            changed.append(f"{suite} ({want} -> {got})")
    assert not changed, (
        f"{len(changed)} suite(s) have changed since the scan, so a check it "
        f"records as unconstrained may now be constrained: {changed}. "
        f"Re-run bench/measure_mutation_coverage.py.")
    return (f"the record ran all {len(now)} of the suites the generator names, "
            f"and all {len(recorded)} match the scanned copies, compared "
            f"independently of line endings")


def _input_set_moved(art: dict, mod, root=None) -> list:
    """What differs between a recorded input map and the tree, by file.

    An empty list means the tree gives the recorded digest. A map taken
    by another membership rule is reported as one entry naming both rules,
    because two such maps cannot agree whatever the files hold.
    """
    now, how = mod.input_set(root)
    then = art.get("members") or mod.MEMBERS_WALK
    if then != how:
        return [f"the recorded map holds {then}; this tree gives {how}"]
    if mod.fingerprint_digest(now) == art.get("digest"):
        return []
    moved = mod.fingerprint_delta(art.get("files") or {}, now)
    out = []
    for kind, names in moved.items():
        out += [f"{kind} {q}" for q in names]
    return out or ["the digests differ and no file differs, so the map "
                   "and its digest disagree"]


class NotComparedHere(Exception):
    """A control that could not compare anything in this checkout. Neither
    a pass nor a failure: the control exits 2 when this is the only
    outcome short of a pass."""


def check_the_record_input_set_is_current(rec: dict) -> str:
    """Every file the scan reads is compared, not only the suites.

    The input map named by the record is read, the generator's own
    `input_set` is run over this tree, and any member that was added,
    removed or changed is named.
    """
    name = rec.get("input_fingerprint_artefact")
    stored = rec.get("input_fingerprint_sha256_16")
    assert name and stored, (
        "the record carries no input-set digest, so a change to a check's "
        "body or to a helper cannot be detected. Re-run the generator.")
    side = ROOT / name
    assert side.is_file(), (
        f"the record names {name} and it does not exist, so the input set "
        f"cannot be compared")
    art = json.loads(side.read_text())
    assert art.get("digest") == stored, (
        f"the record quotes {stored} and {name} carries "
        f"{art.get('digest')}, so the two are from different runs")
    mod = _generator()
    # A source archive carries no git metadata, so which files under the
    # input directories git tracks cannot be told from the ignored ones,
    # and a map taken by git cannot be compared with this tree at all.
    # That is a fact about the checkout: the comparison did not run.
    if (art.get("members") == mod.MEMBERS_GIT
            and mod.input_set(None)[1] == mod.MEMBERS_WALK):
        raise NotComparedHere(
            f"the record's map holds {mod.MEMBERS_GIT}, and this tree is "
            f"not a git work tree, so the files the scan reads cannot be "
            f"told from ignored ones here and the input set was not "
            f"compared. Not a pass.")
    moved = _input_set_moved(art, mod)
    assert not moved, (
        f"{len(moved)} member(s) of the scan's input set differ from the "
        f"set the record was measured over, so whether each check is "
        f"constrained is not established for this tree: "
        f"{moved[:12]}{' ...' if len(moved) > 12 else ''}. "
        f"Re-run bench/measure_mutation_coverage.py.")
    return (f"all {art.get('n_files')} member(s) of the input set match the "
            f"record's map ({stored})")


def check_the_input_set_gate_can_fail() -> str:
    """The input-set comparison, made to pass and then to fail on demand.

    A small tree holding one file per input directory is digested with the
    generator's own `input_set`. Unchanged, it matches its own map. With
    one check module edited, the comparison names that file. Where git can
    run, the same tree is made a work tree with an ignored directory, and
    a file written there is required not to move the digest.

    It runs without the variables that name a calling repository
    (`git_isolation`), so that under a pre-commit hook its throwaway
    work tree's git acts on that work tree and not on the repository
    being committed.
    """
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from git_isolation import outside_the_calling_repository
    with outside_the_calling_repository():
        return _input_set_gate_can_fail()


def _input_set_gate_can_fail() -> str:
    import shutil
    import subprocess
    mod = _generator()
    with tempfile.TemporaryDirectory() as t:
        tree = pathlib.Path(t)
        files = {"depverdict/checks/numbers.py": "TOLERANCE = 60\n",
                 "tests/test_x.py": "def test_x():\n    assert True\n",
                 "scripts/s.py": "print('s')\n", "bench/b.json": "{}\n",
                 "refs/r.txt": "r\n"}
        for rel, text in files.items():
            (tree / rel).parent.mkdir(parents=True, exist_ok=True)
            (tree / rel).write_text(text)
        modes = ["walk"] + (["git"] if shutil.which("git") else [])
        ran = []
        for mode in modes:
            if mode == "git":
                (tree / ".gitignore").write_text("bench/downloads/\n")
                r = subprocess.run(["git", "-C", str(tree), "init", "-q"],
                                   capture_output=True)
                if r.returncode != 0:
                    continue
                subprocess.run(["git", "-C", str(tree), "add", "-A"],
                               capture_output=True, check=True)
            ran.append(mode)
            fp, how = mod.input_set(tree)
            want = mod.MEMBERS_GIT if mode == "git" else mod.MEMBERS_WALK
            assert how == want, (mode, how)
            art = {"digest": mod.fingerprint_digest(fp), "files": fp,
                   "members": how}
            assert _input_set_moved(art, mod, tree) == [], (
                f"{mode}: an unchanged tree did not match its own map")
            if mode == "git":
                (tree / "bench" / "downloads").mkdir(parents=True)
                (tree / "bench" / "downloads" / "big.cif").write_text("x\n")
                assert _input_set_moved(art, mod, tree) == [], (
                    "an ignored file moved the digest")
            q = tree / "depverdict" / "checks" / "numbers.py"
            q.write_text("TOLERANCE = 6000\n")
            moved = _input_set_moved(art, mod, tree)
            assert moved == ["changed depverdict/checks/numbers.py"], (
                f"{mode}: an edited check module was reported as {moved}")
            q.write_text(files["depverdict/checks/numbers.py"])
    return (f"an unchanged tree matches its own map and an edited check "
            f"module is named, under {' and '.join(ran)} membership")


def check_the_scope_is_not_a_filtered_run(rec: dict) -> str:
    assert rec.get("scope") == "ALL", (
        f"the record's scope is {rec.get('scope')!r}, so it is a filtered "
        f"subset and its counts describe that subset only")
    return "the record's scope is ALL, so no --only filter produced it"


def check_the_generators_registry_gate_can_fail() -> str:
    """The generator's registry gate, made to fail on demand.

    The source scan is narrowed by one family file, which reproduces a
    check registered in a file the scan does not read. The generator must
    refuse with exit 2 rather than report a total over what it found.
    """
    mod = _generator()
    live = live_registry()
    keep = [f for f in mod.FAMILY_FILES if f != "data"]
    assert len(keep) == len(mod.FAMILY_FILES) - 1, "nothing was narrowed"
    saved_fam, saved_argv = mod.FAMILY_FILES, sys.argv
    try:
        mod.FAMILY_FILES = keep
        sys.argv = ["measure_mutation_coverage.py"]
        rc = mod.main()
    finally:
        mod.FAMILY_FILES, sys.argv = saved_fam, saved_argv
    assert rc == 2, (
        f"with one family file hidden the generator returned {rc}; it must "
        f"refuse to scan rather than report a total over what it found")
    dropped = sorted(n for n in live if n.startswith("data."))
    return (f"hiding one family file makes the generator refuse with exit 2 "
            f"rather than scan {len(live) - len(dropped)} of {len(live)}")


def check_a_scan_that_cannot_mutate_returns_nonzero() -> str:
    """A run that establishes nothing must not exit 0.

    A scan in which every check comes back NOT MUTATED prints KILLED 0 and
    SURVIVED 0, which is not a finding about the package, so the generator
    must return a non-zero status for it.

    `mutate` is made to refuse every check, which is that case in its
    general form. The suite list is narrowed to one fast suite, because
    the suites are not the subject of this control, and the generator's
    output directory is redirected so that the committed artefact is not
    overwritten. That the committed artefact is byte-identical afterwards
    is asserted.
    """
    mod = _generator()
    before = hashlib.sha256(RECORD.read_bytes()).hexdigest()

    def _refuse(src, name):
        raise LookupError("deliberately unmatchable, to exercise NOT MUTATED")

    saved = (mod.SUITES, mod.mutate, mod.HERE, sys.argv)
    with tempfile.TemporaryDirectory() as t:
        try:
            mod.SUITES = ["tests/test_cell_symmetry.py"]
            mod.mutate = _refuse
            mod.HERE = pathlib.Path(t)
            sys.argv = ["measure_mutation_coverage.py", "--jobs", "4"]
            rc = mod.main()
        finally:
            mod.SUITES, mod.mutate, mod.HERE, sys.argv = saved

    after = hashlib.sha256(RECORD.read_bytes()).hexdigest()
    assert after == before, (
        "this control overwrote bench/mutation_coverage.json, which it must "
        "never do")
    assert rc == 2, (
        f"a scan that could mutate nothing returned {rc}; it must return a "
        f"non-zero status rather than write an artefact and report success")
    written = list(pathlib.Path(t).glob("*.json")) if pathlib.Path(t).exists() \
        else []
    return (f"a scan that can mutate nothing returns 2, and the committed "
            f"artefact is byte-identical afterwards")


def main() -> int:
    if not RECORD.exists():
        print(f"{RECORD.relative_to(ROOT)} is absent.")
        print("NOT A PASS: there is no recorded scan to check, so nothing "
              "was established about coverage. Run "
              "bench/measure_mutation_coverage.py.")
        return 3

    rec = json.loads(RECORD.read_text())
    controls = [
        ("the record covers every registered check",
         lambda: check_the_record_covers_every_registered_check(rec)),
        ("the record states the registry size",
         lambda: check_the_record_states_the_registry_size(rec)),
        ("the record ran every current suite",
         lambda: check_the_record_ran_every_current_suite(rec)),
        ("the record is not a filtered run",
         lambda: check_the_scope_is_not_a_filtered_run(rec)),
        ("the record's input set is this tree's",
         lambda: check_the_record_input_set_is_current(rec)),
        ("the input-set comparison can fail", check_the_input_set_gate_can_fail),
        ("the generator's registry gate can fail",
         check_the_generators_registry_gate_can_fail),
        ("a scan that cannot mutate returns non-zero",
         check_a_scan_that_cannot_mutate_returns_nonzero),
    ]

    failures = 0
    failed_labels = []
    not_compared = []
    for label, fn in controls:
        try:
            print(f"  PASS  {label}: {fn()}")
        except AssertionError as e:
            failures += 1
            failed_labels.append(f"{label}: {e}")
            print(f"  FAIL  {label}: {e}")
        except NotComparedHere as e:
            not_compared.append(f"{label}: {e}")
            print(f"  NOT RUN  {label}: {e}")

    print(f"\n{len(controls) - failures} of {len(controls)} controls pass")
    # The failures are named again at the end, so that a runner which
    # shows only the last part of the output still shows the reason for
    # each failing control.
    if failed_labels:
        print("FAILED: " + "; ".join(failed_labels))
    print("WHAT THIS DOES NOT ESTABLISH: that the recorded verdicts are "
          "right. It establishes that they describe the current registry, "
          "the current suite set and the current input set, which is the "
          "condition for quoting them. Files git ignores are outside the "
          "input set, and the record's map names them.")
    if failures:
        return 1
    if not_compared:
        print("NOT A PASS: " + "; ".join(not_compared))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
