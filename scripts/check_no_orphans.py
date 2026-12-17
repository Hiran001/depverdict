#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Tracked files that nothing tracked refers to.

A file in the repository should be something a user runs, something
read by something a user runs, or something a reader opens. A tracked
file that nothing references is none of those.

A file is reachable when any of five mechanisms finds it. Each is named
so that a report can be checked against them:

  1. By path or basename, from the text of any tracked text file.
  2. By module, from the imports of any tracked Python file, parsed
     rather than matched: `import a.b`, `from a.b import c`, and
     relative imports resolved against the importing file's package.
     Both the dotted path and the bare basename count, because a test
     puts its own directory on `sys.path` and then writes
     `import case_fixtures`.
  3. By dotted name in a string, so a module reached through
     `importlib.import_module("depverdict.triage.run")` is seen.
  4. By glob, where something loads it. A pattern on a line of Python
     that names glob, rglob, iterdir, listdir or scandir is resolved,
     so a fixture loaded as `tests/ligand/*.cif` is referenced. A
     pattern in prose, such as "the numbers are in `bench/*.json`", is
     not a load and is not expanded.
  5. By literal name, for a tracked file whose name has no recognised
     extension, where a script, a workflow or a configuration file
     names it.

An inventory is not a reference. A digest map records one line per file
in a directory tree, so matching its text would mark every file it
lists as referenced. Any JSON carrying a `files` map beside a `digest`
string is excluded from the reference sources by shape rather than by
name, so one added later is excluded too. This file is excluded as
well, because its DECLARED map names every file it exempts. The
excluded files are printed, so the output states which sources were
left out.

An entry point is something that is invoked. For a file that none of
the five mechanisms reaches, a `__main__` block exempts it only if a
hook, a gate script, a CI workflow or `[project.scripts]` names it, or
it is listed in DECLARED with what runs it. Otherwise it is reported as
an entry point nothing invokes. The rule is applied after the five
mechanisms: a script that any tracked text file names, its own text
included, is referenced under mechanism 1 and is not tested for an
invoker.

ON NOTHING, DECLARED: NOT A PASS. With no tracked files there is
nothing to compare, so the verdict is exit 2. `--selftest` exercises
that case and eight others, among them a planted orphan, which is
reported, and a planted inventory naming it, which does not clear it.

Run: ./.venv/bin/python -I scripts/check_no_orphans.py
Exit 0 every tracked file is reachable or declared, 1 at least one is
not, 2 nothing could be compared.
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

TEXT = {".py", ".md", ".sh", ".toml", ".yml", ".yaml", ".json", ".cfg"}
EXTS = "py|json|md|cif|mtz|sh|txt|pdf|yml"
NAMED = re.compile(rf"[\w./-]+\.(?:{EXTS})")
HAS_EXT = re.compile(rf"\.(?:{EXTS})$")
DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
ENTRY = re.compile(r'if __name__ == ["\']__main__')

#: This file, excluded from the reference sources for the same reason
#: an inventory is: the DECLARED map below names every file it exempts,
#: and a declaration counted as a reference would make each declared
#: file read as reachable and its entry read as unnecessary. The path
#: is written out rather than derived from `__file__` so that the
#: selftest can plant a file at it.
SELF = "scripts/check_no_orphans.py"

#: Files that invoke another file. A `__main__` block exempts a script
#: only if one of these names it. Each path is read from the tree, and
#: one that is absent is reported rather than skipped.
INVOKERS = (".githooks/pre-commit", "scripts/verify.sh",
            "scripts/verify_refinement.sh", "scripts/scan.sh",
            "scripts/install.sh", "pyproject.toml")

#: Read by something outside the repository, so no tracked file names
#: them. Each entry states what reads the file, so that the exemption
#: can be checked.
DECLARED = {
    ".audit-allow":
        "read by the credential scanner, which is not in this tree",
    # `.githooks/pre-commit` needs no entry: a tracked file names it.
    # An entry the gate reports as unnecessary is removed from this map.

    # A measuring script is the provenance of its record, so it is
    # kept for as long as its output is read.
    "bench/measure_new_b_rule_residual.py":
        "emits bench/new_b_rule_residual.json, which is read; the "
        "script is that record's provenance and is kept so the number "
        "can be regenerated rather than trusted",

    # Retained measurements with no current consumer. None is quoted
    # in a shipped document. They are kept as data and declared here so
    # that the set is known.
    "bench/cohort_completeness.json":
        "a cohort completeness measurement, retained, quoted nowhere",
    "bench/ligand_rscc_fractional_count_rule.json":
        "a rule measurement, retained, quoted nowhere",
    "bench/mutation_coverage_partial_entity.reference_sequence.json":
        "a reference sequence for one coverage fixture, retained",
    "bench/reruns/refine_end_to_end_2026-11-21_rerun.json":
        "evidence that refmac5 is not bit-reproducible across runs on "
        "one machine; retained as that property's record and not as a "
        "replacement for the registered measurement",
}

#: Never an orphan whatever names them: a reader's entry document, the
#: licence, the packaging files, a package marker, and a test, which is
#: invoked by collection rather than by name.
ALWAYS = {"README.md", "LICENSE", "pyproject.toml", ".gitignore",
          ".gitattributes", "__init__.py"}


def _tracked(root: pathlib.Path) -> list:
    r = subprocess.run(["git", "ls-files"], capture_output=True, text=True,
                       cwd=str(root))
    return r.stdout.split() if r.returncode == 0 else []


def _is_inventory(text: str) -> bool:
    """A digest map: one record per file in a tree, not a reference.

    Matched on shape so a second inventory added later is excluded as
    well. Keyed on `files` being a mapping beside a `digest` string,
    which is what every such record in this tree carries; a results
    artefact that merely has a `files` list is not matched.
    """
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return False
    return (isinstance(d, dict) and isinstance(d.get("files"), dict)
            and isinstance(d.get("digest"), str))


def read_blobs(root: pathlib.Path, tracked: list):
    """Every tracked text file, minus the inventories, which are named."""
    blobs, inventories = {}, []
    for rel in tracked:
        if rel == SELF:
            inventories.append(f"{rel} (this check's own declaration list)")
            continue
        q = root / rel
        if not (q.is_file() and q.suffix in TEXT
                and q.stat().st_size < 3_000_000):
            continue
        try:
            body = q.read_text(errors="replace")
        except OSError:
            continue
        if q.suffix == ".json" and _is_inventory(body):
            inventories.append(rel)
            continue
        blobs[rel] = body
    return blobs, inventories


def module_names(rel: str) -> set:
    """What an import of this file could be written as."""
    if not rel.endswith(".py"):
        return set()
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return set()
    dotted = ".".join(parts)
    return {dotted, parts[-1]}


def _imports(rel: str, body: str) -> set:
    """Module names this file imports, parsed rather than matched.

    A substring search for a module's name finds its every use as well
    as its import, and a text match cannot resolve a relative import at
    all. The grammar separates them.
    """
    out = set()
    try:
        tree = ast.parse(body)
    except (SyntaxError, ValueError):
        return out
    pkg = (list(module_names(rel)) and rel[:-3].split("/")[:-1]) or []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.add(a.name)
                out.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                keep = pkg[:len(pkg) - node.level + 1]
                base = ".".join(keep + ([base] if base else []))
            if base:
                out.add(base)
            for a in node.names:
                out.add(f"{base}.{a.name}" if base else a.name)
    return out


def harvest(root: pathlib.Path, blobs: dict, tracked: list):
    """(names referenced, module names referenced)."""
    refs, modrefs = set(), set()
    for rel, body in blobs.items():
        for m in NAMED.finditer(body):
            t = m.group(0)
            refs.add(t)
            refs.add(t.split("/")[-1])
        for m in DOTTED.finditer(body):
            modrefs.add(m.group(0))
        if not rel.endswith(".py"):
            continue
        modrefs |= _imports(rel, body)
        for line in body.splitlines():
            if not re.search(r"\b(?:glob|rglob|iterdir|listdir|scandir)\b",
                             line):
                continue
            for m in re.finditer(r"([\w./-]+)/\*+\.(\w+)", line):
                for q in (root / m.group(1)).glob(f"**/*.{m.group(2)}"):
                    try:
                        refs.add(str(q.relative_to(root)))
                        refs.add(q.name)
                    except ValueError:
                        pass
            for m in re.finditer(r'r?glob\(["\']([^"\']*\*[^"\']*)["\']',
                                 line):
                try:
                    for q in root.rglob(m.group(1).lstrip("*/")):
                        refs.add(q.name)
                except (OSError, ValueError):
                    pass

    # 5. By literal name, for a file with no recognised extension. The
    #    path harvest above matches a name only when it ends in one of a
    #    fixed set of extensions, so a dotfile read by name from a script
    #    (`.tracked-coordinates`, read by scripts/guard_coordinates.py)
    #    is found here instead.
    #
    #    Code files only. A dotfile read by a script is reachable. One
    #    that a document merely mentions is not, and the files in
    #    DECLARED are there because what reads them is outside this tree.
    #
    #    The loop runs over the tracked set rather than over the blobs,
    #    because a dotfile with no further dot is not read as text and
    #    so is not among the blobs.
    code = {k: v for k, v in blobs.items()
            if k.endswith((".py", ".sh", ".yml", ".yaml", ".toml", ".cfg"))}
    plain = [rel for rel in tracked
             if not HAS_EXT.search(rel.split("/")[-1])]
    for rel in plain:
        name = rel.split("/")[-1]
        for src, body in code.items():
            if src != rel and name in body:
                refs.add(name)
                refs.add(rel)
                break
    return refs, modrefs


def invoked_names(root: pathlib.Path):
    """Names the invoker files mention, and the invokers that are absent."""
    out, absent = set(), []
    for rel in INVOKERS:
        q = root / rel
        if not q.is_file():
            absent.append(rel)
            continue
        body = q.read_text(errors="replace")
        for m in re.finditer(r"[\w./-]+\.(?:py|sh)", body):
            t = m.group(0)
            out.add(t)
            out.add(t.split("/")[-1])
        for m in DOTTED.finditer(body):
            out.add(m.group(0))
    for q in sorted((root / ".github" / "workflows").glob("*.y*ml")):
        body = q.read_text(errors="replace")
        for m in re.finditer(r"[\w./-]+\.(?:py|sh)", body):
            t = m.group(0)
            out.add(t)
            out.add(t.split("/")[-1])
        for m in DOTTED.finditer(body):
            out.add(m.group(0))
    return out, absent


def classify(root: pathlib.Path):
    """Returns (reported, inventories, absent_invokers, n_tracked, n_text)."""
    tracked = _tracked(root)
    blobs, inventories = read_blobs(root, tracked)
    refs, modrefs = harvest(root, blobs, tracked)
    invoked, absent = invoked_names(root)

    reported = []
    for rel in tracked:
        name = rel.split("/")[-1]
        if name.startswith("test_") or rel.startswith(".github/"):
            continue
        if name in ALWAYS:
            continue
        mods = module_names(rel)
        if mods & modrefs:
            continue
        if name in refs or rel in refs:
            continue
        body = blobs.get(rel, "")
        if body and ENTRY.search(body):
            if name in invoked or rel in invoked or (mods & invoked):
                continue
            reported.append((rel, "an entry point nothing invokes"))
            continue
        reported.append((rel, "referenced by nothing tracked"))
    return reported, inventories, absent, len(tracked), len(blobs)


def main(root: pathlib.Path) -> int:
    reported, inventories, absent, n_tracked, n_text = classify(root)

    print(f"  {n_tracked} tracked file(s), {n_text} read as text")
    if inventories:
        print(f"  {len(inventories)} file(s) excluded from the reference "
              f"sources, because a record of a file's existence is not a "
              f"reference to it:")
        for rel in inventories:
            print(f"    {rel}")
    else:
        # Both states are printed, because an inventory appearing or
        # disappearing changes what this check reads.
        print("  nothing was excluded from the reference sources, so "
              "neither a digest inventory nor this check's own "
              "declaration list was present")
    print(f"  entry points are exempt only where one of "
          f"{len(INVOKERS)} invoker file(s) plus the CI workflows names "
          f"them")
    if absent:
        print(f"  {len(absent)} declared invoker file(s) are ABSENT, so "
              f"anything only they invoke reads as unreachable here:")
        for rel in absent:
            print(f"    {rel}")

    if n_tracked == 0:
        print("\nNOT A PASS: no tracked file was found, so nothing was "
              "compared. That is a fact about this checkout rather than "
              "about the tree: run this inside a git working tree with "
              "files in it.")
        return 2

    declared_here = [(r, w) for r, w in reported if r in DECLARED]
    undeclared = [(r, w) for r, w in reported if r not in DECLARED]

    # A declaration for a file that is reachable is stale. It is named
    # rather than failed: the entry is harmless, and removing it is a
    # decision about the tree rather than about this run.
    tracked_set = set(_tracked(root))
    reported_set = {r for r, _ in reported}
    stale = sorted(d for d in DECLARED
                   if d in tracked_set and d not in reported_set)
    if stale:
        print(f"\n  {len(stale)} DECLARED entry(ies) are no longer needed: "
              f"the file is now reachable from something tracked.")
        for d in stale:
            print(f"    {d}")

    print(f"\n  {len(declared_here)} declared as read from outside the "
          f"tree:")
    for rel, _ in sorted(declared_here):
        print(f"    {rel}: {DECLARED[rel]}")

    if undeclared:
        print(f"\n  {len(undeclared)} not reachable and not declared:")
        for rel, why in sorted(undeclared):
            q = root / rel
            sz = q.stat().st_size if q.is_file() else 0
            print(f"    {sz:>9,}  {rel}")
            print(f"               {why}")
        print("\n  A repository is a deliverable. A tracked file nothing "
              "runs, reads or opens belongs outside it, or in DECLARED "
              "with what reads it. An entry point nothing invokes is "
              "wired into a hook, a gate or a workflow, or it is not a "
              "capability.")
        return 1

    print("\n  every tracked file is reachable from something tracked, or "
          "declared")
    print("  WHAT THIS DOES NOT CHECK: whether a referenced file is still "
          "USEFUL, only that something names it; and reachability is "
          "decided per FILE, so a function inside a reachable file that "
          "nothing calls is invisible here.")
    return 0


def _write(p: pathlib.Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _leave_the_calling_repository() -> None:
    """Remove from this process's environment every variable that names a
    git repository: GIT_DIR, GIT_INDEX_FILE, GIT_WORK_TREE, GIT_PREFIX and
    the rest of git's own list (`git rev-parse --local-env-vars`). A
    pre-commit hook receives them from git, as absolute paths in a linked
    worktree, and with them set every git the selftest runs in its
    throwaway repository would act on the repository being committed."""
    names = {"GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_PREFIX"}
    git = shutil.which("git")
    if git is not None:
        r = subprocess.run([git, "rev-parse", "--local-env-vars"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            names |= set(r.stdout.split())
    for k in names:
        os.environ.pop(k, None)


def selftest() -> int:
    """Plant what the gate must report, and require it to report.

    Two arms carry the inventory exclusion: a planted orphan is
    reported, and a planted digest inventory naming that orphan does
    not clear it. The second is the negative control for the exclusion.
    """
    git = shutil.which("git")
    if git is None:
        print("NOT A PASS: git is not on PATH, so no arm could run.")
        return 2
    fails, ran = [], 0
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="orphans_selftest_"))
    try:
        env = dict(os.environ)
        env["GIT_CONFIG_GLOBAL"] = str(tmp / "none")
        env["GIT_CONFIG_SYSTEM"] = str(tmp / "none")
        repo = tmp / "repo"
        repo.mkdir()
        subprocess.run([git, "init", "-q", "--template=", "."],
                       cwd=str(repo), env=env, check=True,
                       capture_output=True)

        def stage(*paths):
            subprocess.run([git, "add", "-f", *paths], cwd=str(repo),
                           env=env, check=True, capture_output=True)

        def arm(label, want_rc, want_in=(), want_not_in=()):
            """One planted tree, one required verdict.

            The exit status is taken from main() rather than recomputed
            from classify()'s output, so each arm exercises the gate's
            own branches, the NOT A PASS branch included.
            """
            nonlocal ran
            ran += 1
            rep, inv, _, _, _ = classify(repo)
            names = {r for r, _ in rep if r not in DECLARED}
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = main(repo)
            bad = [f"exit {rc}, wanted {want_rc}"] if rc != want_rc else []
            bad += [f"{w} not reported" for w in want_in if w not in names]
            bad += [f"{w} reported and should not be" for w in want_not_in
                    if w in names]
            print(f"    {'FAIL' if bad else 'ok  '}  {label}")
            if bad:
                fails.append(f"{label}: {'; '.join(bad)}; "
                             f"reported={sorted(names)}; inventories={inv}")

        print("  orphan gate selftest")

        # 1. The empty case, as the module docstring declares it.
        arm("an empty tree is NOT A PASS, not a green over nothing", 2)

        # 2. A referenced file is not an orphan, or the gate would refuse
        #    every correct tree.
        _write(repo / "README.md", "see `lib/used.py`\n")
        _write(repo / "lib" / "used.py", "VALUE = 1\n")
        stage("README.md", "lib/used.py")
        arm("a file the README names is not reported", 0,
            want_not_in=("lib/used.py",))

        # 3. A planted orphan is reported. The positive arm.
        _write(repo / "lib" / "orphan_plain.py", "VALUE = 2\n")
        stage("lib/orphan_plain.py")
        arm("a planted file nothing names is reported", 1,
            want_in=("lib/orphan_plain.py",))

        # 4. A digest inventory naming it does not clear it. This is the
        #    negative control for the exclusion: without the exclusion,
        #    such a map would vouch for every file it lists.
        _write(repo / "bench" / "inputs.json", json.dumps({
            "digest": "0" * 16,
            "dirs": ["lib"],
            "files": {"lib/orphan_plain.py": "a" * 16,
                      "lib/used.py": "b" * 16},
            "what_this_is": "a digest per file of a scan's input set"}))
        stage("bench/inputs.json")
        arm("a digest inventory naming the orphan does not rescue it", 1,
            want_in=("lib/orphan_plain.py",))

        # 5. An entry point nothing invokes is reported: a `__main__`
        #    block alone does not exempt a file.
        _write(repo / "scripts" / "orphan_gate.py",
               'def main():\n    return 0\n\n\n'
               'if __name__ == "__main__":\n    raise SystemExit(main())\n')
        stage("scripts/orphan_gate.py")
        arm("an entry point nothing invokes is reported", 1,
            want_in=("scripts/orphan_gate.py",))

        # 6. Invoking it clears it, so the rule does not refuse every
        #    script.
        _write(repo / "scripts" / "verify.sh",
               '#!/bin/sh\npython3 -I scripts/orphan_gate.py\n')
        stage("scripts/verify.sh")
        arm("the same entry point, invoked by scripts/verify.sh, passes", 1,
            want_not_in=("scripts/orphan_gate.py",))

        # 7. An import is a reference, including the bare form a test uses
        #    after putting its own directory on sys.path. Without this
        #    rule every imported module would be reported as unreachable.
        _write(repo / "lib" / "helper.py", "def f():\n    return 1\n")
        _write(repo / "lib" / "importer.py",
               "import sys\nsys.path.insert(0, 'lib')\n"
               "import helper\nprint(helper.f())\n")
        _write(repo / "README.md",
               "see `lib/used.py` and `lib/importer.py`\n")
        stage("README.md", "lib/helper.py", "lib/importer.py")
        arm("a module imported by its bare name is not reported", 1,
            want_not_in=("lib/helper.py",))

        # 8. A dotted name in a string is a reference, which is how a
        #    module reached through importlib is seen.
        _write(repo / "pkg" / "__init__.py", "")
        _write(repo / "pkg" / "late.py", "X = 1\n")
        _write(repo / "lib" / "dispatch.py",
               'import importlib\n'
               'importlib.import_module("pkg.late")\n')
        _write(repo / "README.md",
               "see `lib/used.py`, `lib/importer.py` and `lib/dispatch.py`\n")
        stage("README.md", "pkg/__init__.py", "pkg/late.py",
              "lib/dispatch.py")
        arm("a module named only inside a string is not reported", 1,
            want_not_in=("pkg/late.py",))

        # 9. This check's own source is not a reference source. The
        #    DECLARED map names every file it exempts, so counting it
        #    would make each declared file read as reachable.
        _write(repo / SELF,
               'DECLARED = {"lib/orphan_plain.py": "a reason"}\n')
        stage(SELF)
        arm("a reference inside this check's own source does not clear "
            "the orphan", 1, want_in=("lib/orphan_plain.py",))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n  {ran - len(fails)} of {ran} arm(s) hold")
    if fails:
        print("  NOT A PASS: the gate did not behave as declared:")
        for f in fails:
            print(f"    {f}")
        return 1
    print("  the gate reports a planted orphan, is not rescued by a digest "
          "inventory naming it, reports an entry point nothing invokes, "
          "clears one that is invoked, and is NOT A PASS on an empty tree.")
    print("  WHAT THIS DOES NOT CHECK: reachability of a FUNCTION. Every "
          "arm here is about a file.")
    return 0


if __name__ == "__main__":
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    if "--selftest" in sys.argv:
        _leave_the_calling_repository()
        raise SystemExit(selftest())
    raise SystemExit(main(ROOT))
