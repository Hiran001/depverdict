#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every source file parses on the oldest Python this package declares.

A replacement field spanning a newline inside an f-string is PEP 701, new
in Python 3.12. `pyproject.toml` declares a lower floor than that. A file
using the construct raises a SyntaxError at import or collection on the
floor interpreter, which stops every test collected after it and reads as
a broken installation.

The floor is read from `pyproject.toml` rather than written here, so
raising or lowering the declared support changes what this checks.

Run: ./.venv/bin/python -I tests/test_python_floor.py
"""
from __future__ import annotations

import ast
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]


def declared_floor() -> tuple:
    t = (ROOT / "pyproject.toml").read_text()
    m = re.search(r'requires-python\s*=\s*"[^0-9]*(\d+)\.(\d+)', t)
    if not m:
        raise SystemExit("pyproject.toml declares no requires-python, so "
                         "there is no floor to check against. NOT A PASS.")
    return int(m.group(1)), int(m.group(2))


def multiline_fields(path: pathlib.Path, floor=None) -> list:
    """The f-string replacement fields in this file that span a newline.

    A file that does not parse on the running interpreter is reported by
    its syntax error instead. `floor` is accepted and not used.

    Scope. PEP 701 relaxed several f-string rules at once and this finds
    one of them. A nested f-string reusing the outer quote is another, and
    it is not detected here.

    `ast.parse(..., feature_version=(3, 11))` is not a general check: run
    on a newer interpreter it flags neither construct, because
    `feature_version` does not re-restrict the f-string tokenizer. A newer
    interpreter cannot read a file as the floor would, so the authoritative
    check is the CI job that runs the floor interpreter itself. This
    function is a local early warning for one construct.
    """
    src = path.read_text(errors="replace")
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [f"line {exc.lineno}: {exc.msg}"]
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.JoinedStr):
            for v in n.values:
                if isinstance(v, ast.FormattedValue):
                    seg = ast.get_source_segment(src, v.value)
                    if seg and "\n" in seg:
                        out.append(f"line {v.lineno}")
    return out


def ci_matrix() -> list:
    """The Python versions the workflows run, read from the workflow files."""
    import re as _re
    out = []
    wf = ROOT / ".github" / "workflows"
    for q in sorted(wf.glob("*.yml")) if wf.is_dir() else []:
        for m in _re.finditer(r"python-version:\s*\$\{\{\s*matrix\.python",
                              q.read_text()):
            pass
        for m in _re.finditer(r"(?m)^\s*python:\s*\[([^\]]*)\]",
                              q.read_text()):
            out += [v.strip().strip('"\'') for v in m.group(1).split(",")
                    if v.strip()]
        for m in _re.finditer(r'(?m)^\s*python-version:\s*"([0-9.]+)"',
                              q.read_text()):
            out.append(m.group(1))
    return sorted(set(out))


def main() -> int:
    floor = declared_floor()
    # The declared floor is compared with every other place that states
    # it, and then with the lowest version the workflows run. A floor
    # stated differently in two files gives a reader two answers, and a
    # floor no workflow runs is declared without being tested.
    stated = {}
    for rel, pat in (("README.md", r"Requires Python (\d+)\.(\d+) or later"),
                     ("depverdict/setup_cmd.py", r"v >= \((\d+), (\d+)\)")):
        q = ROOT / rel
        if not q.exists():
            continue
        hits = {(int(a), int(b))
                for a, b in re.findall(pat, q.read_text())}
        if hits:
            stated[rel] = sorted(hits)
    disagree = {k: v for k, v in stated.items() if v != [floor]}
    if disagree:
        print(f"  FAIL  these state a floor other than "
              f"{floor[0]}.{floor[1]}: {disagree}")
        print("NOT A PASS: the package declares one floor and states "
              "another.")
        return 1
    print(f"  ok    {len(stated)} other place(s) state the same floor: "
          f"{sorted(stated)}")

    matrix = ci_matrix()
    if matrix:
        lowest = min(tuple(int(x) for x in v.split(".")) for v in matrix)
        if lowest != floor:
            print(f"  FAIL  the declared floor {floor[0]}.{floor[1]} is not "
                  f"the lowest version CI runs, which is "
                  f"{lowest[0]}.{lowest[1]} over {matrix}")
            print("NOT A PASS: the floor is a claim and no workflow tests "
                  "it.")
            return 1
        print(f"  ok    the declared floor {floor[0]}.{floor[1]} is the "
              f"lowest version CI runs, over {matrix}")
    else:
        print("  note  no workflow declares a Python matrix, so the floor "
              "is not tested anywhere this control can see")
    files = sorted(set(list((ROOT / "depverdict").rglob("*.py"))
                       + list((ROOT / "tests").rglob("*.py"))
                       + list((ROOT / "bench").rglob("*.py"))))
    if not files:
        print("no source file was found. NOT A PASS: nothing was checked.")
        return 2
    bad = {}
    for f in files:
        hits = multiline_fields(f, floor)
        if hits:
            bad[str(f.relative_to(ROOT))] = hits
    print(f"  declared floor: Python {floor[0]}.{floor[1]}")
    print(f"  {len(files)} source file(s) examined")
    if floor >= (3, 12):
        print("  the floor is 3.12 or later, so a multi-line replacement "
              "field is allowed and this check is SILENT.")
        return 0
    if bad:
        print(f"\nFAILED, {len(bad)} file(s) use syntax newer than the "
              f"declared floor:")
        for f, hits in bad.items():
            print(f"  {f}: {', '.join(hits)}")
        print("  A replacement field spanning a newline is Python 3.12 "
              "(PEP 701). Compute the expression into a variable first.")
        return 1
    print("  no file uses a replacement field spanning a newline.")
    print("  WHAT THIS DOES NOT CHECK: every other syntax or library "
          "feature newer than the floor. It checks one construct, a "
          "replacement field spanning a newline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
