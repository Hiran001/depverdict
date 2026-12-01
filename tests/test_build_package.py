#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The delivery package can be built as well as checked.

`deliver.build` writes the archive a depositor receives: the model, the
reflections, any restraint dictionary, the notes, and a manifest naming
each member with its digest. The command line reaches it through
`--build-package`. A deliverable is returned as one archive rather than
as loose files, so that the set can be tracked on the receiving side.

Arms:
  1. the flag exists on the parser and is declared in the action
     exclusivity table, so that a command combining it with another
     action is refused rather than resolved by dispatch order;
  2. the dispatch passes only argument names the parser defines. A name
     the parser does not define reads as absent through a `getattr`
     default, which would leave the restraint dictionary out of the
     package without a message;
  3. a refusal writes nothing and exits non-zero;
  4. the library call produces an archive carrying a manifest.

Arms 3 and 4 read the released cohort entry 1DUH and print that they
did not run where it is absent.

Not covered: a pass through the full delivery gate on a released entry.
The gate refuses the cohort entry used here, which arm 3 asserts, so
the build arm calls the library directly with `require_geometry=False`.
"""
import ast
import pathlib
import subprocess
import sys
import tempfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_fail = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}" + (f": {detail}" if detail else ""))
        _fail.append(name)


def main():
    cli = (ROOT / "depverdict" / "cli.py").read_text()

    # 1. the flag and the exclusivity row
    check("the parser declares --build-package",
          '"--build-package"' in cli, "flag absent")
    check("and it is in the action exclusivity table",
          '"--build-package": bool(' in cli,
          "an action with no row there beats every action below it")

    # 2. The dispatch uses names the parser defines. Read from the
    #    source, because a name that does not exist is read through a
    #    getattr default and the argument is dropped without a message.
    tree = ast.parse(cli)
    dests = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            for kw in node.keywords:
                if kw.arg == "dest" and isinstance(kw.value, ast.Constant):
                    dests.add(kw.value.value)
            for a in node.args:
                if not isinstance(a, ast.Constant):
                    continue
                v = str(a.value)
                if v.startswith("--"):
                    dests.add(v[2:].replace("-", "_"))
                elif not v.startswith("-"):
                    # A positional is a destination too. `model` is
                    # declared positionally, so it is collected here
                    # beside the `--` flags.
                    dests.add(v.replace("-", "_"))
    block = cli[cli.index('if getattr(a, "build_package"'):]
    block = block[:block.index("if getattr(a, \"check_delivery\"")]
    used = sorted({n.attr for n in ast.walk(ast.parse(block.strip()))
                   if isinstance(n, ast.Attribute)
                   and isinstance(n.value, ast.Name) and n.value.id == "a"})
    unknown = [u for u in used if u not in dests]
    check("every `a.<name>` the dispatch reads is a parser destination",
          not unknown, f"not on the parser: {unknown}")

    model = ROOT / "bench" / "cohort_files" / "1DUH.cif"
    sf = ROOT / "bench" / "cohort_files" / "1DUH-sf.cif"
    if not model.is_file():
        print("  NOTE: the released cohort is absent, so arms 3 and 4 "
              "did not run and establish nothing")
    else:
        with tempfile.TemporaryDirectory() as d:
            out = pathlib.Path(d) / "pkg.zip"
            # 3. A refusal writes nothing.
            r = subprocess.run(
                [sys.executable, "-I", "-m", "depverdict", str(model),
                 "--sf", str(sf), "--build-package", str(out)],
                cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
            check("a refusal exits non-zero", r.returncode != 0,
                  f"exit {r.returncode}")
            check("and writes no archive", not out.exists(),
                  "a package was written despite a refusal")
            check("and says what it refused on",
                  "refusal" in (r.stderr + r.stdout).lower(),
                  (r.stderr or r.stdout)[:160])

            # 4. The build produces an archive with a manifest.
            from depverdict import deliver
            ok = pathlib.Path(d) / "ok.zip"
            deliver.build(model=str(model), out_zip=str(ok),
                          structure_factors=str(sf),
                          require_geometry=False)
            check("the library writes an archive", ok.exists())
            if ok.exists():
                names = zipfile.ZipFile(ok).namelist()
                check("the archive carries a manifest",
                      any("CHECKED_BEFORE_SENDING" in n for n in names),
                      f"members: {names}")
                check("and the model and the reflections",
                      any(n.endswith(".cif") for n in names)
                      and len(names) >= 3, f"members: {names}")

    print()
    if _fail:
        print(f"FAILED: {len(_fail)}")
        for f in _fail:
            print(f"  - {f}")
        return 1
    print("  all build-package controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that a package which passes "
          "the gate is acceptable to the archive. The gate's conditions "
          "are necessary, not sufficient.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
