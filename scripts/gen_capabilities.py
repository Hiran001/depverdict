#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Emit CAPABILITIES.md from the live source.

The capability reference is generated rather than typed, so that a
document about what the code does changes when the code does.

Every count is read from the object that defines it: the check registry,
the policy's operation table and branch ids, the `add_argument` calls of
the command-line parser and the public functions of the server module.
The coverage figures are read from `bench/mutation_coverage.json`.

Prose that cannot be derived is curated in `docs/capability_prose.json`,
keyed by capability name. A name with no curated entry falls back to the
first sentence of the check's docstring, or of the description the
policy holds for an operation or a branch. If the curated file is absent
or cannot be parsed, every name takes that fallback.

The fixed text written here names no construct, protein, collaborator or
project, and refers to the benchmark only as released PDB entries.

Run without arguments to write CAPABILITIES.md. `--check` compares the
committed file with a fresh render and writes nothing: exit 0 current,
1 different, 2 the file does not exist.
"""
import ast
import importlib
import inspect
import json
import pathlib
import sys

# The repository root is found from this file's location, so the
# generator runs in any clone and the source names no machine.
_HERE = pathlib.Path(__file__).resolve()
REPO = next((d for d in (_HERE.parent, *_HERE.parents)
             if (d / "depverdict").is_dir()), _HERE.parent.parent)
sys.path.insert(0, str(REPO))

import depverdict.run                                           # noqa: E402,F401
from depverdict.checks import registry as R                     # noqa: E402
from depverdict.orchestrate import catalogue as C               # noqa: E402
from depverdict.orchestrate import driver as D                  # noqa: E402
from depverdict.orchestrate import policy as P                  # noqa: E402

OUT = REPO / "CAPABILITIES.md"


#: Curated prose, keyed by capability name. Counts, names and structure
#: are generated from the live source. Prose cannot be derived, so it is
#: curated and merged here. An entry whose name is not in the code is
#: not rendered, and a name with no entry falls back to the function's
#: own docstring.
PROSE_PATH = REPO / "docs" / "capability_prose.json"


def prose():
    if not PROSE_PATH.is_file():
        return {}
    try:
        return json.loads(PROSE_PATH.read_text())
    except Exception:                                         # noqa: BLE001
        return {}


P_ = prose()


def says(name, field, fallback=""):
    """The curated sentence for a capability, or the fallback."""
    rec = P_.get(name) or {}
    v = str(rec.get(field) or "").strip()
    return v or fallback


def _budget_figures():
    """The loop's two budget figures, read from the module that applies them."""
    from depverdict.refine import cycle as _cycle
    return (f" The shipped default is `{_cycle.MAX_CYCLES}` cycles that "
            f"write a model that is kept, a write rolled back not counting, "
            f"and no run executes more than "
            f"`{_cycle.CYCLE_CEILING_FACTOR}` times its budget in cycles of "
            f"any kind.")


def _r_free_bar_figures():
    """The bar on R-free against the run's input, its default and its
    ceiling, read from the module that applies them."""
    from depverdict.refine import cycle as _cycle
    return (f" The shipped default is "
            f"`{_cycle.R_FREE_AGAINST_INPUT_MAX_RISE:.4f}`, and a value from "
            f"`0` to `{_cycle.r_free_max_rise_ceiling():.4f}`, the "
            f"tolerance within which the program's own comparison of two "
            f"archive reports treats an R-free change as noise, is "
            f"accepted.")


#: A sentence appended to a command-line option's row, built from the code
#: that defines the figures it states, so the row changes when they do.
FLAG_FIGURES = {"--max-cycles": _budget_figures,
                "--r-free-max-rise": _r_free_bar_figures}


def first_sentence(text, limit=240):
    if not text:
        return ""
    t = " ".join(str(text).split())
    for end in (". ", ".\n"):
        if end in t:
            t = t.split(end)[0] + "."
            break
    return t[:limit]


def check_rows():
    rows = []
    for name, fn, requires in R._REGISTRY:
        doc = inspect.getdoc(fn) or ""
        rows.append({"name": name,
                     "family": name.split(".")[0],
                     "needs": ", ".join(requires) or "nothing",
                     "does": says(name, "does", first_sentence(doc)),
                     "outcomes": says(name, "outcomes"),
                     "limits": says(name, "limits")})
    rows.sort(key=lambda r: r["name"])
    return rows


def operation_rows():
    rows = []
    for op in P.OPERATIONS:
        rows.append({"name": op.name,
                     "callable": f"{op.module}.{op.func}",
                     "writes": "yes" if op.writes_coordinates else "no",
                     "claims": op.claims,
                     "route": op.route or "",
                     "sf_is": getattr(op, "sf_is", ""),
                     "does": says(op.name, "does",
                                  first_sentence(op.what_it_does, 300)),
                     "refuses": says(op.name, "refuses"),
                     "limits": says(op.name, "limits"),
                     "thresholds": says(op.name, "thresholds")})
    rows.sort(key=lambda r: r["name"])
    return rows


def branch_rows():
    rows = []
    for bid in P.declared_branch_ids():
        b = P.BRANCHES.get(bid) if hasattr(P, "BRANCHES") else None
        rows.append({"id": bid,
                     "scope": getattr(b, "scope", "") if b else "",
                     "order": getattr(b, "order", "") if b else "",
                     "question": says(bid, "does", first_sentence(
                         getattr(b, "question", "") if b else "", 300)),
                     "fires_when": says(bid, "fires_when"),
                     "outcomes": says(bid, "outcomes")})
    rows.sort(key=lambda r: (str(r["scope"]), str(r["order"]), r["id"]))
    return rows


def severity_rows():
    order = getattr(R, "_ORDER", {})
    return [{"name": k, "rank": v} for k, v in
            sorted(order.items(), key=lambda kv: kv[1])]


def transport_rows():
    """The two surfaces, read from the parser and the server module.

    The reference lists what can be run as well as what the package
    contains. The flags are read from the `add_argument` calls in
    `depverdict/cli.py`, and the tools are the documented public
    functions defined in the server module.
    """
    import argparse

    from depverdict import cli as _cli
    from depverdict import server as _srv

    flags = []
    src = (REPO / "depverdict" / "cli.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        name = None
        for a in node.args:
            if isinstance(a, ast.Constant) and str(a.value).startswith("--"):
                name = str(a.value)
                break
        if name is None:
            continue
        helptext = ""
        for kw in node.keywords:
            if kw.arg == "help":
                if isinstance(kw.value, ast.Constant):
                    helptext = str(kw.value.value)
                elif isinstance(kw.value, ast.JoinedStr):
                    helptext = "".join(
                        str(v.value) for v in kw.value.values
                        if isinstance(v, ast.Constant))
                elif isinstance(kw.value, ast.BinOp):
                    helptext = " ".join(
                        str(v.value) for v in ast.walk(kw.value)
                        if isinstance(v, ast.Constant)
                        and isinstance(v.value, str))
        # A curated `row` for the exact option name replaces the first
        # sentence of its help, for an option whose help text is not a
        # complete description of what it sets.
        does = says(name, "row", first_sentence(helptext, 200))
        extra = FLAG_FIGURES.get(name)
        flags.append({"name": name,
                      "does": does + (extra() if extra else "")})
    flags.sort(key=lambda r: r["name"])

    tools = []
    for n in sorted(dir(_srv)):
        if n.startswith("_"):
            continue
        fn = getattr(_srv, n)
        if not callable(fn) or not inspect.isfunction(fn):
            continue
        if inspect.getmodule(fn) is not _srv:
            continue
        doc = inspect.getdoc(fn) or ""
        if not doc:
            continue
        tools.append({"name": n, "does": first_sentence(doc, 200)})
    return flags, tools


def coverage():
    p = REPO / "bench" / "mutation_coverage.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text())
    return {"killed": len(d.get("killed") or []),
            "survived": sorted(d.get("survived") or [])}


def main(argv=None):
    """Render the reference, or verify the file against it.

    `--check` renders and compares without writing, so a stale
    committed copy fails the check instead of being rewritten by it.
    """
    import sys as _s
    check_only = "--check" in (argv if argv is not None else _s.argv[1:])
    checks = check_rows()
    ops = operation_rows()
    branches = branch_rows()
    sev = severity_rows()
    cov = coverage()
    fams = sorted({c["family"] for c in checks})

    L = []
    w = L.append
    w("# What DepVerdict does")
    w("")
    w("**This file is generated from the source by "
      "`scripts/gen_capabilities.py`. Do not edit it.** The counts "
      "below are read from the check registry, the policy's own "
      "tables, the command-line parser and the server module. The "
      "coverage figures are read from `bench/mutation_coverage.json`.")
    w("")
    w("DepVerdict reads a crystallographic deposition before it is sent "
      "to the wwPDB, reports what would stop it or is wrong, and where "
      "the evidence supports a correction can apply one and judge the "
      "result. It never edits an input: every write goes to a new "
      "file, and every input is digested before a run and compared "
      "after.")
    w("")
    w("| | |")
    w("|---|---|")
    w(f"| checks | **{len(checks)}** over **{len(fams)}** families |")
    w(f"| families | {', '.join(fams)} |")
    # The operation count is split by whether an operation writes
    # coordinates, so the table states how many operations can change a
    # model and how many only measure or propose. `ops` is a list of
    # dicts from operation_rows(), keyed "writes" with the values "yes"
    # and "no", and the assertion below fails if that key changes.
    # The counts in the table are in different units, and the paragraph
    # written next states that no sum of them is meaningful.
    w("")
    w("The counts in this table are in different units: "
      "registered checks, policy rows and decision "
      "branches. No sum of them is meaningful, and one "
      "capability can appear in more than one of them.")
    w("")
    _wr = [r for r in ops if r.get("writes") == "yes"]
    assert _wr, ("no operation reports writes==yes; operation_rows() "
                 "has changed its key and this count is void")
    w(f"| operations in the policy table | **{len(ops)}** |")
    w(f"| of those, operations that write coordinates | **{len(_wr)}** |")
    w(f"| of those, read-only operations that measure or propose | **{len(ops) - len(_wr)}** |")
    w(f"| decision branches | **{len(branches)}** |")
    if cov:
        w(f"| checks constrained by a control that fails when the check "
          f"is disabled | **{cov['killed']}** of "
          f"**{cov['killed'] + len(cov['survived'])}** |")
    w("")

    w("## Severity, and what each level means for a depositor")
    w("")
    w("| severity | rank | meaning |")
    w("|---|---|---|")
    MEAN = {
        "BLOCKER": "the deposition system will reject the file, or the "
                   "science is wrong",
        "REQUIRED": "a mandatory annotation is absent; the file itself "
                    "is valid",
        "UPSTREAM": "about the model or the data, so the remedy is not "
                    "an edit to the file",
        "WARNING": "likely a problem, or an inconsistency worth "
                   "explaining",
        "UNCHECKED": "a statement about coverage: nothing was "
                     "established either way",
        "INFO": "worth a glance, and the level at which a check states "
                "what it measured",
    }
    for s in sev:
        w(f"| `{s['name']}` | {s['rank']} | {MEAN.get(s['name'], '')} |")
    w("")
    w("**`UPSTREAM` does not enter the file verdict.** A result "
      "carrying only upstream findings is READY and exits `0`, and "
      "reports separately that it points upstream. That is deliberate: "
      "the finding is about the experiment, not the file.")
    w("")

    w("## The checks")
    w("")
    for fam in fams:
        rows = [c for c in checks if c["family"] == fam]
        w(f"### `{fam}` ({len(rows)})")
        w("")
        w("| check | needs | what it measures |")
        w("|---|---|---|")
        for c in rows:
            w(f"| `{c['name']}` | {c['needs']} | {c['does']} |")
        w("")
        stated = [c for c in rows if c["limits"]]
        if stated:
            w("What these do not establish:")
            w("")
            for c in stated:
                w(f"- **`{c['name']}`**: {c['limits']}")
        w("")
    w("A check whose declared input is absent is reported `UNCHECKED` "
      "and named in the coverage line. It is never read as a pass.")
    w("")

    w("## The operations")
    w("")
    w("| operation | writes coordinates | claims | route | `sf` carries |")
    w("|---|---|---|---|---|")
    for o in ops:
        w(f"| `{o['name']}` | {o['writes']} | {o['claims']} | "
          f"{o['route']} | {o['sf_is']} |")
    w("")
    for o in ops:
        if not o["does"]:
            continue
        w(f"**`{o['name']}`** (`{o['callable']}`)")
        w("")
        w(f"{o['does']}")
        if o["thresholds"]:
            w("")
            w(f"- bars: {o['thresholds']}")
        if o["refuses"]:
            w("")
            w(f"- refuses: {o['refuses']}")
        if o["limits"]:
            w("")
            w(f"- does not establish: {o['limits']}")
        w("")

    w("## The decision branches")
    w("")
    w("Each branch asks one question of the state record and returns a "
      "recommendation, a no-operation with its reason, or a statement "
      "that it does not apply. A branch that fires names the "
      "measurement it fired on.")
    w("")
    w("| branch | scope | the question it asks |")
    w("|---|---|---|")
    for b in branches:
        w(f"| `{b['id']}` | {b['scope']} | {b['question']} |")
    w("")
    detailed = [b for b in branches if b["fires_when"] or b["outcomes"]]
    if detailed:
        w("### When each fires, and what it then returns")
        w("")
        for b in detailed:
            w(f"**`{b['id']}`**")
            w("")
            if b["fires_when"]:
                w(f"- fires when: {b['fires_when']}")
            if b["outcomes"]:
                w(f"- returns: {b['outcomes']}")
            w("")

    if cov:
        w("## What is not constrained by a control")
        w("")
        w(f"`{cov['killed']}` of `{cov['killed'] + len(cov['survived'])}` "
          f"checks are constrained by a control that fails when the "
          f"check is disabled. These are not:")
        w("")
        for s in cov["survived"]:
            w(f"- `{s}`")
        w("")
        w("**That figure can err in both directions.** A control that "
          "notices a check was deleted does not show the check computes "
          "the right thing. The figure overcounts where a suite exits "
          "with a failure for a reason unrelated to the mutation, which "
          "is recorded as a kill. It undercounts where a suite cannot see "
          "the mutation: a suite whose assertions run in a child "
          "interpreter that imports the installed package rather than the "
          "mutated copy, or a suite that reports a failing assertion as "
          "not run. Exit statuses 2 and 3 from a script suite, and 2 to 5 "
          "from a pytest suite, are recorded as could-not-run and never "
          "as a kill.")
        w("")

    flags, tools = transport_rows()
    w("## How it is run")
    w("")
    w(f"Two surfaces, **{len(flags)}** command-line options and "
      f"**{len(tools)}** tools over the Model Context Protocol. A "
      f"capability on one and not the other is declared as such, with "
      f"its reason, and a control compares the two.")
    w("")
    w("### Command line")
    w("")
    w("| option | what it does |")
    w("|---|---|")
    for f in flags:
        w(f"| `{f['name']}` | {f['does']} |")
    w("")
    w("Only one action runs per invocation. An action given alongside "
      "another is refused rather than silently losing to whichever "
      "appears first in the source.")
    w("")
    w("### Model Context Protocol")
    w("")
    w("| tool | what it does |")
    w("|---|---|")
    for t in tools:
        w(f"| `{t['name']}` | {t['does']} |")
    w("")
    w("## Scope of this reference")
    w("")
    w("- It states what each check measures and what it needs, not "
      "whether the check is correct.")
    w("- It does not assess whether a recommendation would improve a "
      "structure.")
    w("- The `UNCHECKED` and `UPSTREAM` arms are covered only by their "
      "definitions above.")
    w("")
    w("The benchmark referred to throughout is a set of released PDB "
      "entries, which are public and are named by their accessions in "
      "`bench/` so that any figure derived from them can be "
      "reproduced.")
    w("")

    rendered = "\n".join(L) + "\n"

    if check_only:
        # The committed file is compared with a fresh render and nothing
        # is written, so a stale copy is reported rather than replaced.
        if not OUT.is_file():
            print(f"NOT A PASS: {OUT} does not exist, so nothing was "
                  f"compared. Run this script without --check to "
                  f"create it.")
            return 2
        on_disk = OUT.read_text()
        if on_disk == rendered:
            print(f"  {OUT.name} is current: {len(L)} lines render "
                  f"byte-identical to the file")
            return 0
        a, b = on_disk.splitlines(), rendered.splitlines()
        for i in range(max(len(a), len(b))):
            x = a[i] if i < len(a) else "<end of file>"
            y = b[i] if i < len(b) else "<end of render>"
            if x != y:
                print(f"FAIL: {OUT.name} differs from its source at "
                      f"line {i + 1}.")
                print(f"  on disk : {x[:110]}")
                print(f"  rendered: {y[:110]}")
                break
        print(f"  {len(a)} lines on disk against {len(b)} rendered. "
              f"Run scripts/gen_capabilities.py to regenerate.")
        return 1

    OUT.write_text(rendered)
    print(f"  wrote {OUT.name}: {len(L)} lines")
    print(f"    checks {len(checks)} over {len(fams)} families, "
          f"operations {len(ops)}, branches {len(branches)}")
    if cov:
        print(f"    coverage {cov['killed']} killed, "
              f"{len(cov['survived'])} survived")
    return 0


if __name__ == "__main__":
    sys.exit(main())
