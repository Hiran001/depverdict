#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""End-to-end controls for the refinement path, through both transports.

What is controlled here is the path a user takes: the command line, the
function, and the presence of the MCP tool, running one real refinement of a
deposited entry against its own deposited structure factors. The synthetic
controls in test_ligands.py cover the inventory diff's logic. This file covers
whether refinement runs and whether its guarantees hold on a real structure.

The entry is chosen by tests/pick_refine_fixture.py, whose selection rule is
stated in its docstring and in tests/refine_fixture.json. No quantity
describing a fit enters that rule.

Without REFMAC, or without the fixture's files, the file reports NOT RUN and
returns status 3. A failed control returns 1. A refinement control that
cannot reach a refinement program establishes nothing and is not a pass.
Requires CCP4: the path has no mode that runs without it.

Run: ./.venv/bin/python -I tests/test_refine_end_to_end.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
# And this file's own directory, for tests/fixture.py. These suites are run
# with -I, which implies -P, so the script's directory is not placed on the
# path as an ordinary invocation would place it.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import gemmi  # noqa: E402

from depverdict.ligand import inventory as inv  # noqa: E402
from depverdict.wording import R_FACTOR_LIMITS  # noqa: E402
from depverdict import process_tree  # noqa: E402
from depverdict.refine import refmac  # noqa: E402

import fixture  # noqa: E402  tests/fixture.py, beside this file

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "refine_fixture.json"
RECORD = ROOT / "bench" / "refine_end_to_end.json"
NCYC = 3          # enough for the R-factors to move; the control is not a
                  # refinement protocol and makes no claim about convergence.


def load_fixture() -> dict:
    """Delegated to tests/fixture.py, which resolves the stored paths.

    The fixture records them relative to the project root, so resolving is
    not optional and doing it here as well would be a second copy of the
    same logic.
    """
    return fixture.load("chosen")


# --------------------------------------------------------------- the run ----

def refine_once(fx: dict, out: pathlib.Path) -> dict:
    """One real refinement. Every later control reads this result."""
    return refmac.run(fx["model"], fx["sf"], str(out), ncyc=NCYC)


def check_outputs_exist(res: dict) -> str:
    for key in ("xyzout", "hklout", "log"):
        p = pathlib.Path(res[key])
        assert p.exists() and p.stat().st_size > 0, \
            f"{key} is missing or empty: {p}"
    model = gemmi.read_structure(res["xyzout"])
    assert len(model) >= 1 and sum(1 for ch in model[0] for _ in ch) > 0, \
        "the refined model carries no residues"
    return (f"the run wrote a model, an MTZ and a log; the model reads back "
            f"with {sum(1 for ch in model[0] for r in ch for _ in r)} atoms")


def check_columns_were_detected(res: dict) -> str:
    cols = res["columns"]
    for role in ("FP", "SIGFP"):
        assert role in cols, f"{role} was not identified: {cols}"
    return (f"columns detected rather than assumed: "
            + ", ".join(f"{k}={cols[k]}" for k in ("FP", "SIGFP", "FREE")
                        if k in cols))


def check_mmcif_reflections_were_converted(res: dict) -> str:
    """The archive's structure-factor mmCIF is the commoner file a depositor
    holds, and REFMAC reads MTZ. The conversion must happen, be recorded, and
    land inside the output directory."""
    assert res["converted_from_mmcif"] is True, \
        "the fixture's reflections are mmCIF and no conversion was recorded"
    used = pathlib.Path(res["reflections_used"])
    assert used.exists() and used.suffix == ".mtz", used
    assert used.parent == pathlib.Path(res["xyzout"]).parent, \
        f"the converted MTZ was written outside the output directory: {used}"
    return f"structure-factor mmCIF converted to {used.name} inside out_dir"


def check_r_factors_are_real_numbers(res: dict) -> str:
    """The central postcondition. Four values, at two time points, all
    finite. A parse that reports R and R-free at one time point as both
    initial and final gives a delta of exactly zero, so the summary's final
    R-free is compared with the last row of the per-cycle table."""
    for k in ("r_initial", "r_final", "rfree_initial", "rfree_final"):
        assert k in res, f"{k} was not parsed from the log"
        v = res[k]
        assert isinstance(v, float) and not math.isnan(v) and 0.0 < v < 1.0, \
            f"{k} is {v!r}, which is not an R-factor"
    assert res["rfree_final"] >= res["r_final"], \
        (f"R-free {res['rfree_final']} is below R {res['r_final']}, which "
         f"means the two were read from the wrong places")
    assert "parse_warning" not in res, res["parse_warning"]
    cyc = res.get("cycles") or []
    assert cyc, "no per-cycle table was read, so the summary has no cross-check"
    assert abs(cyc[-1]["rfree"] - res["rfree_final"]) <= 5e-4, \
        (f"the last cycle's R-free {cyc[-1]['rfree']} disagrees with the "
         f"summary's {res['rfree_final']}")
    return (f"R {res['r_initial']:.4f}->{res['r_final']:.4f}, "
            f"R-free {res['rfree_initial']:.4f}->{res['rfree_final']:.4f}, "
            f"agreeing with the last of {len(cyc)} cycle rows")


def check_inputs_unchanged(res: dict, fx: dict) -> str:
    u = res["inputs_unchanged"]
    assert u.get("intact") is True, f"an input changed during the run: {u}"
    n = u.get("checked")
    assert isinstance(n, int) and n >= 2, \
        (f"{n} input(s) were digested; the model and the reflections are two, "
         f"so a count below that means an input was never registered")
    assert u.get("changed") == [], u["changed"]
    return f"{n} input(s) verified byte-identical after the run"


def check_ligands_preserved(res: dict, fx: dict) -> str:
    lig = res["ligands"]
    assert lig.get("preserved") is True, \
        f"the ligand guard did not pass: {lig.get('summary') or lig.get('why')}"
    return (f"ligands {', '.join(fx['ligand_codes'])} preserved: "
            f"{lig['summary']}")


# ------------------------------------------------------- negative controls ---

def check_output_beside_an_input_is_refused(fx: dict) -> str:
    """An output directory inside the tree that holds an input is refused
    before the directory is created, so a refinement cannot write beside the
    data."""
    beside = str(pathlib.Path(fx["model"]).parent / "refine_out")
    try:
        refmac.run(fx["model"], fx["sf"], beside, ncyc=1)
    except Exception as e:
        assert not pathlib.Path(beside).exists(), \
            f"the directory was created before the refusal: {beside}"
        return (f"an output directory inside an input's tree is refused "
                f"({type(e).__name__})")
    raise AssertionError("writing beside an input was allowed")


def check_the_guard_fires_on_real_refined_coordinates(res: dict) -> str:
    """The ligand guard, exercised against the actual output of the run rather
    than against a synthetic inventory: remove one ligand instance from the
    refined model and confirm the diff refuses it."""
    before = inv.inventory(_read(res["xyzout"]))
    assert before, "the refined model has no ligand instances to remove"
    after = before[1:]
    d = inv.diff(before, after)
    assert d["preserved"] is False, \
        "removing a ligand from the refined model was reported as preserved"
    lost = [i["key"] for i in d["instances_lost"]]
    assert lost == [before[0].key], (lost, before[0].key)
    return (f"the guard refuses a real refined model with {lost[0]} removed, "
            f"and names it")


def _read(path: str):
    st = gemmi.read_structure(path)
    st.setup_entities()
    return st


# ------------------------------------------------------------- transports ---

def check_cli_can_refine(fx: dict, out: pathlib.Path) -> str:
    """The command-line path: the installed program, run as a user types it."""
    # sys.executable, not a hardcoded virtualenv path. The interpreter
    # running this suite is the one that can import the package. A literal
    # ".venv/bin/python" ties the control to one checkout and makes it fail
    # from any other interpreter or any copy of the tree, for a reason
    # unrelated to the CLI.
    cmd = [sys.executable, "-I", "-m", "depverdict.cli",
           fx["model"], "--sf", fx["sf"], "--refine",
           "--out-dir", str(out), "--ncyc", "1"]
    # At the time limit the command and the REFMAC it started both end.
    pr = process_tree.run(cmd, timeout=3600, cwd=str(ROOT))
    assert pr.returncode == 0, \
        f"depverdict --refine exited {pr.returncode}\n{pr.stdout}\n{pr.stderr}"
    o = pr.stdout
    for needed in ("R-free", "before", "after", "inputs unmodified: ",
                   "columns detected"):
        assert needed in o, f"{needed!r} is not in the output:\n{o}"
    assert "WHAT THESE NUMBERS ARE NOT" in o, \
        "the output does not state what the R-factors do not establish"
    return "depverdict --refine runs from the command line and reports both"


def check_mcp_tool_is_registered() -> str:
    """The claim "available through the MCP server" is checkable without
    starting one: the tool must be registered under a name a client sees."""
    import asyncio
    from depverdict import server as S
    tools = asyncio.run(S.mcp.list_tools())
    names = sorted(t.name for t in tools)
    assert "refine" in names, f"no refine tool among {names}"
    doc = [t for t in tools if t.name == "refine"][0].description or ""
    for needed in ("R-free", "out_dir", "byte-identical"):
        assert needed in doc, \
            f"the tool's description does not mention {needed!r}"
    return f"refine is registered as 1 of {len(names)} MCP tools"


# ------------------------------------------------------------------- main ---

def main() -> int:
    # Inputs are checked before tools. Both absences return 3 and neither
    # is a pass, so the order changes no verdict. The order keeps the
    # absent-cohort branch reachable on a machine with no CCP4, where a
    # tool check placed first would return before reaching it.
    fx = load_fixture()
    absent = fixture.missing_inputs(fx)
    if absent:
        for line in fixture.not_run_lines(fx, absent):
            print(line)
        return 3

    try:
        refmac.find_refmac()
    except refmac.RefmacNotFound as e:
        print(f"  NOT RUN  {e}")
        print("\n  0 of 0 controls ran. This is NOT a pass: the refinement "
              "path was not exercised.")
        return 3

    print(f"  fixture  {fx['entry']}, {fx['n_atoms']} atoms, "
          f"ligands {', '.join(fx['ligand_codes'])}")
    tmp = tempfile.TemporaryDirectory()
    out = pathlib.Path(tmp.name) / "refined"
    cli_out = pathlib.Path(tmp.name) / "cli"

    try:
        res = refine_once(fx, out)
    except Exception as e:
        print(f"  FAIL  the refinement itself raised: {type(e).__name__}: {e}")
        tmp.cleanup()
        return 1

    cases = [
        ("outputs exist", lambda: check_outputs_exist(res)),
        ("columns detected", lambda: check_columns_were_detected(res)),
        ("mmcif converted", lambda: check_mmcif_reflections_were_converted(res)),
        ("r-factors parsed", lambda: check_r_factors_are_real_numbers(res)),
        ("inputs unchanged", lambda: check_inputs_unchanged(res, fx)),
        ("ligands preserved", lambda: check_ligands_preserved(res, fx)),
        ("output beside input refused",
         lambda: check_output_beside_an_input_is_refused(fx)),
        ("guard fires on real output",
         lambda: check_the_guard_fires_on_real_refined_coordinates(res)),
        ("cli refines", lambda: check_cli_can_refine(fx, cli_out)),
        ("mcp tool registered", check_mcp_tool_is_registered),
    ]
    failed = 0
    for name, fn in cases:
        try:
            print(f"  ok    {fn()}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {name}: {e}")
        except Exception as e:
            failed += 1
            print(f"  ERROR {name}: {type(e).__name__}: {e}")

    print(f"\n  {len(cases) - failed} of {len(cases)} controls pass")

    RECORD.write_text(json.dumps({
        "entry": fx["entry"],
        "selection_rule": "tests/refine_fixture.json",
        "ncyc": NCYC,
        "keywords": res["keywords"],
        "keywords_are": res["keywords_are"],
        "refmac": res["refmac"],
        "ran_via": res["ran_via"],
        "columns": res["columns"],
        "converted_from_mmcif": res["converted_from_mmcif"],
        "r_initial": res.get("r_initial"), "r_final": res.get("r_final"),
        "rfree_initial": res.get("rfree_initial"),
        "rfree_final": res.get("rfree_final"),
        "delta_r": res.get("delta_r"), "delta_rfree": res.get("delta_rfree"),
        "n_cycles_in_log": len(res.get("cycles") or []),
        "ligands": {k: res["ligands"].get(k)
                    for k in ("preserved", "summary", "n_instances_after",
                              "n_heavy_atoms_after")},
        "inputs_unchanged": res["inputs_unchanged"].get("intact"),
        "controls_run": len(cases),
        "controls_failed": failed,
        # The shared wording from depverdict/wording.py, not a local copy.
        # R-work is the fitted objective, so added parameters can lower
        # it whatever the truth of the model. R-free is computed on
        # reflections withheld from the fit, so it can move either way.
        # With one definition, the artefact and the served guidance
        # state the same limits.
        "what_this_does_not_establish":
            "that this refinement improved the model. " + R_FACTOR_LIMITS
            + " Three cycles is not a refinement protocol. The controls "
              "establish that the path runs, that its numbers are read "
              "from the log at two time points, and that its guarantees "
              "about inputs and ligands hold on a deposited structure.",
    }, indent=2) + "\n")
    print(f"  wrote {RECORD}")
    tmp.cleanup()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
