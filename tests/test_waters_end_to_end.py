#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""End-to-end controls for water triage and pruning, through both transports.

The loop under control is the one a depositor runs: refine to get map
coefficients, judge every ordered water against those maps and its contacts,
then write a copy with the condemned waters gone. REFMAC is used at zero
cycles here, which computes 2mFo-DFc and mFo-DFc without refining a single
coordinate, because what this file controls is the water decision and not a
refinement protocol.

The entry is chosen by tests/pick_refine_fixture.py under the `water_rule`
recorded in tests/refine_fixture.json: the most ordered waters among the
candidates, because the relative EDIAm floor needs at least 20 waters carrying
the metric before it forms a distribution at all.

Where the cohort inputs or REFMAC are absent, the file reports NOT RUN and
returns 3, a status distinct from a failure. Without maps the density criteria
do not apply, so a run without them would exercise the contact path alone.

Run: ./.venv/bin/python -I tests/test_waters_end_to_end.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
# This file's own directory is added for tests/fixture.py. These suites are
# run with -I, which implies -P, so the interpreter does not place the
# script's directory on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import gemmi  # noqa: E402

from depverdict import process_tree  # noqa: E402
from depverdict.ligand import inventory as inv  # noqa: E402
from depverdict.refine import refmac, waters  # noqa: E402

import fixture  # noqa: E402  tests/fixture.py, beside this file
from depverdict.refine.run import (WaterPruneError, review_waters,  # noqa: E402
                                 text as water_text)

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "refine_fixture.json"
RECORD = ROOT / "bench" / "waters_end_to_end.json"


def load_fixture() -> dict:
    """Delegated to tests/fixture.py, which resolves the stored paths."""
    return fixture.load("chosen_for_waters")


# ------------------------------------------------------------------ maps ----

def compute_maps(fx: dict, out: pathlib.Path) -> dict:
    """Zero cycles: map coefficients, with no atom refined."""
    return refmac.run(fx["model"], fx["sf"], str(out), ncyc=0)


def check_maps_are_readable(res: dict) -> str:
    from depverdict.diagnose.density import Maps
    m = Maps(res["hklout"])
    assert m.diff is not None, \
        "the refinement wrote no difference-map coefficients, so no water " \
        "verdict here could rest on negative density"
    return (f"map coefficients read: {'/'.join(m.best_labels)} and "
            f"{'/'.join(m.diff_labels)}, to {m.resolution:.2f} A")


# --------------------------------------------------------------- verdicts ---

def check_density_is_applied(r: dict, fx: dict) -> str:
    assert r["density_applied"] is True, \
        f"maps were supplied and no density was applied: {r.get('density_note')}"
    assert r["n_waters_in_model"] == fx["n_waters"], \
        (f"{r['n_waters_in_model']} waters triaged, the model has "
         f"{fx['n_waters']}")
    assert len(r["verdicts"]) == fx["n_waters"], \
        f"{len(r['verdicts'])} verdicts for {fx['n_waters']} waters"
    with_map = [v for v in r["verdicts"]
                if "map_2fofc_sigma" in v["evidence"]]
    assert len(with_map) == len(r["verdicts"]), \
        (f"{len(with_map)} of {len(r['verdicts'])} waters carry a sampled "
         f"map value, so the lookup did not reach them all")
    return (f"{len(r['verdicts'])} waters judged, every one carrying a "
            f"sampled 2mFo-DFc value")


def check_the_verdicts_are_not_all_one_thing(r: dict) -> str:
    """A triage that returns one verdict for every water has not
    discriminated, and its branches cannot be shown to fire."""
    s = r["summary"]
    kinds = [k for k in ("keep", "review", "remove") if s[k]]
    assert len(kinds) >= 2, \
        (f"every water came back {kinds}, so no branch other than one was "
         f"exercised: {s}")
    assert s["keep"] > 0, "no water was kept, which is deleting, not triage"
    return (f"KEEP {s['keep']}, REVIEW {s['review']}, REMOVE {s['remove']} "
            f"({s['pct_removed']}% removed)")


def check_the_unreached_branch_is_declared(r: dict) -> str:
    """With maps and no validation report the only route to REMOVE is negative
    difference density, so an entry with none returns no REMOVE. The result
    states that route as its coverage, so a count of zero is read against
    it."""
    assert r["remove_reachable_from"] == ["negative difference density"], \
        r["remove_reachable_from"]
    assert "coverage" in r and "REVIEW and not REMOVE" in r["coverage"], \
        f"the limit on REMOVE is not stated: {r.get('coverage')!r}"
    if r["summary"]["remove"] == 0:
        return ("REMOVE fired on nothing, and the output states that its only "
                "route here is negative difference density")
    return (f"REMOVE fired on {r['summary']['remove']} water(s) through "
            f"negative difference density")


def check_the_b_criterion_is_relative_to_this_entry(r: dict) -> str:
    """The B criterion compares each water with the median B of this entry's
    own waters, not with the model mean B, which polymer atoms dominate.
    Measured over 151 entries and 45,548 waters, a bar of 1.8 times the model
    mean flags a median 7.3% of an entry's waters and up to 69.7%, and its hit
    rate follows how well the structure is refined (Spearman -0.856 against
    the model mean B).

    Required here: no verdict carries the absolute reason `high_b`, fewer
    than 25% of this entry's waters are flagged, and every flagged water
    records the ceiling it was compared with."""
    flagged = [v for v in r["verdicts"]
               if "high_b_for_this_structure" in v["reasons"]]
    assert not any("high_b" == x for v in r["verdicts"]
                   for x in v["reasons"]), \
        "the absolute high_b reason is emitted"
    frac = len(flagged) / max(len(r["verdicts"]), 1)
    assert frac < 0.25, \
        (f"the B criterion flags {100 * frac:.1f}% of this entry's waters, "
         f"which is a description of water rather than a flag")
    for v in flagged:
        assert "b_ceiling_this_entry" in v["evidence"], \
            f"{v['chain']}/{v['resnum']} is flagged with no ceiling recorded"
    return (f"the B criterion flags {len(flagged)} of {len(r['verdicts'])} "
            f"waters ({100 * frac:.1f}%), against this entry's own median")


def check_every_non_keep_carries_its_reason(r: dict) -> str:
    for v in r["verdicts"]:
        if v["verdict"] == "KEEP":
            continue
        assert v["reasons"], f"{v['chain']}/{v['resnum']} is {v['verdict']} " \
                             f"with no reason recorded"
        assert v["evidence"], f"{v['chain']}/{v['resnum']} is " \
                              f"{v['verdict']} with no evidence recorded"
        assert v["note"], f"{v['chain']}/{v['resnum']} is {v['verdict']} " \
                          f"with no note for the depositor"
    return "every verdict above KEEP names its reasons, evidence and a note"


def check_no_density_is_not_a_pass(fx: dict) -> str:
    """Declared behaviour on absent evidence. With no maps and no report the
    density criteria are not applied and the result says so: `density_applied`
    is False, `density_note` states it, and `evidence_used` is the model
    geometry alone. A KEEP is then not a statement about the density."""
    r = review_waters(fx["model"])
    assert r["density_applied"] is False, \
        "density was reported as applied with no maps and no report"
    assert "density_note" in r and "No density" in r["density_note"], \
        f"the absence of density is not stated: {r.get('density_note')!r}"
    assert r["evidence_used"] == ["model geometry"], r["evidence_used"]
    return ("with no maps and no report, no verdict rests on density and the "
            "output says so")


# ---------------------------------------------------------------- pruning ---

def check_pruning_writes_a_copy(r: dict, fx: dict) -> str:
    out = pathlib.Path(r["output"])
    assert out.exists() and out.stat().st_size > 0, out
    assert r["waters_removed"] == r["summary"]["remove"], \
        (f"{r['summary']['remove']} condemned, {r['waters_removed']} removed")
    st_in = _read(fx["model"])
    st_out = _read(str(out))
    w_in = _count_waters(st_in)
    w_out = _count_waters(st_out)
    assert w_in - w_out == r["waters_removed"], \
        f"{w_in} -> {w_out} waters, but {r['waters_removed']} were reported"
    d = inv.diff(inv.inventory(st_in), inv.inventory(st_out))
    assert d["preserved"] is True, f"the ligands changed: {d['summary']}"
    return (f"wrote a copy with {w_in} -> {w_out} waters, ligands "
            f"{', '.join(fx['ligand_codes'])} intact")


def check_inputs_unchanged(r: dict) -> str:
    u = r["inputs_unchanged"]
    assert u["intact"] is True, u
    assert isinstance(u["checked"], int) and u["checked"] >= 2, u
    return f"{u['checked']} input(s) verified byte-identical"


def check_a_ligand_loss_in_pruning_refuses(fx: dict, out: pathlib.Path) -> str:
    """Negative control for the ligand guard in `review_waters`. A stand-in
    for `waters.prune` deletes one ligand from the pruned copy, and the
    review is required to raise `WaterPruneError` and to write no file."""
    real = waters.prune

    # The stand-in has the signature and return shape of the real function.
    # It wraps the real one and removes a ligand afterwards, so whatever the
    # real one accepts and returns passes straight through and this control
    # exercises the guard rather than the stand-in.
    def losing(st, verdicts, **kw):
        got = real(st, verdicts, **kw)
        pruned = got[0]
        for chain in pruned[0]:
            for i, res in enumerate(chain):
                if res.het_flag == "H" and not waters._is_water(res.name):
                    del chain[i]
                    return got
        raise AssertionError("no ligand found to remove, so this control "
                             "could not be set up")

    waters.prune = losing
    try:
        review_waters(fx["model"], out_dir=str(out / "must_not_exist"))
    except WaterPruneError as e:
        assert "ligands" in str(e).lower(), str(e)
        assert not any((out / "must_not_exist").glob("*.cif")), \
            "a file was written despite the refusal"
        return f"losing a ligand during pruning refuses and writes nothing"
    finally:
        waters.prune = real
    raise AssertionError("pruning lost a ligand and the result was accepted")


def check_output_beside_an_input_is_refused(fx: dict) -> str:
    beside = str(pathlib.Path(fx["model"]).parent / "water_out")
    try:
        review_waters(fx["model"], out_dir=beside)
    except Exception as e:
        assert not pathlib.Path(beside).exists(), beside
        return f"an output directory inside an input's tree is refused " \
               f"({type(e).__name__})"
    raise AssertionError("writing beside an input was allowed")


# ------------------------------------------------------------- transports ---

def check_cli_can_review_and_prune(fx: dict, maps: str,
                                   out: pathlib.Path) -> str:
    # The subprocess runs under sys.executable, the interpreter that is
    # running this suite and can therefore import the package. The control
    # then depends on no virtualenv path and runs from any copy of the tree.
    cmd = [sys.executable, "-I", "-m", "depverdict.cli",
           fx["model"], "--waters", "--maps", maps, "--prune-waters",
           "--out-dir", str(out)]
    # At the time limit the command and any program it started both end.
    pr = process_tree.run(cmd, timeout=1800, cwd=str(ROOT))
    assert pr.returncode == 0, \
        f"exited {pr.returncode}\n{pr.stdout}\n{pr.stderr}"
    for needed in ("KEEP", "REVIEW", "REMOVE", "wrote ", "polymer residues",
                   "inputs unmodified: True", "WHAT THIS IS NOT"):
        assert needed in pr.stdout, f"{needed!r} missing from:\n{pr.stdout}"
    assert list(out.glob("*_waters_pruned.cif")), \
        f"no pruned model in {out}"
    return "depverdict --waters --prune-waters runs from the command line"


def check_mcp_tool_is_registered() -> str:
    import asyncio
    from depverdict import server as S
    tools = asyncio.run(S.mcp.list_tools())
    names = sorted(t.name for t in tools)
    assert "review_waters" in names, f"not among {names}"
    doc = [t for t in tools if t.name == "review_waters"][0].description or ""
    for needed in ("REVIEW", "R-free", "8,980"):
        assert needed in doc, f"the description does not mention {needed!r}"
    return f"review_waters is registered as 1 of {len(names)} MCP tools"


# ----------------------------------------------------------------- helpers --

def _read(path: str):
    st = gemmi.read_structure(path)
    st.setup_entities()
    return st


def _count_waters(st) -> int:
    return sum(1 for ch in st[0] for r in ch if waters._is_water(r.name))


def main() -> int:
    # The inputs are checked before the tools. Both absences return 3 and
    # neither is a pass, so the order changes no verdict. With the inputs
    # first, the absent-cohort branch is reachable on a machine without
    # CCP4, and tests/test_fixture_portability.py exercises it there too.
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
        print("\n  0 of 0 controls ran. This is NOT a pass: without maps the "
              "density criteria are not applied at all.")
        return 3

    print(f"  fixture  {fx['entry']}, {fx['n_atoms']} atoms, "
          f"{fx['n_waters']} waters, ligands {', '.join(fx['ligand_codes'])}")
    tmp = tempfile.TemporaryDirectory()
    base = pathlib.Path(tmp.name)

    try:
        mres = compute_maps(fx, base / "maps")
    except Exception as e:
        print(f"  FAIL  computing maps raised: {type(e).__name__}: {e}")
        tmp.cleanup()
        return 1
    try:
        rev = review_waters(fx["model"], maps=mres["hklout"],
                            out_dir=str(base / "pruned"))
    except Exception as e:
        print(f"  FAIL  the water review raised: {type(e).__name__}: {e}")
        tmp.cleanup()
        return 1

    cases = [
        ("maps readable", lambda: check_maps_are_readable(mres)),
        ("density applied", lambda: check_density_is_applied(rev, fx)),
        ("verdicts discriminate",
         lambda: check_the_verdicts_are_not_all_one_thing(rev)),
        ("reasons recorded",
         lambda: check_every_non_keep_carries_its_reason(rev)),
        ("unreached branch declared",
         lambda: check_the_unreached_branch_is_declared(rev)),
        ("b criterion is relative",
         lambda: check_the_b_criterion_is_relative_to_this_entry(rev)),
        ("no density is not a pass", lambda: check_no_density_is_not_a_pass(fx)),
        ("pruning writes a copy", lambda: check_pruning_writes_a_copy(rev, fx)),
        ("inputs unchanged", lambda: check_inputs_unchanged(rev)),
        ("ligand loss refuses",
         lambda: check_a_ligand_loss_in_pruning_refuses(fx, base)),
        ("output beside input refused",
         lambda: check_output_beside_an_input_is_refused(fx)),
        ("cli reviews and prunes",
         lambda: check_cli_can_review_and_prune(fx, mres["hklout"],
                                                base / "cli")),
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
        "selection_rule": "tests/refine_fixture.json, water_rule",
        "n_atoms": fx["n_atoms"], "n_waters": fx["n_waters"],
        "maps_from": "refmac5 at 0 cycles, so no atom was refined",
        "evidence_used": rev["evidence_used"],
        "density_applied": rev["density_applied"],
        "summary": rev["summary"],
        "waters_removed": rev.get("waters_removed"),
        "ligands_preserved": rev.get("ligands_preserved"),
        "polymer_residues": rev.get("polymer_residues"),
        "inputs_unchanged": rev["inputs_unchanged"]["intact"],
        "controls_run": len(cases), "controls_failed": failed,
        "what_this_does_not_establish":
            "that any individual verdict is correct. There is no ground truth "
            "for whether a modelled water is real, so what is controlled here "
            "is that the criteria are applied, that the evidence for each "
            "verdict is recorded, that absent evidence is reported as absent "
            "rather than as support, and that pruning changes only waters.",
    }, indent=2) + "\n")
    print(f"  wrote {RECORD}")
    tmp.cleanup()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
