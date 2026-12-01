# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A supplied restraint dictionary reaches the measurement, not only the edit.

A component the monomer library does not define stops the refinement
program before it computes anything. The state record's recalculation
is a refinement run, at zero cycles, and it is what every cycle of the
loop is judged on: without the dictionary a model carrying a novel
ligand has no recalculated R, no R-free and no map coefficients.

The dictionary accepted by the command line and by the loop is therefore
passed to the three calls that measure the model, before a cycle, after
it and between cycles, as well as to the operations.

Two controls read the source, so a measurement call added later cannot
leave the dictionary behind: one reads the loop's calls to `state_of`,
the other the state record's calls to its two readers. A third drives
the recalculation with the refinement replaced by a recorder, so it
needs no refinement program and shows the argument arriving.
"""
from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"
SYNTH_MTZ = ROOT / "tests" / "synthetic" / "synthetic.mtz"


def _calls(src: str, name: str) -> list:
    out = []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        got = (f.id if isinstance(f, ast.Name) else
               f.attr if isinstance(f, ast.Attribute) else "")
        if got == name:
            out.append(node)
    return out


def test_every_measurement_the_loop_makes_is_given_the_dictionary():
    src = (ROOT / "depverdict" / "orchestrate" / "driver.py").read_text()
    calls = _calls(src, "state_of")
    # The walk has to find the calls it concerns: before a cycle, after
    # it, and between cycles. With fewer than three the assertion below
    # could pass over an empty set.
    assert len(calls) >= 3, len(calls)
    without = [c.lineno for c in calls
               if not any(k.arg == "libin" for k in c.keywords)]
    assert not without, (
        f"these measurements of the model are not given the run's "
        f"restraint dictionary, so a component only that dictionary "
        f"defines stops them: driver.py line(s) {without}")


def test_the_state_record_hands_the_dictionary_to_both_readers():
    """The recalculated fit and the standard-geometry measurement."""
    src = (ROOT / "depverdict" / "orchestrate" / "state.py").read_text()
    fit = _calls(src, "recalculated_fit")
    assert fit, "the state record no longer calls the recalculation"
    assert all(any(k.arg == "libin" for k in c.keywords) for c in fit), [
        c.lineno for c in fit]
    sg = _calls(src, "standard_geometry")
    assert any(any(k.arg == "restraint_dictionary" for k in c.keywords)
               for c in sg), [c.lineno for c in sg]


def test_the_recalculation_passes_it_to_the_refinement(tmp_path,
                                                       monkeypatch):
    from depverdict.orchestrate import state
    from depverdict.refine import refmac

    seen = {}

    def recorder(model, mtz, out_dir, **kw):
        seen.update(kw)
        out = pathlib.Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        hkl = out / "refined.mtz"
        hkl.write_bytes(b"not a real map file")
        return {"r_final": 0.2, "rfree_final": 0.25, "hklout": str(hkl),
                "keywords": list(kw.get("keywords") or [])}

    monkeypatch.setattr(refmac, "run", recorder)
    lib = tmp_path / "novel_ligand.cif"
    lib.write_text("data_comp_list\n")

    rec = state.recalculated_fit(str(SYNTH), str(SYNTH_MTZ),
                                 str(tmp_path / "with"), libin=str(lib))
    assert seen.get("libin") == str(lib), seen
    assert seen.get("ncyc") == 0
    assert rec["restraint_dictionary"] == str(lib)
    assert rec["r_free"]["value"] == 0.25

    # With no dictionary given, none is passed and the record holds None
    # rather than an empty string, which a reader could take for a path.
    seen.clear()
    rec = state.recalculated_fit(str(SYNTH), str(SYNTH_MTZ),
                                 str(tmp_path / "without"))
    assert seen.get("libin") is None, seen
    assert rec["restraint_dictionary"] is None
