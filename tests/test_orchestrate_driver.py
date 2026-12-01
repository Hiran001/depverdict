# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the driver: the loop that turns a decision into a state.

No test here needs CCP4, REFMAC, a network or the case coordinates. The
model is `tests/synthetic/synthetic.cif`, the operations are stubs that
write a real file with a real atom moved in it, and the state briefs are
constructed so that every branch of the judge and every stop condition
can be reached on demand. The controls that need the real toolchain and
the case structures are in other files.

Covered here is the part of the driver that a run on a real structure
does not exercise reliably: that a refusal refuses, that a rollback
leaves the input byte identical, that an absent measurement is not a
pass, that every stop reason the loop can return is one that was
registered, and that the readable log is generated from the rows rather
than written beside them.

The replay controls, `test_round8_...` and `test_round1_to_round2_...`,
drive the loop on two independently judged cases, with the values
measured for each supplied as the measurement. They assert the decision
given the measurement, not the measurement.
"""
import hashlib
import json
import pathlib

import gemmi
import pytest

from depverdict.orchestrate import driver
from depverdict.refine import cycle

ROOT = pathlib.Path(__file__).resolve().parents[1]
SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"


# --------------------------------------------------------------- helpers

def sha12(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:12]


def node(value, by="a test"):
    return {"status": "MEASURED", "value": value, "measured_by": by}


def absent(reason):
    return {"status": "NOT MEASURED", "value": None, "reason": reason,
            "what_would_supply_it": "a machine with the programs on it"}


def brief(model, *, clashscore=4.20, rotamer=1.85, r_free=0.3087,
          maps_out="RECOMPUTED.mtz"):
    """A state brief shaped like the real one, with the values a test wants.

    Built by hand so that a test can put a measurement, or the absence
    of one, exactly where the driver reads it. The paths used are
    `state.JUDGING_QUANTITIES`, which is what the driver reads by, so a
    brief that satisfied this and not the driver would mean the two
    disagree.
    """
    def q(v, reason):
        return node(v) if v is not None else absent(reason)
    return {
        "model": {"path": str(model), "sha256_12": sha12(model),
                  "n_atoms": 0, "spacegroup": "P 1", "chains": ["A"]},
        "independent_quality": {
            "clashscore": q(clashscore, "MolProbity is not reachable here"),
            "rotamer_outlier_percent":
                q(rotamer, "MolProbity is not reachable here"),
        },
        "global_fit": {"recalculated": {
            "r_free": q(r_free, "no reflection file was supplied"),
            "r_work": absent("not needed by this test"),
            "map_coefficients": q(
                maps_out, "the refinement wrote no map coefficients"),
        }},
        "disordered_regions": {"do_not_fit": []},
        "n_not_measured": 0,
    }


def write_moved(model, dest, *, shift=0.5, n=1, residue_index=0):
    """A real coordinate file with `n` atoms of one residue moved.

    `residue_index` picks which residue, so a test can make successive
    cycles move the same set, which is the oscillation condition, or
    different sets, which is what reaching the budget needs.
    """
    st = gemmi.read_structure(str(model))
    st.setup_entities()
    residues = [(ch, res) for ch in st[0] for res in ch]
    assert residues, f"{model} carries no residue to move"
    _, res = residues[residue_index % len(residues)]
    for a in list(res)[:n]:
        a.pos = gemmi.Position(a.pos.x + shift, a.pos.y, a.pos.z)
    pathlib.Path(dest).parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(dest))
    return dest


def stub_call(*, model, out_dir, write=True, shift=0.5, n_moved=1,
              residue_index=0, raises=None, declined=0, bad_output=False,
              **kw):
    """An operation: it writes a real model, declines, or raises."""
    if raises is not None:
        raise raises
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if bad_output:
        return {"output": str(out / "never_written.cif")}
    if not write:
        return {"output": None,
                "operations_declined": [{"declined": "nothing qualified"}
                                        for _ in range(declined)]}
    dest = out / "moved.cif"
    write_moved(model, dest, shift=shift, n=n_moved,
                residue_index=residue_index)
    return {"output": str(dest), "atoms_moved": n_moved}


def stub_resolved(fn=stub_call, *, required=("model", "out_dir"),
                  optional=None, sub=None, op_id="stub.op"):
    return {
        "operation_id": op_id,
        "record": {"asserts": "a stub asserts nothing about a structure.",
                   "claim": "conformation",
                   "cannot": ["mean anything outside a test"],
                   "independently_tested": "unvalidated"},
        "call": {"module": "tests.stub", "function": "stub_call",
                 "sub_operation": sub, "required": list(required),
                 "optional": dict(optional or {})},
        "callable": fn,
    }


def patch(monkeypatch, *, resolved=None, states=None):
    """Put a stub operation and a sequence of state briefs in front.

    The brief handed back is stamped with the digest of the model it was
    asked about. The driver asserts that a state handed to it describes
    the file it is about to operate on, and that guard has its own
    control. A fixture that returned one model's digest for another
    would trip the guard rather than test anything.
    """
    stand_in_interval(monkeypatch)
    if resolved is not None:
        monkeypatch.setattr(driver, "resolve", lambda oid: resolved)
    if states is not None:
        seq = list(states)

        def fake_state_of(model, **kw):
            b = json.loads(json.dumps(seq.pop(0))) if seq else brief(model)
            b["model"] = dict(b["model"])
            b["model"]["path"] = str(model)
            b["model"]["sha256_12"] = sha12(model)
            return b
        monkeypatch.setattr(driver, "state_of", fake_state_of)


def stand_in_interval(monkeypatch):
    """The paired interval for stand-in states: a pair whose map files do
    not exist (the briefs name coefficients no refinement wrote) gets no
    interval and no bar, as a pair with no maps does; a pair of real files
    is computed by the package as in a run."""
    from depverdict.refine import paired
    real = paired.free_set_interval

    def interval(a, b, *args, **kw):
        if not (pathlib.Path(str(a)).is_file()
                and pathlib.Path(str(b)).is_file()):
            return {"interval": None, "by_definition": {},
                    "undecided_because": "the stand-in states name map "
                                         "coefficients no refinement wrote"}
        return real(a, b, *args, **kw)
    monkeypatch.setattr(paired, "free_set_interval", interval)


def decision(**kw):
    d = {"operation_id": "stub.op", "chosen_by": "a test",
         "because": "a branch has to be reachable to be a branch"}
    d.update(kw)
    return d


# ------------------------------------------- resolving through the catalogue

def test_an_operation_resolves_to_the_function_the_catalogue_names():
    """The driver and the surface an agent reads cannot disagree.

    Resolution goes through the catalogue rather than through an import
    the driver happens to know, so an agent choosing `real_space.torsion_refit`
    from the index gets the function that record describes.
    """
    r = driver.resolve("real_space.torsion_refit")
    assert r["call"]["module"] == "depverdict.geometry.real_space"
    assert r["call"]["function"] == "apply_fits"
    assert callable(r["callable"])
    assert r["callable"].__name__ == "apply_fits"


def test_an_operation_the_catalogue_does_not_carry_is_refused():
    with pytest.raises(driver.DecisionRefused) as exc:
        driver.resolve("geometry.make_it_better")
    assert "not in the operation catalogue" in str(exc.value)


def test_resolution_fails_when_the_catalogue_and_the_package_drift(
        monkeypatch):
    """The demonstration that resolution can fail: a catalogue record
    naming a function its module does not define is refused, and the
    refusal says the two have drifted."""
    real = driver._catalogue.operation

    def renamed(op_id):
        rec = dict(real(op_id))
        rec["call"] = dict(rec["call"])
        rec["call"]["function"] = "apply_fits_RENAMED"
        return rec
    monkeypatch.setattr(driver._catalogue, "operation", renamed)
    with pytest.raises(driver.DecisionRefused) as exc:
        driver.resolve("real_space.torsion_refit")
    assert "drifted" in str(exc.value)


# ------------------------------------------------- what the driver owns

@pytest.mark.parametrize("arg", driver.DRIVER_SUPPLIES)
def test_the_driver_refuses_a_decision_that_supplies_what_it_owns(arg):
    """Refused, not overridden.

    A caller that passed `maps` believing it would be used holds a
    different picture of the run from the one it would get, and an
    override would not tell it. `maps` and `sf` matter most: a map
    computed before the atoms moved carries the earlier conformation, so
    a move scored against it is partly scored against its own starting
    model.
    """
    with pytest.raises(driver.DecisionRefused) as exc:
        driver._build_kwargs(stub_resolved(), decision(kwargs={arg: "x"}),
                             model="m.cif", out_dir="o", maps="mp.mtz",
                             reflections="r.mtz")
    assert arg in str(exc.value)


def test_the_driver_supplies_the_current_model_and_a_new_directory():
    built = driver._build_kwargs(stub_resolved(), decision(),
                                 model="m.cif", out_dir="o/operation",
                                 maps=None, reflections=None)
    assert built["kwargs"]["model"] == "m.cif"
    assert built["kwargs"]["out_dir"] == "o/operation"
    assert built["supplied_by_driver"] == ["model", "out_dir"]


def test_a_map_scored_operation_with_no_map_is_refused():
    """Not run against a map that is not there, and not run without one."""
    r = stub_resolved(required=("model", "maps", "out_dir"))
    with pytest.raises(driver.DecisionRefused) as exc:
        driver._build_kwargs(r, decision(), model="m.cif", out_dir="o",
                             maps=None, reflections=None)
    assert "no map is available for the current coordinates" in str(exc.value)


def test_the_driver_supplies_the_runs_own_reflections_as_evidence():
    r = stub_resolved(optional={"sf": "", "geometry_only": False})
    built = driver._build_kwargs(r, decision(), model="m.cif", out_dir="o",
                                 maps=None, reflections="data.mtz")
    assert built["kwargs"]["sf"] == "data.mtz"
    assert "sf" in built["supplied_by_driver"]


def test_a_declared_geometry_only_run_is_not_also_given_evidence():
    """Both at once raises inside the operation, by its own design, so a
    declared geometry-only run is not also given `sf`.

    The declaration stays available, and the record says what it costs.
    """
    r = stub_resolved(optional={"sf": "", "geometry_only": False})
    built = driver._build_kwargs(r, decision(kwargs={"geometry_only": True}),
                                 model="m.cif", out_dir="o", maps=None,
                                 reflections="data.mtz")
    assert "sf" not in built["kwargs"]
    off = driver._switched_off({"geometry_only": True})
    assert off, "a declared gate switch must be recorded where a reader sees it"
    assert "no move it made was measured against the experimental data" in \
        off[0]["costs"]


def test_a_decision_naming_one_sub_operation_may_not_carry_another():
    """`geometry.angle` and `geometry.rotamer` are one function and two
    claims. A decision logged under the wrong one would describe the
    cycle under a claim it does not make."""
    r = stub_resolved(required=("model", "operations", "out_dir"),
                      sub="angle")
    ok = driver._build_kwargs(
        r, decision(kwargs={"operations": [{"op": "angle"}]}),
        model="m.cif", out_dir="o", maps=None, reflections=None)
    assert ok["kwargs"]["operations"] == [{"op": "angle"}]
    with pytest.raises(driver.DecisionRefused) as exc:
        driver._build_kwargs(
            r, decision(kwargs={"operations": [{"op": "angle"},
                                               {"op": "rotamer"}]}),
            model="m.cif", out_dir="o", maps=None, reflections=None)
    assert "rotamer" in str(exc.value)


def test_a_missing_required_argument_is_refused_before_anything_runs():
    r = stub_resolved(required=("model", "operations", "out_dir"))
    with pytest.raises(driver.DecisionRefused) as exc:
        driver._build_kwargs(r, decision(), model="m.cif", out_dir="o",
                             maps=None, reflections=None)
    assert "operations" in str(exc.value)


def test_a_run_refuses_to_write_into_a_directory_holding_an_input(tmp_path):
    """A run never writes beside an input, and the refusal comes before
    anything is on disk.

    `ReadOnlyGuard` makes the same refusal inside each operation, which
    is after the driver has written the before-state and the log row.
    The driver applies the same condition first, and to its own files
    as well.
    """
    src = tmp_path / "inputs" / "model.cif"
    src.parent.mkdir()
    src.write_bytes(SYNTH.read_bytes())
    with pytest.raises(driver.DriverError) as exc:
        driver.run(str(src), lambda s, h: None, str(tmp_path / "inputs" / "r"))
    assert "NEW" in str(exc.value)
    assert not (tmp_path / "inputs" / "r").exists(), (
        "the refusal arrived after the directory had been created")


def test_a_run_beside_but_not_inside_the_inputs_is_allowed(tmp_path,
                                                           monkeypatch):
    """The negative case: a check that refused every directory would pass
    the test above and make the driver unusable."""
    src = tmp_path / "inputs" / "model.cif"
    src.parent.mkdir()
    src.write_bytes(SYNTH.read_bytes())
    patch(monkeypatch, resolved=stub_resolved(), states=[brief(src)])
    out = driver.run(str(src), lambda s, h: None, str(tmp_path / "run"))
    assert out["cycles_run"] == 0
    assert (tmp_path / "run" / "cycle_registration.json").is_file()


# ----------------------------------------------------- what actually moved

def test_moved_is_measured_from_the_files_not_from_the_record(tmp_path):
    """What moved is measured from the two coordinate files.

    An operation's own record of what it moved depends on every field
    between the proposal and the write being carried through. Comparing
    the coordinates is independent of that. This is the positive case,
    and the next test is the negative.
    """
    dest = write_moved(SYNTH, tmp_path / "a.cif", shift=0.75, n=2)
    m = driver.moved(str(SYNTH), str(dest))
    assert m["comparable"] is True
    assert m["atoms_moved"] == 2
    assert m["largest_shift_A"] == pytest.approx(0.75, abs=1e-3)
    assert len(m["residues"]) >= 1


def test_an_unmoved_pair_reports_zero_and_not_an_error(tmp_path):
    """The negative case: an identical pair reports zero atoms moved and
    no residue, with the atoms compared counted."""
    st = gemmi.read_structure(str(SYNTH))
    st.setup_entities()
    dest = tmp_path / "same.cif"
    st.make_mmcif_document().write_file(str(dest))
    m = driver.moved(str(SYNTH), str(dest))
    assert m["comparable"] is True
    assert m["atoms_moved"] == 0
    assert m["residues"] == []
    assert m["atoms_compared"] > 0


def test_a_file_that_cannot_be_matched_atom_by_atom_says_so(tmp_path,
                                                            monkeypatch):
    """A pair that cannot be matched atom by atom is reported as not
    comparable, never as "every atom moved"."""
    dest = tmp_path / "dup.cif"
    st = gemmi.read_structure(str(SYNTH))
    st.setup_entities()
    ch = st[0][0]
    ch.add_residue(ch[0].clone(), len(ch))
    st.make_mmcif_document().write_file(str(dest))
    m = driver.moved(str(dest), str(SYNTH))
    assert m["comparable"] is False
    assert m["atoms_moved"] is None
    assert "cannot be matched" in m["because"]


# ------------------------------------- an absence is not a measurement

def test_a_not_measured_quantity_becomes_an_absent_key_not_a_zero():
    b = brief(SYNTH, clashscore=None, rotamer=None)
    m = driver.measurement(b, SYNTH, secondary=False)
    assert "clashscore" not in m
    assert "rotamer_outlier_percent" not in m
    assert "MolProbity is not reachable here" in m["not_measured"]["clashscore"]


def test_the_measurement_is_read_by_the_paths_the_state_brief_declares():
    """A list of paths held here would be this file's opinion of the brief.

    Read from `state.JUDGING_QUANTITIES`, so adding a judging quantity
    to the brief adds it to what the driver reads.
    """
    m = driver.measurement(brief(SYNTH), SYNTH, secondary=False)
    assert m["read_from"] == list(driver._state.JUDGING_QUANTITIES)
    for path in driver._state.JUDGING_QUANTITIES:
        assert path.rsplit(".", 1)[-1] in m


def test_the_secondary_counts_are_measured_and_name_what_they_found():
    """The local counts are kept because they name the pairs."""
    m = driver.measurement(brief(SYNTH), SYNTH, secondary=True)
    assert isinstance(m["clashing_pairs"], int)
    assert "worst" in m["secondary_detail"]["clashing_pairs"]


def test_a_secondary_count_that_cannot_be_made_does_not_take_the_cycle_down():
    """A secondary count that cannot be made is recorded as absent, not
    as zero.

    The local rotamer evaluator raises on a model carrying no rotameric
    residue, which is a fact about the model rather than a broken
    toolchain. The cycle is judged on the two primary criteria, so a
    secondary criterion that cannot be evaluated does not abort it, and
    the count is not read as none found.
    """
    m = driver.measurement(brief(SYNTH), SYNTH, secondary=True)
    assert "rotamer_outliers" not in m, (
        "the synthetic model carries no rotameric residue, so the local "
        "evaluator raises and the count is absent rather than zero")
    assert "was not compared" in m["not_measured"]["rotamer_outliers"]
    j = cycle.judge(m, m)
    assert "rotamer_outliers" in j["not_evaluated"]


# ------------------------------------------------- one cycle, each outcome

def run_one(tmp_path, monkeypatch, *, states, op=None, **dkw):
    """One cycle. `states[0]` is handed in as the before state, so only
    the rest are left for the driver to ask for."""
    patch(monkeypatch, resolved=stub_resolved(op or stub_call),
          states=states[1:])
    return driver.iterate(str(SYNTH), decision(**dkw), str(tmp_path / "it"),
                          state_before=states[0], secondary=False,
                          r_free_interval=0.0030, iteration=1)


def test_a_cycle_that_worsens_a_judged_quantity_is_rolled_back(
        tmp_path, monkeypatch):
    """The round 8 measurements, on a stub. The operation writes, the
    judge reads MolProbity's two quantities, and the cycle is rolled
    back."""
    before = brief(SYNTH, clashscore=4.20, rotamer=1.85)
    after = brief(SYNTH, clashscore=6.04, rotamer=2.67, r_free=0.3091)
    row = run_one(tmp_path, monkeypatch, states=[before, after])
    assert row["outcome"] == driver.ROLLED_BACK
    assert row["kept"] is False
    assert row["rolled_back"] is True
    assert set(row["verdict"]["failed_criteria"]) == {
        "clashscore", "rotamer_outlier_percent"}
    assert row["current_model_after_this_cycle"] == str(SYNTH)


def test_a_cycle_that_moves_nothing_judged_is_accepted(tmp_path,
                                                       monkeypatch):
    """The negative control for the driver itself: a cycle that worsens
    nothing judged is accepted.

    Without it a driver that refused everything would pass every test
    above.
    """
    before = brief(SYNTH, clashscore=4.20, rotamer=1.85, r_free=0.3087)
    after = brief(SYNTH, clashscore=4.20, rotamer=1.85, r_free=0.3087)
    row = run_one(tmp_path, monkeypatch, states=[before, after])
    assert row["outcome"] == driver.ACCEPTED
    assert row["kept"] is True
    assert row["current_model_after_this_cycle"] == row["model_out"]
    assert "does not mean the model improved" in \
        row["verdict"]["what_acceptance_means"]


def test_a_cycle_whose_primary_criteria_were_not_measured_is_not_judged(
        tmp_path, monkeypatch):
    """Not a rejection and not a pass.

    With MolProbity unreachable the two primary criteria are absent, so
    nothing is established, the model is not promoted, and the outcome
    is `NOT_JUDGED`. Recording it as ACCEPTED would keep a write that
    was compared with nothing.
    """
    before = brief(SYNTH, clashscore=None, rotamer=None)
    after = brief(SYNTH, clashscore=None, rotamer=None)
    row = run_one(tmp_path, monkeypatch, states=[before, after])
    assert row["outcome"] == driver.NOT_JUDGED
    assert row["kept"] is False
    assert row["verdict"]["not_judged"] is True
    assert set(row["verdict"]["required_but_not_compared"]) == set(
        driver.REQUIRE)


def test_an_operation_that_writes_nothing_is_a_result_not_a_failure(
        tmp_path, monkeypatch):
    before = brief(SYNTH)
    row = run_one(tmp_path, monkeypatch, states=[before],
                  kwargs={"write": False, "declined": 7})
    assert row["outcome"] == driver.NO_WRITE
    assert row["model_out"] is None
    assert "7 proposal(s) were declined" in row["why"]
    assert row["moved"]["atoms_moved"] == 0


def test_an_operation_that_refused_its_own_write_is_not_convergence(
        tmp_path, monkeypatch):
    """A write the operation refused is a different state from nothing
    to do.

    `real_space.apply_fits` reaches this whenever its own pre-write
    MolProbity gate finds the staged model worse than its source: it
    applies the refits in memory, refuses the write, and returns
    `output: None` with a full `operations_applied` list. Recorded as
    `NO_WRITE`, that would say nothing qualified, when targets
    qualified and the model built from them was refused.
    """
    def refuses(*, model, out_dir, **kw):
        pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
        return {"output": None, "written": False,
                "operations_applied": [{"chain": "A", "seqid": 66}],
                "operations_declined": [],
                "state": "THE WRITE WAS REFUSED.",
                "molprobity": {"verdict": "REFUSE",
                               "why": "clashscore 4.20 -> 6.04 (+1.84)"}}
    before = brief(SYNTH)
    row = run_one(tmp_path, monkeypatch, states=[before], op=refuses)
    assert row["outcome"] == driver.REFUSED_BY_OPERATION
    assert row["outcome"] != driver.NO_WRITE
    assert "REFUSED ITS OWN WRITE" in row["why"]
    assert "4.20 -> 6.04" in row["why"]
    assert row["no_write"]["operations_applied"] == 1


def test_a_refused_write_stops_the_loop_as_a_rejection(tmp_path,
                                                       monkeypatch):
    def refuses(*, model, out_dir, **kw):
        pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
        return {"output": None, "operations_applied": [{"a": 1}],
                "molprobity": {"verdict": "REFUSE", "why": "worse"}}
    out = loop(tmp_path, monkeypatch, states=[brief(SYNTH)],
               decisions=[decision()], op=refuses)
    assert out["stop_reason"] == "rejected"
    assert out["stop_reason"] in cycle.CRITERIA["stop_when"]
    assert "not this one" in out["stop_detail"]
    assert out["cycles_accepted"] == 0


def test_an_operation_that_raises_concludes_nothing(tmp_path, monkeypatch):
    before = brief(SYNTH)
    row = run_one(tmp_path, monkeypatch, states=[before],
                  kwargs={"raises": ValueError("the library defines no X")})
    assert row["outcome"] == driver.OPERATION_FAILED
    assert row["operation"]["raised"]["type"] == "ValueError"
    assert "verdict" not in row
    assert row["current_model_after_this_cycle"] == str(SYNTH)


def test_a_record_naming_an_output_that_does_not_exist_is_not_a_write(
        tmp_path, monkeypatch):
    """A record naming an output file that does not exist reads like a
    successful cycle, and is recorded as a failed operation."""
    before = brief(SYNTH)
    row = run_one(tmp_path, monkeypatch, states=[before],
                  kwargs={"bad_output": True})
    assert row["outcome"] == driver.OPERATION_FAILED
    assert row["operation"]["raised"]["type"] == "MissingOutput"
    assert row["model_out"] is None


# --------------------------------------------------- rollback is byte exact

def test_a_rolled_back_cycle_leaves_the_input_byte_identical(
        tmp_path, monkeypatch):
    """Asserted by digest, over the whole file, before and after.

    The operation writes into a new directory, so a rollback is the
    pointer not advancing rather than a file being restored. The digest
    comparison checks that on the file itself.
    """
    src = tmp_path / "inputs" / "input.cif"
    src.parent.mkdir()
    src.write_bytes(SYNTH.read_bytes())
    sha_before = hashlib.sha256(src.read_bytes()).hexdigest()

    before = brief(src, clashscore=4.20, rotamer=1.85)
    after = brief(src, clashscore=9.99, rotamer=9.99)
    patch(monkeypatch, resolved=stub_resolved(), states=[after])
    row = driver.iterate(str(src), decision(), str(tmp_path / "it"),
                         state_before=before, secondary=False, iteration=1)

    assert row["outcome"] == driver.ROLLED_BACK
    assert hashlib.sha256(src.read_bytes()).hexdigest() == sha_before
    assert row["input_unchanged"]["unchanged"] is True
    assert row["input_unchanged"]["sha256_after"] == sha_before
    # The refused model is kept, because it is the evidence for the
    # refusal. It is not the current model.
    assert pathlib.Path(row["model_out"]).is_file()
    assert row["current_model_after_this_cycle"] == str(src)


def test_an_operation_that_edited_its_input_stops_the_run(tmp_path,
                                                          monkeypatch):
    """Every before-and-after number would otherwise be a comparison of a
    file with a later version of itself."""
    src = tmp_path / "inputs" / "input.cif"
    src.parent.mkdir()
    src.write_bytes(SYNTH.read_bytes())

    def vandal(*, model, out_dir, **kw):
        pathlib.Path(model).write_text(
            pathlib.Path(model).read_text() + "\n# touched\n")
        return {"output": None}

    patch(monkeypatch, resolved=stub_resolved(vandal),
          states=[brief(src)])
    with pytest.raises(driver.DriverError) as exc:
        driver.iterate(str(src), decision(), str(tmp_path / "it"),
                       state_before=brief(src), secondary=False)
    assert "changed while the operation ran" in str(exc.value)


def test_a_state_handed_in_for_another_model_is_refused(tmp_path,
                                                        monkeypatch):
    """A decision taken against one model and applied to another is a
    decision about a file nobody looked at."""
    other = tmp_path / "other.cif"
    write_moved(SYNTH, other, shift=2.0, n=1)
    patch(monkeypatch, resolved=stub_resolved())
    with pytest.raises(driver.DriverError) as exc:
        driver.iterate(str(SYNTH), decision(), str(tmp_path / "it"),
                       state_before=brief(other), secondary=False)
    assert "nobody looked at" in str(exc.value)


# -------------------------------------------------------- the loop stops

def loop(tmp_path, monkeypatch, *, states, decisions, **kw):
    patch(monkeypatch, resolved=stub_resolved(kw.pop("op", stub_call)),
          states=states)
    seq = list(decisions)

    def choose(state, history):
        return seq.pop(0) if seq else None
    return driver.run(str(SYNTH), choose, str(tmp_path / "run"),
                      reflections=kw.pop("reflections", "data.mtz"),
                      secondary=False, r_free_interval=0.0030, **kw)


def test_every_stop_reason_the_loop_returns_was_registered(tmp_path,
                                                           monkeypatch):
    """The loop asserts this itself. This control shows that the
    assertion is reachable and that the set is not empty."""
    out = loop(tmp_path, monkeypatch, states=[brief(SYNTH)], decisions=[])
    assert out["stop_reason"] in cycle.CRITERIA["stop_when"]
    assert out["stop_reason"] == "caller_stopped"
    assert out["cycles_run"] == 0
    assert out["model_changed"] is False


def test_a_rollback_with_nothing_further_reports_rejected(tmp_path,
                                                          monkeypatch):
    """Where nothing further is offered after a rollback, the run
    reports `rejected`.

    A cycle that made clashscore worse is rolled back, its model is not
    promoted, the marker is written beside it, and where the caller
    then offers nothing the run says `rejected` with the reason.
    """
    states = [brief(SYNTH, clashscore=4.20),
              brief(SYNTH, clashscore=6.04)]
    out = loop(tmp_path, monkeypatch, states=states,
               decisions=[decision()])
    assert out["stop_reason"] == "rejected"
    assert out["cycles_run"] == 1
    assert out["model_out"] == str(SYNTH)
    assert "would differ only by the map" in out["stop_detail"]
    assert (tmp_path / "run" / "iteration_1" / "ROLLED_BACK").is_file()


def test_a_rollback_ends_the_cycle_and_NOT_the_run(tmp_path, monkeypatch):
    """A rolled-back cycle ends that cycle, and the run goes on to the
    next decision.

    A rollback is a reason not to repeat the same operation, since a
    second attempt would differ only by the map, and the policy does
    not propose anything already in the log. It is not a reason to
    abandon the other routes: where a whole-model refinement is
    proposed first and rolled back for raising clashscore, a run that
    ended there would stop before a covalent outlier, a close contact
    or a water was considered.

    Two decisions are offered. The first is rolled back, and the second
    runs from the unchanged model.
    """
    states = [brief(SYNTH, clashscore=4.20),
              brief(SYNTH, clashscore=6.04),
              brief(SYNTH, clashscore=4.20)]
    out = loop(tmp_path, monkeypatch, states=states,
               decisions=[decision(),
                          decision(kwargs={"write": False})])
    assert out["cycles_run"] == 2, out["outcomes"]
    assert out["outcomes"][0] == driver.ROLLED_BACK, out["outcomes"]
    assert out["outcomes"][1] == driver.NO_WRITE, out["outcomes"]
    # The rejected model is not promoted: the run ends on the model it
    # started from.
    assert out["model_out"] == str(SYNTH)
    assert out["cycles_accepted"] == 0
    assert (tmp_path / "run" / "iteration_1" / "ROLLED_BACK").is_file()


def test_the_loop_stops_when_nothing_qualifies(tmp_path, monkeypatch):
    out = loop(tmp_path, monkeypatch, states=[brief(SYNTH)],
               decisions=[decision(kwargs={"write": False})])
    assert out["stop_reason"] == "converged"
    assert cycle.CRITERIA["stop_when"]["converged"] == out["stop_reason_means"]


def test_a_boolean_under_a_destination_key_is_not_a_path():
    """A boolean under a destination key is a flag, not the model's path.

    `written` is in `MODEL_OUTPUT_KEYS` because some operations name
    their output there, and others use the same key for a flag:
    `geometry.declash` returns `{"written": not reasons, "out":
    out_path}`. Only a non-empty string or a path is taken as a path,
    so the scan passes over the flag and reaches `out`. Taken as the
    model, `True` would raise TypeError in `pathlib.Path` outside the
    try/except around the operation call, where no outcome is recorded.

    A string under the same key is still taken, which is the behaviour
    the key exists for.
    """
    assert driver._is_a_path_value("some/model.cif") is True
    assert driver._is_a_path_value(pathlib.Path("m.cif")) is True
    assert driver._is_a_path_value(True) is False
    assert driver._is_a_path_value(False) is False
    assert driver._is_a_path_value(1) is False
    assert driver._is_a_path_value("") is False
    assert driver._is_a_path_value(None) is False
    # `out` is read, and before `written`: declash puts the path there.
    assert "out" in driver.MODEL_OUTPUT_KEYS
    assert (driver.MODEL_OUTPUT_KEYS.index("out")
            < driver.MODEL_OUTPUT_KEYS.index("written")), (
        "`out` must be tried before `written`, or a flag is reached "
        "first on the operations that set both")


def test_an_operation_naming_out_path_is_drivable():
    """An operation that names its destination `out_path` can be driven.

    Some catalogue rows, `geometry.declash` among them, name their
    destination `out_path` rather than `out_dir`. The driver derives a
    filename under the directory it owns and supplies it, so such an
    operation is drivable and writes inside the cycle's own directory.

    `out_path` is declared in `DRIVER_SUPPLIES`, which is what
    `decide_next` consults to decide whether a recommendation can be
    driven. Without the declaration the adapter refuses the
    recommendation even though `_build_kwargs` can satisfy it, so both
    halves are asserted here.
    """
    assert "out_path" in driver.DRIVER_SUPPLIES
    from depverdict.orchestrate import catalogue as C
    named = [o.id for o in C.OPERATIONS
             if "out_path" in (getattr(o, "reads", ()) or ())
             or "out_path" in str(getattr(o, "signature", ""))]
    # The driver owns the directory. An operation does not choose it.
    import inspect
    src = inspect.getsource(driver._build_kwargs)
    assert "out_dir" in src and "out_path" in src
    assert "_od / f\"{_stem}_out{_suffix}\"" in src, (
        "the filename is derived under the directory this loop owns, so "
        "an operation cannot write outside the cycle's own directory")


def test_a_no_write_does_not_close_the_other_routes(tmp_path, monkeypatch):
    """An operation that produces nothing is not an exhausted structure.

    A `NO_WRITE` cycle says that one operation ran and wrote nothing,
    for example because both arms of a refinement failed its own
    pre-write gate. It says nothing about the routes ranked below it,
    so the loop asks the caller again and `converged` is kept for a
    run that is then offered nothing.

    Two decisions are offered, the first writing nothing, and both are
    run. One cycle here would mean the first route's refusal closed
    the second.
    """
    out = loop(tmp_path, monkeypatch,
               states=[brief(SYNTH), brief(SYNTH)],
               decisions=[decision(kwargs={"write": False}),
                          decision(kwargs={"write": False})])
    assert out["cycles_run"] == 2, (
        "a no-write ended the loop, so the second route was never "
        "offered")


def test_a_superseded_no_progress_reason_is_not_the_runs_verdict(
        tmp_path, monkeypatch):
    """A cycle that made progress clears the remembered reason.

    The loop remembers why the last route made no progress and reports
    that reason if the routes then run out. An accepted cycle clears
    it, so a run that writes nothing at cycle 1, accepts a model at
    cycle 2 and is then offered nothing reports `caller_stopped`, not
    the reason from cycle 1.
    """
    out = loop(tmp_path, monkeypatch,
               states=[brief(SYNTH), brief(SYNTH), brief(SYNTH)],
               decisions=[decision(kwargs={"write": False}),
                          decision()])
    assert out["cycles_run"] == 2, out["cycles_run"]
    assert out["stop_reason"] == "caller_stopped", (
        f"the run accepted a model at its last cycle, so the earlier "
        f"no-write must not be its verdict: {out['stop_reason']} / "
        f"{out.get('stop_detail')}")


def test_a_no_write_with_nothing_left_still_reports_converged(tmp_path,
                                                              monkeypatch):
    """The complementary case: a no-write with nothing further reports
    `converged`.

    Where the last cycle wrote nothing and no further operation is
    offered, `converged` is the stop reason and the detail says the
    routes ran out. The test above alone would pass a loop that never
    reported a no-progress reason.
    """
    out = loop(tmp_path, monkeypatch, states=[brief(SYNTH)],
               decisions=[decision(kwargs={"write": False})])
    assert out["stop_reason"] == "converged"
    assert out["cycles_run"] == 1
    assert "No further operation was then offered" in out["stop_detail"], (
        "the detail must say the routes ran out, not merely that this "
        "operation wrote nothing"
    )


def test_the_loop_stops_at_its_budget(tmp_path, monkeypatch):
    """Six decisions, each moving a different residue, under a budget of two.

    A different residue each cycle so that the oscillation condition,
    which is about the sequence and fires first, cannot be what stops it.
    """
    states = [brief(SYNTH) for _ in range(10)]
    out = loop(tmp_path, monkeypatch, states=states,
               decisions=[decision(kwargs={"residue_index": i})
                          for i in range(6)], max_cycles=2)
    assert out["stop_reason"] == "budget"
    assert out["cycles_run"] == 2
    assert out["cycles_accepted"] == 2


def test_the_loop_stops_when_the_same_residues_move_twice(tmp_path,
                                                          monkeypatch):
    """Registered as `oscillating`: the set of residues moved repeats.

    The same `residue_index` every cycle, against the budget-reaching
    test above which varies it. The two differ in exactly that.
    """
    states = [brief(SYNTH) for _ in range(10)]
    out = loop(tmp_path, monkeypatch, states=states,
               decisions=[decision(kwargs={"residue_index": 0})
                          for _ in range(6)], max_cycles=5)
    assert out["stop_reason"] == "oscillating"
    assert "the same" in out["stop_detail"]
    assert out["cycles_run"] == 2


def test_the_loop_stops_when_nothing_judged_the_cycle(tmp_path, monkeypatch):
    states = [brief(SYNTH, clashscore=None, rotamer=None),
              brief(SYNTH, clashscore=None, rotamer=None)]
    out = loop(tmp_path, monkeypatch, states=states, decisions=[decision()])
    assert out["stop_reason"] == "not_judged"
    assert out["cycles_accepted"] == 0


def test_the_loop_stops_when_the_map_cannot_be_recomputed(tmp_path,
                                                          monkeypatch):
    """A further cycle would be scored against the conformation it left."""
    states = [brief(SYNTH, maps_out=None), brief(SYNTH, maps_out=None)]
    out = loop(tmp_path, monkeypatch, states=states,
               decisions=[decision(), decision()])
    assert out["stop_reason"] == "maps_stale"
    assert out["cycles_accepted"] == 1


def test_a_run_with_no_reflections_cannot_iterate_past_one_cycle(
        tmp_path, monkeypatch):
    """The map in hand was computed from the conformation just left."""
    states = [brief(SYNTH), brief(SYNTH)]
    out = loop(tmp_path, monkeypatch, states=states,
               decisions=[decision(), decision()], reflections=None)
    assert out["stop_reason"] == "maps_stale"
    assert "cannot be recomputed" in out["stop_detail"]


def test_the_loop_stops_when_the_operation_raises(tmp_path, monkeypatch):
    out = loop(tmp_path, monkeypatch, states=[brief(SYNTH)],
               decisions=[decision(kwargs={"raises": RuntimeError("no")})])
    assert out["stop_reason"] == "operation_failed"
    assert out["cycles_accepted"] == 0


def test_the_driver_takes_a_decision_and_does_not_make_one(tmp_path,
                                                           monkeypatch):
    """The driver takes a decision and does not make one. The caller is
    asked once per cycle and the loop stops when it declines to choose.

    A driver that fell back to an operation of its own when the caller
    returned None would be deciding, and the design keeps every
    decision with the caller.
    """
    asked = []
    patch(monkeypatch, resolved=stub_resolved(), states=[brief(SYNTH)])

    def choose(state, history):
        asked.append(len(history))
        return None
    out = driver.run(str(SYNTH), choose, str(tmp_path / "run"),
                     reflections="d.mtz", secondary=False)
    assert asked == [0]
    assert out["cycles_run"] == 0
    assert out["stop_reason"] == "caller_stopped"


# ----------------------------------------------------- the decision log

def test_the_decision_log_has_a_row_per_cycle(tmp_path, monkeypatch):
    states = [brief(SYNTH) for _ in range(6)]
    out = loop(tmp_path, monkeypatch, states=states,
               decisions=[decision(kwargs={"residue_index": i})
                          for i in range(4)], max_cycles=2)
    rows = [json.loads(x) for x in
            pathlib.Path(out["decision_log"]).read_text().splitlines() if x]
    assert len(rows) == out["cycles_run"] == 2
    for i, r in enumerate(rows, 1):
        assert r["iteration"] == i
        assert r["decision"]["chosen_by"] == "a test"
        assert r["outcome"] in driver.OUTCOMES
        assert r["model_in"]["sha256"]
        assert "seconds" in r


def test_the_readable_log_is_rendered_from_the_rows(tmp_path, monkeypatch):
    """The readable log is generated from the rows, not written beside
    them.

    A log written alongside the record can differ from it once either
    is edited. This edits a row on disk, re-renders, and requires the
    rendered line to follow.
    """
    states = [brief(SYNTH, clashscore=4.20), brief(SYNTH, clashscore=6.04)]
    out = loop(tmp_path, monkeypatch, states=states, decisions=[decision()])
    md = pathlib.Path(out["readable_log"])
    assert "clashscore 4.20 -> 6.04" in md.read_text()
    assert "ROLLED_BACK" in md.read_text()

    log = pathlib.Path(out["decision_log"])
    rows = [json.loads(x) for x in log.read_text().splitlines() if x]
    rows[0]["verdict"]["reasons"][0] = "clashscore 1.11 -> 2.22 (+1.11)"
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    text = driver._render(log, tmp_path / "re.md",
                          json.loads((tmp_path / "run" /
                                      "cycle_registration.json").read_text()))
    assert "- clashscore 1.11 -> 2.22" in text
    assert "- clashscore 4.20 -> 6.04" not in text, (
        "the rendered bullet still carries the value that was edited out "
        "of the row, so the readable log is not being generated from the "
        "rows")


def test_two_runs_into_one_directory_do_not_become_one_run(tmp_path,
                                                           monkeypatch):
    """Two runs into one directory stay two runs in the log.

    The decision log is appended to and `register` permits a second run
    under the same criteria, so a directory can carry two. Each row
    carries its run id, the readable log says how many runs it holds
    and names the run of each cycle, and the run record counts this
    run's cycles rather than the log's rows. The rendered document is
    read here, not only the record.
    """
    first = loop(tmp_path, monkeypatch, states=[brief(SYNTH)],
                 decisions=[decision()], max_cycles=1)
    second = loop(tmp_path, monkeypatch, states=[brief(SYNTH)],
                  decisions=[decision()], max_cycles=1)

    assert first["run_id"] != second["run_id"]
    assert second["rows_in_the_log_from_earlier_runs"] == 1
    assert second["rows_in_the_log"] == 2
    assert second["cycles_run"] == 1, (
        "the run record must count this run's cycles, not the log's rows")
    assert second["the_log_carries_more_than_this_run"] is True

    md = pathlib.Path(second["readable_log"]).read_text()
    assert "carries 2 runs into one directory" in md
    assert md.count(f"of run `{first['run_id']}`") == 1
    assert md.count(f"of run `{second['run_id']}`") == 1

    # The second run does not write over the first run's evidence.
    # Cycles are numbered from the log: numbered from this run alone,
    # its first cycle would go in `iteration_1`, which already holds the
    # state, the operation record and the model of a decision that is
    # in the log.
    assert (tmp_path / "run" / "iteration_1" / "state_before.json").is_file()
    assert (tmp_path / "run" / "iteration_2" / "state_before.json").is_file()
    rows = [json.loads(x) for x in
            pathlib.Path(second["decision_log"]).read_text().splitlines() if x]
    assert [r["iteration"] for r in rows] == [1, 2]
    assert rows[0]["run_id"] == first["run_id"]
    assert rows[1]["run_id"] == second["run_id"]


def test_one_run_in_a_log_is_not_announced_as_several(tmp_path, monkeypatch):
    """The negative case: a log holding one run is not announced as
    several."""
    out = loop(tmp_path, monkeypatch, states=[brief(SYNTH)],
               decisions=[decision()], max_cycles=1)
    md = pathlib.Path(out["readable_log"]).read_text()
    assert "carries" not in md.split("## The criteria")[0]
    assert "## Cycle 1: ACCEPTED" in md
    assert out["rows_in_the_log_from_earlier_runs"] == 0
    assert out["the_log_carries_more_than_this_run"] is False


def test_an_empty_log_says_nothing_was_attempted(tmp_path):
    reg = {"criteria": cycle.CRITERIA, "required_criteria": list(driver.REQUIRE)}
    text = driver._render(tmp_path / "none.jsonl", tmp_path / "out.md", reg)
    assert "No cycle has run yet" in text
    assert "not a statement that nothing needs doing" in text


def test_the_criteria_are_registered_before_the_first_cycle(tmp_path,
                                                            monkeypatch):
    out = loop(tmp_path, monkeypatch, states=[brief(SYNTH)], decisions=[])
    reg = json.loads(
        (tmp_path / "run" / "cycle_registration.json").read_text())
    assert reg["criteria"] == cycle.CRITERIA
    assert reg["required_criteria"] == list(driver.REQUIRE)
    assert out["registration"]["criteria"]["criteria_version"] == \
        cycle.CRITERIA_VERSION


def test_a_run_cannot_continue_under_changed_criteria(tmp_path, monkeypatch):
    loop(tmp_path, monkeypatch, states=[brief(SYNTH)], decisions=[])
    p = tmp_path / "run" / "cycle_registration.json"
    reg = json.loads(p.read_text())
    reg["criteria"] = {"accept_a_cycle_when": "whatever we like"}
    p.write_text(json.dumps(reg))
    with pytest.raises(cycle.CycleAborted):
        loop(tmp_path, monkeypatch, states=[brief(SYNTH)], decisions=[])


# ------------------------------------- the two cases, replayed as decisions

def test_round8_is_rolled_back_by_the_driver(tmp_path, monkeypatch):
    """The positive control, replayed.

    Round 8 of the full-length case was judged independently:
    `molprobity.clashscore` and `molprobity.rotalyze` put it at `4.20`
    -> `6.04` and `1.85` -> `2.67`, reproducing the wwPDB report's
    figures to within `0.11`. The driver refuses a cycle with
    those measurements. This asserts the decision given the numbers.
    The control that runs the operation on the structure is separate
    and needs CCP4.
    """
    states = [brief(SYNTH, clashscore=4.20, rotamer=1.85, r_free=0.3087),
              brief(SYNTH, clashscore=6.04, rotamer=2.67, r_free=0.3091)]
    out = loop(tmp_path, monkeypatch, states=states, decisions=[decision()])
    assert out["stop_reason"] == "rejected"
    assert out["cycles_accepted"] == 0
    row = json.loads(
        pathlib.Path(out["decision_log"]).read_text().splitlines()[0])
    assert row["outcome"] == driver.ROLLED_BACK
    assert row["verdict"]["verdicts"]["r_free"] == "UNDECIDED", (
        "R-free moved +0.0004 across round 8, inside what this free set "
        "resolves, so a loop judged on R-free alone would have accepted "
        "it. That is why the primary criteria are MolProbity's")


def test_round1_to_round2_is_accepted_by_the_driver(tmp_path, monkeypatch):
    """The negative control, replayed.

    The covalent geometry route from round 1 to round 2 of the
    full-length case moved neither MolProbity quantity and was
    independently judged to have cleared `7` of `7` of the angle
    outliers it targeted, with `0` introduced. The driver accepts a
    cycle with those measurements. A driver that accepted nothing would
    be a refusal and not a judge.
    """
    states = [brief(SYNTH, clashscore=4.20, rotamer=1.85, r_free=0.3065),
              brief(SYNTH, clashscore=4.20, rotamer=1.85, r_free=0.3065)]
    out = loop(tmp_path, monkeypatch, states=states,
               decisions=[decision()], max_cycles=1)
    assert out["cycles_accepted"] == 1
    assert out["stop_reason"] == "budget"
    assert out["model_changed"] is True


# -------------------------------------------- the judge and its own table

def test_every_declared_criterion_is_in_the_measure_table():
    """A criterion declared in CRITERIA and absent from MEASURES would be
    announced and never evaluated.

    The two sets are compared with nothing added to either side. An
    exemption written as a union on one side would hide the case this
    control is for: a criterion that is declared and absent from the
    table that drives the comparison.
    """
    declared = set(cycle.CRITERIA["accept_a_cycle_when"])
    tabled = {m["key"] for m in cycle.MEASURES}
    assert declared == tabled, (
        f"declared and not tabled: {sorted(declared - tabled)}; "
        f"tabled and not declared: {sorted(tabled - declared)}")


def test_the_primary_criteria_are_the_ones_molprobity_measures():
    """The primary criteria are MolProbity's, and no entry claims a
    blanket independence from every operation.

    Independence is a property of a whole set and is tested over the
    set in `tests/test_cycle.py`, which derives from the catalogue
    which operations select on each quantity. Here it is enough that
    no entry carries a boolean for it, because a stored boolean is not
    computed over the set.
    """
    for m in cycle.MEASURES:
        assert "independent_of_every_operation_here" not in m, m["key"]
        if m["primary"]:
            assert "molprobity" in m["measured_by"]
    assert set(cycle.PRIMARY_CRITERIA) == {"clashscore",
                                           "rotamer_outlier_percent"}


def test_the_local_rotamer_count_reads_the_key_the_evaluator_returns(
        monkeypatch):
    """The local rotamer count reads the key the evaluator returns.

    `rotamer.evaluate` returns its rows under `rows`, and
    `cycle.rotamer_outliers` counts them under that key and names it
    in `measured_by`. A count read from a key the evaluator does not
    return would be `0` for every model, and a criterion whose two
    sides are always zero passes every comparison. Measured on one
    model, the count under `rows` is `14`, which is the count the wwPDB
    report gives for it.

    Controlled here on a constructed record, so it needs no CCP4 and no
    coordinates.
    """
    # The full output's rows, outliers and not: the count is the rows
    # marked outlier, and the program's SUMMARY line is required.
    rows = {("A", 41, "", "", "PHE"): {"outlier": True},
            ("A", 42, "", "", "LEU"): {"outlier": False},
            ("B", 17, "", "", "THR"): {"outlier": True}}
    monkeypatch.setattr(cycle, "_fake_marker", None, raising=False)
    import depverdict.geometry.rotamer as rot
    monkeypatch.setattr(rot, "evaluate",
                        lambda m, outliers_only=False: {
                            "rows": rows, "ccp4_entry": "x", "version": "y",
                            "summary": "SUMMARY: 66.67% outliers "
                                       "(Goal: < 0.3%)"})
    monkeypatch.setattr(rot, "evaluator_version", lambda: "test")
    out = cycle.rotamer_outliers("anything.cif")
    assert out["n"] == 2, "the count is the number of rows marked outlier"
    assert out["residues"] == ["A/41", "B/17"]
    assert cycle.ROTAMER_ROWS_KEY in out["measured_by"]


def test_a_rotamer_record_without_its_row_key_raises_rather_than_reporting_zero(
        monkeypatch):
    """A record without its row key raises. It is not counted as zero.

    A record from `rotamer.evaluate` that lacks `rows` means the number
    of outliers was not measured, so `cycle.rotamer_outliers` raises
    `CycleAborted` rather than reporting none.
    """
    import depverdict.geometry.rotamer as rot
    monkeypatch.setattr(rot, "evaluate",
                        lambda m, outliers_only=False: {
                            "residues": [], "outliers": []})
    monkeypatch.setattr(rot, "evaluator_version", lambda: "test")
    with pytest.raises(cycle.CycleAborted) as exc:
        cycle.rotamer_outliers("anything.cif")
    assert "not zero outliers" in str(exc.value)


def test_a_criterion_absent_from_both_records_is_not_a_pass():
    j = cycle.judge({"clashing_pairs": 3}, {"clashing_pairs": 3})
    assert "clashscore" in j["not_evaluated"]
    assert "not a pass" in j["not_evaluated"]["clashscore"]
    assert j["verdicts"].get("clashscore") is None


def test_a_judge_with_nothing_to_compare_does_not_accept():
    """A judge given nothing to compare does not accept, and says that
    nothing was compared."""
    j = cycle.judge({}, {})
    assert j["accepted"] is False
    assert j["nothing_was_compared"] is True


def test_the_tolerance_is_the_programs_printed_precision():
    """A bar at zero would refuse a write for rounding alone."""
    from depverdict.validate import molprobity
    j = cycle.judge({"clashscore": 4.20}, {"clashscore": 4.21})
    assert j["verdicts"]["clashscore"] == "PASS"
    j2 = cycle.judge({"clashscore": 4.20}, {"clashscore": 4.22})
    assert j2["verdicts"]["clashscore"] == "FAIL"
    assert molprobity.TOLERANCE == 0.01


# --------------------------------------------------- the gate inside the loop

def test_the_DRIVER_consults_the_phase_gate(tmp_path, monkeypatch):
    """`driver.run` consults the phase gate.

    The phase controls call `phases.gate` directly. This one asserts
    that the loop calls it: a run records a phase verdict for every
    decision, so removing the gate from `driver.run` fails here.

    The setup is the case a ranking alone does not handle, a `choose`
    that offers a route the first phase does not own. The run records
    that the gate advanced the phase rather than running the work in
    the phase where it was offered.
    """
    d = decision()
    # `declash` belongs to `protein_discretionary`. The run starts in
    # `refine`, which does not own it.
    d["route"] = "declash"
    d["where"] = "A/1"
    out = loop(tmp_path, monkeypatch,
               states=[brief(SYNTH), brief(SYNTH)],
               decisions=[d])

    assert out.get("phase_gate") is True, out.get("phase_gate")
    # The gate was consulted: every decision has a verdict recorded.
    decisions = out.get("phase_decisions") or []
    assert decisions, (
        "the run recorded no phase verdict, so the gate was not "
        "consulted inside the loop: it can be deleted from "
        "driver.run and nothing will fail")
    # The phase advanced, because the first phase does not own `declash`.
    advances = out.get("phase_advances") or []
    assert advances, (
        f"the gate admitted a declash in the first phase without "
        f"advancing: {decisions}")
    assert advances[0]["left"] == "refine", advances
    assert "does not own" in str(advances[0].get("because")), advances


def test_turning_the_gate_OFF_is_recorded_as_unenforced(
        tmp_path, monkeypatch):
    """With the gate off, the run record says the phase order was not
    enforced.

    `phase_gate=False` is a legitimate choice for a caller doing its
    own ordering. The record then states it, so a run ordered by the
    ranking alone does not read as gated.
    """
    out = loop(tmp_path, monkeypatch,
               states=[brief(SYNTH), brief(SYNTH)],
               decisions=[decision()],
               phase_gate=False)
    assert out.get("phase_gate") is False
    assert out.get("phase_decisions") == []
    assert "not enforced" in str(out.get("phase_gate_off_means"))


# ----------------------------- a nested refinement record names what it ships

def _solve_success_keys():
    """Top-level keys of `external.solve`'s final return, read from source.

    Parsed rather than typed: a list held here would agree with itself
    whatever the function returns.
    """
    import ast
    src = (ROOT / "depverdict" / "refine" / "external.py").read_text()
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == "solve")
    best = None
    for node in ast.walk(fn):
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
            keys = [k.value for k in node.value.keys
                    if isinstance(k, ast.Constant)]
            if "ships" in keys:
                best = keys
    assert best, "the return that names an arm to ship was not found"
    return best


def test_the_refinement_record_names_its_model_under_a_key_the_driver_reads():
    """The arms' models sit one level down, where the driver does not look.

    Without a top-level key the two sets do not intersect, and a
    refinement that ran, passed its own gate and named an arm to ship is
    logged as having written nothing.
    """
    keys = _solve_success_keys()
    assert set(keys) & set(driver.MODEL_OUTPUT_KEYS), (keys,
                                                       driver.MODEL_OUTPUT_KEYS)
    assert "arms" in keys and "ships" in keys


def test_only_the_arm_named_to_ship_is_handed_on():
    from depverdict.refine import external
    arms = {"control": {"ran": True, "model": "/x/control.cif"},
            "restrained": {"ran": True, "model": "/x/restrained.cif"}}
    assert external.shipped_model(arms, "restrained") == "/x/restrained.cif"
    assert external.shipped_model(arms, "control") == "/x/control.cif"
    # No arm named, no model: both arms wrote one and neither is taken.
    assert external.shipped_model(arms, None) is None
    # A named arm that carries no model gives None, not the other arm's.
    assert external.shipped_model({"control": {"ran": False},
                                   "restrained": arms["restrained"]},
                                  "control") is None
    assert external.shipped_model({}, "restrained") is None


def test_a_record_shaped_like_the_refinements_is_taken_up(tmp_path,
                                                          monkeypatch):
    """The driver, given the refinement's own key set, sees the model.

    The stub returns every top-level key the real function returns, with
    the arms' models written to disk. The shipped arm's model is under
    the top-level `output` key, so the cycle is not read as NO_WRITE.
    """
    from depverdict.refine import external
    keys = _solve_success_keys()

    def like_solve(*, model, out_dir, **kw):
        out = pathlib.Path(out_dir)
        (out / "restrained").mkdir(parents=True, exist_ok=True)
        (out / "control").mkdir(parents=True, exist_ok=True)
        r = out / "restrained" / "refined.mmcif"
        c = out / "control" / "refined.mmcif"
        write_moved(model, r, shift=0.5, n=1)
        write_moved(model, c, shift=0.9, n=2)
        arms = {"restrained": {"ran": True, "model": str(r)},
                "control": {"ran": True, "model": str(c)}}
        ship = kw.get("ship")
        rec = {k: None for k in keys}
        rec.update({"ran": True, "model_in": str(model), "arms": arms,
                    "ships": ship,
                    "output": external.shipped_model(arms, ship)})
        return rec

    before = brief(SYNTH)
    row = run_one(tmp_path / "a", monkeypatch, states=[before, brief(SYNTH)],
                  op=like_solve, kwargs={"ship": "restrained"})
    assert row["model_out"] and pathlib.PurePath(row["model_out"]).as_posix(
    ).endswith("restrained/refined.mmcif"), row["model_out"]
    assert row["outcome"] != driver.NO_WRITE, row["why"]
    assert row["moved"]["atoms_moved"] == 1

    # With no arm named, nothing is taken up, although two models were
    # written beneath the record.
    row = run_one(tmp_path / "b", monkeypatch, states=[before],
                  op=like_solve, kwargs={"ship": None})
    assert row["model_out"] is None, row["model_out"]
    assert row["outcome"] == driver.NO_WRITE, row["outcome"]


# ------------------------------- a refused decision does not end the run

#: A decision the driver refuses before anything runs: it supplies an
#: argument the driver owns. Nothing about the stub operation is
#: involved, so the refusal is the driver's own.
def _refused_decision(**extra):
    kw = {"out_dir": "somewhere/else"}
    kw.update(extra)
    return decision(kwargs=kw)


def _run_with(tmp_path, monkeypatch, choose, *, states):
    patch(monkeypatch, resolved=stub_resolved(stub_call), states=states)
    return driver.run(str(SYNTH), choose, str(tmp_path / "run"),
                      reflections="data.mtz", secondary=False,
                      r_free_interval=0.0030)


def test_the_stub_decision_is_really_refused():
    """The fixture's premise, checked: without it every arm below is vacuous."""
    with pytest.raises(driver.DecisionRefused):
        driver._build_kwargs(stub_resolved(stub_call), _refused_decision(),
                             model=str(SYNTH), out_dir="o", maps=None,
                             reflections=None)


def test_a_refused_decision_does_not_close_the_other_routes(tmp_path,
                                                            monkeypatch):
    """One decision that cannot be executed, then one that can.

    A refused decision applies nothing, so the model and its state are
    what they were. The refusal is written to
    `decision_refusals.jsonl`, the run goes on to the next decision,
    and a run record is written.
    """
    out = loop(tmp_path, monkeypatch, states=[brief(SYNTH), brief(SYNTH)],
               decisions=[_refused_decision(), decision()])
    assert out["cycles_run"] == 1, out
    assert out["outcomes"] == [driver.ACCEPTED], out["outcomes"]
    assert out["decisions_refused"]["n"] == 1
    assert out["decisions_refused"]["entries"][0]["operation_id"] == "stub.op"
    assert "out_dir" in out["decisions_refused"]["entries"][0][
        "refused_because"]
    assert out["stop_reason"] != "decision_refused", out["stop_reason"]
    # The refusal is on disk, and the cycle that ran is the log's only row.
    refusals = (tmp_path / "run" / "decision_refusals.jsonl").read_text()
    assert len(refusals.splitlines()) == 1
    log = (tmp_path / "run" / "decision_log.jsonl").read_text()
    assert len([x for x in log.splitlines() if x.strip()]) == 1
    assert (tmp_path / "run" / "run_record.json").is_file()


def test_a_refusal_with_nothing_further_is_the_stop_reason(tmp_path,
                                                           monkeypatch):
    out = loop(tmp_path, monkeypatch, states=[brief(SYNTH)],
               decisions=[_refused_decision()])
    assert out["stop_reason"] == "decision_refused", out["stop_reason"]
    assert out["stop_reason"] in cycle.CRITERIA["stop_when"]
    assert out["cycles_run"] == 0
    assert out["model_changed"] is False
    assert "refused before anything was applied" in out["stop_detail"]
    assert "No further operation was then offered" in out["stop_detail"]
    # A run record exists after a refusal on the first cycle.
    assert (tmp_path / "run" / "run_record.json").is_file()


def test_a_run_with_no_refusal_says_zero_and_not_nothing(tmp_path,
                                                         monkeypatch):
    out = loop(tmp_path, monkeypatch, states=[brief(SYNTH)], decisions=[])
    assert out["decisions_refused"]["n"] == 0
    assert out["decisions_refused"]["log"] is None
    assert out["decisions_refused"]["entries"] == []


def test_the_caller_is_shown_what_was_refused(tmp_path, monkeypatch):
    """The entry sits beside the rows and carries the decision's identity."""
    seen = []
    queue = [_refused_decision(), None]

    def choose(state, history):
        seen.append([dict(h) for h in history])
        return queue.pop(0)

    _run_with(tmp_path, monkeypatch, choose, states=[brief(SYNTH)])
    assert seen[0] == []
    assert len(seen[1]) == 1
    entry = seen[1][0]
    assert entry["outcome"] == driver.DECISION_REFUSED
    assert entry["kept"] is False
    assert entry["decision"]["operation_id"] == "stub.op"
    # It is not one of the outcomes of a cycle, because none ran.
    assert driver.DECISION_REFUSED not in driver.OUTCOMES


def test_the_same_decision_refused_twice_ends_the_run(tmp_path,
                                                      monkeypatch):
    """A caller that does not read its history cannot loop for ever."""
    calls = []

    def choose(state, history):
        calls.append(len(history))
        return _refused_decision()

    out = _run_with(tmp_path, monkeypatch, choose, states=[brief(SYNTH)])
    assert out["stop_reason"] == "decision_refused"
    assert "proposed again" in out["stop_detail"], out["stop_detail"]
    assert len(calls) == 2, calls
    assert out["decisions_refused"]["n"] == 2
    assert out["cycles_run"] == 0


def test_a_caller_proposing_a_new_refused_decision_each_time_is_bounded(
        tmp_path, monkeypatch):
    monkeypatch.setattr(driver, "MAX_DECISIONS_REFUSED", 3)
    n = {"i": 0}

    def choose(state, history):
        n["i"] += 1
        return _refused_decision(marker=n["i"])

    out = _run_with(tmp_path, monkeypatch, choose, states=[brief(SYNTH)])
    assert out["stop_reason"] == "decision_refused"
    assert out["decisions_refused"]["n"] == 3, out["decisions_refused"]["n"]
    assert n["i"] == 3
    assert "the most a run allows" in out["stop_detail"], out["stop_detail"]


def test_the_policy_adapter_can_identify_a_refused_entry():
    """`decide_next` compares a proposal with what the history records.

    An entry it could not identify raises there, by design, so the entry
    has to carry an identity in the form that function reads: the
    caller's own key where it gave one, and the operation, site and
    arguments otherwise.
    """
    from depverdict.orchestrate import policy as P
    with_key = driver._refused_entry(
        {"operation_id": "geometry.angle", "where": "B/454",
         "kwargs": {}, "proposal_key": "KEY-1"}, ValueError("no map"), 1)
    assert P._key_of_history_row(with_key) == "KEY-1"
    bare = driver._refused_entry(
        {"operation_id": "geometry.angle", "where": "B/454",
         "kwargs": {"a": 1}}, ValueError("no map"), 1)
    assert P._key_of_history_row(bare) == P.proposal_key(
        "geometry.angle", "B/454", {"a": 1})
    # Two decisions differing only in an argument are two decisions.
    other = driver._refused_entry(
        {"operation_id": "geometry.angle", "where": "B/454",
         "kwargs": {"a": 2}}, ValueError("no map"), 1)
    assert bare["refusal_key"] != other["refusal_key"]



# ------------------------- a cycle that wrote nothing says what stopped it

def test_a_cycle_that_wrote_nothing_carries_the_operations_own_reason(
        tmp_path, monkeypatch):
    """The operation knows why it kept nothing, and the row says so.

    Two routes end this way: every refit declined by its density test,
    and neither arm of a refinement passing its gate. The reason is in
    the operation's own record and the row quotes it, so the log says
    what stopped the write and not only that nothing was written.
    """
    reason = ("neither arm both meets the gate and clears every "
              "restrained angle. restrained: failed the gate: clashscore "
              "rose, 7.29 to 7.42")

    def kept_nothing(*, model, out_dir, **kw):
        return {"output": None, "why": reason, "ran": True}

    row = run_one(tmp_path / "a", monkeypatch, states=[brief(SYNTH)],
                  op=kept_nothing)
    assert row["outcome"] == driver.NO_WRITE
    assert "What the operation said: " + reason in row["why"], row["why"]
    assert row["no_write"]["operation_said"] == reason

    # With no reason stated, none is invented and the field is None.
    def silent(*, model, out_dir, **kw):
        return {"output": None}

    row = run_one(tmp_path / "b", monkeypatch, states=[brief(SYNTH)],
                  op=silent)
    assert row["outcome"] == driver.NO_WRITE
    assert "What the operation said" not in row["why"], row["why"]
    assert row["no_write"]["operation_said"] is None

    # A long reason is quoted in part in `why` and kept whole in the
    # `no_write` block.
    def verbose(*, model, out_dir, **kw):
        return {"output": None, "why": "x" * 5000}

    row = run_one(tmp_path / "c", monkeypatch, states=[brief(SYNTH)],
                  op=verbose)
    assert len(row["no_write"]["operation_said"]) == 5000
    assert row["why"].count("x") == driver.OPERATION_REASON_MAX



# ------------------------------- the budget counts the cycles that wrote

def test_a_declined_proposal_does_not_spend_the_budget(tmp_path, monkeypatch):
    """A cycle that wrote nothing is not charged to the budget.

    Two declined proposals, then two that write, under a budget of two:
    the run reaches its budget on the second write, after four cycles,
    where counting every cycle would have stopped it after the two
    declines with nothing written.
    """
    states = [brief(SYNTH) for _ in range(10)]
    out = loop(tmp_path, monkeypatch, states=states,
               decisions=([decision(kwargs={"write": False, "declined": 1,
                                            "residue_index": i})
                           for i in range(2)]
                          + [decision(kwargs={"residue_index": 10 + i})
                             for i in range(3)]),
               max_cycles=2)
    assert out["stop_reason"] == "budget", out["stop_reason"]
    assert out["cycles_run"] == 4, out["outcomes"]
    assert out["cycles_accepted"] == 2
    assert "wrote a model" in out["stop_detail"]


def test_the_ceiling_ends_a_run_that_never_writes(tmp_path, monkeypatch):
    states = [brief(SYNTH) for _ in range(20)]
    out = loop(tmp_path, monkeypatch, states=states,
               decisions=[decision(kwargs={"write": False, "declined": 1,
                                           "residue_index": i})
                          for i in range(12)],
               max_cycles=2)
    assert out["stop_reason"] == "budget", out["stop_reason"]
    assert out["cycles_run"] == cycle.CYCLE_CEILING_FACTOR * 2
    assert "ceiling" in out["stop_detail"]


def test_improve_exits_non_zero_when_the_budget_stopped_it():
    # `--improve` takes its exit status from `endtoend.loop_status`, the
    # table the end-to-end chain reports through, so a budget stop exits
    # 3 on both routes. The status is read from that function rather
    # than from a literal in the command line's source.
    from depverdict import endtoend
    src = (pathlib.Path(driver.__file__).parent.parent / "cli.py").read_text()
    assert "_e2e.loop_status(res)" in src
    st = endtoend.loop_status({"stop_reason": "budget", "cycles_run": 3,
                               "cycles_accepted": 1, "model_changed": True})
    assert st["execution"] == "stopped" and st["exit"] == 3, st
