# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The rule for a correction toward the declared component (criteria
version 10), and the measurement it is kept on.

An operation whose claim is `declared_composition` makes the model agree
with the component it already names. Such a cycle is kept when the
corrected model agrees with that component, against its paired twin (the
same refinement without the correction) R-free is not worse beyond that
pair's interval and the clashscore is not higher by more than 1.0, and the
twin against the cycle's input meets the same two bars. Density is
reported and never decides. Every other operation is judged as before,
which the existing judge controls pin.

The judge arms here give the rule a NEUTRAL twin, one that measures as the
cycle's input, unless an arm says otherwise: the corrected model against
that twin is then the same comparison version 9 made against the input,
so each version 9 arm keeps its meaning. The arms that need a twin of
their own are in `tests/test_paired_twin_judge.py`. Every measurement
carries MolProbity's contact list, empty, and the twin names the atoms the
correction moved, so the local contact check counts none on either model
and decides nothing here (`tests/test_local_contact_check.py`).

The judge arms need nothing. The driver arms use the stub harness of
`tests/test_orchestrate_driver.py`. The measurement arms build residues
and a ligand from the dictionaries' own ideal coordinates; without the
monomer library, the CCD or RDKit they report NOT RUN.

On nothing: an operation that names no site, and an agreement that could
not be measured, leave the cycle NOT JUDGED.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import pathlib

import gemmi
import numpy as np
import pytest

from depverdict.orchestrate import catalogue, driver
from depverdict.refine import composition, cycle

HERE = pathlib.Path(__file__).resolve().parent


def _m(clash=3.0, rot=2.0, pairs=4, rfree=0.2500, **kw):
    out = {"clashscore": clash, "rotamer_outlier_percent": rot,
           "clashing_pairs": pairs, "rotamer_outliers": 2,
           "molprobity_clashes": 10, "ramachandran_outliers": 0,
           "r_free": rfree,
           "secondary_detail": {"molprobity_clashes": {
               "n": 0, "rows_unparsed": 0, "pairs": []}}}
    out.update(kw)
    return out


#: The atoms a stub correction names as moved.
MOVED = {"chain": "A", "seqid": 1, "icode": "", "code": "VAL",
         "atoms": ["CB", "CG1", "CG2", "HB"]}


def _neutral_twin(before, interval):
    """A twin that measures as the cycle's input: the refinement without
    the correction changed nothing."""
    return {"ran": True, "same_keywords": True,
            "measurement": dict(before),
            "interval_against_corrected": interval,
            "interval_against_input": interval,
            "moved_atoms": dict(MOVED)}


def _judge(before, after, agrees=True, interval=0.002, **kw):
    dc = {"agrees": agrees, "summary": "test"}
    dc.update(kw.pop("dc", {}))
    kw.setdefault("paired_twin", _neutral_twin(before, interval))
    return cycle.judge(before, after, r_free_interval=interval,
                       require=cycle.PRIMARY_CRITERIA,
                       declared_composition=dc, **kw)


# ---------------------------------------------------------------- the rule

def test_the_version_and_the_claim_are_declared_in_one_place():
    # Version 10 introduced this rule and versions 11 to 14 keep it: 11
    # and 12 change only the rule for a correction by zone refinement, 13
    # only the rule for a refinement, and 14 adds a bar on R-free against
    # the run's input that decides for every operation, this one included;
    # 15 changes only what the budget counts.
    assert cycle.CRITERIA_VERSION == 15
    assert (catalogue.CLAIM_DECLARED_COMPOSITION
            == cycle.CLAIM_DECLARED_COMPOSITION == "declared_composition")
    assert cycle.judged_as_declared_composition("declared_composition")
    assert cycle.judged_as_declared_composition(" Declared_Composition ")
    for other in ("restraint", "conformation", "refinement", "", None):
        assert not cycle.judged_as_declared_composition(other)
    assert "declared_composition" in cycle.CRITERIA["accept_a_cycle_when"]
    assert catalogue.CLAIM_DECLARED_COMPOSITION in catalogue._CLAIM_MEANS


def test_an_agreeing_correction_inside_its_bars_is_kept():
    v = _judge(_m(), _m(clash=3.5, rfree=0.2490))
    assert v["accepted"] is True and not v["not_judged"], v["reasons"]
    assert v["verdicts"]["declared_composition"] == "PASS"
    assert v["judged_as"].startswith("a correction toward the declared")
    assert v["declared_composition"]["agrees"] is True


def test_a_correction_that_does_not_agree_is_rejected():
    v = _judge(_m(), _m(), agrees=False)
    assert v["accepted"] is False and v["not_judged"] is False
    assert "declared_composition" in v["failed_criteria"], v


def test_an_agreement_not_measured_is_not_judged():
    v = _judge(_m(), _m(), agrees=None, dc={"why": "no CCD here"})
    assert v["accepted"] is False and v["not_judged"] is True
    assert "declared_composition" in v["required_but_not_compared"]
    assert any("no CCD here" in r for r in v["reasons"])


def test_the_clashscore_bar_is_one_unit_and_a_rise_of_exactly_one_keeps():
    keep = _judge(_m(clash=3.96), _m(clash=4.96))
    assert keep["accepted"] is True, keep["reasons"]
    # Version 10: the corrected model against its twin decides; the
    # input-to-corrected clashscore (+1.00, past the printed precision) is
    # reported as ADVISORY.
    assert keep["verdicts"]["clashscore_against_twin"] == "PASS"
    assert keep["verdicts"]["clashscore"] == "ADVISORY"
    drop = _judge(_m(clash=3.96), _m(clash=4.97))
    assert drop["accepted"] is False and not drop["not_judged"]
    # Version 10: the deciding comparison is the corrected model against
    # its twin; the input-to-corrected clashscore is reported (ADVISORY).
    assert drop["failed_criteria"] == ["clashscore_against_twin"], \
        drop["failed_criteria"]
    assert drop["verdicts"]["clashscore"] == "ADVISORY"
    # The same 0.5 rise rejects a local correction, which is judged at the
    # programs' printed precision: the bar is this rule's alone.
    local = cycle.judge(_m(clash=3.0), _m(clash=3.5), r_free_interval=0.002,
                        require=cycle.PRIMARY_CRITERIA)
    assert local["accepted"] is False


def test_r_free_decides_on_the_cycle_s_own_interval():
    inside = _judge(_m(rfree=0.2500), _m(rfree=0.2515), interval=0.002)
    assert inside["accepted"] is True, inside["reasons"]
    past = _judge(_m(rfree=0.2500), _m(rfree=0.2530), interval=0.002)
    assert past["accepted"] is False and not past["not_judged"]
    # Version 10: the pair's own interval is the twin's with the corrected
    # model; with a neutral twin that is the version 9 comparison.
    assert "r_free_against_twin" in past["failed_criteria"]
    fell = _judge(_m(rfree=0.2500), _m(rfree=0.2480), interval=None)
    assert fell["accepted"] is True, fell["reasons"]


def test_r_free_unmeasured_or_a_rise_without_an_interval_is_not_a_pass():
    for before, after, interval in (
            (_m(rfree=None), _m(rfree=0.25), 0.002),
            (_m(rfree=0.25), _m(rfree=None), 0.002),
            (_m(rfree=0.2500), _m(rfree=0.2501), None)):
        v = _judge(before, after, interval=interval)
        assert v["accepted"] is False and v["not_judged"] is True, v
        # Version 10 names the twin comparison that could not be made.
        assert {"r_free_against_twin", "twin_r_free_against_input"} & set(
            v["required_but_not_compared"]), v


def test_the_clashscore_not_compared_is_not_judged():
    before, after = _m(), _m()
    del before["clashscore"], after["clashscore"]
    v = _judge(before, after)
    assert v["accepted"] is False and v["not_judged"] is True
    assert "clashscore" in v["required_but_not_compared"]


def test_every_other_criterion_is_advisory():
    v = _judge(_m(rot=2.0, pairs=4, molprobity_clashes=10),
               _m(rot=5.0, pairs=9, molprobity_clashes=14,
                  rotamer_outliers=6))
    assert v["accepted"] is True, v["reasons"]
    for key in ("rotamer_outlier_percent", "clashing_pairs",
                "rotamer_outliers"):
        assert v["verdicts"][key] == "ADVISORY", (key, v["verdicts"])


def test_r_free_against_the_input_is_reported_and_does_not_decide():
    # The comparison with the run's input on the pair's interval is
    # reported and does not decide this rule. The bar on R-free against the
    # run's input (version 14) decides every operation, this one included,
    # so the rise here (+0.0004 past an interval of 0.0002) is inside that
    # bar; a rise past it rejects.
    v = _judge(_m(rfree=0.2500), _m(rfree=0.2504),
               against_input={"before": 0.2500, "after": 0.2504,
                              "interval": 0.0002})
    assert v["accepted"] is True, v["reasons"]
    assert "r_free_against_input" in v["advisory"]
    past = _judge(_m(rfree=0.2500), _m(rfree=0.2506),
                  against_input={"before": 0.2500, "after": 0.2506,
                                 "interval": 0.0002})
    assert past["accepted"] is False
    assert past["verdicts"][cycle.R_FREE_AGAINST_INPUT_KEY] == "FAIL"
    # The same input comparison rejects a local correction.
    local = cycle.judge(_m(rfree=0.25), _m(rfree=0.25), r_free_interval=0.002,
                        require=cycle.PRIMARY_CRITERIA,
                        against_input={"before": 0.24, "after": 0.25,
                                       "interval": 0.002})
    assert local["accepted"] is False


def test_density_never_changes_the_verdict():
    grid = [None, {"omit_rscc": 0.95}, {"omit_rscc": -0.5},
            {"sigma_at_atoms": [-9.0, -9.0]}, {"anything": "at all"}]
    for before, after, agrees in ((_m(), _m(clash=3.9), True),
                                  (_m(), _m(clash=4.5), True),
                                  (_m(), _m(), False),
                                  (_m(), _m(), None)):
        got = {json.dumps(_judge(before, after, agrees=agrees,
                                 dc={"density": d})["accepted"])
               for d in grid}
        assert len(got) == 1, (before, after, agrees, got)
    v = _judge(_m(), _m(), dc={"density": {"omit_rscc": 0.1}})
    assert v["declared_composition"]["density_reported"] == {
        "omit_rscc": 0.1}
    assert "density" not in v["declared_composition"]["measured"]


def test_combining_the_rule_with_another_rule_is_refused():
    with pytest.raises(ValueError):
        _judge(_m(), _m(), refinement=True)
    with pytest.raises(ValueError):
        _judge(_m(), _m(), standard_geometry=True)


def test_without_the_flag_no_record_names_the_rule():
    v = cycle.judge(_m(), _m(), r_free_interval=0.002,
                    require=cycle.PRIMARY_CRITERIA)
    assert v["declared_composition"] is None
    assert "declared_composition" not in v["verdicts"]
    assert "declared_composition" not in v["not_evaluated"]


# ------------------------------------------------------- through the driver

def _H():
    spec = importlib.util.spec_from_file_location(
        "test_orchestrate_driver", HERE / "test_orchestrate_driver.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _round(tmp_path, monkeypatch, agrees, *, claim="declared_composition",
           name="run"):
    H = _H()
    sites = [{"chain": "A", "seqid": 1, "kind": "residue"}]

    def call(**kw):
        rec = H.stub_call(**kw)
        rec["corrects_toward"] = sites
        rec["moved_atoms"] = dict(MOVED)
        rec["density"] = {"omit_rscc": 0.42}
        # Version 10 judges against the paired twin, so the stub writes
        # one: the input unmoved, refined by nothing, as a baseline that
        # changed nothing. Without it every arm here is NOT JUDGED.
        twin = pathlib.Path(kw["out_dir"]) / "paired_baseline" / "twin.cif"
        H.write_moved(kw["model"], twin, shift=0.0)
        rec["paired_baseline"] = {"ran": True, "xyzout": str(twin),
                                  "same_keywords": True}
        return rec

    seen = []

    def agreement(model, s):
        seen.append((str(model), s))
        return {"agrees": agrees, "summary": "stub", "why": "stub"}

    resolved = copy.deepcopy(H.stub_resolved(fn=call))
    resolved["record"]["claim"] = claim
    H.patch(monkeypatch, resolved=resolved,
            states=[H.brief(H.SYNTH), H.brief(H.SYNTH)])
    monkeypatch.setattr(composition, "agreement", agreement)
    for fn in ("clashing_pairs", "rotamer_outliers", "molprobity_clashes",
               "ramachandran_outliers"):
        # MolProbity's contact list is recorded, empty: the local contact
        # check counts none on either model and decides nothing here.
        monkeypatch.setattr(cycle, fn, lambda model, copy=None: {
            "n": 3, "rows_unparsed": 0, "pairs": []})
    seq = [H.decision()]
    driver.run(str(H.SYNTH), lambda s, rows: seq.pop(0) if seq else None,
               str(tmp_path / name), reflections="data.mtz", secondary=True)
    rows = [json.loads(x) for x in
            (tmp_path / name / "decision_log.jsonl").read_text().splitlines()
            if x.strip()]
    return rows, seen, sites


@pytest.mark.parametrize("agrees,outcome", [
    (True, driver.ACCEPTED), (False, driver.ROLLED_BACK),
    (None, driver.NOT_JUDGED)])
def test_the_driver_measures_the_sites_the_operation_names(
        tmp_path, monkeypatch, agrees, outcome):
    rows, seen, sites = _round(tmp_path, monkeypatch, agrees)
    assert len(rows) == 1, rows
    assert rows[0]["outcome"] == outcome, rows[0]["why"]
    # Measured on the written model and on the input, at the named sites.
    assert len(seen) == 2 and all(s == sites for _, s in seen), seen
    assert seen[0][0] != seen[1][0]
    v = rows[0]["verdict"]
    assert v["judged_as"].startswith("a correction toward the declared")
    assert v["declared_composition"]["density_reported"] == {
        "omit_rscc": 0.42}


def test_another_claim_is_not_measured_for_agreement(tmp_path, monkeypatch):
    rows, seen, _ = _round(tmp_path, monkeypatch, True, claim="conformation")
    assert seen == [] and rows[0]["verdict"]["declared_composition"] is None


# ----------------------------------------------------------- the measurement

def _library_or_skip(*codes):
    from depverdict.geometry import library
    try:
        ml = library.monomer_lib(list(codes))
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no monomer library here ({exc})")
    missing = [c for c in codes if c not in library.loaded_components(ml)]
    if missing:
        pytest.skip(f"NOT RUN, not a pass: the library here has no {missing}")
    return ml


def _residue_model(tmp_path, code, *, mirror=False, name="r.cif"):
    """One residue from the monomer library's own coordinates, as a polymer
    chain. `mirror` reflects every atom through a plane, which inverts
    every centre."""
    ml = _library_or_skip(code)
    cc = ml.monomers[code]
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch, r = gemmi.Model("1"), gemmi.Chain("A"), gemmi.Residue()
    r.name, r.seqid, r.het_flag = code, gemmi.SeqId(1, " "), "A"
    for a in cc.atoms:
        if a.is_hydrogen() or a.id == "OXT":
            continue
        at = gemmi.Atom()
        at.name, at.element = a.id, a.el
        x, y, z = a.xyz.x, a.xyz.y, a.xyz.z
        at.pos = gemmi.Position(-x if mirror else x, y, z)
        at.occ, at.b_iso = 1.0, 20.0
        r.add_atom(at)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    p = tmp_path / name
    st.make_mmcif_document().write_file(str(p))
    return str(p)


def test_a_residue_s_hand_is_read_against_the_library():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        site = [{"chain": "A", "seqid": 1, "kind": "residue"}]
        ok = composition.agreement(_residue_model(d, "SER", name="l.cif"),
                                   site)
        assert ok["agrees"] is True, ok
        bad = composition.agreement(
            _residue_model(d, "SER", mirror=True, name="m.cif"), site)
        assert bad["agrees"] is False, bad
        # A D code declares the other hand, so its ideal residue agrees
        # with it and its mirror image does not.
        _library_or_skip("DSN")
        d_ok = composition.agreement(_residue_model(d, "DSN", name="d.cif"),
                                     site)
        assert d_ok["agrees"] is True, d_ok
        assert d_ok["sites"][0]["library_declares"] != \
            ok["sites"][0]["library_declares"]
        gly = composition.agreement(_residue_model(d, "GLY", name="g.cif"),
                                    site)
        assert gly["agrees"] is None, gly
        wrong = composition.agreement(
            _residue_model(d, "SER", name="w.cif"),
            [{**site[0], "code": "ALA"}])
        assert wrong["agrees"] is None and "carries SER" in wrong["why"]


def test_no_site_named_is_not_measured(tmp_path):
    got = composition.agreement(_residue_model(tmp_path, "SER"), [])
    assert got["agrees"] is None and "named no site" in got["why"]


def _ligand_model(tmp_path, code, *, mirror=False):
    pytest.importorskip("rdkit")
    from depverdict.ligand import ccd
    try:
        c = ccd.shared()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no CCD here ({exc})")
    if code not in c:
        pytest.skip(f"NOT RUN, not a pass: the CCD here has no {code}")
    b = gemmi.cif.read_string(c.block_text(code)).sole_block()
    t = b.find("_chem_comp_atom.", ["atom_id", "type_symbol",
                                    "pdbx_model_Cartn_x_ideal",
                                    "pdbx_model_Cartn_y_ideal",
                                    "pdbx_model_Cartn_z_ideal"])
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch, r = gemmi.Model("1"), gemmi.Chain("B"), gemmi.Residue()
    r.name, r.seqid, r.het_flag = code, gemmi.SeqId(1, " "), "H"
    for row in t:
        if row[1].upper() == "H":
            continue
        x = np.array([float(row[k]) for k in (2, 3, 4)])
        if mirror:
            x[0] = -x[0]
        at = gemmi.Atom()
        at.name, at.element = gemmi.cif.as_string(row[0]), gemmi.Element(
            row[1])
        at.pos, at.occ, at.b_iso = gemmi.Position(*(x + 10.0)), 1.0, 30.0
        r.add_atom(at)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    p = tmp_path / f"{code}_{int(mirror)}.cif"
    st.make_mmcif_document().write_file(str(p))
    return str(p)


def test_a_ligand_s_hand_is_read_against_the_dictionary(tmp_path):
    site = [{"chain": "B", "seqid": 1, "kind": "ligand", "code": "AIX"}]
    ok = composition.agreement(_ligand_model(tmp_path, "AIX"), site)
    assert ok["agrees"] is True, ok
    bad = composition.agreement(_ligand_model(tmp_path, "AIX", mirror=True),
                                site)
    assert bad["agrees"] is False, bad
    assert set(bad["sites"][0]["differ_at"]) == {"C4", "C12", "C13", "C14"}


def test_the_stated_rule_says_the_bar_on_the_runs_input_decides():
    """The recorded statement of this rule names the two comparisons of
    R-free with the run's input apart: the paired one is advisory, the bar
    decides. A claim that both are advisory contradicts the judge."""
    text = " ".join(str(cycle.CRITERIA).split())
    assert ("the paired comparison of R-free with the run's input are "
            "reported as ADVISORY") in text
    assert f"The bar on R-free above the run's input (`{cycle.R_FREE_AGAINST_INPUT_KEY}`" in text
    assert "and R-free against the run's input are reported as ADVISORY" not in text
