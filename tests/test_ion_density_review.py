# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The review of an undeclared ion against its own difference density.

An ion the depositor did not declare structural is reviewed in the
solvent phase against mFo-DFc at its own position and removed only where
the map refutes it, below `phases.ION_REFUTED_SIGMA`. A declared ion is
never removed by the loop.

The fixtures are built here with gemmi: a three-residue chain, a water,
a zinc, a sodium and a sulfate in a P1 cell, and map coefficients
computed from the model. The "observed" map is the structure factors of
the model without whatever the map is meant to refute, so the difference
map holds a hole of known depth at that site and nothing elsewhere but a
reference water. No CCP4 program, network or case structure is used; the
state brief's judging quantities are stubbed as in the driver suite,
while the ion measurement in it comes from `state.per_residue_fit` on the
fixture map.

Covered: the state's measurement, the policy's proposal, the phase
gate's admission and refusals, the prune operation's removal by name,
and the driver keeping the removal and rolling back a write that loses
any other ligand atom.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import gemmi
import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from depverdict.diagnose.density import Maps                    # noqa: E402
from depverdict.ligand import inventory as INV                  # noqa: E402
from depverdict.orchestrate import driver as D                  # noqa: E402
from depverdict.orchestrate import phases as PH                 # noqa: E402
from depverdict.orchestrate import policy as P                  # noqa: E402
from depverdict.orchestrate import state as S                   # noqa: E402
from depverdict.refine import run as RUN                        # noqa: E402

D_MIN = 2.5
ZN, NA = "Z/301", "Z/302"


# ------------------------------------------------------------- fixtures

def _residue(name, seq, atoms, het=False):
    r = gemmi.Residue()
    r.name, r.seqid = name, gemmi.SeqId(str(seq))
    r.het_flag = "H" if het else "A"
    for an, el, xyz in atoms:
        a = gemmi.Atom()
        a.name, a.element = an, gemmi.Element(el)
        a.pos, a.occ, a.b_iso = gemmi.Position(*xyz), 1.0, 20.0
        r.add_atom(a)
    return r


def structure(*, zinc=True, sodium=True, sulfate=True, extra_water=False):
    """The model, or a variant of it the map is computed from."""
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(30, 30, 30, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    a = gemmi.Chain("A")
    for i in range(3):
        x = 4.0 + 3.8 * i
        a.add_residue(_residue("GLY", i + 1, [
            ("N", "N", (x, 5.0, 5.0)), ("CA", "C", (x + 1.45, 5.0, 5.0)),
            ("C", "C", (x + 2.0, 6.4, 5.0)), ("O", "O", (x + 1.3, 7.4, 5.0))]))
    a.add_residue(_residue("HOH", 901, [("O", "O", (6.0, 14.0, 12.0))],
                           het=True))
    if extra_water:
        a.add_residue(_residue("HOH", 902, [("O", "O", (24.0, 6.0, 24.0))],
                               het=True))
    m.add_chain(a)
    z = gemmi.Chain("Z")
    if zinc:
        z.add_residue(_residue("ZN", 301, [("ZN", "Zn", (20.0, 20.0, 20.0))],
                               het=True))
    if sodium:
        z.add_residue(_residue("NA", 302, [("NA", "Na", (10.0, 22.0, 18.0))],
                               het=True))
    if sulfate:
        z.add_residue(_residue("SO4", 401, [
            ("S", "S", (22.0, 9.0, 14.0)), ("O1", "O", (23.4, 9.0, 14.0)),
            ("O2", "O", (21.5, 10.3, 14.0)), ("O3", "O", (21.5, 8.3, 15.2)),
            ("O4", "O", (21.5, 8.3, 12.8))], het=True))
    m.add_chain(z)
    st.add_model(m)
    st.setup_entities()
    return st


def write(st, path):
    st.setup_entities()
    doc = st.make_mmcif_document()
    doc.sole_block().set_pair("_entry.id", "IONS")
    doc.write_file(str(path))
    return str(path)


def _fc(st, hkls):
    st.setup_cell_images()
    calc = gemmi.StructureFactorCalculatorX(st.cell)
    return np.array([calc.calculate_sf_from_model(st[0], h) for h in hkls])


def map_coefficients(path, observed, model):
    """FWT = Fc(observed), DELFWT = Fc(observed) - Fc(model)."""
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = gemmi.find_spacegroup_by_name("P 1")
    mtz.set_cell_for_all(model.cell)
    mtz.add_dataset("maps")
    for lbl, typ in (("FWT", "F"), ("PHWT", "P"),
                     ("DELFWT", "F"), ("PHDELWT", "P")):
        mtz.add_column(lbl, typ)
    hkls = [tuple(int(v) for v in h) for h in gemmi.make_miller_array(
        model.cell, mtz.spacegroup, D_MIN, 50.0)]
    fo, fm = _fc(observed, hkls), _fc(model, hkls)
    diff = fo - fm
    rows = [[h, k, l, abs(a), math.degrees(math.atan2(a.imag, a.real)),
             abs(d), math.degrees(math.atan2(d.imag, d.real))]
            for (h, k, l), a, d in zip(hkls, fo, diff)]
    mtz.set_data(np.array(rows, dtype="float32"))
    mtz.write_to_file(str(path))
    return str(path)


@pytest.fixture()
def case(tmp_path):
    """The model with a zinc the map refutes and a sodium it supports."""
    d = tmp_path / "in"
    d.mkdir()
    model = write(structure(), d / "ions.cif")
    maps = map_coefficients(d / "ions_maps.mtz",
                            structure(zinc=False, extra_water=True),
                            structure())
    return {"dir": tmp_path, "model": model, "maps": maps}


def measured_state(model, maps):
    """The two nodes the review reads, measured by the state's own code
    on the fixture map."""
    st = gemmi.read_structure(model)
    st.setup_entities()
    mo = Maps(maps)
    mo.assert_matches_model(st)
    return {"monatomic_ions": S._monatomic_ions(st),
            "non_polymer": S.per_residue_fit(st, mo, 20.0)["non_polymer"]}


def brief_for(model, maps):
    """A state brief: the driver suite's stub for the judging quantities,
    with the ion review's nodes measured on the fixture map."""
    import test_orchestrate_driver as T
    b = T.brief(model)
    m = measured_state(model, maps)
    b["model"]["monatomic_ions"] = m["monatomic_ions"]
    b["maps_used"] = S.measured(maps, "a fixture")
    b["density"] = {"per_residue_fit": {"non_polymer": m["non_polymer"]}}
    return b


def _row(node, where):
    return next(r for r in node["value"] if r["where"] == where)


# ----------------------------------------------- the state's measurement

def test_the_state_measures_mfo_dfc_at_each_ion(case):
    """The measurement the review rests on: `min_fofc_sigma` per
    non-polymer residue, and the list of monatomic ions, both from the
    state record's own code."""
    m = measured_state(case["model"], case["maps"])
    assert [i["where"] for i in m["monatomic_ions"]] == [ZN, NA], m
    zn, na = _row(m["non_polymer"], ZN), _row(m["non_polymer"], NA)
    so4 = _row(m["non_polymer"], "Z/401")
    print(f"\nmFo-DFc: zinc {zn['min_fofc_sigma']}, sodium "
          f"{na['min_fofc_sigma']}, sulfate {so4['min_fofc_sigma']}; "
          f"bar {PH.ION_REFUTED_SIGMA}")
    assert zn["min_fofc_sigma"] < PH.ION_REFUTED_SIGMA, zn
    assert na["min_fofc_sigma"] > PH.ION_REFUTED_SIGMA, na
    assert "Z/401" not in {i["where"] for i in m["monatomic_ions"]}


# ------------------------------------------------------- the loop, whole

def run_loop(case, monkeypatch, *, structural_ions=None, sub="run"):
    """`driver.run` with the package's own policy and the real prune
    operation. `state_of` measures whichever model it is asked about on
    the fixture map; the judging quantities are the driver suite's
    stub, equal before and after, so a write is judged and kept."""
    import test_orchestrate_driver as T
    maps = case["maps"]

    def fake_state_of(model, **kw):
        b = brief_for(model, maps)
        b["global_fit"]["recalculated"]["map_coefficients"] = \
            T.node(maps)
        return b
    monkeypatch.setattr(D, "state_of", fake_state_of)
    out = case["dir"] / sub
    summary = D.run(case["model"], P.chooser(), str(out), maps=maps,
                    r_free_interval=0.0030, secondary=False,
                    structural_ions=structural_ions)
    log = out / "decision_log.jsonl"
    rows = ([json.loads(x) for x in log.read_text().splitlines()
             if x.strip()] if log.is_file() else [])
    return summary, rows


def _final_model(summary, case):
    return summary.get("model_out") or case["model"]


def _residues(path):
    st = gemmi.read_structure(str(path))
    return {f"{ch.name}/{r.seqid.num}": r.name for ch in st[0] for r in ch}


def test_an_undeclared_ion_the_density_refutes_is_proposed_removed_and_recorded(
        case, monkeypatch):
    """The zinc is undeclared and sits in a -64 sigma hole: the policy
    proposes its removal by name, the gate admits it in the solvent
    phase, the prune operation removes it and nothing else, the driver
    keeps the cycle, and the record carries the measurement at each
    step. The sodium, undeclared and supported, is kept."""
    summary, rows = run_loop(case, monkeypatch)
    ion_rows = [r for r in rows if (r.get("decision") or {}).get(
        "operation_id") == "solvent.prune"]
    assert len(ion_rows) == 1, [r.get("decision") for r in rows]
    row = ion_rows[0]
    dec = row["decision"]
    assert dec["branch"].startswith("S16_"), dec["branch"]
    assert dec["kwargs_given"]["ions_to_remove"] == [["Z", 301]], dec
    assert dec["kwargs_given"]["remove_waters"] is False, dec
    assert row["outcome"] == D.ACCEPTED, (row["outcome"], row.get("why"))

    # Removed: the zinc and nothing else.
    final = _residues(_final_model(summary, case))
    before = _residues(case["model"])
    assert ZN in before and ZN not in final, final
    assert set(before) - set(final) == {ZN}, set(before) - set(final)

    # Recorded with the measurement: the branch's justification, the
    # gate's verdict, the preservation record and the operation's own
    # sample at the site.
    fofc = [f for f in dec["fired_on"]
            if f["quantity"].endswith(".min_fofc_sigma")]
    assert len(fofc) == 1 and fofc[0]["value"] < PH.ION_REFUTED_SIGMA, fofc
    assert fofc[0]["threshold"] == PH.ION_REFUTED_SIGMA, fofc
    gate = [v for v in summary["phase_decisions"]
            if v.get("admitted") and v.get("ions")]
    assert gate and gate[-1]["phase"] == "solvent", summary["phase_decisions"]
    assert gate[-1]["ions_admitted_for_removal"] == [ZN], gate[-1]
    assert gate[-1]["ions"][0]["min_fofc_sigma"] == fofc[0]["value"]
    assert gate[-1]["ions"][0]["authority"] == "the difference map"
    assert row["ligands_preserved"]["preserved"] is True, row
    assert row["ligands_preserved"]["ions"]["removed_as_decided"] == [ZN]
    rec = json.loads(pathlib.Path(row["operation"]["record"]).read_text())
    assert rec["ions_removed"] == 1 and rec["waters_removed"] == 0, rec
    assert rec["ions_named"][0]["where"] == ZN
    assert rec["ions_named"][0]["map_fofc_sigma"] < PH.ION_REFUTED_SIGMA

    # The run's question names what the review removed.
    qs = [q["choice"] for q in summary["questions_for_the_depositor"]
          if (q.get("choice") or {}).get("question", "").startswith(
              "Which of the modelled ions")]
    assert qs and "The review removed 1: Z/301" in qs[0]["why_asked"][0], qs


def test_an_undeclared_ion_the_density_supports_is_kept(case, monkeypatch):
    """The sodium is undeclared and sits at +0.2 sigma in the difference
    map. The policy reviews it and proposes nothing for it; with the
    zinc declared, the run removes no ion at all."""
    b = brief_for(case["model"], case["maps"])
    b["inputs"] = {"structural_ions": PH.structural_ions_input(
        frozenset({ZN}))}
    d = P.decide(b)
    hits = [r for r in d["recommended"] + d["not_recommended"]
            if r["branch"].startswith("S16_")]
    assert len(hits) == 1 and hits[0]["action"] == P.NO_OPERATION, hits
    assert hits[0]["ions_reviewed"] == [
        {"where": NA, "min_fofc_sigma": hits[0]["ions_reviewed"][0][
            "min_fofc_sigma"], "verdict": "not refuted"}], hits
    assert hits[0]["ions_reviewed"][0]["min_fofc_sigma"] > \
        PH.ION_REFUTED_SIGMA
    assert P.verify_justifications(d, b)["failed"] == 0

    summary, rows = run_loop(case, monkeypatch, structural_ions=ZN)
    assert not [r for r in rows if (r.get("decision") or {}).get(
        "operation_id") == "solvent.prune"], rows
    final = _residues(_final_model(summary, case))
    assert final == _residues(case["model"]), final


def test_a_declared_ion_the_density_refutes_is_kept(case, monkeypatch):
    """The zinc sits in the same -64 sigma hole and is declared. The
    policy proposes nothing, the gate refuses a removal offered by any
    other chooser, and the run ends with the zinc in the model."""
    b = brief_for(case["model"], case["maps"])
    b["inputs"] = {"structural_ions": PH.structural_ions_input(
        frozenset({ZN, NA}))}
    d = P.decide(b)
    hits = [r for r in d["recommended"] + d["not_recommended"]
            if r["branch"].startswith("S16_")]
    assert len(hits) == 1 and hits[0]["action"] == P.NO_OPERATION, hits
    assert "declared every one structural" in hits[0]["because"]

    v = PH.gate({"route": "prune_solvent", "where": "",
                 "kwargs": {"ions_to_remove": [["Z", 301]]}},
                model=case["model"], phase_name="solvent",
                structural_ions=frozenset({ZN}),
                ion_density=PH.ion_density_from_state(b))
    assert v["admitted"] is False, v
    assert v["refused_by"] == "the structural-ion protection", v
    assert v["ion"]["declared"] is True and v["ion"]["min_fofc_sigma"] < \
        PH.ION_REFUTED_SIGMA, v["ion"]
    assert "depositor declared" in v["because"], v

    summary, rows = run_loop(case, monkeypatch, structural_ions=f"{ZN},{NA}")
    assert not [r for r in rows if (r.get("decision") or {}).get(
        "operation_id") == "solvent.prune"], rows
    assert ZN in _residues(_final_model(summary, case))


# ---------------------------------------- the driver's preservation check

def _without(model, dest, *, residues=(), atoms=()):
    """A copy of `model` lacking whole residues and single atoms."""
    st = gemmi.read_structure(str(model))
    for ch in st[0]:
        for i in reversed(range(len(ch))):
            r = ch[i]
            key = f"{ch.name}/{r.seqid.num}"
            if key in residues:
                del ch[i]
                continue
            for j in reversed(range(len(r))):
                if (key, r[j].name) in atoms:
                    del r[j]
    return write(st, dest)


def _iterate_with_stub(case, monkeypatch, *, lose_residues, lose_atoms=(),
                       admitted=(ZN,), sub="it"):
    """One cycle of a decision naming the zinc in `ions_to_remove`,
    through a stub operation that writes the model without what it is
    told to lose. The judge's states are equal, so only the
    preservation check can refuse the write."""
    import test_orchestrate_driver as T

    def lose(*, model, out_dir, **kw):
        out = pathlib.Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        return {"output": _without(model, out / "pruned.cif",
                                   residues=lose_residues,
                                   atoms=lose_atoms)}
    T.patch(monkeypatch, resolved=T.stub_resolved(lose),
            states=[T.brief(case["model"])])
    dec = T.decision(route="prune_solvent", where="",
                     kwargs={"ions_to_remove": [["Z", 301]]})
    return D.iterate(case["model"], dec, str(case["dir"] / sub),
                     state_before=T.brief(case["model"]), secondary=False,
                     r_free_interval=0.0030, iteration=1,
                     ions_admitted_for_removal=list(admitted))


def test_the_named_ion_alone_leaving_is_kept(case, monkeypatch):
    """The decision names the zinc and the gate admitted it: the write
    that removes exactly the zinc passes the preservation check."""
    row = _iterate_with_stub(case, monkeypatch, lose_residues={ZN})
    assert row["outcome"] == D.ACCEPTED, (row["outcome"], row.get("why"))
    assert row["ligands_preserved"]["preserved"] is True
    assert row["ligands_preserved"]["ions"]["removed_as_decided"] == [ZN]


@pytest.mark.parametrize("lost", [
    {"residues": {ZN, NA}},
    {"residues": {ZN}, "atoms": {("Z/401", "O1")}},
], ids=["another_ion", "an_atom_of_another_ligand"])
def test_a_cycle_naming_one_ion_that_loses_another_ligand_atom_is_rolled_back(
        case, monkeypatch, lost):
    """The exemption covers exactly the named ion. A write that also
    loses the sodium, or one oxygen of the sulfate, is rolled back, and
    the reason names that loss and not the zinc."""
    row = _iterate_with_stub(case, monkeypatch,
                             lose_residues=lost["residues"],
                             lose_atoms=lost.get("atoms", ()))
    assert row["outcome"] == D.ROLLED_BACK, (row["outcome"], row.get("why"))
    assert row["ligands_preserved"]["preserved"] is False
    assert row["ligands_preserved"]["ions"]["removed_as_decided"] == [ZN]
    why = row["ligands_preserved"]["why"]
    if "atoms" in lost:
        assert "atoms_lost" in why and "instances_lost" not in why, why
    else:
        assert "instances_lost" in why and "2 -> 1" in why, why


def test_an_ion_the_gate_did_not_admit_is_not_exempt(case, monkeypatch):
    """With no admission from the gate, as when the gate is off, the
    named ion's loss is a loss and the write is rolled back."""
    row = _iterate_with_stub(case, monkeypatch, lose_residues={ZN},
                             admitted=())
    assert row["outcome"] == D.ROLLED_BACK, (row["outcome"], row.get("why"))
    assert row["ligands_preserved"]["ions"][
        "admitted_by_the_structural_ion_protection"] == []


# ------------------------------------------------------------ the gate

def test_the_solvent_phase_admits_the_prune_route_on_an_ion_and_no_other_phase_does(
        case):
    """An ion's subject is `ligand`; the review runs in the solvent
    phase, which names the prune route for a monatomic ion."""
    b = brief_for(case["model"], case["maps"])
    dens = PH.ion_density_from_state(b)
    on_site = {"route": "prune_solvent", "where": ZN,
               "kwargs": {"ions_to_remove": [["Z", 301]]}}
    v = PH.gate(on_site, model=case["model"], phase_name="solvent",
                ion_density=dens)
    assert v["admitted"] is True, v
    assert "monatomic ion" in v["because"], v
    assert v["ions_admitted_for_removal"] == [ZN], v
    early = PH.gate(on_site, model=case["model"], phase_name="ligand",
                    ion_density=dens)
    assert early["admitted"] is False and early["owned_instead_by"] == [
        "solvent"], early
    assert [p.name for p in PH.PHASES if p.admits_on_an_ion(
        "prune_solvent")] == ["solvent"]
    # The protection reads the measurement: without it the ion is
    # protected, so the admission above is the density's doing.
    blind = PH.gate(on_site, model=case["model"], phase_name="solvent")
    assert blind["admitted"] is False, blind
    assert "not measured" in blind["because"], blind


def test_the_gate_refuses_a_supported_ion_and_a_named_residue_that_is_not_an_ion(
        case):
    b = brief_for(case["model"], case["maps"])
    dens = PH.ion_density_from_state(b)
    na = PH.gate({"route": "prune_solvent", "where": "",
                  "kwargs": {"ions_to_remove": [["Z", 302]]}},
                 model=case["model"], phase_name="solvent",
                 ion_density=dens)
    assert na["admitted"] is False, na
    assert "does not refute" in na["because"], na
    assert na["ion"]["min_fofc_sigma"] > PH.ION_REFUTED_SIGMA, na
    so4 = PH.gate({"route": "prune_solvent", "where": "",
                   "kwargs": {"ions_to_remove": [["Z", 401]]}},
                  model=case["model"], phase_name="solvent",
                  ion_density=dens)
    assert so4["admitted"] is False, so4
    assert "not a monatomic ion" in so4["because"], so4


# ----------------------------------------------------- the prune operation

def test_the_prune_removes_a_named_ion_from_the_document_and_no_water(case):
    """`review_waters` with `ions_to_remove` and `remove_waters=False`
    writes a copy lacking exactly the named ion, edited in the input's
    own mmCIF document."""
    out = case["dir"] / "prune"
    r = RUN.review_waters(case["model"], maps=case["maps"],
                          out_dir=str(out), ions_to_remove=[("Z", 301)],
                          remove_waters=False)
    assert r["ions_removed"] == 1 and r["waters_removed"] == 0, r
    assert r["annotation"]["preserved_source_document"] is True, r
    assert r["annotation"]["named_residue_rows"] == 1, r["annotation"]
    got = _residues(r["output"])
    assert set(_residues(case["model"])) - set(got) == {ZN}, got
    assert r["ions_named"][0]["map_fofc_sigma"] < PH.ION_REFUTED_SIGMA


def test_the_prune_refuses_a_named_residue_that_is_not_an_ion(case):
    with pytest.raises(RUN.WaterPruneError) as exc:
        RUN.review_waters(case["model"], maps=case["maps"],
                          out_dir=str(case["dir"] / "p2"),
                          ions_to_remove=[("Z", 401)], remove_waters=False)
    assert "monatomic ions" in str(exc.value), str(exc.value)
    assert not (case["dir"] / "p2" / "ions_waters_pruned.cif").exists()


def test_the_set_aside_keeps_a_named_residue_that_is_not_an_ion(case):
    inv = INV.inventory(gemmi.read_structure(case["model"]))
    kept, aside = PH.set_aside_named_ions(inv, [("Z", 301), ("Z", 401)])
    assert [f"{i.chain}/{i.seqid}" for i in aside] == [ZN]
    assert "Z/401" in {f"{i.chain}/{i.seqid}" for i in kept}
