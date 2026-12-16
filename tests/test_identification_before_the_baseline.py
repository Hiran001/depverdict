# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The end-to-end chain identifies every component before its baseline request.

Each modelled component is read by the package's own identification
(`ligand.identify.identify_and_recode`) on the model the loop will edit,
before the first validation report is requested. A component is recoded
only where its coordinates are one current dictionary stereoisomer
exactly, and the recoded copy is then what the baseline request carries
and what the loop edits. A component the user names is compared with the
named code and nothing is searched. Every reading is recorded, and a
failure to identify is recorded while the chain proceeds on the model as
supplied.

The fixtures are tartrate and ascorbate built from the CCD's own ideal
coordinates, and their mirror images. The mirror image of L-tartrate
(TLA) is D-tartrate (TAR) at both centres; the mirror image of
L-ascorbate (ASC) is a stereoisomer no CCD component is; the mirror image
of L-malate (LMR) is two CCD codes, DMR and MLT, whose release statuses
the controls set so that each branch is reached. The transfer, the
deposition check, the input conversion and the loop are replaced, so
nothing is sent and nothing is refined. Without a CCD these do not run,
which is not a pass.

On nothing: a model carrying no component the identification reads is
recorded with an empty component list, recoded nowhere, and sent as
supplied, which `test_a_model_with_no_component_read_is_sent_as_given`
asserts byte for byte.
"""
from __future__ import annotations

import ast
import inspect
import pathlib

import gemmi
import pytest

from depverdict import endtoend as E
from depverdict import fetch_report as FR
from depverdict.ligand import identify as I
from depverdict.ligand import stereo as S
from depverdict.orchestrate import driver as D

REPORT = """<?xml version="1.0" ?>
<wwPDB-validation-information>
  <Entry pdbid="test" PDB-resolution="1.80" clashscore="5.00"
         percent-rota-outliers="2.00" percent-RSRZ-outliers="9.00"
         percent-rama-outliers="0.00" DCC_R="0.2000" DCC_Rfree="0.2500"
         DataCompleteness="99.0"/>
</wwPDB-validation-information>
"""
CLEAN_CHECK = {"findings": [], "counts": {}, "inputs_intact": True,
               "model": "in.cif", "structure_factors": "", "notes": [],
               "integrity": {"intact": True}}


import sys as _sys
import pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent))
from cannot_run import needs_rdkit  # noqa: E402


def _ccd_or_skip(*codes):
    from depverdict.ligand import ccd
    try:
        c = ccd.shared()
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: no CCD here ({exc})")
    for code in codes:
        if code not in c:
            pytest.skip(f"NOT RUN, not a pass: the CCD here has no {code}")
    return c


def _model(tmp_path, code, *, mirror=False, as_code=None, ion_link=False,
           name="model.cif"):
    """One component at A/301 from the CCD's ideal coordinates.

    `as_code` writes the residue under a different code from the one the
    coordinates come from; `mirror` inverts every centre. `ion_link` adds
    a sodium at A/302 and a `_struct_conn` row naming the component's O1.
    """
    c = _ccd_or_skip(code)
    b = gemmi.cif.read_string(c.block_text(code)).sole_block()
    at = b.find("_chem_comp_atom.", ["atom_id", "type_symbol",
                                     "pdbx_model_Cartn_x_ideal",
                                     "pdbx_model_Cartn_y_ideal",
                                     "pdbx_model_Cartn_z_ideal"])
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(80, 80, 80, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch, r = gemmi.Model("1"), gemmi.Chain("A"), gemmi.Residue()
    r.name, r.seqid = (as_code or code), gemmi.SeqId("301")
    anchor = None
    for row in at:
        n = gemmi.cif.as_string(row[0])
        if row[1].upper() == "H":
            continue
        a = gemmi.Atom()
        a.name, a.element = n, gemmi.Element(row[1])
        x = float(row[2])
        a.pos = gemmi.Position(-x if mirror else x, float(row[3]),
                               float(row[4]))
        a.occ, a.b_iso = 1.0, 30.0
        r.add_atom(a)
        if n == "O1":
            anchor = a.pos
    ch.add_residue(r)
    if ion_link:
        ion = gemmi.Residue()
        ion.name, ion.seqid = "NA", gemmi.SeqId("302")
        a = gemmi.Atom()
        a.name, a.element = "NA", gemmi.Element("Na")
        a.pos = gemmi.Position(anchor.x - 2.4, anchor.y, anchor.z)
        a.occ, a.b_iso = 1.0, 30.0
        ion.add_atom(a)
        ch.add_residue(ion)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    if ion_link:
        con = gemmi.Connection()
        con.name, con.type = "metalc1", gemmi.ConnectionType.MetalC
        con.partner1 = gemmi.AtomAddress("A", gemmi.SeqId("301"),
                                         as_code or code, "O1")
        con.partner2 = gemmi.AtomAddress("A", gemmi.SeqId("302"), "NA", "NA")
        st.connections.append(con)
    (tmp_path / "in").mkdir(exist_ok=True)
    p = tmp_path / "in" / name
    st.make_mmcif_document().write_file(str(p))
    return p


def _sf(tmp_path):
    p = tmp_path / "in" / "data.cif"
    p.write_text("data_r\n_refln.index_h 1\n")
    return p


@pytest.fixture
def chain_seen(monkeypatch, tmp_path):
    """The chain's boundaries replaced, and what crossed each recorded."""
    seen = {"sent": [], "loop": None, "loop_kwargs": None}

    def fetch(model, out_dir, **k):
        seen["sent"].append({"model": str(model),
                             "bytes": pathlib.Path(model).read_bytes()})
        od = pathlib.Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "report.xml").write_text(REPORT)
        return {"report_xml": str(od / "report.xml"),
                "sent": {"model": str(model)}}

    def run(model, *a, **k):
        seen["loop"] = str(model)
        seen["loop_kwargs"] = dict(k)
        return {"stop_reason": "routes_exhausted", "stop_detail": "",
                "cycles_run": 0, "cycles_accepted": 0,
                "model_changed": False, "model_out": str(model),
                "questions_for_the_depositor": []}

    monkeypatch.setattr(FR, "fetch", fetch)
    monkeypatch.setattr(FR, "prepare_inputs",
                        lambda model, sf=None, out_dir=None: {
                            "model": str(model), "structure_factors":
                            str(sf) if sf else None, "notes": []})
    monkeypatch.setattr(E.run_mod, "run", lambda *a, **k: CLEAN_CHECK)
    monkeypatch.setattr(D, "run", run)
    return seen


def _chain(tmp_path, model, **kw):
    return E.chain(str(model), str(tmp_path / "run"),
                   structure_factors=str(_sf(tmp_path)),
                   **{FR.CONSENT_ARG: True}, **kw)


def _codes(path) -> dict:
    """{residue name: [chain/seqid, ...]} and the `_chem_comp` and
    `_struct_conn` codes of an mmCIF file."""
    blk = gemmi.cif.read(str(path)).sole_block()
    st = gemmi.read_structure(str(path))
    res = {f"{ch.name}/{r.seqid.num}": r.name for ch in st[0] for r in ch}
    comp = sorted(gemmi.cif.as_string(v)
                  for v in blk.find_values("_chem_comp.id"))
    conn = sorted({gemmi.cif.as_string(v) for v in
                   list(blk.find_values("_struct_conn.ptnr1_label_comp_id"))
                   + list(blk.find_values(
                       "_struct_conn.ptnr2_label_comp_id"))})
    return {"residues": res, "chem_comp": comp, "struct_conn": conn}


def _row(out, where="A/301"):
    rows = [r for r in out["identification"]["components"]
            if r["where"] == where]
    assert len(rows) == 1, out["identification"]
    return rows[0]


# ------------------------------------------------- the search route

@needs_rdkit
def test_an_exact_other_stereoisomer_is_recoded_before_the_baseline(
        tmp_path, chain_seen):
    _ccd_or_skip("TLA", "TAR")
    model = _model(tmp_path, "TLA", mirror=True, ion_link=True)
    out = _chain(tmp_path, model)
    row = _row(out)
    assert row["recoded"] is True and row["recoded_to"] == "TAR", row
    assert row["differ_at"] == ["C2", "C3"], row
    sent = chain_seen["sent"][0]["model"]
    # The baseline request carries the recoded copy, and the loop edits it.
    assert sent == out["identification"]["written"] != str(model)
    assert chain_seen["loop"] == sent
    assert out["converted_for_this_run"]["the_loop_edits"] == sent
    got = _codes(sent)
    assert got["residues"]["A/301"] == "TAR", got
    # The annotation follows the code: `_chem_comp` declares TAR and not
    # TLA, and the link record names TAR at the same atom.
    assert "TAR" in got["chem_comp"] and "TLA" not in got["chem_comp"], got
    assert "TAR" in got["struct_conn"] and "TLA" not in got["struct_conn"]
    assert _codes(model)["residues"]["A/301"] == "TLA"   # input untouched
    assert out["identification"]["recoded"] == [
        {"where": "A/301", "from": "TLA", "to": "TAR"}]
    assert any(s.startswith("identify: 1 component(s) read, 1 recoded")
               for s in out["steps"]), out["steps"]
    # The step precedes the baseline request in the record's own order.
    steps = out["steps"]
    assert (next(i for i, s in enumerate(steps) if s.startswith("identify"))
            < next(i for i, s in enumerate(steps)
                   if s.startswith("fetch_before"))), steps


@needs_rdkit
def test_the_recoded_copy_stands_in_where_the_loop_names_no_model(
        tmp_path, chain_seen, monkeypatch):
    _ccd_or_skip("TLA", "TAR")

    def run(model, *a, **k):
        return {"stop_reason": "routes_exhausted", "stop_detail": "",
                "cycles_run": 0, "cycles_accepted": 0,
                "model_changed": False, "questions_for_the_depositor": []}
    monkeypatch.setattr(D, "run", run)
    out = _chain(tmp_path, _model(tmp_path, "TLA", mirror=True))
    assert out["identification"]["written"]
    assert out["final_model"] == out["identification"]["written"], out


@needs_rdkit
def test_a_hand_matching_no_isomer_is_not_recoded(tmp_path, chain_seen):
    _ccd_or_skip("ASC")
    model = _model(tmp_path, "ASC", mirror=True)
    out = _chain(tmp_path, model)
    row = _row(out)
    assert row["recoded"] is False and row["recode_warranted_to"] is None
    assert row["differ_at"], row
    assert row["modelled_stereoisomer_in_the_dictionary"] is None, row
    assert "differs from ASC" in str(row["reading"]), row
    assert out["identification"]["written"] is None
    assert chain_seen["sent"][0]["bytes"] == model.read_bytes()


def _malate_statuses(monkeypatch, **status):
    """The mirror image of LMR is two CCD codes, DMR and MLT; their
    release statuses are set here so each branch is reached whatever the
    CCD release says."""
    c = _ccd_or_skip("LMR", "DMR", "MLT")
    for code, value in status.items():
        monkeypatch.setattr(c.get(code), "release_status", value)


@needs_rdkit
def test_two_current_codes_with_the_modelled_hand_decide_nothing(
        tmp_path, chain_seen, monkeypatch):
    _malate_statuses(monkeypatch, DMR="REL", MLT="REL")
    out = _chain(tmp_path, _model(tmp_path, "LMR", mirror=True))
    row = _row(out)
    assert sorted(row["modelled_stereoisomer_in_the_dictionary"]) == \
        ["DMR", "MLT"], row
    assert row["recoded"] is False and row["recode_warranted_to"] is None
    assert "not decided by the coordinates" in row["why"], row


@needs_rdkit
def test_an_obsolete_code_beside_a_current_one_is_skipped(
        tmp_path, chain_seen, monkeypatch):
    c = _ccd_or_skip("LMR", "DMR", "MLT")
    _malate_statuses(monkeypatch, DMR="OBS", MLT="REL")
    out = _chain(tmp_path, _model(tmp_path, "LMR", mirror=True))
    row = _row(out)
    assert row["recoded"] is True and row["recoded_to"] == "MLT", row
    sent = chain_seen["sent"][0]["model"]
    assert _codes(sent)["residues"]["A/301"] == "MLT"
    # MLT names its atoms differently from LMR, so the recode renames
    # them: the written component carries MLT's own heavy-atom names.
    want = {a.name for a in c.get("MLT").atoms if a.element.upper() != "H"}
    got = {a.name for ch in gemmi.read_structure(sent)[0] for r in ch
           if r.name == "MLT" for a in r}
    assert got == want, (sorted(got), sorted(want))


@needs_rdkit
def test_an_obsolete_code_is_never_a_target(tmp_path, chain_seen,
                                            monkeypatch):
    c = _ccd_or_skip("TLA", "TAR")
    monkeypatch.setattr(c.get("TAR"), "release_status", "OBS")
    out = _chain(tmp_path, _model(tmp_path, "TLA", mirror=True))
    row = _row(out)
    assert row["recoded"] is False and row["recode_warranted_to"] is None
    assert "TAR (OBS)" in row["why"], row
    assert out["identification"]["written"] is None


def test_a_model_with_no_component_read_is_sent_as_given(tmp_path,
                                                         chain_seen):
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(30, 30, 30, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m, ch, r = gemmi.Model("1"), gemmi.Chain("A"), gemmi.Residue()
    r.name, r.seqid = "ALA", gemmi.SeqId("1")
    for nm, el, xyz in (("N", "N", (0, 0, 0)), ("CA", "C", (1.45, 0, 0)),
                        ("C", "C", (2.0, 1.4, 0)), ("O", "O", (1.4, 2.4, 0)),
                        ("CB", "C", (2.0, -1.0, 0.8))):
        a = gemmi.Atom()
        a.name, a.element, a.pos = nm, gemmi.Element(el), gemmi.Position(*xyz)
        a.occ, a.b_iso = 1.0, 20.0
        r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    (tmp_path / "in").mkdir()
    model = tmp_path / "in" / "protein_only.cif"
    st.make_mmcif_document().write_file(str(model))
    out = _chain(tmp_path, model)
    ident = out["identification"]
    assert ident["ran"] is True and ident["components"] == [], ident
    assert ident["written"] is None and ident["recoded"] == []
    assert chain_seen["sent"][0]["bytes"] == model.read_bytes()
    assert any(s.startswith("identify: 0 component(s) read, 0 recoded")
               for s in out["steps"]), out["steps"]


# ---------------------------------------------------- a failure

def test_identification_raising_does_not_stop_the_run(tmp_path, chain_seen,
                                                      monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no dictionary for this probe")
    monkeypatch.setattr(I, "identify_and_recode", boom)
    model = _model(tmp_path, "TLA", mirror=True)
    out = _chain(tmp_path, model)
    ident = out["identification"]
    assert ident["ran"] is False and "no dictionary" in ident["why"]
    assert chain_seen["sent"][0]["bytes"] == model.read_bytes()
    assert chain_seen["loop"] == str(model)
    assert out["local_loop"]["ran"] is True
    assert any(s.startswith("identify: COULD NOT RUN") for s in out["steps"])


# ----------------------------------------------------- a named code

@needs_rdkit
def test_a_named_code_the_model_matches_is_recoded_without_a_search(
        tmp_path, chain_seen, monkeypatch):
    _ccd_or_skip("TLA", "TAR")
    searched = []
    real = S.inchikey_index

    def spy(*a, **k):
        searched.append(1)
        return real(*a, **k)
    monkeypatch.setattr(S, "inchikey_index", spy)
    out = _chain(tmp_path, _model(tmp_path, "TLA", mirror=True),
                 ligand_identity={"A/301": "TAR"})
    row = _row(out)
    assert row["identity_named_by_the_user"] == "TAR"
    assert row["recoded"] is True and row["recoded_to"] == "TAR", row
    assert searched == [], "the named route searched the dictionary"
    assert _codes(chain_seen["sent"][0]["model"])["residues"]["A/301"] == \
        "TAR"


@needs_rdkit
def test_each_named_check_refuses_on_its_own(tmp_path, chain_seen,
                                             monkeypatch):
    """The named route holds the model to two checks, the hand at every
    declared centre and the InChIKey the CCD states. Each is tested with
    the other made to pass, so neither is covered only by the other."""
    _ccd_or_skip("TLA", "TAR")
    # The hand agrees with TAR and the stated key does not.
    monkeypatch.setattr(S, "ccd_inchikey",
                        lambda code: "AAAAAAAAAAAAAA-AAAAAAAAAA-N")
    out = _chain(tmp_path, _model(tmp_path, "TLA", mirror=True),
                 ligand_identity={"A/301": "TAR"})
    row = _row(out)
    assert row["differ_at"] == [] and row["recoded"] is False, row
    assert "is not the key the CCD states for TAR" in row["why"], row
    # The stated key agrees with the coordinates and the hand does not.
    model = _model(tmp_path, "TLA", name="as_tla.cif")
    key = S.assess(str(model), "A", 301, "TLA",
                   supplied="TAR")["model_inchikey"]
    monkeypatch.setattr(S, "ccd_inchikey", lambda code: key)
    out = E.chain(str(model), str(tmp_path / "run2"),
                  structure_factors=str(_sf(tmp_path)),
                  ligand_identity={"A/301": "TAR"},
                  **{FR.CONSENT_ARG: True})
    row = _row(out)
    assert row["differ_at"] == ["C2", "C3"] and row["recoded"] is False
    assert "differs from TAR, the code named for it" in row["why"], row


@needs_rdkit
def test_a_named_code_the_model_does_not_match_is_put_to_the_depositor(
        tmp_path, chain_seen):
    _ccd_or_skip("TLA", "TAR")
    model = _model(tmp_path, "TLA")
    out = _chain(tmp_path, model, ligand_identity={"A/301": "tar"})
    row = _row(out)
    assert row["recoded"] is False and row["recode_warranted_to"] is None
    assert row["compared_with"] == "TAR" and row["differ_at"] == ["C2", "C3"]
    assert "was named as TAR and is not recoded" in row["for_the_depositor"]
    assert chain_seen["sent"][0]["bytes"] == model.read_bytes()
    # The named code reaches the loop, whose hand question compares the
    # component with it.
    assert chain_seen["loop_kwargs"]["ligand_identity"] == {"A/301": "TAR"}
    assert any("put to the depositor" in s for s in out["steps"])


@needs_rdkit
def test_the_hand_question_compares_a_named_component_with_the_named_code(
        tmp_path):
    from depverdict.advise import present as P
    from depverdict.orchestrate import questions as Q
    _ccd_or_skip("TLA", "TAR")
    model = str(_model(tmp_path, "TLA"))
    assert Q.stereochemistry_questions(model) == []
    got = Q.stereochemistry_questions(model, named={"A/301": "TAR"})
    assert len(got) == 1, got
    assert "was named as TAR" in got[0]["question"]
    assert {o["key"] for o in got[0]["options"]} == {"rebuild", "keep"}
    assert P.verify(got[0])["ok"] is True
    # A named code the model is exactly raises no question.
    mirror = str(_model(tmp_path, "TLA", mirror=True, name="m2.cif"))
    assert Q.stereochemistry_questions(mirror, named={"A/301": "TAR"}) == []
    # The run's question list carries it, and the driver hands the named
    # code to that list: read from the parsed call, because a loop run
    # needs a refinement program this control does not start.
    run_q = Q.for_run(model, None, [], [], ligand_identity={"A/301": "TAR"})
    assert any("was named as TAR" in str((q.get("choice") or {})
                                          .get("question")) for q in run_q)
    tree = ast.parse(pathlib.Path(D.__file__).read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute)
             and n.func.attr == "for_run"]
    assert len(calls) == 1, len(calls)
    kw = {k.arg: k.value for k in calls[0].keywords}
    assert isinstance(kw.get("ligand_identity"), ast.Name) and \
        kw["ligand_identity"].id == "ligand_identity", ast.dump(calls[0])


@needs_rdkit
def test_a_supplied_baseline_records_a_warranted_recode_and_writes_none(
        tmp_path, chain_seen, monkeypatch):
    _ccd_or_skip("TLA", "TAR")
    held = tmp_path / "held.xml"
    held.write_text(REPORT)
    monkeypatch.setattr(E, "baseline_binding",
                        lambda entry, model: {"state": "BOUND", "why": ""})
    model = _model(tmp_path, "TLA", mirror=True)
    out = E.chain(str(model), str(tmp_path / "run"),
                  structure_factors=str(_sf(tmp_path)),
                  report_before=str(held))
    row = _row(out)
    assert row["recode_warranted_to"] == "TAR" and row["recoded"] is False
    assert "baseline report was supplied" in row["why"], row
    assert out["identification"]["written"] is None
    assert chain_seen["loop"] == str(model) and chain_seen["sent"] == []


# ------------------------------------------- the writer is accounted for

def test_the_chain_s_writer_is_declared_and_the_declaration_can_fail():
    """The identification writes a model, so the catalogue's completeness
    control has to see it. It is declared in `catalogue.CHAIN_STEPS`,
    checked here against the code it describes: it writes coordinates,
    the chain calls it, and with the declaration removed the walk
    reports it as missing rather than dropping it."""
    from depverdict.orchestrate import catalogue as C
    writers = C.coordinate_writers()
    tree = ast.parse(pathlib.Path(E.__file__).read_text())
    called = {n.func.attr for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert C.CHAIN_STEPS, "no chain step is declared, so nothing was checked"
    for name, what in C.CHAIN_STEPS.items():
        assert name in writers, f"{name} is declared and writes no coordinates"
        assert name.rsplit(".", 1)[-1] in called, name
        assert len(what) > 40, name
    cov = C.coverage()
    assert set(cov["chain_steps"]) == set(C.CHAIN_STEPS)
    for name in C.CHAIN_STEPS:
        assert cov["accounted_for"][name].startswith(
            "a step of the end-to-end chain"), cov["accounted_for"][name]
    saved = dict(C.CHAIN_STEPS)
    try:
        C.CHAIN_STEPS.clear()
        bare = C.coverage()
        for name in saved:
            assert name in bare["missing_from_catalogue"], name
    finally:
        C.CHAIN_STEPS.update(saved)


# ------------------------------------------------ both transports

def test_both_transports_hand_the_chain_the_named_identity():
    root = pathlib.Path(E.__file__).parent
    for name in ("cli.py", "server.py"):
        tree = ast.parse((root / name).read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "chain"]
        kws = {k.arg for k in calls[0].keywords if k.arg}
        assert "ligand_identity" in kws, (name, sorted(kws))
    tree = ast.parse((root / "server.py").read_text())
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "end_to_end")
    assert "ligand_identity" in {a.arg for a in fn.args.args}
    assert "ligand_identity" in inspect.signature(E.chain).parameters
