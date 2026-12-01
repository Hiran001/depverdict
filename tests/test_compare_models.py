#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls on comparing two depositions of one protein.

Three properties are under test: a numbering shift is not reported as a
list of substitutions, two identical files report no disagreement, and a
real-space figure is not quoted from a report that belongs to a different
model. Each has its own control with a negative arm.

Requires no CCP4, no network and no external coordinates. The model is
`tests/synthetic/synthetic.cif` and every variant is built here in a
temporary directory, validation reports included.

Not covered: the two real depositions that are the module's stated control,
which are not in this repository. On that pair four residue numbers
disagree, nearly every shared number agrees at offset 0, no other offset
in [-3, +3] matches more than a few, and in both structures the worst real-space
fit in the window falls inside the disagreeing residues.

Run: ./.venv/bin/python -m pytest -q tests/test_compare_models.py
"""
from __future__ import annotations

import pathlib
import sys

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.diagnose import compare_models as CM           # noqa: E402
from depverdict.orchestrate.state import (MEASURED,            # noqa: E402
                                        NOT_MEASURED, walk)

SYNTH = ROOT / "tests" / "synthetic" / "synthetic.cif"
FOREIGN_REPORT = ROOT / "tests" / "synthetic" / "sample_validation.xml"


# --------------------------------------------------------------- helpers

def _variant(path, renumber=0, substitute=None, chains=None,
             add_water=False, duplicate=False, rename_chain=None):
    """A copy of the synthetic model with one planted change."""
    st = gemmi.read_structure(str(SYNTH))
    st.setup_entities()
    for ch in st[0]:
        if chains and ch.name not in chains:
            continue
        for res in ch:
            # Substitution is applied in the original numbering, before any
            # renumber, so a test reads in the numbering of model A.
            if substitute and res.seqid.num in substitute:
                res.name = substitute[res.seqid.num]
            if renumber:
                res.seqid.num += renumber
    if rename_chain:
        for ch in st[0]:
            if ch.name == rename_chain[0]:
                ch.name = rename_chain[1]
    if add_water:
        ch = st[0]["A"]
        res = gemmi.Residue()
        res.name, res.seqid = "HOH", gemmi.SeqId("401")
        at = gemmi.Atom()
        at.name, at.element = "O", gemmi.Element("O")
        at.pos = gemmi.Position(10.0, 10.0, 10.0)
        res.add_atom(at)
        ch.add_residue(res)
    if duplicate:
        ch = st[0]["A"]
        ch.add_residue(ch[3])
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))
    return pathlib.Path(path)


def _rename_all(path, mapping):
    st = gemmi.read_structure(str(SYNTH))
    st.setup_entities()
    for ch in st[0]:
        if ch.name in mapping:
            ch.name = mapping[ch.name]
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))
    return pathlib.Path(path)


def _microheterogeneous(path, resnum, second_name, chain="A"):
    """One residue number modelled as two residue types, on two altlocs.

    Written as PDB text because that is how microheterogeneity reaches a
    reader: two residues sharing a number and an insertion code inside one
    chain. Building it through gemmi's own writer does not reproduce it.
    """
    st = gemmi.read_structure(str(SYNTH))
    st.setup_entities()
    tmp = pathlib.Path(str(path) + ".src.pdb")
    st.write_pdb(str(tmp))
    out = []
    for line in tmp.read_text().splitlines():
        if (line.startswith("ATOM") and line[21] == chain
                and line[22:26].strip() == str(resnum)):
            out.append(line[:16] + "A" + line[17:])
            out.append(line[:16] + "B" + second_name + line[20:])
        else:
            out.append(line)
    pathlib.Path(path).write_text("\n".join(out) + "\n")
    return pathlib.Path(path)


def _report(path, model_path, chain="A", rsrz=None, omit=()):
    """A validation report whose residue names come from the model.

    Built from the model rather than typed, so that the binding control
    below tests the binding and not a transcription.
    """
    st = gemmi.read_structure(str(model_path))
    st.setup_entities()
    rows = []
    for res in st[0][chain]:
        info = gemmi.find_tabulated_residue(res.name)
        if not (info and info.is_amino_acid()):
            continue
        z = (rsrz or {}).get(res.seqid.num, 0.3)
        attrs = {"rsrz": z, "rscc": "0.90", "EDIAm": "0.80", "rsr": "0.10",
                 "owab": "30.0"}
        for name in omit:
            attrs.pop(name, None)
        rows.append(
            f'<ModelledSubgroup chain="{chain}" resnum="{res.seqid.num}" '
            f'resname="{res.name}" '
            + " ".join(f'{k}="{v}"' for k, v in attrs.items()) + "/>")
    pathlib.Path(path).write_text(
        '<?xml version="1.0"?><wwPDB-validation-information>'
        '<Entry pdbid="SYNT" PDB-resolution="2.00"/>'
        + "".join(rows) + "</wwPDB-validation-information>")
    return pathlib.Path(path)


def _assert_shape(rec):
    nodes = walk(rec)
    assert nodes
    absent = []
    for path, n in nodes:
        assert "value" in n, f"{path} has no `value` key"
        if n["status"] == MEASURED:
            assert n.get("measured_by"), path
        else:
            assert n["value"] is None, f"{path} is NOT MEASURED with a value"
            assert n["reason"], path
            absent.append(path)
    assert {e["path"] for e in rec["not_measured"]} == set(absent)
    assert rec["verdict"]


# --------------------------------------------------- the negative control

def test_two_copies_of_one_model_report_no_disagreement(tmp_path):
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif")
    rec = CM.compare_depositions(a, b)
    _assert_shape(rec)
    assert rec["disagreements"]["value"] == []
    assert rec["numbering_shift"]["value"] == {"A:A": 0, "B:B": 0}
    assert rec["verdict"].startswith("NO DISAGREEMENT")
    assert CM._main(["x", str(a), str(b)]) == 0


# ------------------------------------- a shift is reported as a shift

def test_a_renumbered_copy_reports_a_shift_not_a_page_of_substitutions(
        tmp_path):
    """A numbering shift is reported as a shift. Shifting every residue
    number by two makes 36 of 38 numbers carry a different name, which a
    comparison at offset 0 alone would report as 36 substitutions."""
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif", renumber=2)
    rec = CM.compare_depositions(a, b)
    _assert_shape(rec)
    assert rec["numbering_shift"]["value"] == {"A:A": 2, "B:B": 2}
    assert rec["verdict"].startswith("NUMBERING SHIFT")
    assert "not substitutions" in rec["verdict"]
    # The offset-0 disagreements are still reported, because they are a
    # fact about the files. The verdict does not call them substitutions.
    assert len(rec["disagreements"]["value"]) > 10
    after = rec["numbering_shift"]["per_chain_disagreements_after_shift"]
    assert after == {"A:A": [], "B:B": []}


def test_a_shift_carrying_a_real_substitution_reports_both(tmp_path):
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif", renumber=2,
                 substitute={7: "TRP"})     # numbered 9 after the shift
    rec = CM.compare_depositions(a, b)
    assert rec["numbering_shift"]["value"]["A:A"] == 2
    after = rec["numbering_shift"]["per_chain_disagreements_after_shift"]
    assert [d["resnum_a"] for d in after["A:A"]] == [7]
    assert after["A:A"][0]["name_a"] == "THR"
    assert after["A:A"][0]["name_b"] == "TRP"
    assert "After the shift, 2 residue(s) still disagree" in rec["verdict"]


# ----------------------------------- a sequence difference is reported

def test_planted_substitutions_are_found_and_the_scan_rules_out_a_shift(
        tmp_path):
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif",
                 substitute={14: "ALA", 15: "GLY", 16: "SER"})
    rec = CM.compare_depositions(a, b)
    _assert_shape(rec)
    assert rec["disagreements"]["value"] == [14, 15, 16]
    assert rec["disagreements"]["runs"] == [[14, 15, 16]]
    assert rec["numbering_shift"]["value"] == {"A:A": 0, "B:B": 0}
    assert rec["verdict"].startswith("SEQUENCE DIFFERENCE at residue "
                                     "number(s) [14, 15, 16]")
    assert "NOT a numbering shift" in rec["verdict"]
    assert CM._main(["x", str(a), str(b)]) == 1


def test_the_offset_scan_reports_its_denominator_at_every_offset(tmp_path):
    """Every offset reports its denominator beside its match count: an
    extreme offset overlapping three residues and agreeing on all three
    would otherwise outscore the true alignment."""
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif", substitute={14: "ALA"})
    rec = CM.compare_depositions(a, b)
    rows = rec["offset_scan"]["value"]["A:A"]["rows"]
    assert [r["offset"] for r in rows] == [-3, -2, -1, 0, 1, 2, 3]
    for r in rows:
        assert r["positions_compared"] >= r["matches"]
        assert 0.0 <= r["fraction_of_shorter_chain"] <= 1.0
    best = rec["offset_scan"]["value"]["A:A"]["best"]
    assert best["offset"] == 0 and best["matches"] == 37
    # Both denominators are carried, so a figure quoted as "N of M" can be
    # reproduced from the record for either M.
    scan = rec["offset_scan"]["value"]["A:A"]
    assert scan["chain_a_residues"] == scan["chain_b_residues"] == 38
    assert scan["shorter_chain_residues"] == 38


def test_chains_that_align_at_no_offset_are_not_measured_not_substitutions(
        tmp_path):
    """A model whose every residue differs is not a model with 38
    substitutions. It is reported as aligning at no offset."""
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif",
                 substitute={n: "ALA" for n in range(1, 39)})
    rec = CM.compare_depositions(a, b)
    _assert_shape(rec)
    assert rec["numbering_shift"]["status"] == NOT_MEASURED
    assert rec["numbering_shift"]["value"] is None
    assert "do not align at any offset" in rec["numbering_shift"]["reason"]
    # The per-pair figures are kept beside the refusal rather than dropped.
    kept = rec["numbering_shift"]["per_chain_best_offset_not_accepted"]
    assert set(kept) == {"A:A", "B:B"}
    assert rec["numbering_shift"]["pairs_that_did_align"] is None
    assert rec["verdict"].startswith("NO ALIGNMENT")
    assert "NOT substitutions" in rec["verdict"]


# ------------------------------------------------ what is not compared

def test_waters_and_ligands_are_excluded_and_counted(tmp_path):
    """Each file numbers its solvent on its own scale, so comparing them
    by number pairs molecules that have nothing to do with each other."""
    a = _variant(tmp_path / "a.cif", add_water=True)
    b = _variant(tmp_path / "b.cif")
    rec = CM.compare_depositions(a, b)
    assert rec["excluded_from_model_a"]["value"] == {"HOH": 1}
    assert rec["excluded_from_model_a"]["n_instances"] == 1
    assert rec["excluded_from_model_b"]["value"] == {}
    assert rec["disagreements"]["value"] == []


def test_a_chain_present_in_only_one_model_is_named_not_dropped(tmp_path):
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif", rename_chain=("B", "C"))
    rec = CM.compare_depositions(a, b)
    assert rec["chains_uncompared"]["value"] == {"only_in_a": ["B"],
                                                 "only_in_c" if False
                                                 else "only_in_b": ["C"]}
    assert [c["chain_a"] for c in rec["chains_compared"]["value"]] == ["A"]
    assert "NOT COMPARED: chain(s) ['B'] of model A" in rec["verdict"]


def test_an_explicit_chain_map_pairs_differently_named_chains(tmp_path):
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif", rename_chain=("B", "C"))
    rec = CM.compare_depositions(a, b, chain_map={"B": "C"})
    assert [c["chain_a"] for c in rec["chains_compared"]["value"]] == ["B"]
    assert rec["disagreements"]["value"] == []


def test_two_models_sharing_no_chain_name_are_not_measured(tmp_path):
    a = _variant(tmp_path / "a.cif", rename_chain=("A", "P"))
    a = _variant(tmp_path / "a2.cif", rename_chain=("B", "Q"))
    a = _variant(tmp_path / "a3.cif", rename_chain=("A", "P"))
    a3 = _variant(tmp_path / "a4.cif", rename_chain=("B", "Q"))
    b = _variant(tmp_path / "b.cif", rename_chain=("A", "X"))
    b2 = _variant(tmp_path / "b2.cif", rename_chain=("B", "Y"))
    # a3 carries A and Q; b2 carries A and Y, so rename once more to leave
    # no shared name at all.
    only_pq = _rename_all(tmp_path / "pq.cif", {"A": "P", "B": "Q"})
    only_xy = _rename_all(tmp_path / "xy.cif", {"A": "X", "B": "Y"})
    rec = CM.compare_depositions(only_pq, only_xy)
    _assert_shape(rec)
    assert rec["chains_compared"]["status"] == NOT_MEASURED
    assert "share no chain name" in rec["chains_compared"]["reason"]
    assert rec["verdict"].startswith("NOT MEASURED")
    assert CM._main(["x", str(only_pq), str(only_xy)]) == 3
    # `real_space_fit` is a dict keyed by model on every branch, so a
    # consumer written against one branch's shape works on all of them.
    assert set(rec["real_space_fit"]) == {"a", "b"}
    for label in ("a", "b"):
        assert rec["real_space_fit"][label]["status"] == NOT_MEASURED


def test_one_number_modelled_as_two_residue_types_is_excluded_and_named(
        tmp_path):
    """Microheterogeneity is legitimate and is not compared, because a
    comparison keyed on the residue number alone would answer about
    whichever copy was read last. The residue counts show the exclusion."""
    a = _microheterogeneous(tmp_path / "a.pdb", 4, "SER")
    b = _variant(tmp_path / "b.cif")
    rec = CM.compare_depositions(a, b)
    _assert_shape(rec)
    amb = rec["ambiguous_positions_in_model_a"]
    assert amb["n_positions"] == 1
    assert amb["value"][0]["resnum"] == 4
    assert amb["value"][0]["names"] == ["LYS", "SER"]
    assert "NOT COMPARED" in amb["note"]
    assert rec["ambiguous_positions_in_model_b"]["n_positions"] == 0
    # It is excluded from the comparison, not reported as a disagreement.
    assert rec["disagreements"]["value"] == []
    chain_a = [c for c in rec["chains_compared"]["value"]
               if c["chain_a"] == "A"][0]
    assert chain_a["residues_a"] == 37 and chain_a["residues_b"] == 38


def test_an_unresolvable_chain_pair_is_not_measured_not_an_empty_pass(
        tmp_path):
    """The empty-comparison arm. A chain_map naming a chain neither model
    carries compares nothing, which is reported as not measured rather
    than as agreement."""
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif")
    rec = CM.compare_depositions(a, b, chain_map={"A": "ZZZ"})
    _assert_shape(rec)
    assert rec["chains_compared"]["status"] == NOT_MEASURED
    assert rec["disagreements"]["status"] == NOT_MEASURED
    assert rec["disagreements"]["value"] is None
    assert "NOTHING was compared" in rec["verdict"]
    assert set(rec["real_space_fit"]) == {"a", "b"}
    assert CM._main(["x", str(a), str(b)]) == 0   # the default map pairs A:A


def test_a_partly_unresolvable_chain_map_names_what_it_skipped(tmp_path):
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif")
    rec = CM.compare_depositions(a, b, chain_map={"A": "A", "B": "ZZZ"})
    assert [c["chain_a"] for c in rec["chains_compared"]["value"]] == ["A"]
    assert rec["chain_pairs_unresolved"]["value"] == [
        "B:ZZZ (ZZZ in model B carries no polymer residue)"]


# ------------------------------------------------- the real-space column

def test_the_fit_is_read_across_the_window_and_its_flanks(tmp_path):
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif", substitute={20: "TRP"})
    ra = _report(tmp_path / "a.xml", a, rsrz={20: 3.4})
    rb = _report(tmp_path / "b.xml", b, rsrz={20: 2.9})
    rec = CM.compare_depositions(a, b, report_a=ra, report_b=rb)
    _assert_shape(rec)
    win = rec["real_space_fit"]["a"]["value"][0]
    assert (win["from"], win["to"]) == (14, 26)
    assert [r["resnum"] for r in win["rows"]] == list(range(14, 27))
    assert [r["resnum"] for r in win["rows"] if r["disagreeing"]] == [20]
    assert win["worst_rsrz_in_disagreeing"] == (3.4, 20, "ALA")
    assert "is INSIDE the disagreeing residues" in rec["verdict"]


def test_every_figure_in_a_row_carries_its_own_status(tmp_path):
    """Each figure in a row is a node with its own status, so an absent
    figure is distinguishable from a measured one beside it. The absent
    ones are also counted at the window level."""
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif", substitute={20: "TRP"})
    ra = _report(tmp_path / "a.xml", a, rsrz={20: 3.4},
                 omit=("EDIAm", "rsr"))
    rec = CM.compare_depositions(a, b, report_a=ra)
    win = rec["real_space_fit"]["a"]["value"][0]
    row = [r for r in win["rows"] if r["resnum"] == 20][0]
    assert row["rsrz"]["status"] == MEASURED
    assert row["rsrz"]["value"] == 3.4
    for field in ("ediam", "rsr"):
        assert row[field]["status"] == NOT_MEASURED, field
        assert row[field]["value"] is None, field
        assert "not a statement that the fit is good" in row[field]["reason"]
    assert win["figures_absent_from_the_report"] == {
        "rsrz": 0, "rscc": 0, "rsr": 13, "ediam": 13}
    # They are not in the top-level index, because they are data inside
    # one measurement, and the enclosing node's note says so.
    assert "real_space_fit.a" not in {e["path"]
                                      for e in rec["not_measured"]}
    assert "figures_absent_from_the_report" in \
        rec["real_space_fit"]["a"]["note"]


def test_the_worst_fit_outside_the_window_is_said_so(tmp_path):
    """Negative arm for the fit sentence: the branch that says the
    disagreement fits worst does not fire when the worst fit is in the
    flanks."""
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif", substitute={20: "TRP"})
    ra = _report(tmp_path / "a.xml", a, rsrz={20: 0.2, 17: 4.1})
    rec = CM.compare_depositions(a, b, report_a=ra)
    assert "is OUTSIDE the disagreeing residues" in rec["verdict"]
    assert rec["real_space_fit"]["a"]["value"][0][
        "worst_rsrz_in_flanks"][1] == 17


def test_a_report_of_another_model_supplies_nothing(tmp_path):
    """Negative arm for the report column. A report whose residue names
    contradict the model is a report of a different model, and no fit
    figure is read from it."""
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif", substitute={20: "TRP"})
    rec = CM.compare_depositions(a, b, report_a=FOREIGN_REPORT)
    node = rec["real_space_fit"]["a"]
    assert node["status"] == NOT_MEASURED
    assert node["value"] is None
    assert "contradicts model a" in node["reason"]
    assert node["binding"]["disagrees"] == 2
    assert node["binding"]["agrees"] == 0
    assert "Fit for model a: NOT MEASURED" in rec["verdict"]


def test_no_report_is_not_measured_with_what_would_supply_it(tmp_path):
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif", substitute={20: "TRP"})
    rec = CM.compare_depositions(a, b)
    for label in ("a", "b"):
        node = rec["real_space_fit"][label]
        assert node["status"] == NOT_MEASURED
        assert "never which one to doubt" in node["reason"]
        assert node["what_would_supply_it"].startswith(
            "the wwPDB validation report")


def test_no_disagreement_means_there_is_no_window_to_read(tmp_path):
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif")
    ra = _report(tmp_path / "a.xml", a)
    rec = CM.compare_depositions(a, b, report_a=ra)
    node = rec["real_space_fit"]["a"]
    assert node["status"] == NOT_MEASURED
    assert "no window to read a fit across" in node["reason"]
    assert "not about the model's density" in node["reason"]


# ------------------------------------------------------------ provenance

def test_the_record_says_a_poor_fit_here_is_not_a_refit_target(tmp_path):
    """A poor fit at a disagreeing residue can be a correct flag. If the
    residue type is wrong, moving the atoms of the wrong side chain cannot
    clear it, so the record states that the figure is not a refit target."""
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif", substitute={20: "TRP"})
    ra = _report(tmp_path / "a.xml", a, rsrz={20: 3.4})
    rec = CM.compare_depositions(a, b, report_a=ra)
    assert "NOT A REFIT TARGET" in rec["what_it_cannot_establish"]
    assert "cosmetic" in rec["what_it_cannot_establish"]


def test_the_thresholds_are_printed_with_where_they_came_from(tmp_path):
    a = _variant(tmp_path / "a.cif")
    b = _variant(tmp_path / "b.cif", substitute={20: "TRP"})
    ra = _report(tmp_path / "a.xml", a)
    rec = CM.compare_depositions(a, b, report_a=ra)
    for name in ("offset_range", "window_pad_residues",
                 "alignment_min_fraction",
                 "report_binding_max_disagreements"):
        assert rec["thresholds"][name]["provenance"], name
    assert rec["model_a_digest"] and rec["model_b_digest"]
    # The report is named and digested, which ties each figure to the
    # validation round it came from. Two reports of one deposition from
    # different rounds carry different real-space figures.
    assert rec["real_space_fit"]["a"]["report"] == str(ra)
    assert len(rec["real_space_fit"]["a"]["report_digest"]) == 12
