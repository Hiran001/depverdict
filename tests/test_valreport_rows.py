#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Rows from a validation report: every attribute, and no silent absence.

What this guards. `valreport_rows.rows()` builds, from a report file, the
per-residue row dicts that `refine.waters.triage()` takes, and
`triage_waters()` runs that triage from a report path.

Three properties are controlled.

Every attribute reaches a row. The reader returns every attribute the
report declares, including one that no consumer reads, and this file checks
that against an independent parse of the same XML rather than against the
reader's own list.

An absent value does not read as a good one. The wwPDB computes RSRZ for
standard amino acids and nucleotides only, so a water carries none. Its row
holds `rsrz` as None and names it absent, because a missing key or a zero
would say the water fits perfectly.

An unreadable file does not give an empty list. A file that does not parse,
one carrying no `Entry`, and one declaring no residue each come back NOT
MEASURED with the reason, because an empty row list is indistinguishable
from a structure with nothing to report.

The reproduction control needs a report that is not in this repository, so
it runs only where that file is present and skips with that reason
otherwise.

Run: ./.venv/bin/python -m pytest -q tests/test_valreport_rows.py
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suite runs both under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path, so it is
# added here to make the sibling module importable.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import case_fixtures                                        # noqa: E402
import pathlib
import xml.etree.ElementTree as ET

import pytest

from depverdict.diagnose import valreport_rows as VR
from depverdict.diagnose.valreport import ValidationReport
from depverdict.refine import waters

ROUND11 = case_fixtures.path("full_round11_report")
ROUND11_PDF = case_fixtures.path("full_round11_report_pdf")
#: The figures an independent reading of the round 11 report gives,
#: from the local fixture map. None where the map does not hold them.
E = case_fixtures.expected("valreport_rows")

MEASURED = "MEASURED"
NOT_MEASURED = "NOT MEASURED"


# ------------------------------------------------------------- fixtures

def _write(tmp_path, subgroups, *, entry=True, name="val.xml",
           entity=True, models=None):
    """A validation XML carrying the given subgroups, written to disk."""
    root = ET.Element("wwPDB-validation-information")
    if entry:
        ET.SubElement(root, "Entry", {"pdbid": "TEST",
                                      "PDB-resolution": "2.00",
                                      "DCC_Rfree": "0.2960"})
    progs = ET.SubElement(root, "programs")
    ET.SubElement(progs, "program", {"name": "eds", "version": "3.0",
                                     "properties": "rsrz,rscc,EDIAm,owab"})
    parent = ET.SubElement(root, "ModelledEntityInstance",
                           {"chain": "A", "said": "A"}) if entity else root
    for sg in subgroups:
        sg = dict(sg)
        clashes = sg.pop("clashes", [])
        angles = sg.pop("angles", [])
        el = ET.SubElement(parent, "ModelledSubgroup", sg)
        for c in clashes:
            ET.SubElement(el, "clash", c)
        for a in angles:
            ET.SubElement(el, "angle-outlier", a)
    p = tmp_path / name
    ET.ElementTree(root).write(p, encoding="utf-8", xml_declaration=True)
    return p


def _water(num, ediam="0.90", owab="30.0", **kw):
    """One water subgroup, carrying no rsrz, as a real report writes it."""
    d = {"chain": "A", "resnum": str(num), "resname": "HOH",
         "icode": " ", "altcode": " ", "model": "1", "said": "C",
         "ent": "2", "seq": ".", "rscc": "0.95", "rsr": "0.04",
         "EDIAm": ediam, "OPIA": "100.000", "owab": owab,
         "avgoccu": "1.000", "NatomsEDS": "1"}
    d.update(kw)
    return d


def _residue(num, resname="LEU", **kw):
    d = {"chain": "A", "resnum": str(num), "resname": resname,
         "icode": " ", "altcode": " ", "model": "1", "said": "A",
         "ent": "1", "seq": str(num), "rscc": "0.92", "rsr": "0.09",
         "rsrz": "0.40", "EDIAm": "0.80", "OPIA": "50.000",
         "owab": "25.6", "avgoccu": "1.000", "NatomsEDS": "8",
         "rama": "Favored", "rota": "mt", "phi": "-60.0", "psi": "-45.0",
         "num-H-reduce": "10"}
    d.update(kw)
    return d


# -------------------------------------------- every attribute reaches a row

def _attribute_sets(path):
    """Parsed here, independently of the reader under test."""
    root = ET.parse(path).getroot()
    return [dict(el.attrib)
            for el in root.findall(".//ModelledSubgroup")]


def test_every_attribute_in_the_xml_reaches_its_row(tmp_path):
    """The reader's rows against an independent parse of the same file.

    Compared attribute set by attribute set, including an attribute this
    package does not name, because a field with no consumer is still
    carried.
    """
    p = _write(tmp_path, [
        _residue(10, SomeFutureMetric="1.234", another_one="x"),
        _water(201),
    ])
    rec = VR.rows(p)
    assert rec["rows"]["status"] == MEASURED, rec["rows"]
    rows = rec["rows"]["value"]
    independent = _attribute_sets(p)
    assert len(rows) == len(independent)
    for row, attrib in zip(rows, independent):
        assert row["raw"] == attrib, (row["raw"], attrib)
        assert set(row["attributes"]) == set(attrib)
    novel = rows[0]
    assert "SomeFutureMetric" in novel["unmapped"], novel["unmapped"]
    assert novel["attributes"]["SomeFutureMetric"] == 1.234
    assert novel["attributes"]["another_one"] == "x"


def test_the_comparison_can_fail(tmp_path):
    """The negative control for the test above.

    `ValidationReport.residues()` is the reader this module sits beside,
    and it drops attributes by design, so the same comparison against it
    must find attributes missing. That shows a dropped attribute fails
    the comparison above.
    """
    p = _write(tmp_path, [_residue(10, SomeFutureMetric="1.234")])
    independent = _attribute_sets(p)[0]
    subset = ValidationReport(str(p)).residues()[0]
    missing = set(independent) - set(subset)
    assert missing, ("residues() carried every attribute, so the "
                     "comparison in the test above cannot fail")
    assert "SomeFutureMetric" in missing
    assert "NatomsEDS" in missing, sorted(missing)


def test_residues_is_unchanged(tmp_path):
    """The key set of `ValidationReport.residues()` is pinned.

    `rows()` is a separate method on the same class, so a consumer of
    `residues()` reads the same keys whether or not it is used.
    """
    p = _write(tmp_path, [_residue(10)])
    got = set(ValidationReport(str(p)).residues()[0])
    assert got == {
        "chain", "resnum", "resname", "altcode", "model", "icode", "rsrz", "rscc",
        "rsr", "ediam", "owab", "rama", "rota", "n_clashes",
        "worst_clash", "clash_ids", "clash_atoms", "bonds_rmsz",
        "angles_rmsz"}, sorted(got)


def test_the_report_method_reaches_the_same_rows(tmp_path):
    p = _write(tmp_path, [_residue(10), _water(201)])
    rep = ValidationReport(str(p))
    assert rep.rows()["rows"]["value"] == VR.rows(p)["rows"]["value"]


# --------------------------------------------------- absent is not a zero

def test_a_water_carries_rsrz_None_not_zero_and_not_absent(tmp_path):
    """The wwPDB computes RSRZ for standard residues only.

    A row with no `rsrz` key makes a consumer fall through to a default,
    and a zero there says the water fits its density perfectly.
    """
    p = _write(tmp_path, [_residue(10), _water(201)])
    rows = VR.rows(p)["rows"]["value"]
    w = [r for r in rows if r["is_water"]][0]
    assert "rsrz" in w, "the key is absent, so a consumer sees no field"
    assert w["rsrz"] is None, w["rsrz"]
    assert w["rsrz"] != 0
    assert "rsrz" in w["absent"], w["absent"]
    # and the residue that does carry one is unaffected
    aa = [r for r in rows if not r["is_water"]][0]
    assert aa["rsrz"] == 0.40


def test_a_distribution_over_a_field_no_row_carries_says_so(tmp_path):
    """The distribution says NOT MEASURED with n = 0. It is not None, not
    an empty dict and not a distribution of zeros."""
    p = _write(tmp_path, [_water(200 + i) for i in range(25)]
               + [_residue(10)])
    t = VR.triage_waters(p)
    d = t["distribution"]["value"]
    assert d["waters"]["rsrz"]["status"] == NOT_MEASURED, d["waters"]
    assert d["waters"]["rsrz"]["n"] == 0
    assert d["waters"]["ediam"]["n"] == 25
    assert d["waters"]["natoms_eds"]["max"] == 1, d["waters"]["natoms_eds"]


# ------------------------------------------------ a report that cannot be read

def test_a_file_that_does_not_parse_is_not_measured(tmp_path):
    p = tmp_path / "broken.xml"
    p.write_text("<wwPDB-validation-information><Entry pdbid='X'>")
    rec = VR.rows(p)
    assert rec["rows"]["status"] == NOT_MEASURED
    assert rec["rows"]["value"] is None
    assert "did not parse" in rec["rows"]["reason"]
    assert rec["rows"]["what_would_supply_it"]
    assert [n["path"] for n in rec["not_measured"]]


def test_a_missing_file_is_not_measured(tmp_path):
    rec = VR.rows(tmp_path / "nothing-here.xml")
    assert rec["rows"]["status"] == NOT_MEASURED
    assert "not a clean report" in rec["rows"]["reason"]


def test_a_report_with_no_entry_is_not_measured(tmp_path):
    """Parses, and is not a validation report.

    Returning its subgroups would hand back a row list assembled from a
    file nothing identifies as a report.
    """
    p = _write(tmp_path, [_residue(10)], entry=False)
    rec = VR.rows(p)
    assert rec["rows"]["status"] == NOT_MEASURED, rec["rows"]
    assert "Entry" in rec["rows"]["reason"]
    assert rec["rows"]["value"] is None


def test_a_report_declaring_no_residue_is_not_measured(tmp_path):
    """An empty row list reads as a structure with nothing to report."""
    p = _write(tmp_path, [])
    rec = VR.rows(p)
    assert rec["rows"]["status"] == NOT_MEASURED, rec["rows"]
    assert rec["coverage"]["status"] == NOT_MEASURED
    assert rec["completeness"]["status"] == NOT_MEASURED


def test_every_failure_path_reaches_the_not_measured_index(tmp_path):
    """The one field an agent that reads nothing else still reads."""
    for rec in (VR.rows(tmp_path / "absent.xml"),
                VR.rows(_write(tmp_path, [], name="empty.xml"))):
        paths = {n["path"] for n in rec["not_measured"]}
        assert {"rows", "completeness"} <= paths, paths
        assert all(n["reason"] for n in rec["not_measured"])


# ------------------------------------------------------- model selection

def test_an_ensemble_returns_one_model_and_says_which(tmp_path):
    """Summing across models would double count every residue."""
    p = _write(tmp_path, [_residue(10, model="1"), _residue(11, model="1"),
                          _residue(10, model="2")])
    rec = VR.rows(p)
    assert rec["rows"]["n_rows"] == 2
    assert rec["rows"]["model"] == 1
    assert rec["rows"]["n_rows_other_models"] == 1
    assert rec["rows"]["models_present"] == {"1": 2, "2": 1}
    assert VR.rows(p, model=2)["rows"]["n_rows"] == 1


def test_a_model_the_report_does_not_declare_is_not_measured(tmp_path):
    p = _write(tmp_path, [_residue(10, model="1")])
    rec = VR.rows(p, model=7)
    assert rec["rows"]["status"] == NOT_MEASURED, rec["rows"]
    assert "model 7" in rec["rows"]["reason"]


# ------------------------------------------------- the water triage wiring

def test_triage_runs_from_a_report_path_in_one_step(tmp_path):
    """A report path in and verdicts out, with `triage` called on the rows
    unchanged."""
    p = _write(tmp_path, [_residue(10)]
               + [_water(200 + i) for i in range(25)])
    t = VR.triage_waters(p)
    assert t["n_waters"]["value"] == 25
    assert t["summary"]["value"]["n_waters"] == 25
    assert len(t["verdicts"]["value"]) == 25
    # the same answer as calling triage on the rows by hand
    rows = VR.rows(p)["rows"]["value"]
    assert t["verdicts"]["value"] == waters.triage(rows)


def test_a_criterion_that_could_not_be_applied_says_so(tmp_path):
    """`triage` is silent when the relative floors cannot be computed.

    `_ediam_floor` and `_b_ceiling` return None below 20 waters and the
    density test then never fires, so a KEEP from such a run was reached
    without the density criterion. The adapter reports which criteria ran.
    """
    few = _write(tmp_path, [_water(200 + i) for i in range(5)],
                 name="few.xml")
    t = VR.triage_waters(few)
    c = t["criteria"]
    assert c["ediam_floor_this_entry"]["status"] == NOT_MEASURED
    assert "20" in c["ediam_floor_this_entry"]["reason"]
    assert c["b_ceiling_this_entry"]["status"] == NOT_MEASURED
    # the fixed bars are reported with the constant they came from
    assert c["clash_serious_overlap_A"]["value"] == waters.CLASH_SERIOUS
    assert (c["clash_serious_overlap_A"]["measured_by"]
            == "depverdict.refine.waters.CLASH_SERIOUS")
    # and the verdicts are still produced, on the evidence that was there
    assert len(t["verdicts"]["value"]) == 5

    many = _write(tmp_path, [_water(200 + i) for i in range(25)],
                  name="many.xml")
    c2 = VR.triage_waters(many)["criteria"]
    assert c2["ediam_floor_this_entry"]["status"] == MEASURED, c2
    assert c2["b_ceiling_this_entry"]["status"] == MEASURED


def test_the_report_is_not_bound_to_a_model_and_says_so(tmp_path):
    """This route takes no model, so it cannot check the report is its.

    Verdicts are joined by chain and residue number. A report from
    another model keys onto whatever water carries that number, and a
    water is then judged on evidence about a different structure. The
    coordinate route binds them; this one records that it did not.
    """
    p = _write(tmp_path, [_water(200 + i) for i in range(25)])
    t = VR.triage_waters(p)
    n = t["report_matches_model"]
    assert n["status"] == NOT_MEASURED, n
    assert n["value"] is None
    assert "review_waters" in n["what_would_supply_it"]
    assert "report_matches_model" in {x["path"] for x in t["not_measured"]}


def test_a_model_with_no_water_is_not_a_verdict(tmp_path):
    """Zero waters is a fact about the model, not a clean solvent."""
    p = _write(tmp_path, [_residue(10)])
    t = VR.triage_waters(p)
    assert t["n_waters"]["status"] == MEASURED
    assert t["n_waters"]["value"] == 0
    assert t["verdicts"]["status"] == NOT_MEASURED
    assert t["summary"]["status"] == NOT_MEASURED
    assert "no water" in t["verdicts"]["reason"]


def test_triage_on_an_unreadable_report_is_not_measured(tmp_path):
    p = tmp_path / "broken.xml"
    p.write_text("not xml at all")
    t = VR.triage_waters(p)
    for k in ("n_waters", "verdicts", "summary", "distribution"):
        assert t[k]["status"] == NOT_MEASURED, (k, t[k])
        assert t[k]["value"] is None


# ----------------------------------------------------------- the PDF route

def test_a_pdf_is_refused_for_water_triage(tmp_path):
    """Its rows carry no density, and `triage` reads None as "no fire".

    Every water would come back KEEP from a run that consulted no
    density, so the route is refused and the verdicts are NOT MEASURED.
    """
    p = tmp_path / "report.pdf"
    p.write_bytes(b"%PDF-1.7\n")
    t = VR.triage_waters(p)
    assert t["verdicts"]["status"] == NOT_MEASURED
    assert "no per-residue density" in t["verdicts"]["reason"]


def test_pdf_rows_are_the_outliers_and_say_so():
    """Assembled from the lists `valreport_pdf` reconciles, not from a
    residue table, so the record refuses to call them complete."""
    found = {
        "rotamer": [{"mol": "1", "chain": "A", "resnum": "29",
                     "resname": "VAL"}],
        "rsrz": [{"mol": "1", "chain": "A", "resnum": "52A",
                  "resname": "SER", "rsrz": "3.10"}],
        "clash": [{"mol1": "1", "chain1": "A", "resnum1": "217[A]",
                   "resname1": "ARG", "atom1": "HH11",
                   "mol2": "1", "chain2": "B", "resnum2": "91",
                   "resname2": "GLU", "atom2": "OE2",
                   "distance": "1.80", "overlap": "0.47"}],
    }
    rows, lists = VR.rows_from_pdf_outliers(found)
    assert lists == ["clash", "rotamer", "rsrz"]
    by = {(r["chain"], r["resnum"], r["icode"]): r for r in rows}
    assert by[("A", 29, "")]["rota"] == "OUTLIER"
    assert by[("A", 52, "A")]["rsrz"] == 3.10
    # the insertion code and the alternate conformer both survive the
    # residue-number column, which is where the PDF writes them
    alt = by[("A", 217, "")]
    assert alt["altcode"] == "A", alt
    assert alt["n_clashes"] == 1 and alt["worst_clash"] == 0.47
    assert by[("B", 91, "")]["n_clashes"] == 1
    # every density field is absent on every row, and named
    for r in rows:
        assert r["ediam"] is None and r["owab"] is None
        assert "EDIAm" in r["absent"] and "owab" in r["absent"]
    assert by[("A", 52, "A")]["rsrz"] is not None
    assert "rsrz" not in by[("A", 52, "A")]["absent"]


# -------------------------------------------------- provenance and surplus

def test_the_record_names_what_produced_each_attribute(tmp_path):
    """Read from the report's own `programs` block."""
    p = _write(tmp_path, [_residue(10)])
    rec = VR.rows(p)
    prov = rec["attribute_provenance"]
    assert prov["rsrz"] == {"program": "eds", "version": "3.0"}
    cov = rec["coverage"]["value"]
    assert cov["rsrz"]["produced_by"] == {"program": "eds",
                                          "version": "3.0"}
    assert cov["rsrz"]["n_rows_with"] == 1
    lines = VR.attribute_lines(rec)
    assert any("rsrz" in l and "eds 3.0" in l for l in lines), lines


def test_entry_attributes_with_no_consumer_are_named(tmp_path):
    """Entry attributes the summary does not read are listed, so a field
    with no consumer stays visible."""
    p = _write(tmp_path, [_residue(10)])
    rec = VR.rows(p)
    assert rec["entry"]["value"]["DCC_Rfree"] == 0.2960
    assert "DCC_Rfree" in rec["entry"]["not_in_summary"]
    assert "pdbid" not in rec["entry"]["not_in_summary"]


def test_the_conventions_are_carried_in_the_record(tmp_path):
    rec = VR.rows(_write(tmp_path, [_residue(10)]))
    assert set(rec["conventions"]) == {"water_names", "model_selection",
                                       "resnum_type"}
    assert all(v["why"] for v in rec["conventions"].values())


def test_the_measurement_shape_is_the_projects_own(tmp_path):
    """Imported from `orchestrate.state`, not a second copy of it, so the
    record shape has one definition."""
    from depverdict.orchestrate import state
    rec = VR.rows(_write(tmp_path, [_residue(10)]))
    for path, node in state.walk(rec):
        assert node["status"] in (state.MEASURED, state.NOT_MEASURED), path
        assert "value" in node, path
        if node["status"] == state.NOT_MEASURED:
            assert node["value"] is None and node["reason"], path
        else:
            assert node["measured_by"], path


# ------------------------------------------- the reproduction control

@pytest.mark.skipif(not ROUND11.is_file() or not E,
                    reason=f"NOT MEASURED on this machine: {ROUND11} or "
                           f"its expected figures in the local fixture "
                           f"map are not here, so the reproduction "
                           f"control did "
                           f"not run. It is a collaborator's unpublished "
                           f"report and is not in this repository")
def test_the_water_triage_of_one_report_reproduces_an_independent_reading():
    """The water triage of one real report, against the figures held for it.

    The expected figures come from an independent analysis of the same
    report: the XML parsed directly and `waters.triage` called on the
    result. The adapter is held to that answer.

    The EDIAm figures are asserted because they decide how this report is
    read: a residue-level bar of 0.8 calls about a third of the waters
    unsupported, while these waters' median is above the protein's in
    the same
    structure and every one of them is a single atom.
    """
    t = VR.triage_waters(ROUND11)
    s = t["summary"]["value"]
    w = E["waters"]
    assert t["n_waters"]["value"] == w["n"], t["n_waters"]
    assert (s["n_waters"], s["keep"], s["review"], s["remove"]) \
        == (w["n"], w["keep"], w["review"], w["remove"]), s

    d = t["distribution"]["value"]
    assert d["waters"]["ediam"]["median"] == w["ediam_median"], \
        d["waters"]["ediam"]
    assert d["protein"]["ediam"]["median"] == pytest.approx(
        E["protein_ediam_median"])
    assert d["waters"]["ediam"]["median"] > d["protein"]["ediam"]["median"]
    assert d["waters"]["natoms_eds"]["max"] == 1
    assert d["protein"]["natoms_eds"]["min"] > 1
    assert t["criteria"]["ediam_floor_this_entry"]["value"] == \
        E["ediam_floor"]


@pytest.mark.skipif(not ROUND11.is_file() or not E,
                    reason=f"NOT MEASURED on this machine: {ROUND11} or "
                           f"its expected figures are not here")
def test_round11_rows_carry_every_attribute_of_the_real_report():
    """The attribute-set comparison on a real report, parsed here."""
    rec = VR.rows(ROUND11)
    rows = rec["rows"]["value"]
    independent = _attribute_sets(ROUND11)
    assert len(rows) == len(independent) == E["rows"]
    for row, attrib in zip(rows, independent):
        assert row["raw"] == attrib
    seen = {k for a in independent for k in a}
    assert set(rec["coverage"]["value"]) == seen, sorted(seen)
    # attributes that `residues()` does not carry
    assert {"NatomsEDS", "OPIA", "avgoccu", "said", "seq", "ent",
            "phi", "psi"} <= seen


@pytest.mark.skipif(not ROUND11_PDF.is_file(),
                    reason=f"NOT MEASURED on this machine: {ROUND11_PDF} "
                           f"is not here")
def test_the_real_pdf_is_refused_rather_than_truncated():
    """Its lists do not reconcile against their declared counts.

    The PDF reader refuses the file for that reason, and the record
    carries the refusal as NOT MEASURED rather than returning the rows
    that were read.
    """
    rec = VR.rows(ROUND11_PDF)
    assert rec["rows"]["status"] == NOT_MEASURED, rec["rows"]
    assert "declares" in rec["rows"]["reason"]
    opted = VR.rows(ROUND11_PDF, allow_unreconciled=True)
    assert opted["rows"]["status"] == MEASURED
    assert opted["rows"]["read_is_partial"] is True
    assert opted["rows"]["unreconciled_classes"]
    assert opted["completeness"]["status"] == NOT_MEASURED


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
