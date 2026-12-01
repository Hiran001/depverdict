# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""One binding policy, and a reader that does not overstate its coverage.

A report-driven decision rests on two properties.

**A flag whose residue type contradicts the model gets no biological
verdict.** A report and a model arrive as two paths with no cryptographic
relationship. Residue identity is the cheapest independent witness, and a
disagreement at a flagged position proves the two do not describe the same
model at that position. A density verdict attached there would state that
the atoms of a residue the model does not carry are supported by the map.

**A read that finds more rows than the report declares is not a complete
read.** A list truncated to the declaration would be a subset presented as
the whole, the same hazard a short read carries. Both directions refuse,
and so does a duplicate row, because the number of distinct positions is
then not the declared count.

ON NOTHING: SILENT. A report that flags nothing supplies no residue name to
compare and no row to reconcile, so neither property has a subject. No arm
in this file constructs that case.
"""
from unittest.mock import patch
import pathlib
import pytest
import gemmi

from depverdict.triage import run as triage
from depverdict.diagnose import valreport_pdf as vp

HERE = pathlib.Path(__file__).resolve().parent
MODEL = HERE / "synthetic" / "synthetic.cif"
MAPS = HERE / "synthetic" / "synthetic_maps.mtz"


def _two_residues():
    st = gemmi.read_structure(str(MODEL))
    ch = st[0][0]
    return ch.name, ch[0], ch[1]


def _report(declared, rows):
    head = (f"All ({declared}) Ramachandran outliers are listed below:\n"
            f"Mol Chain Res Type\n")
    return head + "".join(f"1 {c} {n} {t}\n" for c, n, t in rows)


# ---------------------------------------------------------------- binding

def _mismatched_answer():
    cname, r1, r2 = _two_residues()
    wrong = "GLY" if r2.name != "GLY" else "ALA"
    text = _report(2, [(cname, r1.seqid.num, r1.name),
                       (cname, r2.seqid.num, wrong)])
    with patch.object(vp, "to_text", return_value=text):
        return triage.triage(str(MODEL), "constructed.pdf",
                             maps=str(MAPS)), wrong, r2


def test_a_contradicted_flag_carries_no_density_verdict():
    answer, wrong, r2 = _mismatched_answer()
    assert r2.name.strip().upper() != wrong
    row = [f for f in answer["flags"]
           if str(f["resnum"]) == str(r2.seqid.num)]
    assert len(row) == 1, row
    row = row[0]
    assert row["density_verdict"] is None, (
        f"a flag naming {wrong} where the model carries {r2.name} was given "
        f"the density verdict {row['density_verdict']!r}, which describes a "
        f"residue the report is not talking about")


def test_a_contradicted_flag_is_quarantined_with_its_reason():
    answer, wrong, r2 = _mismatched_answer()
    row = [f for f in answer["flags"]
           if str(f["resnum"]) == str(r2.seqid.num)][0]
    assert row["outcome"] == "unchecked", row["outcome"]
    because = row["because"].lower()
    assert wrong.lower() in because and r2.name.lower() in because, (
        "the reason does not name both residues, so a reader cannot see "
        "which way the contradiction runs: " + row["because"])


def test_the_matching_flag_is_still_judged():
    """The negative control for the quarantine. A policy that quarantined
    every flag once any flag disagreed would pass the two tests above. The
    agreeing position still receives its verdict."""
    answer, _, r2 = _mismatched_answer()
    others = [f for f in answer["flags"]
              if str(f["resnum"]) != str(r2.seqid.num)]
    assert others, "the constructed report has a second, agreeing flag"
    assert any(f["density_verdict"] is not None for f in others), (
        "no agreeing flag kept its density verdict, so the quarantine is "
        "over-broad")


def test_the_pairing_block_reports_the_contradiction():
    answer, _, _ = _mismatched_answer()
    pairing = answer["report_model_pairing"]
    assert pairing["flags_naming_a_different_residue_type"] == 1
    assert pairing["examples_mismatched"]


def test_an_agreeing_report_quarantines_nothing():
    """The other negative control: with no contradiction, no flag is held."""
    cname, r1, r2 = _two_residues()
    text = _report(2, [(cname, r1.seqid.num, r1.name),
                       (cname, r2.seqid.num, r2.name)])
    with patch.object(vp, "to_text", return_value=text):
        answer = triage.triage(str(MODEL), "constructed.pdf", maps=str(MAPS))
    assert answer["report_model_pairing"][
        "flags_naming_a_different_residue_type"] == 0
    held = [f for f in answer["flags"]
            if f["outcome"] == "unchecked"
            and "does not carry" in str(f.get("because", ""))]
    assert not held, held


# ------------------------------------------------------- reader coverage

def test_a_surplus_row_refuses_like_a_short_one():
    cname, r1, r2 = _two_residues()
    text = _report(1, [(cname, r1.seqid.num, r1.name),
                       (cname, r2.seqid.num, r2.name)])
    with patch.object(vp, "to_text", return_value=text):
        with pytest.raises(vp.ReportUnreadable) as e:
            vp.outliers("constructed.pdf")
    msg = str(e.value).lower()
    assert "1" in msg and "2" in msg, (
        "the refusal does not state the declaration and what was found: "
        + str(e.value))


def test_a_short_row_still_refuses():
    """The short read refuses as well, so the surplus case cannot be met by
    removing the reconciliation altogether."""
    cname, r1, _ = _two_residues()
    text = _report(2, [(cname, r1.seqid.num, r1.name)])
    with patch.object(vp, "to_text", return_value=text):
        with pytest.raises(vp.ReportUnreadable):
            vp.outliers("constructed.pdf")


def test_a_reconciled_read_does_not_refuse():
    """The negative control for both. A reader that refused every report
    would pass the two tests above."""
    cname, r1, r2 = _two_residues()
    text = _report(2, [(cname, r1.seqid.num, r1.name),
                       (cname, r2.seqid.num, r2.name)])
    with patch.object(vp, "to_text", return_value=text):
        parsed = vp.outliers("constructed.pdf")
    acc = parsed["accounting"]["ramachandran"]
    assert acc["state"] == "ok", acc
    assert len(parsed["outliers"]["ramachandran"]) == 2


def test_a_surplus_read_cannot_be_called_complete_coverage():
    """A coverage statement is unreachable over a truncated list.

    The reader refuses before triage runs, so no tally can be computed over
    rows that were cut to the declared count.
    """
    cname, r1, r2 = _two_residues()
    text = _report(1, [(cname, r1.seqid.num, r1.name),
                       (cname, r2.seqid.num, r2.name)])
    with patch.object(vp, "to_text", return_value=text):
        with pytest.raises(vp.ReportUnreadable):
            triage.triage(str(MODEL), "constructed.pdf")


# ------------------------------------------- the outer denominator's absence

def test_a_section_with_no_handler_is_named_and_counted():
    """A declared class this reader cannot parse is report content that was
    not read. Counted in the outer denominator and named, rather than left
    out of a tally over the classes that happen to be handled."""
    text = ("All (1) chirality outliers are listed below:\n"
            "Mol Chain Res Type\n1 A 1 ALA\n")
    with patch.object(vp, "to_text", return_value=text):
        parsed = vp.outliers("constructed.pdf")
    assert parsed["n_declared_sections"] == 1
    assert parsed["n_sections_without_a_handler"] == 1
    assert parsed["flags_declared_in_sections_without_a_handler"] == 1
    assert "chirality" in parsed["sections_without_a_handler"][0]["text"]


def test_a_handled_report_has_no_unhandled_section():
    """The negative control. A detector that called every section unhandled
    would pass the test above."""
    cname, r1, r2 = _two_residues()
    text = _report(2, [(cname, r1.seqid.num, r1.name),
                       (cname, r2.seqid.num, r2.name)])
    with patch.object(vp, "to_text", return_value=text):
        parsed = vp.outliers("constructed.pdf")
    assert parsed["n_declared_sections"] == 1
    assert parsed["n_sections_without_a_handler"] == 0, (
        parsed["sections_without_a_handler"])


def test_a_reader_with_no_section_accounting_leaves_it_unmeasured():
    """An absent section accounting is UNMEASURED, not zero. A reader that
    reports no section coverage has not shown that it read the whole
    report, and a zero here would say it had."""
    from depverdict.triage import run as T
    import tempfile
    flag = {"chain": "A", "resnum": "1", "icode": "", "resname": None,
            "kind": "ramachandran", "severity": "WARNING"}
    real = T.flags_from_report
    T.flags_from_report = lambda report: (
        [flag], {"accounting": {}, "report": str(report),
                 "is_preliminary": False})
    try:
        with tempfile.TemporaryDirectory(prefix="nosections_") as td:
            answer = T.triage(str(MODEL), "REPORT")
    finally:
        T.flags_from_report = real
    assert answer["report_sections_declared"] is None
    assert answer["report_sections_without_a_handler"] is None
    assert "UNMEASURED" in answer["scope"], answer["scope"][:200]
    assert "0 declared section" not in answer["scope"]
