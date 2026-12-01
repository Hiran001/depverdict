#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Each reader's declared capability, against what that reader returns.

Two readers answer the report-coverage question differently, and a
consumer cannot tell which one ran from the flag list alone.
`READER_CAPABILITY` declares, per reader, whether a parsed list can be
reconciled against a count the report declares and whether declared
sections of the report can be counted. The controls compare that
declaration with what each reader returns, so a table that no longer
matches a reader fails here.

Each property is asserted in both directions, so neither branch passes by
returning nothing:

  * a reader that claims to reconcile returns an accounting, and one that
    does not returns None with a reason, so that an absent accounting is
    not read as a clean one;
  * a reader that claims to account for sections returns a declared-section
    count, and one that does not omits it rather than returning zero;
  * the triage over the XML reader carries the capability through, and its
    report-level denominator is UNMEASURED, because that reader cannot
    supply one;
  * the text surfaces state the three denominators from one function, so
    the command line and the server cannot say different things.

Requires gemmi and the synthetic fixture that tests/make_synthetic.py
writes. CCP4, the network and a real validation report are not needed. The
PDF branch is exercised through a stub reader, because a real report
carries unpublished coordinates. What is under test is the contract
between the branch and its consumers, not the text extraction, which
tests/test_report_reader_coverage.py and
tests/test_report_reader_on_real_shapes.py cover.

Run: ./.venv/bin/python -I tests/test_reader_capability.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from depverdict.triage import run as T                        # noqa: E402

SYN = ROOT / "tests" / "synthetic"
MODEL = SYN / "synthetic.cif"

results: list = []


def check(name: str, ok, detail: str = "") -> None:
    # Coerced to bool: an `and` over a list returns the list, and the
    # tally over the results would then raise instead of reporting a
    # verdict.
    ok = bool(ok)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def matching_xml(tmp: pathlib.Path) -> pathlib.Path:
    """An XML report whose residue identities match the fixture model.

    The triage refuses a report that names residues the model does not
    carry, so the rows are written from the fixture model's own residues.
    """
    import gemmi
    st = gemmi.read_structure(str(MODEL))
    st.setup_entities()
    rows = [(st[0][0].name, r.seqid.num, r.name) for r in st[0][0]][:2]
    (c1, n1, m1), (c2, n2, m2) = rows
    p = tmp / "capability_report.xml"
    p.write_text(
        '<?xml version="1.0"?><wwPDB-validation-information>'
        '<Entry pdbid="TEST" PDB-resolution="2.00" PDB-Rfree="0.234" '
        'clashscore="3.2" percent-RSRZ-outliers="1.1"/>'
        f'<ModelledSubgroup chain="{c1}" resnum="{n1}" resname="{m1}" '
        'rsrz="3.10" rscc="0.55" owab="88.0" rama="OUTLIER" rota="Favored"/>'
        f'<ModelledSubgroup chain="{c2}" resnum="{n2}" resname="{m2}" '
        'rsrz="-0.40" rscc="0.96" owab="20.0" rama="Favored" rota="Favored"/>'
        '</wwPDB-validation-information>')
    return p


def declaration_matches(record: dict, reader: str) -> list:
    """Every way `record` contradicts what `reader` declares it can do."""
    cap = record.get("reader_capability") or {}
    bad = []
    if not cap:
        return [f"{reader}: the record carries no reader_capability"]
    if cap.get("reconciles_each_list"):
        if not record.get("accounting"):
            bad.append(f"{reader} claims to reconcile each list and "
                       f"returned no accounting")
    else:
        if record.get("accounting") is not None:
            bad.append(f"{reader} claims no reconciliation and returned an "
                       f"accounting")
        if not record.get("accounting_absent_because"):
            bad.append(f"{reader} returned no accounting and no reason, so "
                       f"an absent one reads as a clean one")
    if cap.get("accounts_for_sections"):
        if record.get("n_declared_sections") is None:
            bad.append(f"{reader} claims to account for sections and "
                       f"returned no declared-section count")
    else:
        if record.get("n_declared_sections") is not None:
            bad.append(f"{reader} claims no section accounting and returned "
                       f"a declared-section count")
    # The third key is compared the same way as the other two, so the
    # table and the reader cannot differ on it without this failing.
    if cap.get("reports_ligand_geometry_coverage"):
        if record.get("ligand_geometry_coverage") is None:
            bad.append(f"{reader} claims to report ligand geometry coverage "
                       f"and returned none")
    else:
        if record.get("ligand_geometry_coverage") is not None:
            bad.append(f"{reader} claims no ligand geometry coverage and "
                       f"returned some")
    return bad


def xml_arm(tmp: pathlib.Path) -> None:
    report = matching_xml(tmp)
    rec = T.read_report(str(report))
    check("the XML reader names itself", rec.get("source") == "xml",
          str(rec.get("source")))
    check("the XML record matches its own declaration",
          not declaration_matches(rec, "xml"),
          "; ".join(declaration_matches(rec, "xml")))
    cap = rec["reader_capability"]
    check("and it declares both accountings absent",
          cap["reconciles_each_list"] is False
          and cap["accounts_for_sections"] is False,
          str(cap))
    check("and it declares no ligand geometry coverage",
          cap.get("reports_ligand_geometry_coverage") is False,
          str(cap.get("reports_ligand_geometry_coverage")))
    check("the classes it returned travel with it",
          isinstance(cap.get("classes_returned"), list)
          and cap["classes_returned"],
          str(cap.get("classes_returned")))

    t = T.triage(str(MODEL), str(report))
    check("the triage carries the capability through",
          (t.get("reader_capability") or {}).get("accounts_for_sections")
          is False)
    check("and its report-level denominator is UNMEASURED",
          t.get("report_sections_declared") is None
          and "UNMEASURED" in t["scope"])
    lines = T.denominator_lines(t)
    check("the denominator lines say so in the same words",
          any(l.startswith("report") and "UNMEASURED" in l for l in lines),
          " | ".join(lines))
    check("and the coverage line is over the flags the reader returned",
          any(l.startswith("coverage") and "this reader returned" in l
              for l in lines))


class _StubPdf:
    """The PDF reader's record shape, with its two accountings present.

    A real report is not in the repository, so the branch is exercised on
    the shape its consumers read. The arm tests that the PDF branch
    attaches the pdf capability and that the capability agrees with the
    keys the record carries.
    """

    #: `read_report` reads the ligand-geometry coverage before the outlier
    #: lists, so the stub provides it. A stub without it fails with
    #: AttributeError before the branch is exercised. The coverage is
    #: returned in its complete shape with no ligand in it, so the arm tests
    #: the capability attachment and not the coverage verdict, which has its
    #: own suite in tests/test_ligand_geometry_coverage.py.
    class ReportUnreadable(RuntimeError):
        pass

    @staticmethod
    def ligand_geometry_coverage(path):
        return {"modelled": [], "analysed": [], "unanalysed": [],
                "coverage_sentence": None,
                "excluded_from_standard_geometry_section": [],
                "accounting": {"state": "no ligands table found",
                               "modelled_copies": 0, "analysed_copies": 0,
                               "unanalysed_copies": 0,
                               "repeated_rows_collapsed": 0,
                               "coverage_sentence_present": False,
                               "why_no_sentence_is_not_evidence":
                                   "stub: cannot distinguish"}}

    @staticmethod
    def outliers(path):
        return {"outliers": {"bond": [], "angle": [], "clash": []},
                "accounting": {"bond": {"declared": 0, "parsed": 0,
                                        "state": "reconciled"}},
                "declared_sections": [],
                "n_declared_sections": 3,
                "n_sections_without_a_handler": 1,
                "flags_declared_in_sections_without_a_handler": 7,
                "is_preliminary": False,
                "report": str(path)}


def pdf_arm(tmp: pathlib.Path) -> None:
    import depverdict.diagnose as D
    real = getattr(D, "valreport_pdf", None)
    D.valreport_pdf = _StubPdf                              # type: ignore
    try:
        p = tmp / "not_xml.pdf"
        p.write_bytes(b"%PDF-1.4\n% a container, not a report\n")
        rec = T.read_report(str(p))
    finally:
        if real is not None:
            D.valreport_pdf = real                          # type: ignore
    check("a non-XML file goes to the PDF branch",
          rec.get("source") == "pdf", str(rec.get("source")))
    check("the PDF record matches its own declaration",
          not declaration_matches(rec, "pdf"),
          "; ".join(declaration_matches(rec, "pdf")))
    cap = rec["reader_capability"]
    check("and it declares both accountings present",
          cap["reconciles_each_list"] is True
          and cap["accounts_for_sections"] is True, str(cap))


def negative_control() -> None:
    """The comparison fails on a record that contradicts its declaration.

    Two records are planted: one claiming to reconcile while returning
    nothing, and one claiming no section accounting while returning a
    count. Each is caught, and a consistent record is not.
    """
    liar_a = {"reader_capability": {"reconciles_each_list": True,
                                    "accounts_for_sections": True},
              "accounting": None, "n_declared_sections": 3}
    liar_b = {"reader_capability": {"reconciles_each_list": False,
                                    "accounts_for_sections": False},
              "accounting": None,
              "accounting_absent_because": "stated",
              "n_declared_sections": 3}
    honest = {"reader_capability": {"reconciles_each_list": False,
                                    "accounts_for_sections": False},
              "accounting": None,
              "accounting_absent_because": "stated",
              "n_declared_sections": None}
    check("a reader claiming an accounting it did not return is caught",
          bool(declaration_matches(liar_a, "planted")))
    check("a reader returning a section count it disclaims is caught",
          bool(declaration_matches(liar_b, "planted")))
    check("and an honest record is not caught",
          not declaration_matches(honest, "planted"),
          "; ".join(declaration_matches(honest, "planted")))


def surfaces_share_one_formatter() -> None:
    """Both text surfaces read the denominators from one function.

    With one formatter the command line and the server state the same
    three denominators, and a figure over the flags read does not appear
    under the bare word `coverage`, which a reader would take for coverage
    of the report. Asserted on the source: both files name
    `denominator_lines`.
    """
    for rel in ("depverdict/cli.py", "depverdict/server.py"):
        text = (ROOT / rel).read_text()
        check(f"{rel} reads denominator_lines",
              "denominator_lines" in text)


def main() -> int:
    results.clear()
    if not MODEL.is_file():
        print(f"  {MODEL} is absent. Run tests/make_synthetic.py first.")
        print("  NOT A PASS: nothing was compared.")
        return 2
    tmp = ROOT / "tests" / "_capability_tmp"
    tmp.mkdir(exist_ok=True)
    try:
        xml_arm(tmp)
        pdf_arm(tmp)
    finally:
        for f in tmp.iterdir():
            f.unlink()
        tmp.rmdir()
    negative_control()
    surfaces_share_one_formatter()
    print(f"\n  {sum(results)} of {len(results)} checks pass over "
          f"{len(T.READER_CAPABILITY)} declared reader(s)")
    print("  WHAT THIS DOES NOT CHECK: whether either reader's lists are "
          "correct, and whether a real report's sections are all handled. "
          "The PDF arm runs on the record shape rather than on a report.")
    return 0 if all(results) else 1


def table_arm() -> None:
    """The table's own obligations, which are not a record's.

    `declaration_matches` compares one record's behaviour against what its
    reader declares, and a minimal record that declares two keys
    consistently satisfies it. Whether the table documents a declared
    incapability is a separate property, asserted here: a reader that
    reports no ligand geometry coverage states why, so that an absent
    coverage is not read as a report with no ligands.
    """
    for reader, cap in T.READER_CAPABILITY.items():
        check(f"{reader} declares the ligand-geometry capability at all",
              "reports_ligand_geometry_coverage" in cap,
              str(sorted(cap)))
        if cap.get("reports_ligand_geometry_coverage") is False:
            check(f"and {reader}, which cannot report it, says why",
                  bool(cap.get("because")), str(cap.get("because"))[:70])


def test_reader_capability():
    """The pytest entry point, so an ordinary run collects this file."""
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
