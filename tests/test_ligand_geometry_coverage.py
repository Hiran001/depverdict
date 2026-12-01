# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the ligand-geometry coverage reader.

A ligand with no entry in the wwPDB Chemical Component Dictionary is
excluded from Mogul analysis, and section 5.6 of the validation report then
prints "There are no bond length outliers" scoped to the components it did
analyse. A depositor reading that sentence cannot tell that their ligand was
not among them. The reader reports which modelled copies the verdict of the
section covers.

The fixtures are synthetic text. Real reports carrying an excluded ligand
are unpublished and are not committed, and a control has to run on a
committed input, so the text below reproduces the table shapes of such a
report, including the diagonal watermark tokens that text extraction
scatters into the rows.

Run directly or under pytest.
"""
from __future__ import annotations

import pathlib
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))))
# The tests directory itself is added for the shared helpers. pytest puts
# it on the path, and a direct run, which the gate uses, does not.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

from depverdict.diagnose.valreport_pdf import (                 # noqa: E402
    ligand_geometry_coverage_from_text as cov)
from cannot_run import not_run, skip_types                   # noqa: E402


class _CannotRun(Exception):
    """This control cannot run here, for the reason it carries."""


# A report where the novel ligand has no definition: three copies of LIG at
# `22/?`, one GOL at `6/?`, and a Mogul table naming only GOL. The watermark
# tokens (`i`, `tR`, `cr`, `us`) are interleaved as pdftotext emits them,
# because an anchored pattern would reject the rows and the reader would
# then report a clean section.
EXCLUDED = """
5.6    Ligand geometry
                       i
Of 4 ligands modelled in this entry, 3 could not be matched to an existing wwPDB Chemical
Component Dictionary definition at this stage - leaving 1 for Mogul analysis.
                                                          tR
 Mol      Type    Chain    Res     Link
                                              cr    Bond lengths
                                             Counts RMSZ #|Z| > 2
                                                                                 Bond angles
                                                                          Counts RMSZ #|Z| > 2
   3      GOL       B      401       -        5,5,5    0.90      0         5,5,5    1.21     0
                                    us
There are no bond length outliers.
There are no bond angle outliers.
There are no chirality outliers.

Bond lengths and bond angles in the following residue types are not validated in this section: GOL,
LIG

6.4    Ligands
 Mol      Type   Chain     Res    Atoms     RSCC    RSR    B-factors(A2 )    Q<0.9
  3       GOL     B        401     6/?       0.69   0.18    28,37,45,55        0
  4        LIG    A        409     22/?      0.77   0.23    14,32,38,68       22
  4        LIG    A        408     22/?      0.85   0.16    18,23,29,35       22
  4        LIG    B        402     22/?      0.91   0.12    16,22,28,37       22
"""

# The same entry after the archive assigned a code: every copy has a Mogul
# row, the `Atoms` column carries a dictionary count, and the coverage
# sentence is absent because nothing was excluded.
COVERED = """
5.6    Ligand geometry
 Mol      Type    Chain     Res   Link
   3      A1DRI     B       402     -     21,24,24  2.50   8 (38%)          27,37,37   3.67  11 (40%)
   2       GOL      B       401     -      5,5,5    0.90       0             5,5,5     1.21      0
   3      A1DRI     A       401     -     21,24,24  2.43   8 (38%)          27,37,37   3.79  12 (44%)
   3      A1DRI     B       403     -     21,24,24  2.43  10 (47%)          27,37,37   4.73  12 (44%)

6.4    Ligands
 Mol      Type   Chain     Res    Atoms     RSCC    RSR    B-factors(A2 )    Q<0.9
  2        GOL      B        401     6/6       0.69   0.18    28,37,45,55        0
  3       A1DRI     B        403    22/22      0.77   0.23    14,32,38,68       22
  3       A1DRI     A        401    22/22      0.85   0.16    18,23,29,35       22
  3       A1DRI     B        402    22/22      0.91   0.12    16,22,28,37       22
"""

NO_LIGANDS = """
5.6    Ligand geometry
There are no ligands in this entry.
"""

# A table reprinted across a page break: the same copy twice.
REPEATED = COVERED + """
  3       A1DRI     B        403    22/22      0.77   0.23    14,32,38,68       22
"""

_results = []


def check(name, ok, detail=""):
    _results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail else ""))


def test_an_excluded_ligand_is_named_and_the_section_is_not_a_pass():
    r = cov(EXCLUDED)
    a = r["accounting"]
    check("an excluded ligand gives INCOMPLETE COVERAGE",
          a["state"] == "INCOMPLETE COVERAGE", a["state"])
    check("all four modelled copies are read",
          a["modelled_copies"] == 4, a["modelled_copies"])
    check("only the one analysed copy counts as covered",
          a["analysed_copies"] == 1, a["analysed_copies"])
    names = sorted((u["comp"], u["chain"], u["res"]) for u in r["unanalysed"])
    check("the three excluded copies are NAMED, not counted",
          names == [("LIG", "A", "408"), ("LIG", "A", "409"),
                    ("LIG", "B", "402")], str(names))
    # The assertion is not "has no dictionary definition". The Atoms column
    # reads `n/?` on a standalone report for components that are analysed,
    # glycerol among them, so it reflects the type of report and not the
    # component. These three copies carry no Mogul row and more than one
    # atom, which is what the verdict is computed from.
    check("each excluded copy has more than one atom, so there is geometry "
          "that was not analysed",
          all(u["atoms_modelled"] > 1 for u in r["unanalysed"]),
          str([u["atoms_modelled"] for u in r["unanalysed"]]))
    check("and the column is reported as what it is, a printed count or not",
          all("dictionary_atom_count_printed" in u for u in r["unanalysed"]))
    check("the report's own sentence is read and AGREES with the tables",
          a["sentence_agrees_with_the_tables"] is True)
    check("the standard-geometry exclusion list is read too",
          r["excluded_from_standard_geometry_section"] == ["GOL", "LIG"],
          str(r["excluded_from_standard_geometry_section"]))
    assert all(o for _n, o, _d in _results), _results
    return (f"{a['analysed_copies']} of {a['modelled_copies']} copies "
            f"covered; {a['unanalysed_copies']} named")


def test_a_fully_covered_report_reads_ok_with_no_sentence():
    """The negative arm. A reader that always returned INCOMPLETE COVERAGE
    would pass the case above and fails this one."""
    r = cov(COVERED)
    a = r["accounting"]
    check("full coverage reads ok", a["state"] == "ok", a["state"])
    check("no copy is reported unanalysed", a["unanalysed_copies"] == 0)
    check("the absent sentence is recorded as absent",
          a["coverage_sentence_present"] is False)
    check("and its absence is explicitly NOT read as evidence",
          "cannot distinguish" in a["why_no_sentence_is_not_evidence"])
    assert all(o for _n, o, _d in _results[-4:]), _results[-4:]
    return f"{a['analysed_copies']} of {a['modelled_copies']} covered, ok"


def test_no_ligands_table_is_no_verdict_rather_than_full_coverage():
    """An empty unanalysed list does not read as nothing excluded.

    The `NO_LIGANDS` fixture is the sentence a report prints when it has no
    ligand, and it is reported as "report states no ligands". A section with
    neither a table nor that sentence is reported as "no ligands table
    found". The two states are different facts: the report saying it has
    none, and this reader finding nothing where a table should be. Keeping
    them apart means a user is not sent to look for a table the report
    never had.
    """
    r = cov(NO_LIGANDS)
    a = r["accounting"]
    check("a report that STATES it has no ligands is reported as saying so",
          a["state"] == "report states no ligands", a["state"])
    check("and unanalysed is empty, which is why the state must be read",
          a["unanalysed_copies"] == 0)
    check("state distinguishes it from ok", a["state"] != "ok")
    r2 = cov("5.6    Ligand geometry\nno table and no statement here\n")
    check("while a report with neither a table nor a statement still reads "
          "as a reader that found nothing",
          r2["accounting"]["state"] == "no ligands table found",
          r2["accounting"]["state"])
    assert all(o for _n, o, _d in _results[-4:]), _results[-4:]
    return f"{a['state']}, and the silent case still reads as a parser miss"


def test_a_row_reprinted_across_a_page_break_is_one_copy():
    r = cov(REPEATED)
    a = r["accounting"]
    check("the repeated row is collapsed",
          a["repeated_rows_collapsed"] == 1, a["repeated_rows_collapsed"])
    check("and the copy count is unchanged", a["modelled_copies"] == 4,
          a["modelled_copies"])
    check("coverage is still ok", a["state"] == "ok", a["state"])
    assert all(o for _n, o, _d in _results[-3:]), _results[-3:]
    return f"collapsed {a['repeated_rows_collapsed']} repeated row"


def test_the_reader_can_still_fail_on_a_planted_exclusion():
    """Removing one Mogul row from the covered report turns the verdict,
    which shows that the ok above comes from the data and not from the
    parser missing the table."""
    broken = COVERED.replace(
        "   3      A1DRI     A       401     -     21,24,24  2.43   8 (38%)"
        "          27,37,37   3.79  12 (44%)\n", "")
    r = cov(broken)
    a = r["accounting"]
    check("removing one Mogul row turns ok into INCOMPLETE COVERAGE",
          a["state"] == "INCOMPLETE COVERAGE", a["state"])
    check("and names exactly the copy whose row was removed",
          [(u["comp"], u["chain"], u["res"]) for u in r["unanalysed"]]
          == [("A1DRI", "A", "401")],
          str([(u["comp"], u["chain"], u["res"]) for u in r["unanalysed"]]))
    # The distinguishing fact is not a dictionary claim: this report prints
    # a dictionary atom count for the copy, which shows only that the
    # report is a post-assignment one and nothing about whether the
    # component is defined.
    check("the copy's Atoms column prints a dictionary count, unlike the "
          "excluded case, which is a fact about the REPORT and not about "
          "whether the component is defined",
          all(u["dictionary_atom_count_printed"] for u in r["unanalysed"]))
    assert all(o for _n, o, _d in _results[-3:]), _results[-3:]
    return "the ok verdict is earned, not a parser miss"


def test_a_refused_outlier_list_does_not_suppress_the_coverage():
    """The coverage is carried whether or not the outlier lists are refused.

    `outliers` refuses a PDF whose declared counts do not reconcile, which is
    right for the lists. The coverage comes from the Ligands and Mogul
    tables and does not depend on the clash list, so it is read separately:
    a report whose clash list declares 27 where text extraction recovers 25
    still yields the ligand coverage, a denominator only the PDF supplies.

    Both paths are asserted. A refusal carries the coverage on the
    exception, and a success attaches it to the record.
    """
    import types
    from depverdict.diagnose import valreport_pdf as vp
    from depverdict.triage import run as T

    planted = cov(EXCLUDED)

    class _Refuses:
        ReportUnreadable = vp.ReportUnreadable

        @staticmethod
        def ligand_geometry_coverage(path):
            return planted

        @staticmethod
        def outliers(path):
            raise vp.ReportUnreadable("clash: declares 27, found 25")

    class _Succeeds(_Refuses):
        @staticmethod
        def outliers(path):
            return {"outliers": {}, "accounting": {}, "declared_sections": [],
                    "n_declared_sections": 0,
                    "n_sections_without_a_handler": 0,
                    "flags_declared_in_sections_without_a_handler": 0,
                    "is_preliminary": False}

    import depverdict.diagnose as D
    import tempfile
    real = getattr(D, "valreport_pdf", None)
    got_refusal = got_success = None
    with tempfile.TemporaryDirectory() as td:
        f = pathlib.Path(td) / "r.pdf"
        f.write_bytes(b"%PDF-1.4\n")
        try:
            D.valreport_pdf = _Refuses                        # type: ignore
            try:
                T.read_report(str(f))
            except vp.ReportUnreadable as e:
                got_refusal = getattr(e, "ligand_geometry_coverage", None)
            D.valreport_pdf = _Succeeds                       # type: ignore
            got_success = T.read_report(str(f)).get(
                "ligand_geometry_coverage")
        finally:
            if real is not None:
                D.valreport_pdf = real                        # type: ignore

    check("a refusal carries the coverage on the exception",
          got_refusal is not None and
          got_refusal["accounting"]["unanalysed_copies"] == 3,
          str(got_refusal and got_refusal["accounting"]["unanalysed_copies"]))
    check("and a success attaches it to the record",
          got_success is not None and
          got_success["accounting"]["unanalysed_copies"] == 3,
          str(got_success and got_success["accounting"]["unanalysed_copies"]))
    assert all(o for _n, o, _d in _results[-2:]), _results[-2:]
    return "coverage reported on both the refusal and the success path"


def main() -> int:
    out = []
    for fn in (test_an_excluded_ligand_is_named_and_the_section_is_not_a_pass,
               test_a_fully_covered_report_reads_ok_with_no_sentence,
               test_no_ligands_table_is_no_verdict_rather_than_full_coverage,
               test_a_row_reprinted_across_a_page_break_is_one_copy,
               test_the_reader_can_still_fail_on_a_planted_exclusion,
               test_a_refused_outlier_list_does_not_suppress_the_coverage,
               test_an_excluded_ligand_is_named_and_the_section_is_not_a_pass,
               test_a_monatomic_copy_is_not_reported_as_uncovered,
               test_a_real_exclusion_still_fires_beside_a_monatomic_one,
               test_a_report_stating_it_has_no_ligands_says_so,
               test_a_row_the_watermark_cut_is_rejoined,
               test_a_head_with_no_counts_is_not_read_as_an_exclusion,
               test_the_atoms_column_is_not_read_as_a_dictionary_definition,
               test_the_refusal_PRINTS_the_coverage_on_both_served_surfaces):
        print(f"\n{fn.__name__}")
        try:
            out.append(fn())
        # An arm that cannot run here (a dependency absent) is reported as
        # not run, neither a pass nor a failure; under pytest its signal is
        # a skip, which derives from BaseException.
        except skip_types(_CannotRun) as e:
            print(f"  NOT RUN: {e}")
        except AssertionError as e:
            print(f"  FAILED: {e}")
    n_ok = sum(1 for _n, o, _d in _results if o)
    print(f"\n{n_ok} of {len(_results)} controls pass")
    print("WHAT THIS DOES NOT ESTABLISH: that the archive's Mogul verdict "
          "can be predicted. It cannot. This establishes which copies the "
          "report's own verdict covers, which is a coverage claim.")
    return 0 if n_ok == len(_results) else 1




# ---------------------------------------------------------------------------
# Each fixture reproduces the shape of a real report rather than an invented
# one, because the shapes that matter here are what text extraction does to
# a table: a watermark fragment on its own line, a row cut in half, a count
# column that prints a question mark.

#: Two monatomic ions and one sulfate. The report's own sentence gives the
#: reason as "are monoatomic", which is a different form from "could not be
#: matched" and has to be matched separately.
MONATOMIC = """
5.6     Ligand geometry
Of 3 ligands modelled in this entry, 2 are monoatomic - leaving 1 for Mogul analysis.
 Mol      Type    Chain     Res   Link
   3      SO4       D        1      -     4,4,4    0.85      0       6,6,6    0.54     0

6.4    Ligands
 Mol      Type   Chain     Res    Atoms     RSCC    RSR    B-factors(A2 )    Q<0.9
  3       SO4      D        1       5/5       0.88   0.14    31,38,44,52        0
  4       CD       E        2       1/1       0.91   0.10    22,22,22,22        0
  4       CD       E        1       1/1       0.89   0.11    24,24,24,24        0
"""

#: The report says it has none, which is a different state from a table
#: this reader did not find.
STATES_NO_LIGANDS = """
5.6    Ligand geometry
There are no ligands in this entry.
"""

#: A Mogul row cut by the watermark: the head, a stray token, then the
#: counts. Matched one line at a time the row would not be seen and its
#: copy would read as not analysed, so the reader joins the pieces.
SPLIT_ROW = """
5.6     Ligand geometry
 Mol      Type    Chain     Res   Link
   2      SO4       I       12      -
                                              cr
     4,4,4    0.34      0       6,6,6    0.08     0

6.4    Ligands
 Mol      Type   Chain     Res    Atoms     RSCC    RSR    B-factors(A2 )    Q<0.9
  2       SO4      I        12      5/5       0.90   0.12    30,36,41,49        0
"""

#: A head whose counts never arrive. It is reported as a row this reader
#: could not read, not as a copy the report declined to analyse.
HEAD_WITH_NO_TAIL = """
5.6     Ligand geometry
 Mol      Type    Chain     Res   Link
   2      SO4       I       12      -
This is prose, not a counts row, so the head above has no tail.

6.4    Ligands
 Mol      Type   Chain     Res    Atoms     RSCC    RSR    B-factors(A2 )    Q<0.9
  2       SO4      I        12      5/5       0.90   0.12    30,36,41,49        0
"""


def test_a_monatomic_copy_is_not_reported_as_uncovered():
    """A metal or a halide has no bond and no angle, so nothing is withheld.

    A monatomic copy has no Mogul row because it has no geometry to
    analyse. It is counted as monatomic and is not named among the copies
    the verdict does not cover, so the coverage line does not fire on every
    entry that carries a metal or a halide.
    """
    r = cov(MONATOMIC)
    a = r["accounting"]
    check("two monatomic ions do NOT give INCOMPLETE COVERAGE",
          a["state"] != "INCOMPLETE COVERAGE", a["state"])
    check("they are counted as monatomic",
          a["unanalysed_monatomic"] == 2, a["unanalysed_monatomic"])
    check("and nothing is counted as withheld",
          a["unanalysed_withheld"] == 0, a["unanalysed_withheld"])
    check("the report's 'are monoatomic' sentence is read too",
          r["coverage_sentence"] is not None
          and r["coverage_sentence"]["left_for_mogul"] == 1,
          str(r["coverage_sentence"]))
    check("and the sentence AGREES with the tables",
          a.get("sentence_agrees_with_the_tables") is True)
    assert all(o for _n, o, _d in _results[-5:]), _results[-5:]
    return (f"{a['analysed_copies']} of {a['modelled_copies']} analysed, "
            f"{a['unanalysed_monatomic']} monatomic, 0 withheld")


def test_a_real_exclusion_still_fires_beside_a_monatomic_one():
    """The paired arm. A multi-atom copy with no Mogul row is still named
    when an ion sits beside it, so the monatomic branch does not exempt the
    section."""
    planted = MONATOMIC.replace(
        "  4       CD       E        1       1/1       0.89   0.11"
        "    24,24,24,24        0",
        "  4       LIG      E        1      22/?      0.89   0.11"
        "    24,24,24,24        0")
    r = cov(planted)
    a = r["accounting"]
    check("a multi-atom unanalysed copy beside an ion still gives "
          "INCOMPLETE COVERAGE",
          a["state"] == "INCOMPLETE COVERAGE", a["state"])
    check("the ion is still counted as monatomic, not as withheld",
          (a["unanalysed_monatomic"], a["unanalysed_withheld"]) == (1, 1),
          f"{a['unanalysed_monatomic']}, {a['unanalysed_withheld']}")
    check("and only the multi-atom copy is named as uncovered",
          [u["comp"] for u in r["unanalysed_withheld"]] == ["LIG"],
          str([u["comp"] for u in r["unanalysed_withheld"]]))
    assert all(o for _n, o, _d in _results[-3:]), _results[-3:]
    return "one monatomic excused, one real exclusion still named"


def test_a_report_stating_it_has_no_ligands_says_so():
    """Distinct from a table this reader could not find."""
    r = cov(STATES_NO_LIGANDS)
    check("the state names the report's own statement",
          r["accounting"]["state"] == "report states no ligands",
          r["accounting"]["state"])
    r2 = cov("5.6    Ligand geometry\nnothing parseable here at all\n")
    check("and a report that says nothing still reads as a parser miss",
          r2["accounting"]["state"] == "no ligands table found",
          r2["accounting"]["state"])
    assert all(o for _n, o, _d in _results[-2:]), _results[-2:]
    return "the two empty states are distinguished"


def test_a_row_the_watermark_cut_is_rejoined():
    r = cov(SPLIT_ROW)
    a = r["accounting"]
    check("the split Mogul row is read, so the copy is analysed",
          a["state"] == "ok" and a["analysed_copies"] == 1,
          f"{a['state']} {a['analysed_copies']}/{a['modelled_copies']}")
    assert all(o for _n, o, _d in _results[-1:]), _results[-1:]
    return "the split row is rejoined and its copy is analysed"


def test_a_head_with_no_counts_is_not_read_as_an_exclusion():
    """A row this reader could not read is not a copy the report declined.

    The join does not reach across arbitrary distance: attaching a head to a
    later row's counts would report one copy's numbers under another's name,
    which is worse than missing the row.
    """
    r = cov(HEAD_WITH_NO_TAIL)
    a = r["accounting"]
    check("an unjoinable head leaves the copy unanalysed rather than "
          "inventing counts for it",
          a["analysed_copies"] == 0, a["analysed_copies"])
    check("and the copy is still counted as modelled",
          a["modelled_copies"] == 1, a["modelled_copies"])
    assert all(o for _n, o, _d in _results[-2:]), _results[-2:]
    return "no counts are invented for a head with no tail"


def test_the_atoms_column_is_not_read_as_a_dictionary_definition():
    """`n/?` tracks the type of report, not the component.

    Glycerol reads `6/?` on a standalone report and is in that report's
    Mogul table, and PO4 and SO4 behave the same. The field is therefore
    named `dictionary_atom_count_printed`, for what the column prints, and
    no field named `has_dictionary_definition` is returned. The verdict is
    computed from Mogul-table membership and not from this column.
    """
    r = cov(EXCLUDED)
    gol = [m for m in r["modelled"] if m["comp"] == "GOL"]
    check("glycerol is present in the Ligands table", len(gol) == 1,
          str(len(gol)))
    check("its Atoms column prints no dictionary count",
          gol[0]["dictionary_atom_count_printed"] is False)
    analysed = {(x["comp"], x["chain"], x["res"]) for x in r["analysed"]}
    check("and it IS analysed, so the column cannot mean 'no definition'",
          ("GOL", "B", "401") in analysed, str(sorted(analysed)))
    check("the field does not claim to be about a definition",
          "has_dictionary_definition" not in gol[0], str(sorted(gol[0])))
    assert all(o for _n, o, _d in _results[-4:]), _results[-4:]
    return "the column is reported as what it is"


def test_the_refusal_PRINTS_the_coverage_on_both_served_surfaces():
    """Storing the coverage on the exception is not reporting it.

    The coverage attached to `ReportUnreadable` reaches a depositor only
    where a served surface prints it. This arm therefore reads the text the
    served tool returns on a refusal, not the attribute: the text names the
    uncovered copies beside the refusal it was given, and a refusal that
    carries no coverage prints no ligand line.
    """
    import tempfile
    import depverdict.diagnose as D
    from depverdict.diagnose import valreport_pdf as vp
    # The served surface needs the transport dependency, which a runner
    # installing only this package's own requirements does not have. Without
    # it this arm reports that it could not run, which is neither a pass nor
    # a failure. The command line prints the same ligand line on a refusal,
    # from the same attribute. This file does not exercise that route.
    try:
        from depverdict import server as S
    except ModuleNotFoundError as exc:
        not_run(f"the served transport is unavailable: {exc}. The command "
                f"line prints the same ligand line and is covered by the "
                f"gate.", _CannotRun)

    planted = cov(EXCLUDED)

    class _Refuses:
        ReportUnreadable = vp.ReportUnreadable

        @staticmethod
        def ligand_geometry_coverage(path):
            return planted

        @staticmethod
        def outliers(path):
            raise vp.ReportUnreadable(
                "clash: the report declares 27 and this reader found 25")

    real = getattr(D, "valreport_pdf", None)
    with tempfile.TemporaryDirectory() as td:
        rp = pathlib.Path(td) / "r.pdf"
        rp.write_bytes(b"%PDF-1.4\n")
        mp = pathlib.Path(td) / "m.cif"
        mp.write_text("data_x\n_entry.id x\n")
        try:
            D.valreport_pdf = _Refuses                        # type: ignore
            served = S.triage_report(str(mp), str(rp))
        finally:
            if real is not None:
                D.valreport_pdf = real                        # type: ignore

    check("the served tool's text names the uncovered copies",
          "LIG" in served and "A/409" in served,
          served[-200:].replace("\n", " ") if served else "(empty)")
    check("and it still reports the refusal it was given",
          "declares 27" in served)
    check("and says the coverage does not depend on that list",
          "does not depend" in served)

    # The paired arm. A refusal carrying no coverage prints no ligand line.
    class _RefusesBare(_Refuses):
        @staticmethod
        def ligand_geometry_coverage(path):
            raise vp.ReportUnreadable("pdftotext is not installed")

    with tempfile.TemporaryDirectory() as td:
        rp = pathlib.Path(td) / "r.pdf"
        rp.write_bytes(b"%PDF-1.4\n")
        mp = pathlib.Path(td) / "m.cif"
        mp.write_text("data_x\n_entry.id x\n")
        try:
            D.valreport_pdf = _RefusesBare                    # type: ignore
            bare = S.triage_report(str(mp), str(rp))
        finally:
            if real is not None:
                D.valreport_pdf = real                        # type: ignore
    check("a refusal with no coverage reports no ligand line rather than "
          "an empty one",
          "ligands " not in bare, bare[-120:].replace("\n", " "))
    assert all(o for _n, o, _d in _results[-4:]), _results[-4:]
    return "the coverage reaches the served text, and is absent when unmeasured"


if __name__ == "__main__":
    _sys.exit(main())
