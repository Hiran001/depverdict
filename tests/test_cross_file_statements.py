#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What a statement in the text is compared against, and when it is not.

Two checks read the accompanying document and compare it with the coordinate
file: `consistency.numbers_across_files` for refinement statistics, and
`consistency.ligand_provenance` for where a modelled component came from.
Both decide what a sentence says before deciding whether it agrees, and
every control here is about that first decision.

Each case states the header, the text, and the finding the pair has to
produce. Cases that have to produce nothing carry equal weight: a correct
deposition is not to be reported as disagreeing.

Exit status: 0 every control passed, 1 one or more failed.

Run: ./.venv/bin/python -I tests/test_cross_file_statements.py
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.checks.registry import Context                   # noqa: E402
from depverdict.checks import consistency                        # noqa: E402

WAVE = ("_diffrn_radiation_wavelength", "wavelength")
RES = ("_refine", "ls_d_res_high")
RW = ("_refine", "ls_R_factor_R_work")
RF = ("_refine", "ls_R_factor_R_free")

results = []


def check(name: str, ok, detail: str = "") -> None:
    # Coerced to bool before it is tallied. Several cases express their
    # condition as a list of matching findings, which is truthy or falsy
    # without being True or False. `results.count(False)` counts only the
    # value False, so an uncoerced empty list would print FAIL and leave
    # the exit status at 0.
    ok = bool(ok)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


class FakeCif:
    """Only the two accessors these checks use."""

    def __init__(self, cols=None):
        self._cols = {k: [v] for k, v in (cols or {}).items()}

    def column(self, cat, item):
        return self._cols.get((cat, item), [])

    def table(self, cat, items):
        return []


def numbers(header: dict, text: str) -> list:
    return consistency.numbers_across_files(
        Context(model_path="m.cif", cif=FakeCif(header), notes_text=text))


def sev(findings, severity) -> list:
    return [f for f in findings if f.severity == severity]


def summary(findings) -> str:
    return "; ".join(f"[{f.severity}] {f.summary}" for f in findings) or "none"


# --------------------------------------------------------- the grammar ----

def a_history_sentence_completes_with_every_header_field() -> None:
    """A header label without a hyphen does not interrupt the comparison.

    The from-to form is anchored on R(work|free), and which of the two a
    label names is looked up rather than derived by splitting the label on
    a hyphen. A header carrying `wavelength` or `ls_d_res_high` alongside
    an ordinary sentence of refinement history is therefore compared in
    full, with no finding left UNCHECKED.
    """
    header = {WAVE: "0.9793", RES: "2.83", RW: "0.2000", RF: "0.2500"}
    for text in (
            "Data were collected at a wavelength of 0.9793 A to 2.83 A "
            "resolution. R-free improved from 0.3100 to 0.2500 during "
            "refinement.",
            "R-work fell from 0.2800 to 0.2000. The wavelength was 0.9793 A.",
            "R-free dropped from 0.3100 to 0.2500 and R-work from 0.2800 "
            "to 0.2000, at 2.83 A resolution."):
        got = numbers(header, text)
        check("a from-to sentence completes with wavelength and resolution "
              "in the header",
              not sev(got, "WARNING") and not sev(got, "UNCHECKED"),
              f"{summary(got)} for {text[:60]!r}")


def the_final_value_of_a_pair_is_the_one_compared() -> None:
    """A pair is history or it is the model, and the sentence says which.

    Paired forms are read sentence by sentence, so a package that states
    its history and then its final values is compared on the final values
    and agrees with a header they match.
    """
    header = {RW: "0.2000", RF: "0.2500"}
    text = ("Initially R-work / R-free were 0.3000 / 0.3500. "
            "Final R-work / R-free were 0.2000 / 0.2500.")
    got = numbers(header, text)
    check("a historical pair followed by a final pair raises no "
          "disagreement", not sev(got, "WARNING"), summary(got))


def either_order_of_the_pair_is_read() -> None:
    header = {RW: "0.2352", RF: "0.2749"}
    for text in ("R-work / R-free = 0.2352 / 0.2749.",
                 "R-free / R-work = 0.2749 / 0.2352."):
        got = numbers(header, text)
        check(f"the pair is read in the order it is written: {text[:28]!r}",
              not sev(got, "WARNING") and not sev(got, "UNCHECKED"),
              summary(got))


def a_pair_in_the_wrong_order_is_still_caught() -> None:
    """The control above does not pass by reading nothing.

    If the pair were skipped rather than read, the case above would be
    silent for the same reason it is silent when correct. Swapping the
    header makes the same two sentences wrong, and the check reports both.
    """
    header = {RW: "0.2749", RF: "0.2352"}
    for text in ("R-work / R-free = 0.2352 / 0.2749.",
                 "R-free / R-work = 0.2749 / 0.2352."):
        got = numbers(header, text)
        check(f"and a pair contradicting the header is reported: "
              f"{text[:28]!r}", len(sev(got, "WARNING")) == 2, summary(got))


def two_decimals_are_a_statement_of_the_quantity() -> None:
    header = {RES: "2.83", RW: "0.2000", RF: "0.2500"}
    text = ("The structure was refined at 2.83 A resolution to an R-work "
            "of 0.40 and an R-free of 0.45.")
    got = numbers(header, text)
    names = {f.summary.split()[0] for f in sev(got, "WARNING")}
    check("R factors written to two decimals are compared",
          names == {"R-work", "R-free"}, summary(got))
    check("and the two-decimal R factor is not read as a resolution",
          "resolution" not in names, summary(got))


def a_rounded_value_is_an_interval() -> None:
    """0.25 is not 0.2500, and a header inside its interval agrees with it."""
    got = numbers({RW: "0.2473", RF: "0.2981"},
                  "The final R-work was 0.25 and the R-free was 0.30.")
    check("a header inside the interval a two-decimal value denotes does "
          "not disagree with it", not sev(got, "WARNING"), summary(got))
    got = numbers({RW: "0.2000", RF: "0.2500"},
                  "The final R-work was 0.25 and the R-free was 0.30.")
    check("and a header outside that interval still does",
          len(sev(got, "WARNING")) == 2, summary(got))


def a_percentage_is_the_same_statement() -> None:
    got = numbers({RW: "0.2000", RF: "0.2500"},
                  "R-work was 20.0% and R-free was 25.0%.")
    check("R factors written as percentages agree with a fractional header",
          not sev(got, "WARNING"), summary(got))
    got = numbers({RW: "0.2000", RF: "0.2500"},
                  "R-work was 30.0% and R-free was 35.0%.")
    check("and a percentage that disagrees is reported",
          len(sev(got, "WARNING")) == 2, summary(got))


def resolution_is_read_in_either_word_order() -> None:
    for text in ("The crystals diffracted to 2.83 A.",
                 "The model was refined at 2.83 A resolution.",
                 "Data were processed to 2.83 Angstrom resolution."):
        got = numbers({RES: "2.83"}, text)
        check(f"resolution is read from {text[:34]!r}",
              not sev(got, "UNCHECKED") and not sev(got, "WARNING"),
              summary(got))
    got = numbers({RES: "2.83"}, "The model was refined at 3.40 A resolution.")
    check("and a resolution that disagrees is reported",
          len(sev(got, "WARNING")) == 1, summary(got))


def nothing_to_compare_is_said_out_loud() -> None:
    got = numbers({}, "R-work was 0.2000 and R-free was 0.2500 at 2.83 A.")
    check("a header stating none of these quantities is reported UNCHECKED",
          len(sev(got, "UNCHECKED")) == 1, summary(got))
    got = numbers({RW: "0.2000"}, "The protein was expressed in E. coli.")
    check("and so is text stating none of them",
          len(sev(got, "UNCHECKED")) == 1, summary(got))


# ------------------------------------------------------- the provenance ----

def _st_with(code: str, element: str):
    import gemmi
    st = gemmi.Structure()
    m, ch = gemmi.Model("1"), gemmi.Chain("A")
    r = gemmi.Residue()
    r.name, r.seqid, r.het_flag = code, gemmi.SeqId("1"), "H"
    a = gemmi.Atom()
    a.name, a.element = code[:4], gemmi.Element(element)
    r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    return st


def provenance(code: str, element: str, model_text: str, notes: str) -> list:
    cif = FakeCif({("_exptl_crystal_grow", "pdbx_details"): model_text})
    return consistency.ligand_provenance(
        Context(model_path="m.cif", st=_st_with(code, element), cif=cif,
                notes_text=notes))


def a_component_is_named_by_a_token() -> None:
    """"na" inside "native" is not a sodium ion.

    A component is matched as a whole token, so a word that contains its
    code is not a mention and cannot make the model and the text agree
    about where a modelled NA came from.
    """
    got = provenance("NA", "Na", "NA ions are carry-over from purification.",
                     "The native protein was purified.")
    check("a component code inside an unrelated word is not a mention",
          not [f for f in got if "agree" in f.summary], summary(got))
    check("and the check says it could not compare rather than agreeing",
          len(sev(got, "UNCHECKED")) == 1, summary(got))
    got = provenance("NA", "Na", "NA ions are carry-over from purification.",
                     "NA was carried over from purification.")
    check("while the component named as itself is compared",
          [f for f in got if "agrees" in f.summary], summary(got))


def an_overlap_is_not_an_agreement() -> None:
    got = provenance("SO4", "S", "Sulfate is carry-over from purification.",
                     "Sulfate is carry-over from purification. Sulfate was "
                     "also present in the crystallisation reservoir.")
    check("an unequal but overlapping stage set is not reported as "
          "agreement",
          all("provenance agrees across files" not in f.summary
              for f in got), summary(got))
    check("and the finding names what each source said",
          any("purification" in f.evidence and "crystallisation" in f.evidence
              for f in got), summary(got))
    got = provenance("SO4", "S", "Sulfate is carry-over from purification.",
                     "Sulfate is carry-over from purification.")
    check("while two sources naming the same stage do agree",
          any("provenance agrees across files" in f.summary for f in got),
          summary(got))


def each_naming_a_stage_the_other_does_not_is_a_warning() -> None:
    got = provenance("SO4", "S",
                     "Sulfate came from the crystallisation reservoir and "
                     "from soaking.",
                     "Sulfate is carry-over from purification. The crystals "
                     "were grown from a reservoir containing sulfate.")
    check("a partial conflict over the stage is reported as a WARNING",
          len(sev(got, "WARNING")) == 1, summary(got))


def main() -> int:
    for fn in (a_history_sentence_completes_with_every_header_field,
               the_final_value_of_a_pair_is_the_one_compared,
               either_order_of_the_pair_is_read,
               a_pair_in_the_wrong_order_is_still_caught,
               two_decimals_are_a_statement_of_the_quantity,
               a_rounded_value_is_an_interval,
               a_percentage_is_the_same_statement,
               resolution_is_read_in_either_word_order,
               nothing_to_compare_is_said_out_loud,
               a_component_is_named_by_a_token,
               an_overlap_is_not_an_agreement,
               each_naming_a_stage_the_other_does_not_is_a_warning):
        fn()
    bad = results.count(False)
    print(f"\n  {results.count(True)} of {len(results)} cross-file "
          f"statement controls passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that the grammar reads every way "
          "a crystallographer writes these quantities. It fixes the forms "
          "listed above and says nothing about the ones it does not list, "
          "and a form that is not read produces no finding, which is why "
          "both checks report UNCHECKED when they compared nothing.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
