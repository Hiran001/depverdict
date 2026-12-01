#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every flag a report raises lands in exactly one outcome, and the
denominators stay visible.

The quantity a reader wants from an automated response to a validation
report is not how many operations succeeded. Several operations can address
one flag, one operation can address several, and a flag can survive an
accepted move, so an operation count answers a different question. The unit
here is the flag, and the two denominators are kept apart: coverage over
every flag the report raises, and performance over the flags an operation in
this package could address at all.

The reader is controlled by the report's own declared count. A validation
report states the size of each list before printing it, and a partial read
looks like a complete one unless it is compared with that size. Every list
is therefore compared against its declared count, and a short read raises.

Exit status: 0 every control passed, 1 one or more failed, 2 could not run.

Run: ./.venv/bin/python -I tests/test_triage.py
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.diagnose import valreport_pdf as vp       # noqa: E402
from depverdict.triage import run as T                    # noqa: E402

results = []
_FIXTURES = {}


def _model_of(spec: tuple, tag: str) -> str:
    """A minimal model carrying the residues `spec` names, written once.

    `spec` is a tuple of (chain, seqid, icode, resname). `triage` compares
    the report's residue identities against the model, so a control whose
    constructed report names residues the model does not carry is pairing
    a report with an unrelated structure, which `triage` refuses. This
    builds the model that report describes.
    """
    if tag in _FIXTURES:
        return _FIXTURES[tag]
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(60, 60, 60, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    chains = {}
    for i, (cname, seqid, icode, resname) in enumerate(spec):
        ch = chains.get(cname)
        if ch is None:
            ch = chains[cname] = gemmi.Chain(cname)
        r = gemmi.Residue()
        r.name = resname
        r.seqid = gemmi.SeqId(seqid, icode or " ")
        for j, nm in enumerate(("N", "CA", "C", "O", "CB")):
            a = gemmi.Atom()
            a.name, a.element = nm, gemmi.Element("C")
            a.pos = gemmi.Position(float(i) * 4.0, float(j), 0.0)
            a.occ, a.b_iso = 1.0, 20.0
            r.add_atom(a)
        ch.add_residue(r)
    for ch in chains.values():
        m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    d = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_triage_fixture_"))
    pth = d / f"{tag}.cif"
    st.make_mmcif_document().write_file(str(pth))
    _FIXTURES[tag] = str(pth)
    return str(pth)


#: Every residue REPORT names, on both sides of each close contact, so the
#: model and the report describe the same structure.
REPORT_RESIDUES = (
    ("A", 16, "", "MET"), ("A", 17, "", "ILE"), ("A", 109, "", "SER"),
    ("B", 52, "", "GLU"), ("B", 109, "A", "SER"),
    ("D", 12, "", "ALA"),
    ("G", 10, "", "ILE"), ("G", 16, "", "MET"), ("G", 80, "", "GLU"),
    ("G", 81, "", "LEU"),
)


def _model_file(resname: str, atoms: tuple, chain: str = "A",
                seqid: int = 1) -> str:
    """A minimal model carrying one residue, written once and reused.

    `triage` reads the model and compares the report's residue identities
    against it, so each control passes a real file. The file carries the
    residue the control's own constructed report names, so the pairing
    comparison runs in every control.
    """
    key = (chain, seqid, resname, atoms)
    if key in _FIXTURES:
        return _FIXTURES[key]
    st = gemmi.Structure()
    st.cell = gemmi.UnitCell(40, 40, 40, 90, 90, 90)
    st.spacegroup_hm = "P 1"
    m = gemmi.Model("1")
    ch = gemmi.Chain(chain)
    r = gemmi.Residue()
    r.name, r.seqid = resname, gemmi.SeqId(seqid, " ")
    for i, nm in enumerate(atoms):
        a = gemmi.Atom()
        a.name, a.element = nm, gemmi.Element("C")
        a.pos = gemmi.Position(float(i), 0.0, 0.0)
        a.occ, a.b_iso = 1.0, 20.0
        r.add_atom(a)
    ch.add_residue(r)
    m.add_chain(ch)
    st.add_model(m)
    st.setup_entities()
    d = pathlib.Path(tempfile.mkdtemp(prefix="depverdict_triage_fixture_"))
    p = d / f"{chain}{seqid}_{resname}.cif"
    st.make_mmcif_document().write_file(str(p))
    _FIXTURES[key] = str(p)
    return str(p)


def check(name: str, ok, detail: str = "") -> None:
    ok = bool(ok)
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + str(detail)) if detail else ''}")


# A report's text carrying the two layout accidents a real one contains: the
# watermark fragments the extractor scatters into the tables, and a row whose
# trailing numbers wrapped to the following line. Both present as a short
# list rather than as an error, which is why the declared-count control has
# to be the thing that decides whether a read succeeded.
REPORT = """
All (3) Ramachandran outliers are listed below:

 Mol     Chain Res       Type
No
  1       G       80     GLU
  1        A     109      SER
  1        B     109A     SER

All (2) residues with a non-rotameric sidechain are listed below:

 Mol     Chain Res       Type
  1        A      16     MET
  tF
  1        A      17      ILE

All (2) RSRZ outliers are listed below:

 Mol       Chain Res Type RSRZ
  1         G      81    LEU      4.1
  1         D      12    ALA      2.5     cr

All (2) close contacts within the same asymmetric unit are listed below.

  1:A:109:SER:OG      1:B:52:GLU:HG2            1.77             0.84
  1:G:10:ILE:CD1     1:G:16:MET:HB2
                                        cr      2.12             0.80
"""


def _reader(text):
    """vp.outliers against supplied text, with the extractor replaced."""
    real = vp.to_text
    vp.to_text = lambda _p: text
    try:
        return vp.outliers("<constructed>")
    finally:
        vp.to_text = real


def the_reader_matches_every_declared_count() -> None:
    d = _reader(REPORT)
    acc = d["accounting"]
    for kind, want in (("ramachandran", 3), ("rotamer", 2), ("rsrz", 2),
                       ("clash", 2)):
        check(f"{kind}: {want} declared and {want} read",
              acc[kind]["declared"] == want and acc[kind]["parsed"] == want,
              acc[kind])
    check("a watermark fragment inside a row does not lose it",
          any(r["resnum"] == "12" for r in d["outliers"]["rsrz"]),
          [r["resnum"] for r in d["outliers"]["rsrz"]])
    check("a contact whose numbers wrapped to the next line is read",
          any(r["atom1"] == "CD1" for r in d["outliers"]["clash"]),
          [r["atom1"] for r in d["outliers"]["clash"]])
    check("an insertion code is kept with the residue",
          any(r["resnum"] == "109A"
              for r in d["outliers"]["ramachandran"]),
          [r["resnum"] for r in d["outliers"]["ramachandran"]])


def a_short_read_is_refused() -> None:
    """A short read raises rather than returning a subset. Every other
    count in this file relies on that."""
    broken = REPORT.replace("  1        A     109      SER\n", "")
    try:
        _reader(broken)
        check("a list shorter than its declared count is refused", False,
              "it returned a subset")
    except vp.ReportUnreadable as e:
        check("a list shorter than its declared count is refused", True)
        check("and the refusal gives both numbers",
              "declares 3" in str(e) and "found 2" in str(e), str(e)[:160])


def a_missing_declaration_is_not_zero() -> None:
    d = _reader("All (2) RSRZ outliers are listed below:\n\n"
                " Mol Chain Res Type RSRZ\n  1  A  5  LEU  3.0\n"
                "  1  A  6  LEU  2.8\n")
    check("a list the report does not declare is reported as not found, "
          "not as zero",
          d["accounting"]["ramachandran"]["state"] == "no declaration found",
          d["accounting"]["ramachandran"])


def every_flag_lands_in_exactly_one_outcome() -> None:
    flags, _ = T.flags_from_report.__wrapped__("<x>") \
        if hasattr(T.flags_from_report, "__wrapped__") else (None, None)
    # Exercised through the public path instead, with the reader replaced.
    real = vp.to_text
    vp.to_text = lambda _p: REPORT
    try:
        t = T.triage(_model_of(REPORT_RESIDUES, "report_residues"),
                     "<constructed>")
    finally:
        vp.to_text = real
    check("every flag read is placed", sum(t["counts"].values())
          == t["flags_read"], f"{sum(t['counts'].values())} of "
                              f"{t['flags_read']}")
    check("and the total is the report's own total",
          t["flags_read"] == 3 + 2 + 2 + 2, t["flags_read"])
    check("with no map supplied, a class with no operation is 'no "
          "operation' rather than a pass",
          t["counts"]["no_operation"] > 0, t["counts"])
    check("and the scope states both denominators",
          "placed in exactly one outcome" in t["scope"]
          and "declared section" in t["scope"]
          and "Performance is" in t["scope"],
          t["scope"][:120])
    check("and does not call the flags-classified tautology coverage",
          "coverage is" not in t["scope"], t["scope"][:120])
    check("and the outer denominator is reported as its own field",
          isinstance(t["report_sections_declared"], int)
          and isinstance(t["report_sections_without_a_handler"], int),
          {k: t[k] for k in ("report_sections_declared",
                             "report_sections_without_a_handler",
                             "flags_declared_in_sections_without_a_handler")})


def rsrz_is_not_independent_evidence_about_itself() -> None:
    check("a density verdict is marked independent for a geometric flag",
          T.INDEPENDENT_OF_DENSITY["ramachandran"] is True
          and T.INDEPENDENT_OF_DENSITY["rotamer"] is True
          and T.INDEPENDENT_OF_DENSITY["clash"] is True)
    check("and NOT independent for an RSRZ flag, which is itself a "
          "real-space fit statistic",
          T.INDEPENDENT_OF_DENSITY["rsrz"] is False)


def every_flag_class_has_a_declared_operation_set() -> None:
    """A class absent from the table would be silently uncounted."""
    seen = set(T.ADDRESSABLE)
    needed = {"ramachandran", "rotamer", "rsrz", "clash", "bond", "angle",
              "planarity", "chirality"}
    check("every flag class this reader can emit has an entry saying which "
          "operations address it, even when that is none",
          needed <= seen, sorted(needed - seen))


def an_edit_elsewhere_in_the_residue_is_not_this_flag_corrected() -> None:
    """An operation is credited to a flag only where it acts on the flag's
    own atoms, not to every flag in its residue."""
    # Same residue, same operation kind, different atoms, so that the atom
    # filter and not the kind filter is what rejects the match.
    flag_report = ("All (1) bond length outliers are listed below:\n\n"
                   " Mol Chain Res Type Atoms Z Observed Ideal\n"
                   "  1   A   1   LYS  CG-CD  -8.99  1.16  1.51\n")
    ledger = {"operations_applied": [
        {"op": "bond", "chain": "A", "seqid": 1, "icode": "",
         "atoms": ["N", "CA"], "atoms_moved": ["CA"],
         "z_before": 9.0, "z_after": 0.1}]}
    real = vp.to_text
    vp.to_text = lambda _p: flag_report
    try:
        t = T.triage(_model_file("LYS", ("N", "CA", "CB", "CG", "CD")), "<r>", geometry_record=ledger)
    finally:
        vp.to_text = real
    got = t["flags"][0]["outcome"]
    check("a bond edit at N-CA does not mark a bond flag on CG-CD as "
          "addressed, though both are bond operations in one residue",
          got != "applied_awaiting_verification", got)
    check("and an applied operation never reads as a verified resolution",
          t["counts"]["resolved_verified"] == 0, t["counts"])


def an_operation_on_the_flag_s_own_atoms_does_count() -> None:
    """Negative control: the atom test accepts an operation on the flag's
    own atoms."""
    flag_report = ("All (1) bond length outliers are listed below:\n\n"
                   " Mol Chain Res Type Atoms Z Observed Ideal\n"
                   "  1   A   1   ALA  CA-CB  -8.99  1.16  1.51\n")
    ledger = {"operations_applied": [
        {"op": "bond", "chain": "A", "seqid": 1, "icode": "",
         "atoms": ["CA", "CB"], "atoms_moved": ["CB"],
         "z_before": -8.99, "z_after": 0.0}]}
    real = vp.to_text
    vp.to_text = lambda _p: flag_report
    try:
        t = T.triage(_model_file("ALA", ("N", "CA", "C", "O", "CB")), "<r>", geometry_record=ledger)
    finally:
        vp.to_text = real
    f = t["flags"][0]
    check("a bond operation on the flag's own atoms is recorded as applied",
          f["outcome"] == "applied_awaiting_verification", f["outcome"])
    check("and the record says the library criterion is not the flag's",
          "not the criterion this flag was raised under" in f["because"],
          f["because"][:120])


def a_decline_for_a_missing_input_is_not_a_decline_for_damage() -> None:
    flag_report = ("All (1) bond length outliers are listed below:\n\n"
                   " Mol Chain Res Type Atoms Z Observed Ideal\n"
                   "  1   A   1   ALA  CA-CB  -8.99  1.16  1.51\n")
    ledger = {"operations_declined": [
        {"op": "bond", "chain": "A", "seqid": 1, "icode": "",
         "atoms": ["CA", "CB"],
         "declined": "the restraint library defines no ALA, so there is no "
                     "ideal value to move toward"}]}
    real = vp.to_text
    vp.to_text = lambda _p: flag_report
    try:
        t = T.triage(_model_file("ALA", ("N", "CA", "C", "O", "CB")), "<r>", geometry_record=ledger)
    finally:
        vp.to_text = real
    f = t["flags"][0]
    check("a decline caused by a missing dictionary is not_assessed",
          f["outcome"] == "not_assessed", f["outcome"])
    check("and the record says missing knowledge is not evidence of damage",
          "not evidence that the move would damage" in f["because"],
          f["because"][:120])

    ledger2 = {"operations_declined": [
        {"op": "bond", "chain": "A", "seqid": 1, "icode": "",
         "atoms": ["CA", "CB"],
         "declined": "the operation would create a clash: worst van der "
                     "Waals overlap goes from 0.00 to 0.59 A"}]}
    vp.to_text = lambda _p: flag_report
    try:
        t2 = T.triage(_model_file("ALA", ("N", "CA", "C", "O", "CB")), "<r>", geometry_record=ledger2)
    finally:
        vp.to_text = real
    check("while a decline on a measured condition is declined_would_damage",
          t2["flags"][0]["outcome"] == "declined_would_damage",
          t2["flags"][0]["outcome"])


def a_model_that_is_not_a_file_is_refused() -> None:
    """An absent model is refused. Every outcome is attached to a residue,
    so no triage is produced for a model that was not opened."""
    flag_report = ("All (1) bond length outliers are listed below:\n\n"
                   " Mol Chain Res Type Atoms Z Observed Ideal\n"
                   "  1   A   1   ALA  CA-CB  -8.99  1.16  1.51\n")
    real = vp.to_text
    vp.to_text = lambda _p: flag_report
    try:
        T.triage("/nonexistent/model.cif", "<r>")
        check("a model path that is not a file is refused", False,
              "it returned a triage")
    except FileNotFoundError as exc:
        check("a model path that is not a file is refused",
              "No triage was produced" in str(exc), str(exc)[:90])
    except Exception as exc:                                 # noqa: BLE001
        check("a model path that is not a file is refused",
              False, f"{type(exc).__name__}: {exc}")
    finally:
        vp.to_text = real


def a_report_naming_no_residue_in_the_model_is_refused() -> None:
    """A report and a model are two paths with nothing binding them. Where
    not one flagged residue is in the model, the pairing is refuted and no
    triage is produced."""
    flag_report = ("All (1) bond length outliers are listed below:\n\n"
                   " Mol Chain Res Type Atoms Z Observed Ideal\n"
                   "  1   Z 999   ALA  CA-CB  -8.99  1.16  1.51\n")
    real = vp.to_text
    vp.to_text = lambda _p: flag_report
    try:
        T.triage(_model_file("ALA", ("N", "CA", "C", "O", "CB")), "<r>")
        check("a report naming no residue in the model is refused", False,
              "it returned a triage")
    except ValueError as exc:
        check("a report naming no residue in the model is refused",
              "does not describe this model" in str(exc), str(exc)[:90])
    except Exception as exc:                                 # noqa: BLE001
        check("a report naming no residue in the model is refused",
              False, f"{type(exc).__name__}: {exc}")
    finally:
        vp.to_text = real


def the_pairing_is_reported_and_claims_only_what_it_shows() -> None:
    """Negative control for the two refusals: a matching pairing passes,
    and the result says what the comparison can and cannot establish."""
    flag_report = ("All (1) bond length outliers are listed below:\n\n"
                   " Mol Chain Res Type Atoms Z Observed Ideal\n"
                   "  1   A   1   ALA  CA-CB  -8.99  1.16  1.51\n")
    real = vp.to_text
    vp.to_text = lambda _p: flag_report
    try:
        t = T.triage(_model_file("ALA", ("N", "CA", "C", "O", "CB")), "<r>")
    finally:
        vp.to_text = real
    p = t["report_model_pairing"]
    check("a flag naming a residue the model has is counted as matching",
          p["flags_matching_a_residue_in_the_model"] == 1, p)
    check("and none is counted absent or of a different type",
          p["flags_naming_a_residue_absent_from_the_model"] == 0
          and p["flags_naming_a_different_residue_type"] == 0, p)
    check("and the result states that the comparison cannot CONFIRM a "
          "pairing, only refute one",
          "cannot confirm one" in p["what_this_establishes"],
          p["what_this_establishes"][:80])


def a_mismatched_residue_type_is_counted_rather_than_ignored() -> None:
    """The counting branch, which needs a flag that matches beside it.

    With every flag mismatched nothing matches, and the refusal above fires
    first, so a single-flag report cannot reach this branch at all. Two
    flags are used: one the model carries, and one at a residue number the
    model carries under another name.
    """
    flag_report = ("All (2) bond length outliers are listed below:\n\n"
                   " Mol Chain Res Type Atoms Z Observed Ideal\n"
                   "  1   A   1   ALA  CA-CB  -8.99  1.16  1.51\n"
                   "  1   A   2   TRP  CA-CB  -8.50  1.17  1.51\n")
    model = _model_of((("A", 1, "", "ALA"), ("A", 2, "", "GLY")), "mismatch")
    real = vp.to_text
    vp.to_text = lambda _p: flag_report
    try:
        t = T.triage(model, "<r>")
    finally:
        vp.to_text = real
    p = t["report_model_pairing"]
    check("the flag the model carries is counted as matching",
          p["flags_matching_a_residue_in_the_model"] == 1, p)
    check("and the flag naming another residue type is counted, not ignored",
          p["flags_naming_a_different_residue_type"] == 1, p)
    check("and an example names both sides",
          any("report says TRP" in e and "model has GLY" in e
              for e in p["examples_mismatched"]), p["examples_mismatched"])
    check("and a mismatch alone does not refuse, because one flag matched",
          t["flags_read"] == 2, t["flags_read"])


def main() -> int:
    for fn in (the_reader_matches_every_declared_count,
               a_short_read_is_refused,
               a_missing_declaration_is_not_zero,
               every_flag_lands_in_exactly_one_outcome,
               rsrz_is_not_independent_evidence_about_itself,
               every_flag_class_has_a_declared_operation_set,
               an_edit_elsewhere_in_the_residue_is_not_this_flag_corrected,
               an_operation_on_the_flag_s_own_atoms_does_count,
               a_decline_for_a_missing_input_is_not_a_decline_for_damage,
               a_model_that_is_not_a_file_is_refused,
               a_report_naming_no_residue_in_the_model_is_refused,
               the_pairing_is_reported_and_claims_only_what_it_shows,
               a_mismatched_residue_type_is_counted_rather_than_ignored):
        try:
            fn()
        except Exception as e:                               # noqa: BLE001
            check(f"{fn.__name__} ran without an unhandled error", False,
                  f"{type(e).__name__}: {e}")
    bad = [i for i, x in enumerate(results) if x is not True]
    print(f"\n  {len(results) - len(bad)} of {len(results)} triage controls "
          f"passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that an outcome is the right "
          "scientific answer for a residue. It establishes that every flag "
          "the report raises is placed in exactly one outcome, that the "
          "reader refuses a list shorter than the report declares, and that "
          "the two denominators are reported separately. Whether a flag "
          "placed in 'needs judgement' should in fact be corrected is a "
          "question this package does not answer.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
