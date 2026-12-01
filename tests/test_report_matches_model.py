#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does the validation report describe the model it is judged against?

Residue-level diagnosis joins the report to the model by chain and residue
number alone. A report produced from a different model would therefore
attach every flag to whatever residue carries that number, and each verdict
would be about the wrong residue. The pair is compared before any residue is
judged, and a disagreement raises `ReportModelMismatch`.

A wwPDB session identifier does not identify a model. Several reports for
one entry can carry a single identifier, across deposition sessions, while
their models differ in atom count and in ligand. The identifier does not
order them and does not say which coordinates each was computed from, and a
composition change made within a series (a phosphate reassigned to sulfate)
leaves reports on both sides of the change carrying the same identifier. The
correspondence is therefore established from content.

Three keys are compared, each with its own coverage. Residue names are only
available where the report flags something, so a clean report offers none,
and they agree between any two models of the same sequence however far apart
those models are in atom count. The atom count and the set of chemical
component types are compared as well. A key the report does not carry is
UNCHECKED and the overall verdict is taken after coverage, because a cryo-EM
report omits the per-residue atom count and so compares nothing on that key.

Usage: ./.venv/bin/python -I tests/test_report_matches_model.py
Exit 0 no control failed and at least one ran, 1 a failure, 3 a fixture is
absent or no control could run, so nothing was checked.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.diagnose.run import (  # noqa: E402
    ReportModelMismatch, _report_composition, diagnose, text_report)
from depverdict.diagnose.valreport import ValidationReport  # noqa: E402

REPORT = ROOT / "tests" / "synthetic" / "sample_validation.xml"
WRONG_MODEL = ROOT / "tests" / "ligand" / "ligand_clean.cif"
DEPOSITED_REPORTS = ROOT / "bench" / "downloads" / "valreports"


class NotRun(Exception):
    """An input this control needs is absent, so it compared nothing.

    Distinct from a failure: a failure accuses the code, this one describes
    the checkout. Counted and printed separately, and never as a pass.
    """


# ------------------------------------------------------------- fixtures ----
# A report and a model built from one specification, so that a matching pair
# is matching by construction and every mismatch below is introduced
# deliberately, one quantity at a time.
#
# spec rows are (chain, residue number, component name, atoms in the residue).

MATCHING_SPEC = (("A", 10, "LEU", 8), ("A", 11, "ALA", 5),
                 ("A", 12, "SO4", 5), ("A", 101, "HOH", 1))


def _build_model(directory: pathlib.Path, spec, name: str = "model.cif") -> str:
    """A coordinate file carrying exactly the residues and atoms in spec."""
    import gemmi
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(60, 60, 60, 90, 90, 90)
    model = gemmi.Model("1")
    chains: dict[str, gemmi.Chain] = {}
    for chain, num, resname, natoms in spec:
        ch = chains.get(chain)
        if ch is None:
            ch = chains[chain] = gemmi.Chain(chain)
        res = gemmi.Residue()
        res.name = resname
        res.seqid = gemmi.SeqId(num, " ")
        for i in range(natoms):
            at = gemmi.Atom()
            at.name = f"C{i + 1}"
            at.element = gemmi.Element("C")
            at.pos = gemmi.Position(float(num), float(i), 0.0)
            at.occ = 1.0
            at.b_iso = 20.0
            res.add_atom(at)
        ch.add_residue(res)
    for ch in chains.values():
        model.add_chain(ch)
    st.add_model(model)
    st.setup_entities()
    p = directory / name
    st.make_mmcif_document().write_file(str(p))
    return str(p)


def _build_report(directory: pathlib.Path, spec, name: str = "report.xml",
                  atom_counts: bool = True, flagged: tuple = ()) -> str:
    """A validation report describing the model that spec defines.

    `atom_counts` False omits NatomsEDS from every residue, which is what a
    cryo-EM report looks like. `flagged` names the residue numbers to mark as
    outliers, so that a report with nothing flagged can be built: the residue
    name key has nothing to work with there.
    """
    rows = ['<?xml version="1.0"?><wwPDB-validation-information>',
            '<Entry pdbid="TEST" PDB-resolution="2.00" PDB-Rfree="0.234" '
            'clashscore="3.2" percent-RSRZ-outliers="1.1"/>']
    for chain, num, resname, natoms in spec:
        attrs = [f'model="1"', f'chain="{chain}"', f'resnum="{num}"',
                 'icode=" "', 'altcode=" "', f'resname="{resname}"',
                 'owab="20.0"']
        if atom_counts:
            attrs.append(f'NatomsEDS="{natoms}"')
        if num in flagged:
            attrs += ['rsrz="3.10"', 'rscc="0.55"', 'rama="OUTLIER"']
        else:
            attrs += ['rsrz="-0.40"', 'rscc="0.96"', 'rama="Favored"']
        rows.append("<ModelledSubgroup " + " ".join(attrs) + "/>")
    rows.append("</wwPDB-validation-information>")
    p = directory / name
    p.write_text("".join(rows))
    return str(p)


# -------------------------------------------------------------- controls ----

def check_a_report_for_another_model_is_refused() -> str:
    """The negative control: a report for another model is refused.

    The refusal names both residues at the position that disagrees and
    says how the pair should be matched.
    """
    try:
        diagnose(str(WRONG_MODEL), "", str(REPORT))
    except ReportModelMismatch as e:
        msg = str(e)
        assert "does not describe this model" in msg, msg
        assert "report says" in msg and "model has" in msg, (
            f"the refusal does not name the disagreement: {msg}")
        assert "session identifier does not identify a model" in msg, (
            f"the refusal does not say how to avoid it: {msg}")
        return ("a report naming LEU at A/10 against a model with SER there "
                "is refused, and the refusal names both residues")
    raise AssertionError(
        "a validation report describing a different model was accepted. "
        "Every residue verdict from it is attached to the wrong residue.")


def check_the_refusal_is_not_merely_printed() -> str:
    """The mismatch raises, so no verdict is returned beside it.

    A caller that does not read the result would otherwise keep an answer
    attached to the wrong residues. The control asserts the behaviour
    rather than the text of a function: the comparison is made in a
    validator shared by every operation that uses a report, and a search of
    `diagnose` for the `raise` would measure where the statement is written.
    """
    try:
        got = diagnose(str(WRONG_MODEL), "", str(REPORT))
    except ReportModelMismatch:
        pass
    else:
        raise AssertionError(
            f"the mismatch was reported without raising, so a caller that "
            f"does not read the result keeps a relabelled answer: verdict "
            f"{(got.get('report_matches_model') or {}).get('status')!r} with "
            f"{len(got.get('residues') or [])} residue(s) judged")
    assert issubclass(ReportModelMismatch, ValueError), (
        "the exception is not a ValueError, so a caller catching that misses it")
    return "the mismatch raises rather than being reported alongside a verdict"


def check_a_matching_report_is_not_refused() -> str:
    """The converse: a report that matches the model is accepted.

    The model is built here and carries exactly the residues the fixture
    report names. A guard that refused everything would pass the control
    above and fail this one.
    """
    import gemmi
    import tempfile
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(50, 50, 50, 90, 90, 90)
    model = gemmi.Model("1")
    ch = gemmi.Chain("A")
    for num, name in ((10, "LEU"), (11, "ALA")):
        res = gemmi.Residue()
        res.name = name
        res.seqid = gemmi.SeqId(num, " ")
        at = gemmi.Atom()
        at.name = "CA"
        at.element = gemmi.Element("C")
        at.pos = gemmi.Position(float(num), 0.0, 0.0)
        at.occ = 1.0
        at.b_iso = 20.0
        res.add_atom(at)
        ch.add_residue(res)
    model.add_chain(ch)
    st.add_model(model)
    with tempfile.TemporaryDirectory() as t:
        p = pathlib.Path(t) / "matching.cif"
        st.setup_entities()
        st.make_mmcif_document().write_file(str(p))
        d = diagnose(str(p), "", str(REPORT))
    m = d.get("report_matches_model")
    assert m is not None, "the result does not say whether the report matches"
    assert m["resname_disagrees"] == 0, f"unexpected disagreement: {m}"
    assert m["resname_agrees"] >= 1, f"nothing agreed, so nothing was compared: {m}"
    return (f"a report matching the model is accepted, with "
            f"{m['resname_agrees']} position(s) agreeing and 0 disagreeing")


def check_no_report_is_not_a_mismatch() -> str:
    """Declared behaviour on an absent input: SILENT, not a refusal.

    No report is a different state from a wrong report. Refusing here would
    fire on correct work, since diagnosis without a report is a supported
    mode that assesses every residue.
    """
    d = diagnose(str(WRONG_MODEL), "", "")
    assert d.get("report_matches_model") is None, (
        f"with no report the result claims a comparison was made: "
        f"{d.get('report_matches_model')}")
    return "with no report supplied the comparison is reported as not made"


def check_a_matching_report_agrees_on_all_three_keys() -> str:
    """Full coverage reaches the agreeing branch on every key.

    Without this, a guard that refused or abstained everywhere would pass
    every control below.
    """
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        model = _build_model(t, MATCHING_SPEC)
        report = _build_report(t, MATCHING_SPEC, flagged=(10,))
        d = diagnose(model, "", report)
    m = d["report_matches_model"]
    assert m["status"] == "agrees", (
        f"a matching pair is not reported as agreeing: {m}")
    assert m["keys"] == {"resnames": "agrees", "atom_count": "agrees",
                         "component_types": "agrees"}, m["keys"]
    a = m["atom_count"]
    assert a["groups_compared"] == len(MATCHING_SPEC), a
    assert a["report_atoms_over_compared_groups"] == 19, a
    assert a["model_atoms_total"] == 19, a
    assert a["coverage_complete"] is True, a
    c = m["component_types"]
    assert (c["report_component_types"], c["model_component_types"]) == (4, 4), c
    return (f"a matching pair agrees on all three keys: "
            f"{a['report_atoms_over_compared_groups']} atoms over "
            f"{a['groups_compared']} of {a['groups_in_report']} residue "
            f"groups, {c['report_component_types']} component types")


def check_a_report_without_atom_counts_does_not_read_as_a_match() -> str:
    """A key the report does not carry is UNCHECKED, never a pass.

    A cryo-EM report omits the per-residue atom count. The residue names and
    the component types still agree here, so a verdict taken before coverage
    would read as a clean match on a quantity that was never compared.
    """
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        model = _build_model(t, MATCHING_SPEC)
        report = _build_report(t, MATCHING_SPEC, atom_counts=False,
                               flagged=(10,))
        d = diagnose(model, "", report)
        text = text_report(d)
    m = d["report_matches_model"]
    assert m["status"] == "UNCHECKED", (
        f"a report carrying no atom count reads as {m['status']!r}, so a "
        f"quantity that was never compared is being counted as agreement: {m}")
    a = m["atom_count"]
    assert a["status"] == "UNCHECKED", a
    assert a["groups_with_an_atom_count"] == 0, a
    assert a["groups_in_report"] == len(MATCHING_SPEC), a
    assert "NatomsEDS" in a["reason"], a["reason"]
    assert m["keys"]["resnames"] == "agrees", m["keys"]
    assert m["keys"]["component_types"] == "agrees", m["keys"]
    assert "UNCHECKED" in text, (
        "the text report does not show the unchecked key, so a caller who "
        "reads only the text cannot tell it was not compared")
    return ("a report with no per-residue atom count reads as UNCHECKED, not "
            f"as a match, with {a['groups_in_report']} residue group(s) in "
            "the report and none carrying a count")


def check_a_report_with_no_residues_does_not_read_as_a_match() -> str:
    """The empty input: nothing to compare is not agreement, and not a refusal.

    An empty report is a fact about the file, not about the model, so the
    result says every key compared nothing rather than accusing correct
    coordinates.
    """
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        model = _build_model(t, MATCHING_SPEC)
        report = _build_report(t, (), name="empty.xml")
        d = diagnose(model, "", report)
    m = d["report_matches_model"]
    assert m["status"] == "UNCHECKED", m
    assert set(m["keys"].values()) == {"UNCHECKED"}, m["keys"]
    assert m["atom_count"]["groups_in_report"] == 0, m["atom_count"]
    assert m["component_types"]["report_component_types"] == 0, (
        m["component_types"])
    return ("a report listing no modelled residue leaves all three keys "
            "UNCHECKED and refuses nothing")


def check_an_atom_count_disagreement_is_refused() -> str:
    """The key the residue names cannot supply, on a report with nothing flagged.

    The model is the matching one with a single atom removed from one
    residue. Every component type still matches and no residue is flagged,
    so names and composition both have nothing to say.
    """
    short = (("A", 10, "LEU", 7),) + MATCHING_SPEC[1:]
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        model = _build_model(t, short)
        with_counts = _build_report(t, MATCHING_SPEC, name="counts.xml")
        without = _build_report(t, MATCHING_SPEC, name="nocounts.xml",
                                atom_counts=False)

        # The same wrong model is accepted when the report carries no atom
        # count, which is what makes this the atom count's own control
        # rather than a restatement of the residue-name check.
        blind = diagnose(model, "", without)["report_matches_model"]
        assert blind["status"] == "UNCHECKED", blind
        assert blind["keys"]["component_types"] == "agrees", blind["keys"]

        try:
            diagnose(model, "", with_counts)
        except ReportModelMismatch as e:
            msg = str(e)
            assert "report counts 8 atom(s), model has 7" in msg, (
                f"the refusal does not name both numbers: {msg}")
            assert "19 atom(s)" in msg and "18" in msg, (
                f"the refusal does not name both totals: {msg}")
            return ("a model one atom short of the report is refused, naming "
                    "8 against 7 at the residue and 19 against 18 in total, "
                    "while the same pair without atom counts reads UNCHECKED")
    raise AssertionError(
        "a model whose atom count disagrees with the report was accepted. "
        "Residue names agree between any two models of one sequence, so "
        "nothing else here could have caught it.")


def check_a_report_accounting_for_absent_atoms_is_refused() -> str:
    """The second atom-count comparison: a total the model cannot hold.

    With partial coverage the report's total is a lower bound on the model's
    atoms, so a report accounting for more atoms than the model contains
    describes something else. A removed water leaves every remaining residue
    group agreeing exactly, which the per-group comparison alone would pass.
    """
    without_water = tuple(r for r in MATCHING_SPEC if r[2] != "HOH")
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        model = _build_model(t, without_water)
        report = _build_report(t, MATCHING_SPEC)
        try:
            diagnose(model, "", report)
        except ReportModelMismatch as e:
            msg = str(e)
            assert "19 atom(s)" in msg and "18 atom(s) in total" in msg, (
                f"the refusal does not name both totals: {msg}")
            return ("a report accounting for 19 atoms against a model holding "
                    "18 is refused, naming both totals")
    raise AssertionError(
        "a report accounting for atoms the model does not contain was "
        "accepted.")


def check_a_component_type_swap_is_refused() -> str:
    """The composition key, on the case that motivates it.

    A phosphate reassigned to sulfate changes neither the number of
    component types (4 against 4) nor the atom count (5 against 5), and the
    residue is not flagged. Only the set of component names separates the
    two, so the set is compared and not the count.
    """
    swapped = tuple((c, n, "PO4" if m == "SO4" else m, a)
                    for c, n, m, a in MATCHING_SPEC)
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        model = _build_model(t, MATCHING_SPEC)
        report = _build_report(t, swapped)
        try:
            diagnose(model, "", report)
        except ReportModelMismatch as e:
            msg = str(e)
            assert "1 in the report but not the model (PO4)" in msg, msg
            assert "1 in the model but not the report (SO4)" in msg, msg
            assert "4 component type(s)" in msg and "contains 4" in msg, (
                f"the refusal does not name both counts: {msg}")
            assert "report says" not in msg, (
                f"the residue-name key fired, so this does not demonstrate "
                f"the composition key: {msg}")
            return ("a report naming PO4 against a model holding SO4 is "
                    "refused on composition, 4 types against 4, with the "
                    "residue-name key silent")
    raise AssertionError(
        "a report describing a different component was accepted. The counts "
        "and the atom totals are equal, so only the component set could have "
        "caught it.")


def check_an_ensemble_report_is_not_double_counted() -> str:
    """A report on an ensemble carries every model, the file holds one.

    Summing atom counts across models would report twice the atoms for a
    two-model report and refuse coordinates that match, so the report side
    is restricted to its lowest-numbered model. This control covers the
    false-refusal direction of the atom count.
    """
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t)
        model = _build_model(t, MATCHING_SPEC)
        single = pathlib.Path(_build_report(t, MATCHING_SPEC, flagged=(10,)))
        body = single.read_text()
        repeat = body.split("<Entry", 1)[1].split("/>", 1)[1]
        ensemble = t / "ensemble.xml"
        ensemble.write_text(
            body.replace("</wwPDB-validation-information>", "")
            + repeat.replace('model="1"', 'model="2"'))
        assert ensemble.read_text().count("<ModelledSubgroup") == \
            2 * len(MATCHING_SPEC), "the ensemble fixture was not built"
        d = diagnose(model, "", str(ensemble))
    a = d["report_matches_model"]["atom_count"]
    assert a["status"] == "agrees", a
    assert a["groups_in_report"] == len(MATCHING_SPEC), (
        f"the comparison spans more than one model: {a}")
    assert a["report_atoms_over_compared_groups"] == 19, a
    return (f"a two-model report over {2 * len(MATCHING_SPEC)} residue "
            f"entries is compared as {a['groups_in_report']} residue group(s) "
            f"and {a['report_atoms_over_compared_groups']} atoms, not twice "
            f"that")


def check_the_atom_count_is_repeated_consistently_within_a_residue() -> str:
    """The constraint the per-residue atom count rests on, on deposited reports.

    A residue with alternate conformations appears once per altcode, and each
    of those entries carries the residue's atom total with the conformers
    merged. The comparison takes one value per residue group, so it is only
    sound if every entry of a group agrees. Checked against reports the
    synthetic fixtures above cannot test, because a fixture built to the
    assumption cannot discover the assumption is wrong.
    """
    files = (sorted(DEPOSITED_REPORTS.glob("*.xml"))
             if DEPOSITED_REPORTS.is_dir() else [])
    if not files:
        raise NotRun(
            f"no deposited validation report under "
            f"{DEPOSITED_REPORTS.relative_to(ROOT)}, so the assumption behind "
            f"the per-residue atom count was not checked against real reports")
    groups = conflicts = multi = without = 0
    reports_without_any = 0
    for f in files:
        rep = _report_composition(ValidationReport(str(f)).root)
        groups += len(rep["atoms"])
        conflicts += len(rep["inconsistent"])
        multi += rep["subgroups"] - len(rep["atoms"])
        missing = sum(1 for v in rep["atoms"].values() if v is None)
        without += missing
        if missing == len(rep["atoms"]):
            reports_without_any += 1
    assert conflicts == 0, (
        f"{conflicts} residue group(s) of {groups} carry conflicting atom "
        f"counts across their alternate conformations, so taking one value "
        f"per group is not sound")
    return (f"over {len(files)} deposited report(s), {groups} residue group(s) "
            f"of which {multi} carry more than one conformation: 0 conflicting "
            f"atom counts. {without} group(s) carry no atom count at all, and "
            f"{reports_without_any} of {len(files)} report(s) carry none "
            f"anywhere, which is the UNCHECKED case")


def main() -> int:
    for f in (REPORT, WRONG_MODEL):
        if not f.exists():
            print(f"{f} is absent.")
            print("NOT A PASS: nothing was checked.")
            return 3

    controls = [
        ("a report for another model is refused",
         check_a_report_for_another_model_is_refused),
        ("the refusal raises rather than printing",
         check_the_refusal_is_not_merely_printed),
        ("a matching report is not refused",
         check_a_matching_report_is_not_refused),
        ("no report is not a mismatch", check_no_report_is_not_a_mismatch),
        ("a matching report agrees on all three keys",
         check_a_matching_report_agrees_on_all_three_keys),
        ("a report without atom counts does not read as a match",
         check_a_report_without_atom_counts_does_not_read_as_a_match),
        ("a report with no residues does not read as a match",
         check_a_report_with_no_residues_does_not_read_as_a_match),
        ("an atom count disagreement is refused",
         check_an_atom_count_disagreement_is_refused),
        ("a report accounting for absent atoms is refused",
         check_a_report_accounting_for_absent_atoms_is_refused),
        ("a component type swap is refused",
         check_a_component_type_swap_is_refused),
        ("an ensemble report is not double counted",
         check_an_ensemble_report_is_not_double_counted),
        ("the atom count is repeated consistently within a residue",
         check_the_atom_count_is_repeated_consistently_within_a_residue),
    ]
    fails = notrun = 0
    for label, fn in controls:
        try:
            print(f"  PASS  {label}: {fn()}")
        except NotRun as e:
            notrun += 1
            print(f"  NOT RUN  {label}: {e}")
        except AssertionError as e:
            fails += 1
            print(f"  FAIL  {label}: {e}")

    print(f"\n  {len(controls) - fails - notrun} of {len(controls)} controls "
          f"pass, {fails} fail, {notrun} could not run and are not passes")
    print("  WHAT THIS DOES NOT CHECK: that a report agreeing on all three "
          "keys was in fact generated from this model. The keys establish "
          "composition, not coordinates: two refinements of one model, "
          "identical in residue names, atom counts and component types, "
          "agree here. Nor does it establish the atom count on a cryo-EM "
          "report, which omits the per-residue count entirely and leaves "
          "that key UNCHECKED. A model missing a few residues of a component "
          "type it still contains is caught only by the atom total, and only "
          "where the report's coverage of that total is complete.")
    # A run in which no control ran establishes nothing and exits 3. The
    # control that reads deposited reports needs data the repository does
    # not carry, so on a fresh checkout it is reported as NOT RUN rather
    # than as a pass, and the exit status is taken from the controls that
    # did run.
    if fails:
        return 1
    if notrun and notrun == len(controls):
        print("  NOT A PASS: every control could not run, so nothing about "
              "report binding was established by this run.")
        return 3
    if notrun:
        print(f"  {notrun} control(s) could not run and are not counted as "
              f"passes. What they cover is unestablished by this run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
