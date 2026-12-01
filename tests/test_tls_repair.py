#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for depverdict.fix.tls, and for what metadata.required_fields reports.

Two surfaces are controlled in one file: the TLS repair, and the coverage
line of the required-fields check.

What is controlled in the repair:

  * the apply path, on a file whose own refinement record states that its
    displacement parameters carry the TLS contribution. The BLOCKER
    `format.tls_needs_anisou` fires on the input and not on the output.
  * every refusal, each of which writes nothing: the file states residual
    values, the diagnosis reads residual, nothing settles the question and
    the caller did not opt in, the file states no TLS category at all, the
    file already carries anisotropic parameters, the model is not mmCIF.
  * that the opt-in lifts the UNDECIDED refusal and not the residual one,
    so it cannot be used to drop a displacement contribution the file
    states is absent from its B factors.
  * that the records are excised from the text and the rest of the file is
    kept line for line. The negative control performs the same removal
    through a parser and requires it to lose a comment line that the
    excision keeps, so a read-and-write round trip is shown to differ.
  * that the record's reading of the data witness branches on the group
    count, with both branches exercised and saying different things.
  * that the policy sentence the module quotes is in the local copy of the
    policy, and that the refinement program's vocabulary the module reads
    is the vocabulary the program on this machine emits.
  * that a refinement script settles an undecided diagnosis in the verdict
    vocabulary the repair reads, on the command line and on the server.

What is controlled in the check: `metadata.required_fields` reports the
requirements it did not evaluate whatever the outcome, keeps them apart
from the requirements the experiment excludes, and carries the count beside
the findings a reader sees.

On a missing input: the policy arm fails rather than passes if the local
policy copy is absent, because that file is tracked and its absence is a
fact about this checkout. The program-vocabulary arm declares that it did
not run when no refinement program is installed, and is not counted as a
pass.

Run: ./.venv/bin/python -I -m pytest tests/test_tls_repair.py -q
"""
from __future__ import annotations

import ast
import json
import pathlib
import re
import shutil
import subprocess
import tempfile

import gemmi
import pytest

from depverdict.checks import format as fmt
from depverdict.checks import metadata
from depverdict.checks.registry import Context, INFO, REQUIRED, WARNING
from depverdict.cif import Cif
from depverdict.diagnose import tls as diagnose_tls
from depverdict.fix import tls as fix_tls
from depverdict.safety import WouldModifyInput

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = HERE / "synthetic" / "synthetic.cif"
POLICY = ROOT / "refs" / "wwpdb" / "wwPDB-A-2025Mar-V5.5.txt"
COHORT_GENERATOR = ROOT / "bench" / "recount_cohort_rates.py"

#: A comment line and an aligned loop, both of which a parser round trip
#: destroys and an excision keeps. Written into every fixture so that any
#: control over a fixture also exercises the preservation.
PROVENANCE_COMMENT = "# written by a control; this line must survive\n"


# --------------------------------------------------------------- fixtures

def _fixture(tmp: pathlib.Path, *, n_groups: int = 1, b_values=(22.0, 30.0),
             program_record: str = "", aniso: bool = False,
             tls: bool = True, name: str = "m.cif") -> pathlib.Path:
    """A model with TLS records, a program record, and a comment line.

    The structure is the package's own synthetic model, so no case data is
    needed and every control here runs on a clone.
    """
    st = gemmi.read_structure(str(MODEL))
    st.setup_entities()
    atoms = [a for ch in st[0] for r in ch for a in r]
    for i, a in enumerate(atoms):
        a.b_iso = b_values[i % len(b_values)]
        if aniso:
            u = a.b_iso / (8 * 3.141592653589793 ** 2)
            a.aniso = gemmi.SMat33f(u, u, u, 0.0, 0.0, 0.0)
    doc = st.make_mmcif_document()
    block = doc.sole_block()
    if tls:
        tags = ["id", "method",
                "T[1][1]", "T[2][2]", "T[3][3]",
                "T[1][2]", "T[1][3]", "T[2][3]",
                "L[1][1]", "L[2][2]", "L[3][3]",
                "L[1][2]", "L[1][3]", "L[2][3]",
                "S[1][1]", "S[1][2]", "S[1][3]",
                "S[2][1]", "S[2][2]", "S[2][3]",
                "S[3][1]", "S[3][2]", "S[3][3]", "origin_x"]
        loop = block.init_loop("_pdbx_refine_tls.", tags)
        for g in range(n_groups):
            loop.add_row([str(g + 1), "refined"] + ["0.2000"] * 3
                         + ["0.0"] * 19)
        g = block.init_loop("_pdbx_refine_tls_group.", ["id", "refine_tls_id"])
        for i in range(n_groups):
            g.add_row([str(i + 1), str(i + 1)])
    if program_record:
        block.set_pair("_ccp4_refine_tls.details",
                       gemmi.cif.quote(program_record))
    dest = tmp / name
    dest.write_text(doc.as_string())
    # The comment line and an aligned loop are appended as text, because
    # they exist to show what a parser does to them.
    with open(dest, "a") as fh:
        fh.write("\n" + PROVENANCE_COMMENT)
        fh.write("loop_\n_citation_author.citation_id\n"
                 "_citation_author.name\n"
                 "primary   'Aligned, A.'\n"
                 "primary   'Spaced,  B.'\n")
    return dest


def _diagnosis(verdict: str, *, b_says: str = diagnose_tls.TOTAL,
               d_says: str = diagnose_tls.UNDECIDED,
               d_available: bool = False, n_groups: int = 1) -> dict:
    """A diagnosis record in the shape `diagnose.tls.diagnose` returns.

    Constructed rather than computed, so every arm of the repair's own
    decision can be reached without a refinement program.
    """
    return {"verdict": verdict, "n_tls_groups": n_groups,
            "b_factor_witness": {"available": True, "says": b_says},
            "data_witness": {"available": d_available, "says": d_says,
                             "why": "constructed for a control",
                             "delta_r": 0.0, "margin": 0.005},
            "implied_contribution": {"available": True, "max_b": 5.26}}


def _flag_findings(path: pathlib.Path) -> list:
    ctx = Context(model_path=str(path),
                  st=gemmi.read_structure(str(path)), cif=Cif(str(path)),
                  raw_model=path.read_text())
    return fmt.tls_needs_anisou(ctx)


# ------------------------------------------------------- the apply path

def test_the_removal_applies_when_the_file_states_totals():
    """The one path that writes a file, and the flag it is for clears."""
    with tempfile.TemporaryDirectory(prefix="tlsfix_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in", program_record="U values: with tls added",
                       name="states_total.cif")
        assert len(_flag_findings(src)) == 1, "the fixture must carry the flag"
        rec = fix_tls.remove_tls_records(str(src), str(tmp / "out"))
        out = pathlib.Path(rec["wrote"])
        assert out.exists(), rec
        assert rec["applied"] is True and rec["status"] == "APPLIED"
        assert rec["accepted_undecided"] is False, rec
        assert "the file's own statement" in rec["settled_by"], rec
        assert _flag_findings(out) == [], "the BLOCKER must not survive"
        assert rec["atoms"] == rec["asserted"]["atoms_compared"]
        assert set(rec["categories_removed"]) == set(fix_tls.TLS_CATEGORIES)
        assert pathlib.Path(rec["record"]).exists()


def test_the_written_file_changes_nothing_but_the_tls_records():
    """Measured here on the written file rather than taken from the
    record, so the result is independent of the writer's own assertions."""
    with tempfile.TemporaryDirectory(prefix="tlsfix_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in", program_record="U values: with tls added")
        before = src.read_text()
        rec = fix_tls.remove_tls_records(str(src), str(tmp / "out"))
        after = pathlib.Path(rec["wrote"]).read_text()

        b_st, a_st = (gemmi.read_structure(str(src)),
                      gemmi.read_structure(rec["wrote"]))
        assert b_st[0].count_atom_sites() == a_st[0].count_atom_sites()
        b_at = [(a.name, a.element.name, a.altloc, a.pos.x, a.pos.y, a.pos.z,
                 a.occ, a.b_iso) for ch in b_st[0] for r in ch for a in r]
        a_at = [(a.name, a.element.name, a.altloc, a.pos.x, a.pos.y, a.pos.z,
                 a.occ, a.b_iso) for ch in a_st[0] for r in ch for a in r]
        assert b_at == a_at, "a coordinate, occupancy or B factor moved"
        assert b_st.cell.parameters == a_st.cell.parameters
        assert b_st.spacegroup_hm == a_st.spacegroup_hm

        # The text arm: every surviving line is a line of the input.
        kept = after.splitlines(keepends=True)
        assert set(kept) <= set(before.splitlines(keepends=True))
        assert PROVENANCE_COMMENT in kept, "a comment line was lost"
        assert "primary   'Spaced,  B.'\n" in kept, "alignment was lost"
        for cat in fix_tls.TLS_CATEGORIES:
            assert cat not in after


def test_a_parser_round_trip_loses_what_the_excision_keeps():
    """The negative control for the excision.

    The same removal through a read-and-write round trip drops the comment
    line and re-spaces the aligned loop, so an implementation that works
    that way fails the control above. This arm shows that the control
    above separates the two.
    """
    with tempfile.TemporaryDirectory(prefix="tlsrt_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in", program_record="U values: with tls added")
        doc = gemmi.cif.read(str(src))
        block = doc.sole_block()
        for cat in fix_tls.TLS_CATEGORIES:
            block.find_mmcif_category(cat).erase()
        rewritten = tmp / "round_trip.cif"
        doc.write_file(str(rewritten))
        text = rewritten.read_text()
    assert PROVENANCE_COMMENT not in text, (
        "the parser round trip kept the comment line, so this control no "
        "longer demonstrates the difference it exists to demonstrate")
    assert "primary   'Spaced,  B.'\n" not in text, (
        "the parser round trip kept the alignment")


# ---------------------------------------------------------- the refusals

def test_a_file_stating_residual_values_is_refused():
    """The shape of the truncated construct: `_ccp4_refine_tls.details`
    says residual."""
    with tempfile.TemporaryDirectory(prefix="tlsres_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in", program_record="U values: residual only")
        with pytest.raises(fix_tls.TLSRepairRefused) as e:
            fix_tls.remove_tls_records(str(src), str(tmp / "out"))
        assert e.value.record["status"] == "FILE_STATES_RESIDUAL"
        assert e.value.record["applied"] is False
        assert not (tmp / "out").exists(), "a refusal wrote a directory"


def test_the_opt_in_does_not_lift_a_residual_statement():
    """The opt-in is for an unsettled question, not for overriding an
    answer. If it lifted this refusal, it would drop a displacement
    contribution the file says is not in its B factors."""
    with tempfile.TemporaryDirectory(prefix="tlsres2_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in", program_record="U values: residual only")
        with pytest.raises(fix_tls.TLSRepairRefused) as e:
            fix_tls.remove_tls_records(str(src), str(tmp / "out"),
                                       accept_undecided=True)
        assert e.value.record["status"] == "FILE_STATES_RESIDUAL"


def test_a_diagnosis_reading_residual_is_refused():
    """A witness, rather than the file, reading residual."""
    with tempfile.TemporaryDirectory(prefix="tlsdres_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in", b_values=(0.5, 1.2))
        d = _diagnosis("UNDECIDED", b_says=diagnose_tls.RESIDUAL)
        with pytest.raises(fix_tls.TLSRepairRefused) as e:
            fix_tls.remove_tls_records(str(src), str(tmp / "out"),
                                       diagnosis=d, accept_undecided=True)
        assert e.value.record["status"] == "DIAGNOSIS_SAYS_RESIDUAL"


def test_an_unrecognised_statement_is_refused_rather_than_ignored():
    """A statement the module cannot read is refused, and is not treated
    as the absence of a statement."""
    with tempfile.TemporaryDirectory(prefix="tlsunk_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in", program_record="U values: something else")
        with pytest.raises(fix_tls.TLSRepairRefused) as e:
            fix_tls.remove_tls_records(str(src), str(tmp / "out"),
                                       diagnosis=_diagnosis("UNDECIDED"),
                                       accept_undecided=True)
        assert e.value.record["status"] == "PROGRAM_RECORD_UNRECOGNISED"
        assert "something else" in str(e.value.record["program_record"])


def test_an_undecided_diagnosis_needs_the_opt_in_and_records_it():
    """Both sides of the opt-in, on one fixture, so the difference between
    them is the argument and nothing else."""
    with tempfile.TemporaryDirectory(prefix="tlsund_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in")
        d = _diagnosis("UNDECIDED")
        with pytest.raises(fix_tls.TLSRepairRefused) as e:
            fix_tls.remove_tls_records(str(src), str(tmp / "out"),
                                       diagnosis=d)
        assert e.value.record["status"] == "DIAGNOSIS_UNDECIDED"
        assert "accept_undecided=True" in e.value.record["why"]

        rec = fix_tls.remove_tls_records(str(src), str(tmp / "out"),
                                        diagnosis=d, accept_undecided=True)
        assert rec["applied"] is True
        assert rec["accepted_undecided"] is True, rec
        assert rec["settled_by"] == "", rec
        assert "accept_undecided=True" in rec["diagnosis"][
            "undecided_was_accepted_by_the_caller"]


def test_the_single_group_limit_is_stated_and_the_other_branch_differs():
    """An undecided data witness over one group is uninformative rather
    than balanced. All three readings are produced here, to show that the
    sentence varies with the group count and with whether the witness ran."""
    one = fix_tls._data_witness_reading(
        1, {"available": True, "says": "undecided", "delta_r": 0.0})
    two = fix_tls._data_witness_reading(
        2, {"available": True, "says": "total", "delta_r": 0.01,
            "margin": 0.005})
    none = fix_tls._data_witness_reading(
        3, {"available": False, "why": "no reflection file was supplied"})
    assert "UNINFORMATIVE" in one and "uniform B offset" in one
    assert "UNINFORMATIVE" not in two and "ran over 2 groups" in two
    assert "did not run" in none
    assert len({one, two, none}) == 3


def test_a_file_with_no_tls_category_is_not_a_pass():
    """Nothing to remove. The absence is a fact about the file and not a
    verdict on its displacement parameters, and no file is written."""
    with tempfile.TemporaryDirectory(prefix="tlsnone_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in", tls=False)
        with pytest.raises(fix_tls.TLSRepairRefused) as e:
            fix_tls.remove_tls_records(str(src), str(tmp / "out"),
                                       accept_undecided=True)
        rec = e.value.record
        assert rec["status"] == "NOTHING_TO_REMOVE"
        assert "NOT A PASS" in rec["why"]
        assert "says nothing about" in rec["why"]
        assert rec["wrote"] is None
        assert not (tmp / "out").exists()


def test_a_file_carrying_anisotropic_parameters_is_declined():
    """The flag does not fire on such a file, so there is nothing to
    repair, and an edit with no flag behind it is declined."""
    with tempfile.TemporaryDirectory(prefix="tlsani_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in", aniso=True,
                       program_record="U values: with tls added")
        assert _flag_findings(src) == [], (
            "the fixture must not carry the flag, or this control is "
            "measuring something else")
        with pytest.raises(fix_tls.TLSRepairRefused) as e:
            fix_tls.remove_tls_records(str(src), str(tmp / "out"),
                                       accept_undecided=True)
        assert e.value.record["status"] == "ANISOU_PRESENT"


def test_a_pdb_format_model_is_declined():
    with tempfile.TemporaryDirectory(prefix="tlspdb_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        st = gemmi.read_structure(str(MODEL))
        st.setup_entities()
        src = tmp / "in" / "m.pdb"
        src.write_text(st.make_pdb_string())
        with pytest.raises(fix_tls.TLSRepairRefused) as e:
            fix_tls.remove_tls_records(str(src), str(tmp / "out"),
                                       accept_undecided=True)
        assert e.value.record["status"] == "NOT_MMCIF"
        assert "REMARK 3" in e.value.record["why"]


def test_the_output_directory_may_not_be_inside_the_input_tree():
    """The package's own read-only rule, asserted on this writer rather
    than assumed from the helper it calls."""
    with tempfile.TemporaryDirectory(prefix="tlsguard_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in", program_record="U values: with tls added")
        with pytest.raises(WouldModifyInput) as e:
            fix_tls.remove_tls_records(str(src), str(tmp / "in" / "out"))
        assert "input" in str(e.value).lower()


# ----------------------------------------------- the file's own statement

def test_the_program_record_reads_each_recognised_value():
    """Every mapping in the table, and an absence, which is not a total."""
    with tempfile.TemporaryDirectory(prefix="tlsrec_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        cases = {
            "U values: residual only": diagnose_tls.RESIDUAL,
            "U values: with tls added": diagnose_tls.TOTAL,
            "U values: refined individually": diagnose_tls.UNDECIDED,
            "nonsense": fix_tls.UNRECOGNISED,
        }
        for i, (value, expect) in enumerate(cases.items()):
            src = _fixture(tmp / "in", program_record=value,
                           name=f"c{i}.cif")
            got = fix_tls.program_record(str(src))
            assert got["says"] == expect, (value, got)
            assert got["stated"], got
        src = _fixture(tmp / "in", name="silent.cif")
        got = fix_tls.program_record(str(src))
        assert got["says"] == diagnose_tls.UNDECIDED
        assert got["stated"] == {}
        assert "absence of a statement" in got["what_this_is"]


def test_a_residual_reading_outranks_a_total_one():
    """The two tags can disagree, and only one of the two errors loses a
    displacement contribution."""
    with tempfile.TemporaryDirectory(prefix="tlsboth_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in", program_record="U values: with tls added")
        text = src.read_text().replace(
            "_ccp4_refine_tls.details",
            "_refine.pdbx_TLS_residual_ADP_flag 'LIKELY RESIDUAL'\n"
            "_ccp4_refine_tls.details", 1)
        src.write_text(text)
        got = fix_tls.program_record(str(src))
        assert got["says"] == diagnose_tls.RESIDUAL, got
        assert len(got["stated"]) == 2, got


# ------------------------------------------------------- reference data

def test_the_policy_sentence_is_in_the_local_policy_copy():
    """A quoted requirement is checked against the document it is quoted
    from.

    The policy text is not redistributed with this package.
    `refs/wwpdb/SOURCE.md` says where to obtain it and where to place a
    text extract of it. Where that extract is present, the sentence the
    module quotes must be in it. Where it is absent, the comparison does
    not run and the arm skips with that reason, because a sentence
    compared against nothing is not established. The name the module
    records for its source is checked either way.
    """
    assert fix_tls.POLICY_SOURCE.endswith(POLICY.name)
    if not POLICY.exists():
        pytest.skip(f"NOT A PASS, nothing was compared: the policy extract "
                    f"{POLICY.relative_to(ROOT)} is not redistributed with "
                    f"this package and is absent here; "
                    f"refs/wwpdb/SOURCE.md says where to obtain it")
    text = " ".join(POLICY.read_text(errors="replace").split())
    assert fix_tls.POLICY_SENTENCE in text, (
        "the sentence the module quotes is not in the local policy copy")


def test_the_program_vocabulary_is_the_programs_own():
    """The strings read from a file are the strings the program emits.

    Where no refinement program is installed the arm skips and declares
    that it did not run: the comparison is against the binary, and with no
    binary nothing is compared.
    """
    try:
        from depverdict.refine import refmac
        exe = refmac.find_refmac()
    except Exception as exc:                                   # noqa: BLE001
        pytest.skip(f"NOT A PASS, nothing was compared: no refinement "
                    f"program to read the vocabulary from ({exc})")
    if not shutil.which("strings"):
        pytest.skip("NOT A PASS, nothing was compared: `strings` is absent")
    out = subprocess.run(["strings", exe], capture_output=True, text=True,
                         check=False).stdout.lower()
    from_program = [k for k in fix_tls.PROGRAM_RECORD_READINGS
                    if k.startswith("u values")]
    assert from_program, "no program string is in the table"
    missing = [k for k in from_program if k not in out]
    assert not missing, (
        f"{len(missing)} of {len(from_program)} strings the module reads "
        f"are not in {exe}: {missing}")
    # The set is also complete: a value the program can write and the
    # module cannot read fails here.
    emitted = sorted(set(re.findall(r"u values: [a-z ]+", out)))
    assert emitted, (
        f"no `u values:` string was found in {exe}, so the completeness "
        f"arm compared nothing. NOT A PASS for that arm.")
    unreadable = [v for v in emitted
                  if v.strip() not in fix_tls.PROGRAM_RECORD_READINGS]
    assert not unreadable, (
        f"{exe} emits {unreadable}, which the module would report as "
        f"unrecognised. Add them to PROGRAM_RECORD_READINGS with the "
        f"reading each one supports.")


def test_the_records_are_removed_in_their_key_value_form_too():
    """A category written as pairs rather than as a loop.

    A single TLS group can be written either way, so the scan handles both
    forms. This arm reaches the key-value branch. A record left in place
    is covered by the survival assertion inside the operation.
    """
    with tempfile.TemporaryDirectory(prefix="tlspair_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in", tls=False,
                       program_record="U values: with tls added")
        src.write_text(src.read_text()
                       + "\n_pdbx_refine_tls.id 1\n"
                         "_pdbx_refine_tls.method refined\n"
                         "_pdbx_refine_tls.T[1][1] 0.2000\n"
                         "_pdbx_refine_tls_group.id 1\n"
                         "_pdbx_refine_tls_group.refine_tls_id 1\n")
        assert len(_flag_findings(src)) == 1, "the fixture must carry the flag"
        rec = fix_tls.remove_tls_records(str(src), str(tmp / "out"))
        text = pathlib.Path(rec["wrote"]).read_text()
        for cat in fix_tls.TLS_CATEGORIES:
            assert cat not in text
        forms = {f for c in rec["categories_removed"].values()
                 for f in c["form"]}
        assert forms == {"item"}, rec["categories_removed"]
        assert PROVENANCE_COMMENT in text


def test_records_at_the_end_of_the_file_are_removed():
    """No terminator follows the last data row, so the scan must stop at
    the end of the file rather than at a line that is not there."""
    with tempfile.TemporaryDirectory(prefix="tlseof_") as t:
        tmp = pathlib.Path(t)
        (tmp / "in").mkdir()
        src = _fixture(tmp / "in", tls=False,
                       program_record="U values: with tls added")
        src.write_text(
            src.read_text()
            + "\nloop_\n_pdbx_refine_tls_group.id\n"
              "_pdbx_refine_tls_group.refine_tls_id\n1 1\n"
              "loop_\n_pdbx_refine_tls.id\n_pdbx_refine_tls.T[1][1]\n"
              "1 0.2000")
        assert len(_flag_findings(src)) == 1
        rec = fix_tls.remove_tls_records(str(src), str(tmp / "out"))
        text = pathlib.Path(rec["wrote"]).read_text()
        for cat in fix_tls.TLS_CATEGORIES:
            assert cat not in text
        assert PROVENANCE_COMMENT in text


def test_the_category_pair_comes_from_the_diagnosis():
    """One source for what a TLS record is. Two hand-maintained copies of
    the pair would diverge on the first file that carried a third."""
    assert fix_tls.TLS_CATEGORIES is diagnose_tls.TLS_CATEGORIES


# ------------------------------- what metadata.required_fields reports

ATOMS = """loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 1.000 1.000 1.000 1.00 20.00 1 A N 1
ATOM 2 C CA . ALA A 1 1 2.000 2.000 2.000 1.00 20.00 1 A CA 1
"""


def _entry(path: pathlib.Path, *, src_method: str = "", source: str = "",
           complete: bool = False) -> pathlib.Path:
    """An entry with the governing items stated or unstated.

    `src_method` and `source` empty are the shape of the worked
    structures: the items deciding whether the expression host and the
    beamline apply are absent, so neither requirement can be evaluated.
    """
    head = "data_TEST\n_entry.id TEST\n_exptl.method 'X-RAY DIFFRACTION'\n"
    head += "_entity.id 1\n"
    if src_method:
        head += f"_entity.src_method {src_method}\n"
    if source:
        head += f"_diffrn_source.source '{source}'\n"
    head += "_entity_src_nat.pdbx_organism_scientific 'Homo sapiens'\n"
    if complete:
        head += ("_exptl_crystal_grow.pdbx_details 'PEG 4000'\n"
                 "_diffrn_radiation_wavelength.wavelength 0.9795\n"
                 "_diffrn_detector.detector PIXEL\n"
                 "_diffrn.ambient_temp 100\n")
    path.write_text(head + "#\n" + ATOMS)
    return path


def _required(path: pathlib.Path) -> list:
    return metadata.required_fields(
        Context(model_path=str(path),
                st=gemmi.read_structure(str(path)), cif=Cif(str(path))))


def _coverage_line(findings: list):
    lines = [f for f in findings if f.severity == INFO
             and "annotations" in f.summary]
    assert len(lines) == 1, [f.summary for f in findings]
    return lines[0]


def test_the_not_evaluated_list_is_reported_with_findings_outstanding():
    """A model that is missing a required field and carries an unevaluable
    one reports both."""
    with tempfile.TemporaryDirectory(prefix="meta_") as t:
        f = _entry(pathlib.Path(t) / "m.cif")
        found = _required(f)
        missing = [x for x in found if "is not recorded" in x.summary]
        assert missing, "the fixture must leave something missing"
        line = _coverage_line(found)
        assert "not evaluated (expression host, beamline)" in line.summary
        assert "4 missing" in line.evidence, line.evidence
        assert "2 not evaluated" in line.evidence
        assert "_entity.src_method" in line.evidence
        assert "_diffrn_source.source" in line.evidence
        assert "not a pass" in line.evidence
        assert "_entity.src_method" in line.fix
        # The count is also carried on the findings a reader sees, because
        # the text report suppresses INFO unless --verbose is given.
        for x in missing:
            assert "2 not evaluated" in x.evidence, x.evidence


def test_the_not_evaluated_list_appears_when_nothing_is_missing():
    """The complementary state: with nothing missing, the not-evaluated
    list is reported as well."""
    with tempfile.TemporaryDirectory(prefix="meta2_") as t:
        f = _entry(pathlib.Path(t) / "m.cif", complete=True)
        found = _required(f)
        assert not [x for x in found if "is not recorded" in x.summary]
        line = _coverage_line(found)
        assert line.summary.startswith("all 6 applicable annotations present")
        assert "not evaluated (expression host, beamline)" in line.summary


def test_not_applicable_and_not_evaluated_are_reported_apart():
    """A stated non-synchrotron source excludes the beamline requirement.
    An unstated one leaves it unevaluated. Reporting the second as the
    first would assert an exclusion the file does not state."""
    with tempfile.TemporaryDirectory(prefix="meta3_") as t:
        tmp = pathlib.Path(t)
        stated = _coverage_line(_required(_entry(
            tmp / "anode.cif", src_method="nat", source="ROTATING ANODE",
            complete=True)))
        assert "2 not applicable to this experiment" in stated.summary
        assert "not evaluated" not in stated.summary
        assert "ROTATING ANODE" in stated.evidence
        assert not stated.fix, "nothing to do where the items do not apply"

        unstated = _coverage_line(_required(_entry(
            tmp / "silent.cif", complete=True)))
        assert "2 not evaluated" in unstated.summary
        assert "not applicable" not in unstated.summary.split(";")[-1]


def test_the_four_counts_partition_the_requirement_table():
    """Each state is reached, and in each the counts sum to the table."""
    pattern = re.compile(
        r"(\d+) required items: (\d+) present, (\d+) missing, "
        r"(\d+) not applicable to this experiment, (\d+) not evaluated")
    seen = set()
    with tempfile.TemporaryDirectory(prefix="meta4_") as t:
        tmp = pathlib.Path(t)
        for i, kw in enumerate((
                {},                                        # unstated, missing
                {"complete": True},                        # unstated, present
                {"src_method": "nat", "source": "ROTATING ANODE"},
                {"src_method": "nat", "source": "ROTATING ANODE",
                 "complete": True},
                {"src_method": "man", "source": "SYNCHROTRON",
                 "complete": True})):
            line = _coverage_line(_required(
                _entry(tmp / f"e{i}.cif", **kw)))
            m = pattern.search(line.evidence)
            assert m, line.evidence
            total, present, missing, na, ne = (int(x) for x in m.groups())
            assert total == len(metadata.REQUIRED_ITEMS)
            assert present + missing + na + ne == total, line.evidence
            seen.add((missing > 0, na > 0, ne > 0))
    assert len(seen) >= 4, f"only {len(seen)} states were reached: {seen}"


def test_the_cohort_generators_pattern_reads_only_the_excluded_items():
    """The downstream reader, whose pattern is parsed out of its own source.

    `bench/recount_cohort_rates.py` counts requirements the experiment
    excludes by matching the INFO summary. The not-evaluated clause falls
    outside that pattern, so the count it feeds holds only the excluded
    requirements.

    On an absent generator this fails rather than passes: the file is
    tracked, so its absence is a fact about this checkout.
    """
    assert COHORT_GENERATOR.exists(), f"{COHORT_GENERATOR} is absent"
    tree = ast.parse(COHORT_GENERATOR.read_text())
    patterns = [n.value for n in ast.walk(tree)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)
                and "not applicable to this experiment" in n.value]
    assert patterns, ("the generator no longer carries the pattern this "
                      "control compares against")
    with tempfile.TemporaryDirectory(prefix="meta5_") as t:
        line = _coverage_line(_required(_entry(
            pathlib.Path(t) / "mixed.cif", src_method="nat",
            source="ROTATING ANODE")))
    assert "not applicable to this experiment" in line.summary
    for pat in patterns:
        m = re.search(pat, line.summary)
        assert m, (pat, line.summary)
        labels = [x.strip() for x in m.group(1).split(",")]
        assert labels == ["expression host", "beamline"], labels



# -------------- the refinement script settles it in the repair's own words

#: Three lines of a refinement script, stating one isotropic parameter
#: per atom with a TLS contribution carried separately, which is what
#: makes the deposited parameters residual.
_SCRIPT = "refi bref ISOT\ntlsd waters exclude\nncyc 10\n"


def _script(tmp: pathlib.Path) -> str:
    p = tmp / "final.refmac"
    p.write_text(_SCRIPT)
    return str(p)


def _inputs(tmp_path: pathlib.Path) -> pathlib.Path:
    """The inputs in their own directory, apart from every output.

    The repair refuses to write inside a tree that holds one of its
    inputs, so a fixture that puts the model beside the output
    directory tests that refusal and nothing else.
    """
    d = tmp_path / "in"
    d.mkdir(exist_ok=True)
    return d


def test_the_script_s_verdict_is_one_the_repair_accepts(tmp_path):
    """The script answers in the vocabulary the repair reads.

    The diagnosis returns the script's answer as one of the verdict
    constants the repair accepts, so a file that states nothing about its
    displacement parameters can be settled by its refinement script.
    """
    from depverdict.diagnose import tls as dtls
    from depverdict.fix import tls as ftls

    model = _fixture(_inputs(tmp_path))
    bare = dtls.diagnose(str(model))
    with_script = dtls.diagnose(
        str(model), refinement_script=_script(_inputs(tmp_path)))
    # The premise: the script changes the answer. If the measured
    # witnesses already decided, the arm below would say nothing about
    # the script.
    assert bare["verdict"] == dtls.VERDICT_UNDECIDED, bare["verdict"]
    assert with_script["verdict"] in (dtls.VERDICT_EXPAND,
                                      dtls.VERDICT_DROP), (
        with_script["verdict"])
    assert with_script["verdict"] == dtls.VERDICT_EXPAND, (
        "this script states residual parameters")
    assert with_script.get("verdict_from"), with_script

    # The repair takes it as settled. This fixture's tensors are not in
    # the form the expansion reads, so the repair still stops, and the
    # arm reads which refusal it gives: with the bare diagnosis it
    # refuses because nothing settles the question, and with the
    # script's it passes that check and reports a fact about the file.
    with pytest.raises(ftls.TLSRepairRefused) as bare_refusal:
        ftls.expand_tls_into_adp(str(model), str(tmp_path / "out_a"),
                                 diagnosis=bare)
    assert "nothing settles" in str(bare_refusal.value)
    with pytest.raises(ftls.TLSRepairRefused) as settled_refusal:
        ftls.expand_tls_into_adp(str(model), str(tmp_path / "out_b"),
                                 diagnosis=with_script)
    assert "nothing settles" not in str(settled_refusal.value)
    assert "no tensors to expand" in str(settled_refusal.value)


def test_the_repair_and_the_diagnosis_share_one_spelling():
    from depverdict.diagnose import tls as dtls
    from depverdict.fix import tls as ftls
    assert ftls.TLSANL_VERDICT is dtls.VERDICT_EXPAND
    assert ftls.DROP_VERDICT is dtls.VERDICT_DROP
    # The repair and the command line hold no second copy of the strings.
    for rel in ("depverdict/fix/tls.py", "depverdict/cli.py"):
        src = (ROOT / rel).read_text()
        for literal in ('"RUN TLSANL"', '"DROP THE TLS RECORDS"'):
            assert literal not in src, (rel, literal)


def test_the_command_line_forwards_the_script_to_the_diagnosis(tmp_path,
                                                               capsys):
    """`--refinement-script` reaches the diagnosis: the verdict differs with
    and without it."""
    import json as _json

    from depverdict import cli

    model = _fixture(_inputs(tmp_path))

    def run(*extra):
        rc = cli.main([str(model), "--diagnose-tls", "--json", *extra])
        return rc, _json.loads(capsys.readouterr().out)

    rc0, out0 = run()
    rc1, out1 = run("--refinement-script", _script(_inputs(tmp_path)))
    assert out0["verdict"] == "UNDECIDED" and rc0 == 1, (rc0, out0["verdict"])
    assert out1["verdict"] == "RUN TLSANL", out1["verdict"]
    # A decided verdict is not a failure of the diagnosis: exit status 0.
    assert rc1 == 0, rc1


def test_the_served_repair_takes_the_script(tmp_path):
    import json as _json

    # The served tool is called for real, which needs the optional MCP
    # package. Without it this reports itself skipped, with the reason.
    pytest.importorskip(
        "mcp", reason="the MCP package is not installed, so the served "
                      "tool cannot be called")
    from depverdict import server

    model = _fixture(_inputs(tmp_path))
    refused = _json.loads(server.repair_tls(str(model),
                                            str(tmp_path / "a"), "",
                                            "expand"))
    assert "nothing settles" in refused.get("error", ""), refused
    # With the script, which the tool forwards as `refinement_script`,
    # the refusal is the one about the tensors and not the one about
    # settlement.
    settled = _json.loads(server.repair_tls(
        str(model), str(tmp_path / "b"), "", "expand",
        refinement_script=_script(_inputs(tmp_path))))
    assert "nothing settles" not in settled.get("error", ""), settled
    assert "no tensors to expand" in settled.get("error", ""), settled



# ------------- the expansion reads the records, not only the statement

def _expandable(path: pathlib.Path) -> pathlib.Path:
    """Give a fixture what the expansion reads: every atom's group and the
    three coordinates of the group's origin."""
    doc = gemmi.cif.read(str(path))
    block = doc.sole_block()
    block.find_loop("_atom_site.id").get_loop().add_columns(
        ["_atom_site.pdbx_tls_group_id"], "1")
    block.find_loop("_pdbx_refine_tls.id").get_loop().add_columns(
        ["_pdbx_refine_tls.origin_y", "_pdbx_refine_tls.origin_z"], "0.0")
    doc.write_file(str(path))
    return path


def test_the_expansion_refuses_group_atoms_that_are_already_anisotropic(
        tmp_path):
    """A file may state residual values while its atoms hold the total.

    The statement and the records are two sources. Where the group atoms
    already carry anisotropic records, adding the TLS contribution
    counts it twice, so the expansion is refused on the records.
    """
    (tmp_path / "in").mkdir()
    src = _expandable(_fixture(
        tmp_path / "in", program_record="U values: residual only",
        aniso=True))
    with pytest.raises(fix_tls.TLSRepairRefused) as e:
        fix_tls.expand_tls_into_adp(str(src), str(tmp_path / "out"))
    assert e.value.record["status"] == "GROUP_ATOMS_ALREADY_ANISOTROPIC"
    assert e.value.record["atoms_already_anisotropic"] > 0
    assert not list((tmp_path / "out").glob("*.cif"))


def test_the_expansion_still_runs_on_a_file_with_isotropic_atoms(tmp_path):
    """The other arm: the same file without anisotropic records is expanded."""
    (tmp_path / "in").mkdir()
    src = _expandable(_fixture(
        tmp_path / "in", program_record="U values: residual only"))
    rec = fix_tls.expand_tls_into_adp(str(src), str(tmp_path / "out"))
    assert rec["b_increase_median"] > 0, rec
