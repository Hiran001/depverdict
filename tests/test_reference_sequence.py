#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Can the deposition be checked against a sequence it did not produce?

A deposition's SEQRES and its modelled residues come from the same
model-building, so they agree even when both are wrong, and
`entity.seqres_vs_modelled` reports nothing in that case: the two can
agree at every position while some of those positions disagree with
the construct's own sequence. `entity.reference_sequence` compares the
model with a sequence supplied from outside the deposition.

Every control here is for a failure that produces a plausible list. A
wrong offset yields a conflict at every residue. A missing one-to-three
conversion yields an empty residue name and misclassifies every
conflict. A reference for a different protein yields a list that
describes the alignment. None of the three raises an error.

Usage: ./.venv/bin/python -m pytest tests/test_reference_sequence.py
"""
from __future__ import annotations

import gemmi
import pytest

from depverdict.checks import entity as E
from depverdict.checks.registry import Context, INFO, UNCHECKED, UPSTREAM

#: A sequence long enough that an offset search is a real search.
#: Invented for this control, with no repeated 6-residue run.
SEQ = ("MKRSYPIVTARCTEGRSLFPKNECHNEAEITVGTFFLTVSISETFTCCIRATAGILIGVA"
       "TFSDENIMWNLIRSLSVKVAQKEINSARNGRGTQNACVVDKATEHHEVRSPVFQQIYALE"
       "LQLQAALYLKLNMSLCEDFKKSRQDGNQEEGAAMKVGNIGNNRQEFLGSLGDTEKSEARGG")


def _fasta(seq=SEQ, header="test reference"):
    return f">{header}\n" + "\n".join(seq[i:i + 60]
                                      for i in range(0, len(seq), 60))


def _model(seq, first=1, swap=None):
    """A structure whose chain A spells `seq`, numbered from `first`.

    `swap` is {position: three-letter name} applied after building, so a
    deliberate disagreement with the reference can be planted.
    """
    st = gemmi.Structure()
    st.spacegroup_hm = "P 1"
    st.cell = gemmi.UnitCell(200, 200, 200, 90, 90, 90)
    model = gemmi.Model("1")
    ch = gemmi.Chain("A")
    for i, one in enumerate(seq):
        num = first + i
        name = (swap or {}).get(num) or E._three_letter(one)
        r = gemmi.Residue()
        r.name = name
        r.seqid = gemmi.SeqId(num, " ")
        a = gemmi.Atom()
        a.name = "CA"
        a.element = gemmi.Element("C")
        a.pos = gemmi.Position(i * 3.8, 0, 0)
        a.occ = 1.0
        a.b_iso = 20.0
        r.add_atom(a)
        ch.add_residue(r)
    model.add_chain(ch)
    st.add_model(model)
    st.setup_entities()
    return st


def _ctx(st, ref=None, source="test.fasta"):
    return Context(st=st,
                   reference_sequence=(_fasta() if ref is None else ref),
                   reference_sequence_source=source)


def _only(findings):
    assert len(findings) == 1, [f.summary for f in findings]
    return findings[0]


# ------------------------------------------------ nothing to compare


def test_called_without_its_requirement_it_reports_not_measured():
    """Called directly without a reference, it reports nothing compared.

    The registry does not call the check without its declared
    requirement, so this is the direct-caller contract rather than the
    normal path. An empty list would be indistinguishable from a
    comparison that ran and found nothing.
    """
    st = _model(SEQ)
    out = E.reference_sequence(Context(st=st))
    assert out, "a silent empty list is the defect, not the contract"
    f = _only(out)
    assert f.measured is False
    assert "NOT compared" in f.summary


def _unchecked_rows(ctx):
    """Every UNCHECKED finding `run_all` emits for this context.

    The absence is reported by the registry. The list
    `checks_that_could_not_run_named` is built from declared
    requirements, so the row comes from the check's own declaration. A
    separate hand-written UNCHECKED finding would declare none and would
    not reach that list. These controls therefore exercise the registry
    mechanism rather than a function.
    """
    import depverdict.run                                     # noqa: F401
    from depverdict.checks import registry as R
    return [f for f in R.run_all(ctx)
            if f.check == "entity.reference_sequence"
            and f.severity == UNCHECKED]


def test_the_absence_is_reported_as_a_declared_requirement():
    """A check that did not run and a check that found nothing look
    identical in a report unless the absence is stated, so it is stated as
    an UNCHECKED row naming what would supply the requirement."""
    st = _model(SEQ)
    rows = _unchecked_rows(Context(st=st))
    assert len(rows) == 1, rows
    f = rows[0]
    assert f.measured is False
    assert "did not run" in f.summary
    assert "external reference" in f.summary
    # The fix names the flag that resolves it, so the line says what to
    # do.
    assert "--reference-sequence" in f.fix


def test_no_absence_is_reported_once_a_reference_is_given():
    st = _model(SEQ)
    assert _unchecked_rows(_ctx(st)) == []


def test_an_unreadable_reference_is_distinguished_from_none_supplied():
    """Supplied and unreadable is a different fact from never supplied,
    and only one of them is fixed by supplying something."""
    st = _model(SEQ)
    rows = _unchecked_rows(
        Context(st=st, reference_sequence_unreadable=["/no/such.fasta"]))
    assert len(rows) == 1, rows
    f = rows[0]
    assert "/no/such.fasta" in f.evidence
    assert "could not be read" in f.summary
    # The two states do not share a sentence.
    plain = _unchecked_rows(Context(st=st))[0]
    assert plain.summary != f.summary


def test_a_reference_with_no_sequence_lines_reports_not_measured():
    st = _model(SEQ)
    f = _only(E.reference_sequence(_ctx(st, ref=">header only\n")))
    assert f.measured is False
    assert "no residues could be read" in f.summary


# --------------------------------------------------- full agreement


def test_a_model_agreeing_everywhere_is_reported_as_agreeing():
    st = _model(SEQ)
    f = _only(E.reference_sequence(_ctx(st)))
    assert f.severity == INFO
    assert "agrees with the reference at every one" in f.summary
    assert f"{len(SEQ)}" in f.summary


def test_agreement_holds_when_the_model_is_numbered_with_an_offset():
    """The offset is searched, not assumed. A model numbered from 21 is
    the ordinary case and is not read as a conflict at every residue."""
    st = _model(SEQ[20:], first=21)
    f = _only(E.reference_sequence(_ctx(st)))
    assert f.severity == INFO, f.summary
    assert "Offset +0" in f.evidence or "Offset -0" in f.evidence


# ------------------------------------------------------- a conflict


def test_a_planted_conflict_is_found_at_the_right_position():
    st = _model(SEQ, swap={30: "TRP"})
    f = _only(E.reference_sequence(_ctx(st)))
    assert f.severity == UPSTREAM
    assert "at 1 of" in f.summary
    assert "30 TRP against" in f.evidence


def test_the_reference_residue_is_named_in_three_letters():
    """A one-letter code is not a residue name. HARD_TO_SEPARATE is keyed
    on three-letter names, so a reference residue left as one letter
    would misclassify every conflict."""
    st = _model(SEQ, swap={30: "TRP"})
    f = _only(E.reference_sequence(_ctx(st)))
    expect = E._three_letter(SEQ[29])
    assert f"30 TRP against {expect}" in f.evidence
    assert len(expect) == 3


def test_methionine_maps_to_MET_and_not_to_the_modified_residue():
    """A plain inversion of the table maps M to MSE, because
    selenomethionine appears later and overwrites it."""
    assert E._three_letter("M") == "MET"
    assert E._three_letter("U") == "SEC"


# ------------------------------------------- the classification, both ways


def test_a_pair_the_density_cannot_separate_is_reported_as_such():
    """ILE against THR differs by two electrons at the same positions."""
    pos = next(i + 1 for i, c in enumerate(SEQ)
               if E._three_letter(c) == "THR")
    st = _model(SEQ, swap={pos: "ILE"})
    f = _only(E.reference_sequence(_ctx(st)))
    assert "density does not separate" in f.evidence
    assert "differ by enough atoms" not in f.evidence


def test_a_pair_the_density_CAN_separate_is_reported_as_such():
    """The negative control for the classification. Without it, the test
    above would pass on a check that called every conflict unseparable."""
    pos = next(i + 1 for i, c in enumerate(SEQ)
               if E._three_letter(c) == "GLY")
    st = _model(SEQ, swap={pos: "TRP"})
    f = _only(E.reference_sequence(_ctx(st)))
    assert "differ by enough atoms" in f.evidence
    assert "density does not separate" not in f.evidence


def test_both_classes_are_reported_when_both_occur():
    thr = next(i + 1 for i, c in enumerate(SEQ)
               if E._three_letter(c) == "THR")
    gly = next(i + 1 for i, c in enumerate(SEQ)
               if E._three_letter(c) == "GLY")
    st = _model(SEQ, swap={thr: "ILE", gly: "TRP"})
    f = _only(E.reference_sequence(_ctx(st)))
    assert "1 of them are between residues X-ray density does not" in \
        f.evidence
    assert "1 differ by enough atoms" in f.evidence


@pytest.mark.parametrize("pair", list(E.HARD_TO_SEPARATE))
def test_every_hard_to_separate_pair_is_two_real_residue_names(pair):
    """A pair naming something `AA3to1` does not contain can never match,
    so the entry would have no effect."""
    for name in pair:
        assert name in E.AA3to1, name
    assert len(pair) == 2


# ----------------------------------------- it refuses to guess an alignment


def test_a_reference_for_a_different_protein_reports_no_conflicts():
    """A position-by-position list against an unrelated sequence
    describes the alignment, not the model."""
    other = "".join("A" if i % 2 else "G" for i in range(len(SEQ)))
    st = _model(SEQ)
    f = _only(E.reference_sequence(_ctx(st, ref=_fasta(other))))
    assert f.severity == INFO
    assert "DIFFERENT protein" in f.summary
    assert "no conflicts are reported" in f.summary


#: A reference that repeats and is longer than the model, so several
#: offsets place the whole modelled range inside it and score
#: identically. A repeat of the same length as the model admits only one
#: offset, so nothing competes and the alignment is not ambiguous. The
#: reference is therefore three times the model's length.
_REPEAT_REF = "GA" * 60
_REPEAT_MODEL = "GA" * 20


def test_an_ambiguous_offset_is_UNDECIDED_and_reports_no_conflicts():
    st = _model(_REPEAT_MODEL)
    f = _only(E.reference_sequence(_ctx(st, ref=_fasta(_REPEAT_REF))))
    assert f.measured is False, f.summary
    assert "UNDECIDED" in f.summary
    assert "margin" in f.evidence


def test_the_margin_required_is_stated_in_the_finding():
    st = _model(_REPEAT_MODEL)
    f = _only(E.reference_sequence(_ctx(st, ref=_fasta(_REPEAT_REF))))
    assert str(E.OFFSET_MARGIN) in f.evidence


def test_the_ambiguous_fixture_really_is_ambiguous():
    """A control on the fixture. Without it, the two tests above would
    pass on any fixture the check declined, including one that is not
    ambiguous for the reason given."""
    modelled = [(i + 1, E._three_letter(c), c)
                for i, c in enumerate(_REPEAT_MODEL)]
    al = E._align(modelled, _REPEAT_REF)
    assert al["status"] == "MEASURED"
    assert al["matches"] == al["runner_up_matches"], al
    assert al["margin"] == 0, al


def test_a_chain_too_short_to_align_is_skipped_rather_than_guessed():
    """A skip is reported, not returned as an empty list.

    An empty list is indistinguishable from a comparison that ran and
    agreed, so a chain the offset search cannot reach is reported with
    its reason and `measured=False`. The verdict is still not a pass:
    nothing was compared.
    """
    st = _model(SEQ[:10])
    out = E.reference_sequence(_ctx(st))
    assert len(out) == 1, [str(x.summary)[:60] for x in out]
    f = out[0]
    assert f.severity == "INFO", f.severity
    assert f.measured is False, f.measured
    assert "was NOT compared" in f.summary, f.summary
    # The reason names the bound and the count, so a reader can tell
    # this from a chain that was compared.
    assert "10 modelled" in f.summary, f.summary
    assert "20" in f.summary, f.summary


# ------------------------------------------------------- the fix it gives


def test_the_fix_names_the_measurement_that_decides():
    st = _model(SEQ, swap={30: "TRP"})
    f = _only(E.reference_sequence(_ctx(st)))
    assert "the atom the" in f.fix and "do NOT share" in f.fix
    assert "control" in f.fix
    assert "compares the deposited sequence against the database" in f.fix


def test_the_finding_declines_to_say_which_is_right():
    st = _model(SEQ, swap={30: "TRP"})
    f = _only(E.reference_sequence(_ctx(st)))
    assert "DOES NOT ESTABLISH: which is right" in f.evidence
    assert "different construct" in f.evidence
