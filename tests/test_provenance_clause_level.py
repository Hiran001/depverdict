#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A negated clause beside an agreement does not downgrade it, and a clause
about another component does not enter this one's evidence.

`consistency.ligand_provenance` compares the stage the coordinate file
attributes a component to against the stage the accompanying text
attributes it to. Two properties of that comparison are asserted here.

1. An attribution is a clause, not a sentence. A deposition note can say,
in one sentence, that the modelled sulfate derives from a named additive
and that the base reservoir held none. The second clause corroborates the
first, by excluding the other candidate source. A sentence-wide negation
veto would discard the whole sentence, and with it the only statement of
provenance the document makes, so that a negated clause anywhere in the
text would replace an agreement with a warning. Each clause is therefore
judged on its own. Where the two sources overlap the comparison has been
made, so a clause the check recognises as negated is reported beside the
agreement and does not replace it.

2. A clause enters a component's evidence only if the clause names the
component. A wrapped document puts several statements in one sentence,
and a clause about an unmodelled nucleic acid is not a statement about
where a sulfate came from.

Where the stages disagree, or where only one source speaks, a negated
clause is still a WARNING. Both halves are asserted, because a control
showing only the permissive half would also pass with the check removed.

Scope of the fixtures. The first two word the exclusion as "neither
sulfate nor phosphate", which the check's negation vocabulary does not
match, so that clause is read as one naming the reservoir and the
agreement is reported alone. The last fixture words it as "contained no
sulfate", which the vocabulary matches. Controls 4 and 5 are therefore
the ones in which a clause is recognised as negated: with a disagreement
in control 4, and beside an agreement in control 5.

Exit 0 every control passed, 1 one or more failed, 2 could not run.
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import gemmi                                            # noqa: E402
    from depverdict.checks import consistency                  # noqa: E402
    from depverdict.checks.registry import Context             # noqa: E402
    from depverdict.cif import Cif                             # noqa: E402
except Exception as exc:                                     # noqa: BLE001
    print(f"COULD NOT RUN: {type(exc).__name__}: {exc}")
    raise SystemExit(2)

CIF_CRYST = """data_test
_exptl_crystal_grow.pdbx_details
;The sulfate derives from the ammonium sulfate crystallisation additive in
 the reservoir.
;
"""
CIF_PURIF = """data_test
_exptl_crystal_grow.pdbx_details
;The sulfate ions are ammonium sulfate carried over from protein
 purification by affinity chromatography.
;
"""

#: A positive attribution to the crystallisation additive and, in the
#: same sentence, a clause that excludes the base reservoir with
#: "neither ... nor".
NOTES_AGREE_WITH_NEGATED_CLAUSE = (
    "Note for the deposition: the 16 sulfate ions in the model derive "
    "from the 0.1 M ammonium sulfate crystallisation additive; the base "
    "reservoir contains neither sulfate nor phosphate.")

#: The same text wrapped across lines as a Markdown blockquote, the form
#: a methods draft can carry it in.
NOTES_AGREE_BLOCKQUOTED = (
    "> Note for the deposition: the 16 sulfate ions in the model derive "
    "from\n> the 0.1 M ammonium sulfate crystallisation additive; the "
    "base reservoir\n> contains neither sulfate nor phosphate.")

#: A clause about another component, in a sentence that also names the
#: sulfate. It is not evidence about the sulfate.
NOTES_AGREE_PLUS_OTHER_COMPONENT = (
    "The sulfate came from the ammonium sulfate crystallisation "
    "additive, and the protein was co-crystallised with a synthetic DNA "
    "duplex which is disordered and not modelled.")

#: A disagreement, with a negated clause present. It still warns.
NOTES_DISAGREE_WITH_NEGATED_CLAUSE = (
    "Sulfate was carried through protein purification on the affinity "
    "column; the crystallisation reservoir contained no sulfate.")

results = []


def check(name: str, ok, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


def run(cif_text: str, notes: str) -> list:
    td = tempfile.mkdtemp()
    path = pathlib.Path(td) / "model.cif"
    path.write_text(cif_text)
    st = gemmi.Structure()
    model = gemmi.Model("1")
    ch = gemmi.Chain("A")
    res = gemmi.Residue()
    res.name, res.seqid = "SO4", gemmi.SeqId(1, " ")
    res.het_flag = "H"
    atom = gemmi.Atom()
    atom.name, atom.element = "S", gemmi.Element("S")
    atom.pos = gemmi.Position(0, 0, 0)
    atom.occ, atom.b_iso = 1.0, 20.0
    res.add_atom(atom)
    ch.add_residue(res)
    model.add_chain(ch)
    st.add_model(model)
    ctx = Context(model_path=str(path), st=st, cif=Cif(str(path)),
                  notes_text=notes)
    return consistency.ligand_provenance(ctx)


def severities(findings: list) -> set:
    return {str(f.severity) for f in findings}


def worst(findings: list) -> str:
    """The most serious severity present, by this package's own order."""
    order = ["BLOCKER", "REQUIRED", "UPSTREAM", "WARNING", "UNCHECKED",
             "INFO"]
    names = {str(f.severity).upper() for f in findings}
    for o in order:
        if any(o in n for n in names):
            return o
    return "NONE"


def summaries(findings: list) -> str:
    return " | ".join(f.summary for f in findings)


def main() -> int:
    """Run every control. 0 all passed, 1 one or more failed."""
    # 1. An agreement stated in a sentence that also carries an excluding
    #    clause is not a WARNING.
    f = run(CIF_CRYST, NOTES_AGREE_WITH_NEGATED_CLAUSE)
    check("a negated clause beside an agreement does not warn",
          worst(f) == "INFO", f"worst severity {worst(f)}: {summaries(f)}")
    check("the agreement itself is reported",
          any("agree" in x.summary for x in f), summaries(f))

    # 2. The same text as a wrapped Markdown blockquote. The line markers
    #    do not reach the middle of a sentence.
    f = run(CIF_CRYST, NOTES_AGREE_BLOCKQUOTED)
    check("a wrapped blockquote reads the same as one line",
          worst(f) == "INFO", f"worst severity {worst(f)}: {summaries(f)}")
    check("no evidence quotes a blockquote marker",
          not any(">" in (x.evidence or "") for x in f),
          " | ".join((x.evidence or "") for x in f))

    # 3. A clause about another component does not enter this one's
    #    evidence.
    f = run(CIF_CRYST, NOTES_AGREE_PLUS_OTHER_COMPONENT)
    check("a clause about another component does not warn",
          worst(f) == "INFO", f"worst severity {worst(f)}: {summaries(f)}")
    check("no evidence names the other component",
          not any("DNA" in (x.evidence or "") or "duplex" in (x.evidence or "")
                  for x in f),
          " | ".join((x.evidence or "") for x in f))

    # 4. The negative control. A real disagreement still warns when a
    #    negated clause is present, which separates the clause-level rule
    #    from a check that never warns.
    #    The fixture has to disagree. A purification mmCIF paired with
    #    notes that positively say purification agrees, so INFO is the
    #    right answer there and an assertion of disagreement over it
    #    would test nothing. The mmCIF attributing the sulfate to
    #    crystallisation is what makes the two stage sets disjoint.
    f = run(CIF_CRYST, NOTES_DISAGREE_WITH_NEGATED_CLAUSE)
    check("a disagreement still warns when a negated clause is present",
          worst(f) == "WARNING", f"worst severity {worst(f)}: {summaries(f)}")
    check("the disagreement is named as such",
          any("different stages" in x.summary for x in f), summaries(f))

    # 5. The agreeing half of the same pair, so that neither fixture
    #    carries the result alone: the same notes against the mmCIF that
    #    agrees with them do not warn. The negated clause is reported
    #    beside the agreement at INFO.
    f = run(CIF_PURIF, NOTES_DISAGREE_WITH_NEGATED_CLAUSE)
    check("the agreeing half of the same pair does not warn",
          worst(f) == "INFO", f"worst severity {worst(f)}: {summaries(f)}")

    bad = [n for n, ok, _ in results if not ok]
    print()
    print(f"  {len(results) - len(bad)} of {len(results)} control(s) passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that the stage vocabulary is "
          "complete, that negation is detected in every form English offers, "
          "or that a clause splitter handles every sentence. It establishes "
          "that a negated clause does not replace an agreement, that line "
          "markers do not reach a sentence, that a clause about another "
          "component is not this one's evidence, and that a genuine "
          "disagreement is still reported.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
