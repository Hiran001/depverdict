#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A wrong bond order is caught by the hydrogen count, and only by it.

Standard geometry is validated against the restraint dictionary, so a
dictionary with a wrong bond order supplies a wrong target, the
refinement pulls the model onto it, and every geometry verdict computed
afterwards agrees with that target. A check that reads geometry cannot
detect it.

Nor can a check that reads heavy atoms, because a bond order does not
change the heavy-atom composition: the atom names, the inventory and the
restraint coverage all match. What changes is the hydrogen count. A
double bond written as single frees two valences, so the formula gains
two hydrogens per wrong bond.

The fixtures reproduce, on a four-carbon ring, a deposition in which a
five-membered ring is declared as a saturated imidazolidin-2-one where
the compound is an imidazol-2-one. There the archive's report lists no
bond-length and no bond-angle outlier, the bond concerned sits at
1.518 A against a 1.515 A target (1.40 sigma, the largest deviation in
that ligand), and the formula is the only disagreement: C16 H13 stated,
C16 H15 modelled.

A dictionary cannot be checked against itself, since one description
agrees with itself whatever it says. Where no second description exists
the check reports that the comparison could not be made, and does not
report the ligand as consistent. Both directions are asserted, which
distinguishes the check from one that passes everything it cannot read.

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
    from depverdict.checks import ligand                       # noqa: E402
    from depverdict.checks.registry import Context             # noqa: E402
    from depverdict.cif import Cif                             # noqa: E402
except Exception as exc:                                     # noqa: BLE001
    print(f"COULD NOT RUN: {type(exc).__name__}: {exc}")
    raise SystemExit(2)

COMP = "LIG"

#: A four-carbon ring, declared saturated. Eight hydrogens.
DICT_SATURATED = """data_comp_list
loop_
_chem_comp.id
_chem_comp.three_letter_code
_chem_comp.name
_chem_comp.group
_chem_comp.number_atoms_all
_chem_comp.number_atoms_nh
_chem_comp.desc_level
LIG LIG 'test' ligand 12 4 .

data_comp_LIG
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
LIG C01 C
LIG C02 C
LIG C03 C
LIG C04 C
LIG H011 H
LIG H012 H
LIG H021 H
LIG H022 H
LIG H031 H
LIG H032 H
LIG H041 H
LIG H042 H
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
LIG C01 C02 SINGLE
LIG C02 C03 SINGLE
LIG C03 C04 SINGLE
LIG C04 C01 SINGLE
"""

#: The same four carbons with one double bond. Six hydrogens.
DICT_UNSATURATED = DICT_SATURATED.replace(
    "LIG C01 C02 SINGLE", "LIG C01 C02 DOUBLE").replace(
    "LIG H041 H\nLIG H042 H\n", "")

#: The same molecule with no hydrogens declared, the form of a
#: heavy-atom-only dictionary. This fixture separates a check that reads
#: the declared hydrogens from one that reads the count the bond orders
#: imply. The fixtures that declare their hydrogens pass under either.
DICT_SATURATED_NO_H = """data_comp_list
loop_
_chem_comp.id
_chem_comp.three_letter_code
_chem_comp.name
_chem_comp.group
_chem_comp.number_atoms_all
_chem_comp.number_atoms_nh
_chem_comp.desc_level
LIG LIG 'test' ligand 4 4 .

data_comp_LIG
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
LIG C01 C
LIG C02 C
LIG C03 C
LIG C04 C
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
LIG C01 C02 SINGLE
LIG C02 C03 SINGLE
LIG C03 C04 SINGLE
LIG C04 C01 SINGLE
"""

#: The same, with the one double bond. Implies 6 hydrogens, declares 0.
DICT_UNSATURATED_NO_H = DICT_SATURATED_NO_H.replace(
    "LIG C01 C02 SINGLE", "LIG C01 C02 DOUBLE")

#: The other spelling of the bond-order tag. The CCP4 monomer library
#: format, written by AceDRG and passed by this package to Refmac, names
#: it `type` rather than `value_order`. Both spellings are read, so that
#: a monomer-library file is not taken for an atom list with no bonds.
DICT_SATURATED_TYPE_SPELLING = DICT_SATURATED_NO_H.replace(
    "_chem_comp_bond.value_order", "_chem_comp_bond.type")

#: A model stating the unsaturated formula, C4 H6.
MODEL = """data_test
_entry.id test
loop_
_chem_comp.id
_chem_comp.formula
LIG 'C4 H6'
"""


#: A phosphate: P with four oxygens, one doubly bonded, so the orders
#: around P sum to 5. Phosphorus is pentavalent here and implies no
#: hydrogen. No fixture above contains P, S, Se or any over-valence
#: atom, so the phosphorus fixtures are the ones that execute the
#: branch deciding such atoms.
DICT_PHOSPHATE = """data_comp_list
loop_
_chem_comp.id
_chem_comp.three_letter_code
_chem_comp.name
_chem_comp.group
_chem_comp.number_atoms_all
_chem_comp.number_atoms_nh
_chem_comp.desc_level
LIG LIG 'phosphate' ligand 5 5 .

data_comp_LIG
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
LIG P   P
LIG O1  O
LIG O2  O
LIG O3  O
LIG O4  O
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
LIG P O1 DOUBLE
LIG P O2 SINGLE
LIG P O3 SINGLE
LIG P O4 SINGLE
"""

#: The same phosphorus one order short, a phosphonate: the spare
#: valence is a hydrogen on the phosphorus. A rule that exempts an
#: over-valence P implies no hydrogen here, and so blocks the released
#: component 2PO (phosphonate).
DICT_PHOSPHONATE = DICT_PHOSPHATE.replace(
    "LIG P O4 SINGLE\n", "").replace(
    "LIG O4  O\n", "").replace("ligand 5 5", "ligand 4 4")

#: A formula the phosphate dictionary cannot produce under any allowed
#: valence state, for the negative control. It implies 3; this states 5.
MODEL_IMPOSSIBLE = """data_test
_entry.id test
loop_
_chem_comp.id
_chem_comp.formula
LIG 'H5 O4 P'
"""

#: 'O4 P' is the phosphate trianion, so the charge is stated with the
#: formula: the comparison is made at equal formal charge, and a
#: formula with no hydrogen token is a stated count of zero.
MODEL_PHOSPHATE = """data_test
_entry.id test
loop_
_chem_comp.id
_chem_comp.formula
_chem_comp.pdbx_formal_charge
LIG 'O4 P' -3
"""

#: H3 O3 P. The dictionary above builds neutral phosphonic acid: one
#: hydrogen on the phosphorus, and one on each of the two singly bonded
#: oxygens. 2PO's own formula is `H O3 P` because it is the dianion,
#: whose two oxygens carry the charge rather than a proton, so the two
#: formulae describe different species and only this one matches the
#: dictionary here.
MODEL_PHOSPHONATE = """data_test
_entry.id test
loop_
_chem_comp.id
_chem_comp.formula
LIG 'H3 O3 P'
"""


#: Two components in one file, the ordinary REFMAC input for a structure
#: with two ligands. LIG is the correct unsaturated ring; OTH is a
#: different, larger molecule. Each modelled code is judged against the
#: block that declares it. Judging the block with the most heavy atoms
#: against every code would return a BLOCKER on whichever component did
#: not supply that block.
DICT_MERGED = DICT_UNSATURATED_NO_H.replace(
    "data_comp_LIG", "data_comp_LIG", 1) + """
data_comp_OTH
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
OTH C01 C
OTH C02 C
OTH C03 C
OTH C04 C
OTH C05 C
OTH C06 C
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
OTH C01 C02 SINGLE
OTH C02 C03 SINGLE
OTH C03 C04 SINGLE
OTH C04 C05 SINGLE
OTH C05 C06 SINGLE
OTH C06 C01 SINGLE
"""


results = []


def check(name: str, ok, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          + (f": {detail}" if detail and not ok else ""))


def run(model_text: str, dict_text: str | None):
    td = pathlib.Path(tempfile.mkdtemp())
    mp = td / "model.cif"
    mp.write_text(model_text)
    st = gemmi.Structure()
    model = gemmi.Model("1")
    ch = gemmi.Chain("A")
    res = gemmi.Residue()
    res.name, res.seqid = COMP, gemmi.SeqId(1, " ")
    res.het_flag = "H"
    for i, nm in enumerate(("C01", "C02", "C03", "C04")):
        a = gemmi.Atom()
        a.name, a.element = nm, gemmi.Element("C")
        a.pos = gemmi.Position(float(i), 0.0, 0.0)
        a.occ, a.b_iso = 1.0, 20.0
        res.add_atom(a)
    ch.add_residue(res)
    model.add_chain(ch)
    st.add_model(model)
    ctx = Context(model_path=str(mp), st=st, cif=Cif(str(mp)))
    if dict_text is not None:
        dp = td / "restraints.cif"
        dp.write_text(dict_text)
        ctx.restraint_dictionary = str(dp)
    return ligand.bond_order_consistency(ctx)


def sev(findings) -> set:
    return {str(f.severity).upper() for f in findings}


def summaries(findings) -> str:
    return " | ".join(f.summary for f in findings)


def main() -> int:
    """Run every control. 0 all passed, 1 one or more failed."""
    # 1. A saturated dictionary against an unsaturated stated formula
    #    is flagged. A difference is a WARNING and never a BLOCKER:
    #    a residual at equal formal charge is reported for a person
    #    to read, so this expectation moved from BLOCKER to WARNING
    #    with that rule.
    f = run(MODEL, DICT_SATURATED)
    check("a saturated dictionary against an unsaturated formula warns",
          any("WARNING" in s for s in sev(f))
          and not any("BLOCKER" in s for s in sev(f)), summaries(f))
    check("and the finding names the hydrogen counts",
          any("8" in x.summary and "6" in x.summary for x in f),
          summaries(f))
    check("and says how many bond orders the difference is",
          any("bond order" in (x.evidence or "") for x in f),
          " | ".join((x.evidence or "")[:90] for x in f))

    # 2. The negative control. The corrected dictionary against the same
    #    formula does not block, which distinguishes the check from one
    #    that blocks on everything.
    # With no BLOCKER left in the check, "does not block" holds of
    # every input, so the negative control is held to no WARNING
    # either. That keeps it able to fail.
    f = run(MODEL, DICT_UNSATURATED)
    check("the corrected dictionary neither blocks nor warns",
          not sev(f) & {"BLOCKER", "WARNING"}, summaries(f))
    check("and reports the match rather than staying silent",
          any("INFO" in str(x.severity).upper() for x in f), summaries(f))

    # 3. A dictionary with no second description is not a pass, because a
    #    dictionary cannot be checked against itself.
    f = run("data_test\n_entry.id test\n", DICT_SATURATED)
    check("with no stated formula it reports UNCHECKED, not consistent",
          any("UNCHECKED" in s for s in sev(f)), summaries(f))
    check("and does NOT block on a component it could not compare",
          not any("BLOCKER" in s for s in sev(f)), summaries(f))

    # 3b. A formula is stated and no dictionary is supplied. This is the
    #     state a scan by the package itself reaches, because nothing in
    #     the package sets the dictionary attribute; every other arm
    #     here sets ctx.restraint_dictionary directly. The check returns
    #     an UNCHECKED finding naming the component. An empty list
    #     would leave it out of the report and out of the count of
    #     checks that could not run.
    f = run(MODEL, None)
    check("a stated formula with NO dictionary reports UNCHECKED",
          any("UNCHECKED" in s for s in sev(f)), summaries(f))
    check("and it is NOT silent: something is returned",
          len(f) > 0, f"{len(f)} finding(s)")
    check("and the component is named, so the absence cannot read "
          "as a pass",
          any(COMP in (x.evidence or "") for x in f),
          " | ".join((x.evidence or "")[:70] for x in f))
    check("and it does NOT block, having compared nothing",
          not any("BLOCKER" in s for s in sev(f)), summaries(f))

    # 4. With neither a formula nor a dictionary the result is also not
    #    a pass.
    f = run("data_test\n_entry.id test\n", None)
    check("with no dictionary it reports UNCHECKED",
          any("UNCHECKED" in s for s in sev(f)), summaries(f))

    # 5. The component that could not be verified is named, so its
    #    absence from the findings is not read as a pass.
    f = run("data_test\n_entry.id test\n", DICT_SATURATED)
    check("the component that could not be compared is named",
          any(COMP in (x.evidence or "") for x in f),
          " | ".join((x.evidence or "")[:90] for x in f))

    # 6. A dictionary declaring no hydrogens is judged on the count its
    #    bond orders imply. Fixtures that declare their hydrogens cannot
    #    separate the implied count from the declared one, so these arms
    #    use the heavy-atom-only form.
    f = run(MODEL, DICT_SATURATED_NO_H)
    check("a heavy-atom-only SATURATED dictionary still warns",
          any("WARNING" in s for s in sev(f)), summaries(f))
    check("and the warning quotes the IMPLIED count, not the declared 0",
          any("8" in x.summary for x in f) and
          not any("implies 0 " in x.summary for x in f), summaries(f))

    f = run(MODEL, DICT_UNSATURATED_NO_H)
    check("a heavy-atom-only CORRECTED dictionary neither blocks nor "
          "warns",
          not sev(f) & {"BLOCKER", "WARNING"}, summaries(f))

    # 7. The `type` spelling of the bond-order tag is read. It is the
    #    spelling the whole CCP4 monomer library uses.
    f = run(MODEL, DICT_SATURATED_TYPE_SPELLING)
    check("the `type` spelling of the bond order is read",
          any("WARNING" in s for s in sev(f)), summaries(f))
    check("and it is not reported as a dictionary with no bonds",
          not any("no bond rows" in (x.evidence or "") for x in f),
          " | ".join((x.evidence or "")[:70] for x in f))


    # 8. The over-valence branch, which no fixture above reaches.
    #    A phosphate P carries five bond orders and no hydrogen; a
    #    phosphonate P carries four and one hydrogen. A rule asserting
    #    zero for both blocks 93 released components, among them 2PO,
    #    CSX, PHS and DFP. A rule declaring both undecidable gives no
    #    verdict on ATP or any nucleotide phosphate.
    f = run(MODEL_PHOSPHATE, DICT_PHOSPHATE)
    check("a pentavalent phosphate implies no hydrogen and neither "
          "blocks nor warns",
          not sev(f) & {"BLOCKER", "WARNING"}, summaries(f))
    check("and it is not reported as undecidable either",
          not any("could not be determined" in x.summary for x in f),
          summaries(f))

    f = run(MODEL_PHOSPHONATE, DICT_PHOSPHONATE)
    check("a phosphonate P implies the one hydrogen it carries",
          not sev(f) & {"BLOCKER", "WARNING"}, summaries(f))
    check("and that arm reports a match rather than silence",
          any("INFO" in str(x.severity).upper() for x in f), summaries(f))

    # The negative control for the valence states. A phosphate implies 3
    # hydrogens, one on each singly bonded oxygen, so a formula stating
    # 5 still blocks. This distinguishes a wider valence table from a
    # check that accepts anything.
    f = run(MODEL_IMPOSSIBLE, DICT_PHOSPHATE)
    check("a formula no allowed valence state can produce STILL warns",
          any("WARNING" in s for s in sev(f)), summaries(f))


    # 9. A merged dictionary. The file declares LIG and OTH; the model
    #    states only LIG's formula. LIG is judged against LIG's own
    #    block, not against the larger OTH block.
    f = run(MODEL, DICT_MERGED)
    check("a merged dictionary judges LIG against LIG's own block",
          not sev(f) & {"BLOCKER", "WARNING"}, summaries(f))
    check("and reports the match rather than staying silent",
          any("INFO" in str(x.severity).upper() for x in f), summaries(f))

    # A component that no block declares is reported rather than
    # skipped, so that matching each code to its own block never ends
    # in a component with no verdict.
    f = run(MODEL, DICT_SATURATED_TYPE_SPELLING.replace(
        "data_comp_LIG", "data_comp_ZZZ").replace("LIG ", "ZZZ "))
    check("a component no supplied dictionary declares is REPORTED",
          any("UNCHECKED" in s for s in sev(f)), summaries(f))
    check("and that report names it",
          any(COMP in (x.evidence or "") for x in f),
          " | ".join((x.evidence or "")[:70] for x in f))


    # 10. The formal-charge rule, asserted against the chemistry rather
    #     than against the library it was measured on. A lone-pair
    #     element gains a bond when positive and loses one when negative;
    #     an electron-deficient element does the reverse. Applying
    #     `v - |q|` to everything outside N, P and S has the wrong sign
    #     for anionic boron and for cationic oxygen, both of which occur
    #     in the standard monomer library.
    from depverdict.checks.ligand import _charged_valence as _cv
    _BASE = {"N": 3, "O": 2, "S": 2, "B": 3, "C": 4}
    for _sym, _q, _want in (("N", +1, 4), ("N", -1, 2),
                            ("O", +1, 3), ("O", -1, 1),
                            ("S", -1, 1), ("B", -1, 4),
                            ("C", 0, 4)):
        check(f"{_sym}({_q:+d}) takes {_want} bond(s)",
              _cv(_BASE[_sym], _sym, _q) == _want,
              f"got {_cv(_BASE[_sym], _sym, _q)}")

    bad = [n for n, ok, _ in results if not ok]
    print()
    print(f"  {len(results) - len(bad)} of {len(results)} control(s) passed")
    print("  WHAT THIS DOES NOT ESTABLISH: that the stated formula is "
          "right. It establishes that two descriptions of one component are "
          "compared, that a disagreement warns, that agreement does not, "
          "and that having only one description is reported as unverified "
          "rather than as consistent.")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
