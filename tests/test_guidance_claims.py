#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The served advice does not assert what crystallography denies.

The control covers two claims that advice shown to a user or to a driving
model must not make.

R factors. R-work is the fitted objective, so added parameters can lower it
without the model being closer to the truth. R-free is computed on
reflections withheld from the refinement (Bruenger, Nature 355, 472-475), so
it can move either way and neither direction on its own establishes that a
change was correct. Advice saying it always moves one way contradicts the
purpose of the free set. It also contradicts observation: in one validation
series R-free rose from 0.254 to 0.269 across the round that most improved
the model.

Partial ligands. wwPDB processing procedures state that a partially observed
ligand keeps the code of the fully defined component, so missing coordinates
do not by themselves establish a different chemical species. Advice telling a
depositor to change the code to match the visible fragment turns incomplete
coordinates into a wrong annotation. The converse is required as well: where
independent chemical evidence supports a different compound, changing the
code is correct, and guidance that forbade it outright would be wrong in the
other direction.

The control has three arms, each covering what the others do not.

* Behavioural: the functions that produce recommendations are called with
  controlled inputs and their returned text is read. A phrase search over
  documents cannot see what a function assembles at run time.
* Structural: the surfaces that explain the partial-ligand rule share one
  string constant, and each is asserted to reference it, so the
  explanations cannot diverge.
* Textual: documents, decoded docstrings and string constants are read as
  normalised paragraphs rather than as lines, because a claim that spans a
  line break is invisible to a line-by-line search.

Run: ./.venv/bin/python -I tests/test_guidance_claims.py
"""
from __future__ import annotations

import ast
import pathlib
import re
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DOCS = ["README.md", "GUIDE.md", "INSTRUCTIONS.md", "AGENT_BRIEF.md",
        "depverdict/guidance/INSTRUCTIONS.md",
        "depverdict/guidance/AGENT_BRIEF.md"]
SOURCE = sorted(p.relative_to(ROOT) for p in (ROOT / "depverdict").rglob("*.py"))

# The benchmark records and the scripts that write them are read as well.
# A record under bench/ is read, quoted and shipped as a document is, and a
# statement held in its generator is written again on every regeneration,
# so both are in scope.
#
# The generator set is defined by content rather than listed: any script
# under tests/ or bench/ that writes one of the two fields a record states
# its own limits in is in scope, so a new generator is covered without
# editing this file. This file is excluded because it holds the forbidden
# patterns themselves.
_LIMIT_FIELDS = ("what_this_does_not_establish", '"caveat"')


def _writes_a_limit(p: pathlib.Path) -> bool:
    try:
        text = p.read_text(errors="replace")
    except OSError:
        return False
    return any(f in text for f in _LIMIT_FIELDS)


# The shell scripts under scripts/ are read too. Each prints a summary
# that a reader acts on as on a document, and a scan of Python source does
# not reach it.
SHELL = sorted(p.relative_to(ROOT) for p in (ROOT / "scripts").glob("*.sh"))
ARTEFACTS = sorted(p.relative_to(ROOT) for p in (ROOT / "bench").glob("*.json"))
GENERATORS = sorted(
    p.relative_to(ROOT)
    for d in ("tests", "bench")
    for p in (ROOT / d).glob("*.py")
    if p.name != "test_guidance_claims.py" and _writes_a_limit(p))

# Each pattern is a statement the evidence does not support. They are matched
# against normalised paragraphs, so `.` spanning a line break still matches.
FORBIDDEN = [
    # A claim of direction, not any sentence with "always" near the label.
    # "R-free is essentially always the larger" is a true statement about the
    # ordering of the two R factors and is not matched here.
    # Every inflection of the verb is matched, so that the claim is caught
    # in the infinitive as well as in the third person: "R-free will
    # improve when waters are added and worsen when they are removed,
    # whatever the truth of the matter". The planted statements below
    # include that form.
    (r"R-?\s*free[^.]{0,60}\b(fall|rise|drop|improve|lower|worsen|"
     r"move)(s|d|ing)?\b[^.]{0,80}\b(always|whatever the truth|regardless|"
     r"in every case)",
     "R-free asserted to move in one direction regardless of the truth"),
    (r"\b(lowers|improves|raises|falls|rises)\s+R-?\s*free\s+(whatever|"
     r"always|regardless)",
     "R-free asserted to move in one direction regardless of the truth"),
    (r"adding parameters lowers R-?\s*free",
     "R-free asserted to fall when parameters are added"),
    (r"cannot have a better R-?\s*free than its parent without refinement",
     "a bound on R-free asserted from the edit rather than from provenance"),
    (r"improves? the fit,?\s*(always|whatever the truth)",
     "a fit statistic asserted to improve without exception"),
    (r"(atoms removed|removing atoms)[^.]{0,60}(different compound|"
     r"CCD code must)",
     "missing coordinates asserted to make a different compound"),
    (r"the CCD code must (then )?change",
     "a component code change asserted to follow from missing coordinates"),
    (r"delet(e|ing) the unsupported atoms and keeping the code is not",
     "keeping the component code for a partially observed ligand called "
     "invalid, which wwPDB policy permits"),
    # A single writer asserted where many operations write. A model told
    # that the package has one writer does not look for the destination
    # argument of the others. The current set of writers is generated into
    # the brief by scripts/write_capability.py and is not restated by hand.
    (r"\b(one|a single|the only)\s+tool\b[^.]{0,40}\bwrites?\b",
     "a single writing tool asserted where many operations write"),
    (r"never (an|any) atomic position",
     "a write asserted to move no atom, which holds for the ligand "
     "annotation operations and not for the package"),
    # Flag coverage that holds over the flags a reader returned, stated
    # over the report. The two differ by whatever the reader has no handler
    # for, and only the PDF reader can say what that is.
    (r"every flag\s+(a|the)\s+(wwPDB\s+)?(validation\s+)?report\s+raises",
     "flag coverage stated over the report rather than over the flags the "
     "reader returned"),
    (r"every flag in a validation report",
     "flag coverage stated over the report rather than over the flags the "
     "reader returned"),
    # The privacy assurance without its scope. It holds for this package's
    # own processing and not for a hosted client that receives a tool's
    # output, so the sentence is accepted only with the scope stated in it.
    (r"nothing leaves your machine(?![^.]*\b(through this package|"
     r"through depverdict|through the installed package)\b)",
     "the privacy assurance stated without the scope it holds under"),
]

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{(': ' + detail) if detail else ''}")


def paragraphs(text: str) -> list:
    """Blank-line separated blocks with internal line breaks collapsed."""
    return [re.sub(r"\s+", " ", b).strip()
            for b in re.split(r"\n\s*\n", text) if b.strip()]


def prose_of(path: pathlib.Path) -> list:
    """Every paragraph a reader or a driving model can be shown.

    For a document that is the document. For a source file it is the
    decoded docstrings and string constants, so a claim written across two
    adjacent string literals is read as the one sentence it becomes.
    """
    text = path.read_text(errors="replace")
    if path.suffix != ".py":
        return paragraphs(text)
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return paragraphs(text)
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.extend(paragraphs(node.value))
    return out


def ligand_instance(sigmas):
    """A ten-atom ligand whose per-atom density is given."""
    import gemmi
    cell = gemmi.UnitCell(60, 60, 60, 90, 90, 90)
    grid = gemmi.FloatGrid(30, 30, 30)
    grid.set_unit_cell(cell)
    grid.spacegroup = gemmi.SpaceGroup("P 1")
    st = gemmi.Structure()
    st.cell, st.spacegroup_hm = cell, "P 1"
    model, chain = gemmi.Model("1"), gemmi.Chain("L")
    res = gemmi.Residue()
    res.name, res.seqid = "ATP", gemmi.SeqId(1, " ")
    heavy = []
    for i, _s in enumerate(sigmas):
        a = gemmi.Atom()
        a.name, a.element = f"C{i}", gemmi.Element("C")
        a.pos = gemmi.Position(float(i), 0.0, 0.0)
        a.occ, a.b_iso = 1.0, 30.0
        res.add_atom(a)
        heavy.append(types.SimpleNamespace(
            name=a.name, element="C", x=float(i), y=0.0, z=0.0,
            occ=1.0, b_iso=30.0))
    chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    inst = types.SimpleNamespace(key="L/ATP1", code="ATP", heavy=heavy,
                                 occupancies=[1.0], mean_b=30.0,
                                 chain="L", seqid=1)

    class Maps:
        def __init__(self):
            self.best = self.diff = grid

        def at(self, pos):
            return sigmas[int(round(pos.x))], 0.0

    return inst, st, Maps(), grid


def behavioural(check) -> None:
    """The recommendations the code actually returns, on controlled input."""
    from depverdict.ligand import density as LD
    from depverdict.wording import PARTIAL_LIGAND_IDENTITY

    # A partially observed ligand: half its atoms in density, half not.
    inst, st, maps, grid = ligand_instance([3.0] * 5 + [0.1] * 5)
    got = LD.assess_instance(inst, st, maps, grid)
    rec = got["recommendation"]
    check("the density report reaches the partial-ligand case",
          got["verdict"] == "atoms_absent", f"verdict {got['verdict']}")
    bad = [why for pat, why in FORBIDDEN if re.search(pat, rec, re.I)]
    check("and recommends no code change for missing coordinates alone",
          not bad, "; ".join(bad[:2]))
    check("and states what a partially observed ligand keeps",
          PARTIAL_LIGAND_IDENTITY in rec)

    # The converse. The explanation permits a code change where
    # independent chemical evidence supports a different species, so the
    # guidance is not wrong in the other direction.
    check("and still permits a code change on independent chemical evidence",
          re.search(r"independent chemical evidence supports a different",
                    PARTIAL_LIGAND_IDENTITY, re.I) is not None)

    # A well-supported ligand is given no advice about its identity.
    inst, st, maps, grid = ligand_instance([3.0] * 10)
    rec2 = LD.assess_instance(inst, st, maps, grid)["recommendation"]
    check("a fully supported ligand is given no identity advice at all",
          PARTIAL_LIGAND_IDENTITY not in rec2,
          rec2[:60])


def structural(check) -> None:
    """Every surface that explains this uses the one shared string."""
    from depverdict import wording
    sites = {
        "depverdict/ligand/density.py": "PARTIAL_LIGAND_IDENTITY",
        "depverdict/checks/ligand.py": "PARTIAL_LIGAND_IDENTITY",
        "depverdict/ligand/edit.py": "PARTIAL_LIGAND_IDENTITY",
    }
    missing = [f for f, name in sites.items()
               if name not in (ROOT / f).read_text(errors="replace")]
    check("the three recommendation sites share one explanation",
          not missing, f"not referenced in {missing}")

    bad = [why for text in (wording.PARTIAL_LIGAND_IDENTITY,
                            wording.R_FACTOR_LIMITS,
                            wording.FIT_STATISTIC_LIMITS)
           for pat, why in FORBIDDEN if re.search(pat, text, re.I)]
    check("and the shared explanations themselves pass", not bad,
          "; ".join(bad[:2]))


def main() -> int:
    results.clear()                    # so a second call is a fresh result
    files = [(f, ROOT / f) for f in
             DOCS + [str(s) for s in SOURCE]
             + [str(s) for s in ARTEFACTS] + [str(s) for s in GENERATORS]
             + [str(s) for s in SHELL]]
    present = [(f, p) for f, p in files if p.exists()]
    if not present:
        print("no document or source file was found. NOT A PASS: nothing "
              "was read, which is not a pass.")
        return 2

    prose = {f: prose_of(p) for f, p in present}
    n_para = sum(len(v) for v in prose.values())
    for pat, why in FORBIDDEN:
        hits = [f for f, paras in prose.items()
                if any(re.search(pat, para, re.I) for para in paras)]
        check(why, not hits, ", ".join(hits[:4]))

    behavioural(check)
    structural(check)

    # The positive control. A pattern that matches nothing may be one that
    # cannot match, so statements the patterns must catch are planted, and
    # each has to be matched by at least one pattern. One of them spans a
    # line break.
    probes = ["adding parameters lowers R-free whatever the truth",
              "R-free will improve when waters are added and worsen when "
              "they are removed, whatever the truth of the matter",
              "a lower occupancy will improve the fit, always",
              "a ligand with atoms removed is a\ndifferent compound, and the "
              "CCD code must then change too",
              "a child model cannot have a better R-free than its parent "
              "without refinement",
              "deleting the unsupported atoms and keeping the code is not "
              "on that list",
              "One tool writes: fix_ligands applies a list of edits as a "
              "unit to a NEW file",
              "fix_ligands is the only tool here that writes, and it "
              "decides nothing",
              "it alters component codes, atom names and occupancies, "
              "never an atomic position",
              "place every flag a validation report raises into one "
              "outcome",
              "Every flag in a validation report, placed: each flag lands "
              "in exactly one of eight outcomes",
              "Nothing leaves your machine. There is no network code in "
              "the installed package"]
    fired = sum(1 for probe in probes
                if any(re.search(pat, " ".join(probe.split()), re.I)
                       for pat, _ in FORBIDDEN))
    check(f"the patterns fire on {fired} of {len(probes)} planted statements",
          fired == len(probes))

    print(f"\n  {sum(results)} of {len(results)} checks pass over "
          f"{len(present)} file(s) and {n_para} paragraph(s): "
          f"{len(DOCS)} document(s), {len(SOURCE)} source file(s), "
          f"{len(ARTEFACTS)} benchmark record(s), {len(GENERATORS)} "
          f"script(s) that write one and {len(SHELL)} shell script(s)")
    print("  WHAT THIS DOES NOT CHECK: any claim these patterns do not "
          "name, and every recommendation the behavioural arm does not "
          "call. The chemistry check and the edit record are covered "
          "structurally, by sharing the explanation, and not by execution.")
    return 0 if all(results) else 1


def test_guidance_claims():
    """The pytest entry point, so an ordinary run collects this file."""
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
