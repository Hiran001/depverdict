#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for coverage reporting: a check that could not run is not a pass.

`ctx.cif` is populated only for `.cif` and `.mmcif` input. A check that
returned an empty list in its absence would be indistinguishable from one
that checked and found nothing, and a PDB-format model would read
`VERDICT: READY` from a run in which most of the battery had not looked.

Checks therefore declare what they need, the runner reports an unmet
requirement as `UNCHECKED`, and the verdict says how many could not run and
names them.

Run: ./.venv/bin/python -I tests/test_coverage.py
"""
from __future__ import annotations

import pathlib
import ast
import re
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi  # noqa: E402

from depverdict import run as R  # noqa: E402
from depverdict.checks.registry import _REGISTRY  # noqa: E402
from depverdict.report import text  # noqa: E402

SRC = pathlib.Path(__file__).resolve().parent / "synthetic" / "synthetic.cif"
CHECKS_DIR = pathlib.Path(__file__).resolve().parent.parent / "depverdict" / "checks"


def as_pdb(dest: pathlib.Path) -> pathlib.Path:
    st = gemmi.read_structure(str(SRC))
    st.setup_entities()
    dest.write_text(st.make_pdb_string())
    return dest


def main() -> int:
    fails, checks = [], 0

    def check(name, cond, detail=""):
        nonlocal checks
        checks += 1
        print(f"  {'PASS' if cond else 'FAIL'}  {name}")
        if not cond:
            fails.append(f"{name}{(': ' + detail) if detail else ''}")

    if not SRC.exists():
        print(f"  fixture missing: {SRC}")
        print("  NOT A PASS: nothing was compared.")
        return 2

    with tempfile.TemporaryDirectory() as t:
        pdb = as_pdb(pathlib.Path(t) / "synthetic.pdb")

        cif_res = R.run(str(SRC))
        pdb_res = R.run(str(pdb))

        # 1. The same model in PDB format must not report zero UNCHECKED.
        n_unchecked = pdb_res["counts"].get("UNCHECKED", 0)
        check("PDB input reports the checks that could not run",
              n_unchecked > 0, f"UNCHECKED={n_unchecked}")

        # 2. And mmCIF input must report no UNCHECKED *for want of mmCIF*:
        #    the requirement is met there, so declaring it must not create
        #    noise on correct input. It may still report UNCHECKED for a
        #    different unmet requirement, and does here, because this
        #    fixture is run without a reflection file.
        cif_unchecked = [f for f in cif_res["findings"]
                         if f["severity"] == "UNCHECKED"]
        for_cif = [f for f in cif_unchecked if "PDBx/mmCIF input" in f["summary"]]
        check("mmCIF input reports no UNCHECKED for want of mmCIF",
              not for_cif,
              f"got {[f['check'] for f in for_cif]}")
        # The set of other requirements is read from the registry rather
        # than listed here, so a requirement declared later is covered
        # without editing this control.
        from depverdict.checks.registry import _REQUIREMENTS
        others = [v[1] for k, v in _REQUIREMENTS.items() if k != "cif"]
        def names_a_declared_requirement(f):
            return any(msg.split(";")[0].strip() in f["summary"]
                       for msg in others)
        check("and any UNCHECKED it does report names a different "
              "requirement",
              all(names_a_declared_requirement(f) for f in cif_unchecked),
              f"got {[(f['check'], f['summary'][:40]) for f in cif_unchecked]}; "
              f"declared requirements other than cif: "
              f"{[k for k in _REQUIREMENTS if k != 'cif']}")

        # 3. The verdict says so: a run that skipped checks does not read
        #    as a bare READY.
        out = text(pdb_res, verbose=False)
        check("the verdict line says how many checks could not run",
              "COULD NOT RUN" in out)

        # 3a. The verdict word itself does not claim readiness. Naming the
        #     missing coverage beside the word READY would not qualify it
        #     for a reader who reads one word. The deciding case is a
        #     package with nothing above INFO and checks that could not
        #     run, where the verdict would otherwise be a bare READY over
        #     an unexamined package. A PDB-format model supplied with its
        #     reflection file is that case: no blocking finding, and the
        #     mmCIF-only checks not run.
        #
        #     The assertion is on the verdict word, taken as the field
        #     before any parenthetical and compared as a whole string. A
        #     substring test cannot be used: "NOT READY" contains "READY",
        #     so `"READY" not in line` would fail on a correct verdict.
        #
        # `convert_pdb=False` reproduces the state this control is about:
        # checks that could not run and nothing above INFO, so that the
        # verdict word alone carries the missing coverage. Automatic
        # conversion removes that state by design: a converted mmCIF
        # carries no `_entity_poly_seq`, so `entity.seqres_present`
        # becomes a BLOCKER and `metadata.required_fields` a REQUIRED.
        # Those are true findings and more informative than the UNCHECKED
        # they replace, which is why conversion is on by default. With a
        # blocker present the verdict cannot be a bare READY for a
        # different reason, so without the opt-out the assertion below
        # would test nothing.
        pdb_sf_res = R.run(str(pdb), str(SRC.parent / "synthetic.mtz"), None,
                           convert_pdb=False)
        pdb_sf_out = text(pdb_sf_res, verbose=False)
        word = next((ln.split("VERDICT:")[1].split("(")[0].strip()
                     for ln in pdb_sf_out.splitlines()
                     if ln.startswith("VERDICT:")), "")
        n_unchecked = sum(1 for f in pdb_sf_res["findings"]
                          if f["severity"] == "UNCHECKED")
        n_above = sum(1 for f in pdb_sf_res["findings"]
                      if f["severity"] in ("BLOCKER", "REQUIRED"))
        check("the fixture for this control has coverage gaps and no blocker",
              n_unchecked > 0 and n_above == 0,
              f"{n_unchecked} unchecked, {n_above} blocking")
        check("the verdict word is not READY when checks did not run",
              word != "READY" and not word.startswith("READY,"),
              f"verdict word was {word!r}")
        check("and it names the state instead of qualifying READY",
              word.startswith("INCOMPLETE"),
              f"verdict word was {word!r}")

        # 3b. The converse: READY is still reachable. A package whose
        #     checks all ran and found nothing reads READY, or the severity
        #     contract would carry no information.
        #
        # Meeting every requirement includes supplying accompanying text
        # that the checks can compare. The cross-file checks declare that
        # they need text, and they report that they compared nothing when
        # the text names none of the quantities they read, so an unrelated
        # document does not satisfy them. The notes written here state the
        # header's own values, which the comparison finds and agrees with.
        notes = SRC.parent / "synthetic_notes.txt"
        notes.write_text(
            "Methods. Diffraction data were collected at a wavelength of "
            "0.9790 A and the structure was refined at 2.00 A resolution "
            "to R-work 0.1980 and R-free 0.2340. No ligands were modelled "
            "beyond those listed in the coordinate file.\n")
        # Every declared requirement is supplied.
        # `entity.reference_sequence` declares one, so a run without the
        # construct's sequence has an unmet requirement and is UNCHECKED
        # there. The control below asserts that a package meeting all of
        # them reads READY.
        clean_res = R.run(str(SRC), str(SRC.parent / "synthetic.mtz"),
                          [str(notes)],
                          reference_sequence=[
                              str(SRC.parent / "synthetic_reference.fasta")],
                          maps=str(SRC.parent / "synthetic_maps.mtz"))
        clean_word = next((ln.split("VERDICT:")[1].split("(")[0].strip()
                           for ln in text(clean_res, verbose=False).splitlines()
                           if ln.startswith("VERDICT:")), "")
        clean_unchecked = sum(1 for f in clean_res["findings"]
                              if f["severity"] == "UNCHECKED")
        # The dictionary is a declared requirement that this control cannot
        # supply as a file. On a machine without one, a check needing it is
        # UNCHECKED and the verdict is INCOMPLETE, so the premise of this
        # arm, that every requirement is met, cannot be constructed. The
        # arm is then NOT RUN rather than failed: asserting READY there
        # would assert coverage the run did not have.
        from depverdict.ligand.ccd import find_ccd
        if find_ccd() is None:
            print("  NOT RUN  a package with no unmet requirement still "
                  "reads READY\n             this machine has no Chemical "
                  "Component Dictionary, so the clean case cannot be built")
        else:
            check("a package with no unmet requirement still reads READY",
                  clean_unchecked == 0 and clean_word == "READY",
                  f"{clean_unchecked} unchecked, verdict word {clean_word!r}")

        # The converse, so the arm above is not satisfied by a verdict
        # that is always READY: with one declared requirement dropped,
        # the same package stops reading clean.
        short_res = R.run(str(SRC), str(SRC.parent / "synthetic.mtz"),
                          [str(notes)])
        short_word = next(
            (ln.split("VERDICT:")[1].split("(")[0].strip()
             for ln in text(short_res, verbose=False).splitlines()
             if ln.startswith("VERDICT:")), "")
        short_unchecked = sum(1 for f in short_res["findings"]
                              if f["severity"] == "UNCHECKED")
        check("and dropping one requirement stops it reading READY",
              short_unchecked > 0 and short_word != "READY",
              f"{short_unchecked} unchecked, verdict word "
              f"{short_word!r}")

        # 4. And must name them, so the reader knows what is uncovered.
        check("the report names the checks that did not run",
              "THESE CHECKS DID NOT RUN" in out
              and "entity.seqres_present" in out)

        # 5. UNCHECKED must never be rendered under a heading that reads as a
        #    pass.
        head_ok = "NOT CHECKED" in text(pdb_res, verbose=True)
        check("UNCHECKED has its own heading and is not filed under CHECKED",
              head_ok)

        # 6. Drift guard. Any check whose body returns early on a missing
        #    cif has to declare the requirement, or the runner cannot
        #    report it. The declarations are compared with the source, so
        #    a new check is covered without being listed here.
        #
        #    The source is read through the AST rather than by regular
        #    expression, for three reasons:
        #
        #    - the name is taken from the decorator's argument, so a name
        #      of any spelling is seen, including one that carries a digit
        #      such as `format.probe2`;
        #    - the guard is recognised by structure, so
        #      `doc = getattr(ctx, "cif", None)` followed by
        #      `if doc is None: return []` is found as well as a test on
        #      `ctx.cif` itself;
        #    - a function's body is its own node, so a module-level helper
        #      below a check is not attributed to it.
        declared = {n for n, _fn, req in _REGISTRY if "cif" in req}

        def _is_ctx_cif(node) -> bool:
            """`ctx.cif`, or `getattr(ctx, "cif", ...)`."""
            if (isinstance(node, ast.Attribute) and node.attr == "cif"
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "ctx"):
                return True
            return (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "getattr"
                    and len(node.args) >= 2
                    and isinstance(node.args[0], ast.Name)
                    and node.args[0].id == "ctx"
                    and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value == "cif")

        def _bails_on_cif(fn) -> bool:
            # Names bound to the cif, so a guard on the local name counts
            # as a guard on the cif.
            aliases = set()
            for n in ast.walk(fn):
                if isinstance(n, ast.Assign) and _is_ctx_cif(n.value):
                    for t in n.targets:
                        if isinstance(t, ast.Name):
                            aliases.add(t.id)
            def _cifish(n) -> bool:
                return (_is_ctx_cif(n)
                        or (isinstance(n, ast.Name) and n.id in aliases))

            def _test_asserts_absence(test) -> bool:
                """Does this test fire when the cif is missing?

                Polarity decides. A test of the form
                `if ctx.cif is not None and not is_xray(ctx): return []`
                fires when the cif is present, so it is not an early
                return on a missing one. The check carrying it runs
                deliberately without a cif: `data.structure_factors_supplied`
                reports a missing reflection file even when no mmCIF was
                supplied, and declaring a cif requirement there would turn
                its BLOCKER into UNCHECKED. A guard that ignored polarity
                would flag that check incorrectly.
                """
                for n in ast.walk(test):
                    # `X is None` / `X == None`
                    if isinstance(n, ast.Compare) and _cifish(n.left):
                        for op, comp in zip(n.ops, n.comparators):
                            if (isinstance(op, (ast.Is, ast.Eq))
                                    and isinstance(comp, ast.Constant)
                                    and comp.value is None):
                                return True
                    # `not X`
                    if (isinstance(n, ast.UnaryOp)
                            and isinstance(n.op, ast.Not)
                            and _cifish(n.operand)):
                        return True
                    # the suffix form: a model handled only when it is mmCIF
                    if (isinstance(n, ast.Constant)
                            and isinstance(n.value, str)
                            and n.value == ".cif"):
                        return True
                return False
            for n in ast.walk(fn):
                if isinstance(n, ast.If) and _test_asserts_absence(n.test):
                    if any(isinstance(x, ast.Return)
                           for x in ast.walk(ast.Module(body=n.body,
                                                        type_ignores=[]))):
                        return True
            return False

        bails, scanned = set(), 0
        for f in CHECKS_DIR.glob("*.py"):
            tree = ast.parse(f.read_text())
            for fn in tree.body:
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                name = None
                for dec in fn.decorator_list:
                    if (isinstance(dec, ast.Call)
                            and isinstance(dec.func, ast.Name)
                            and dec.func.id == "check"
                            and dec.args
                            and isinstance(dec.args[0], ast.Constant)):
                        name = dec.args[0].value
                if name is None:
                    continue
                scanned += 1
                if _bails_on_cif(fn):
                    bails.add(name)
        missing = sorted(bails - declared)
        check("every check that bails on a missing cif declares it",
              not missing, f"undeclared: {missing}")
        # The scan has to have seen the registry. A walk that matched no
        # decorated function would report no undeclared dependency and
        # pass, which is indistinguishable from a clean result, so the
        # number of functions walked is compared with the registry.
        check("and the AST walk found every registered check",
              scanned == len(_REGISTRY),
              f"walked {scanned} decorated function(s), registry has "
              f"{len(_REGISTRY)}")

    print(f"\n  {checks - len(fails)} of {checks} coverage controls passed")
    for x in fails:
        print(f"    FAILED: {x}")
    print("\n  WHAT THIS DOES NOT CHECK: whether a check that DID run was "
          "correct. It checks that a check which could not run is reported "
          "as not run, and that the verdict does not claim coverage the run "
          "did not have.")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
