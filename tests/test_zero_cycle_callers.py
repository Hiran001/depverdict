# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Every zero-cycle call of the refinement arm says it is a measurement.

`refmac.run` refuses to refine a model carrying TLS groups or
anisotropic parameters, because refining it under one isotropic
parameter per atom produces a different model. That refusal concerns
refinement. A zero-cycle call refines nothing: it computes R factors
and map coefficients. The state record's recalculation, the hand
diagnosis and the paired-refinement score are zero-cycle calls, and
each has to run on such a model for the record to carry an R-free and
map coefficients.

Two rules are controlled. In the wrapper the refusal is conditional on
the number of cycles asked for, so a zero-cycle call is not refused,
inside the package or outside it. Inside the package each zero-cycle
call also passes `b_model_mismatch_is_accepted`, so the run record
states, under `b_model`, where a displacement mismatch was accepted.

The calls are read from the source rather than from a run, because a
run covers only the paths it takes. The walk finds each call in the
package, including one added later, and needs no refinement program.
"""
from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent / "depverdict"
FLAG = "b_model_mismatch_is_accepted"


def _zero_cycle_calls():
    """`(file, line, declares_flag, forwards_a_mapping)` for each call."""
    found = []
    for path in sorted(ROOT.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            if not (isinstance(f, ast.Attribute) and f.attr == "run"):
                continue
            owner = f.value
            name = (owner.id if isinstance(owner, ast.Name) else
                    owner.attr if isinstance(owner, ast.Attribute) else "")
            if "refmac" not in name.lower():
                continue
            zero = any(k.arg == "ncyc" and isinstance(k.value, ast.Constant)
                       and k.value.value == 0 for k in node.keywords)
            if not zero:
                continue
            declares = any(k.arg == FLAG for k in node.keywords)
            forwards = any(k.arg is None for k in node.keywords)
            found.append((path.relative_to(ROOT.parent).as_posix(), node.lineno,
                          declares, forwards))
    return found


def test_the_walk_finds_the_calls_it_is_about():
    """A walk that finds nothing would pass the control below vacuously.

    At least 4 calls are required, one of them in
    `depverdict/orchestrate/state.py`.
    """
    calls = _zero_cycle_calls()
    files = {c[0] for c in calls}
    assert "depverdict/orchestrate/state.py" in files, files
    assert len(calls) >= 4, calls


def test_every_zero_cycle_call_declares_it_is_a_measurement():
    undeclared = []
    for path, line, declares, forwards in _zero_cycle_calls():
        if declares:
            continue
        if forwards:
            # A call that forwards a mapping is checked where the mapping
            # is built: the flag has to appear by name in the source lines
            # around the call, from 11 before it to 2 after.
            src = (ROOT.parent / path).read_text().splitlines()
            window = "\n".join(src[max(0, line - 12):line + 2])
            if FLAG in window:
                continue
        undeclared.append(f"{path}:{line}")
    assert not undeclared, (
        "these zero-cycle calls of the refinement arm do not pass "
        "b_model_mismatch_is_accepted, so they do not say they are "
        "measurements: " + ", ".join(undeclared))


def test_the_measurement_keyword_is_derived_from_the_model(tmp_path):
    """An isotropic model keeps the default keywords, and an anisotropic
    one is read as such.

    Both models are built here, and no refinement program is needed: the
    keyword is derived by reading the model.
    """
    import gemmi

    from depverdict.refine import refmac

    def build(aniso):
        st = gemmi.Structure()
        st.spacegroup_hm = "P 1"
        st.cell = gemmi.UnitCell(30, 30, 30, 90, 90, 90)
        model = gemmi.Model("1")
        chain = gemmi.Chain("A")
        res = gemmi.Residue()
        res.name, res.seqid = "ALA", gemmi.SeqId("1")
        for nm, el in (("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")):
            a = gemmi.Atom()
            a.name, a.element = nm, gemmi.Element(el)
            a.pos = gemmi.Position(1.0 + len(nm), 2.0, 3.0)
            a.occ, a.b_iso = 1.0, 20.0
            if aniso:
                a.aniso = gemmi.SMat33f(0.25, 0.25, 0.25, 0.0, 0.0, 0.0)
            res.add_atom(a)
        chain.add_residue(res)
        model.add_chain(chain)
        st.add_model(model)
        st.setup_entities()
        path = tmp_path / ("a.cif" if aniso else "i.cif")
        st.make_mmcif_document().write_file(str(path))
        return str(path)

    kw, note = refmac.keywords_for_measurement(build(False))
    assert note is None, note
    assert kw == list(refmac.DEFAULT_KEYWORDS), kw

    kw, note = refmac.keywords_for_measurement(build(True))
    assert note and note["derived"] is True, note
    assert note["n_anisotropic_atoms"] == 4, note
    assert "refi bref MIXED" in kw, kw
    assert not any(k.lower().startswith("refi bref isot") for k in kw), kw
    # Exactly one displacement keyword: the default is replaced, not
    # joined by a second, which the program would resolve by whichever it
    # read last.
    assert sum(1 for k in kw if k.lower().startswith("refi bref")) == 1, kw
    # Deriving the keywords does not mutate the defaults.
    assert any(k.lower().startswith("refi bref isot")
               for k in refmac.DEFAULT_KEYWORDS)



# ------------------------ the refusal is about refining, not measuring

def test_the_refusal_is_conditional_on_cycles_in_the_wrapper():
    """Read from the source: the refusal sits behind a test of the cycles.

    A zero-cycle run refines nothing. Callers outside the package, two
    suites and four measuring scripts among them, compute their maps
    that way. The condition is in the wrapper, so such a caller is not
    refused on a model carrying anisotropic parameters and does not have
    to pass the waiver.
    """
    src = (ROOT / "refine" / "refmac.py").read_text()
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == "run")
    guarded = False
    for node in ast.walk(fn):
        if not isinstance(node, ast.If):
            continue
        text = ast.unparse(node.test)
        if "_unassisted" in text and "b_model_mismatch_is_accepted" in text:
            assert "cycles_asked_for(ncyc, keywords) != 0" in text, text
            guarded = True
    assert guarded, "the displacement refusal was not found in run()"


def test_an_unstated_cycle_count_is_not_zero():
    """The refusal must still apply to a refinement that states no count.

    A call that passes no cycle count runs what its keywords say, and
    the default keywords say ten. Reading "not stated" as zero would
    switch the refusal off for the refinements it exists for.
    """
    from depverdict.refine import refmac
    assert refmac.cycles_asked_for(None, None) == 10
    assert refmac.cycles_asked_for(None, list(refmac.DEFAULT_KEYWORDS)) == 10
    assert refmac.cycles_asked_for(0, None) == 0
    assert refmac.cycles_asked_for(None, ["refi bref ISOT", "ncyc 0"]) == 0
    assert refmac.cycles_asked_for(5, ["ncyc 0"]) == 5
    # Neither states one: the program's own default applies, and it
    # refines, so this is not zero either.
    assert refmac.cycles_asked_for(None, ["weight AUTO"]) is None
    assert refmac.cycles_asked_for(None, ["ncyc many"]) is None


def test_every_zero_cycle_runner_outside_the_package_is_listed():
    """The denominator: who relies on a zero-cycle run being a measurement.

    Suites, benchmarks and scripts call the wrapper at zero cycles to
    compute maps. They are found here so that the rule above is known to
    have callers, and so one that passes a cycle count by variable, which
    this walk cannot read, is visible as not counted.
    """
    repo = ROOT.parent
    found, by_variable = [], []
    for sub in ("tests", "bench", "scripts"):
        for path in sorted((repo / sub).glob("*.py")):
            try:
                tree = ast.parse(path.read_text())
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "run"):
                    continue
                owner = node.func.value
                name = (owner.id if isinstance(owner, ast.Name) else
                        owner.attr if isinstance(owner, ast.Attribute)
                        else "")
                if "refmac" not in name.lower():
                    continue
                kw = {k.arg: k.value for k in node.keywords if k.arg}
                if "ncyc" not in kw:
                    continue
                if isinstance(kw["ncyc"], ast.Constant):
                    if kw["ncyc"].value == 0:
                        found.append(f"{sub}/{path.name}:{node.lineno}")
                else:
                    by_variable.append(f"{sub}/{path.name}:{node.lineno}")
    print(f"zero-cycle runners outside the package: {len(found)}; "
          f"cycle count passed by variable and not read: "
          f"{len(by_variable)}")
    assert len(found) >= 4, found
