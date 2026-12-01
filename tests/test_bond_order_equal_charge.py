# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The bond-order comparison is made at equal formal charge, a difference
is a WARNING and never a BLOCKER, and the restraint dictionary reaches the
comparison on every route that runs it, the loop's ligand routes included.

A dictionary and a formula can describe one molecule in two protonation
states. The CCP4 monomer library commonly writes a carboxylate at -1 where
the archive's formula is the neutral acid, and the two hydrogen counts then
differ by one with every bond order right. Compared as given, that reads
as a bond-order error. Reduced on both sides to hydrogens minus net formal
charge it does not, while a bond order written wrongly still does,
because it moves hydrogens and not charge. Both directions are asserted.

The fixtures are built here. No test reads a file outside the repository.
The one arm that uses the wwPDB Chemical Component Dictionary skips with a
message starting "NOT RUN, not a pass:" where no copy is located; the same
logic is also exercised against a stand-in dictionary, so the skip removes
one demonstration on real data and not the control.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import types

import gemmi
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from depverdict.checks import ligand as L                      # noqa: E402
from depverdict.checks.registry import Context                 # noqa: E402
from depverdict.cif import Cif                                 # noqa: E402

CHECK = "ligand.bond_order_consistency"
CODE = "ZQA"


# ----------------------------------------------------------------- fixtures

def acetate_dictionary(*, carboxylate_charge=-1, c2_o1="double",
                       code=CODE) -> str:
    """Acetate in the monomer library's own form: the `type` spelling of
    the bond order, a `charge` column, no hydrogens declared.

    With the defaults it is the anion: C1 implies three hydrogens, the
    carboxyl carbon and both oxygens none, so 3 at net charge -1, which is
    4 at charge 0, the neutral acid's C2 H4 O2. Writing C2-O1 as single
    is a wrong bond order: it frees one valence on C2 and one on O1, so 5
    at -1, which is 6 at charge 0.
    """
    return f"""data_comp_list
loop_
_chem_comp.id
_chem_comp.three_letter_code
_chem_comp.name
_chem_comp.group
_chem_comp.number_atoms_all
_chem_comp.number_atoms_nh
_chem_comp.desc_level
{code} {code} 'acetate' non-polymer 4 4 .

data_comp_{code}
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.type_energy
_chem_comp_atom.charge
{code} C1 C CH3 0
{code} C2 C C 0
{code} O1 O O 0
{code} O2 O OC {carboxylate_charge}
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.type
{code} C1 C2 single
{code} C2 O1 {c2_o1}
{code} C2 O2 single
"""


#: Neutral phosphoric acid, heavy atoms only: P=O and three P-O, so each
#: singly bonded oxygen implies one hydrogen, 3 at charge 0.
PHOSPHORIC = """data_comp_list
loop_
_chem_comp.id
_chem_comp.three_letter_code
_chem_comp.name
_chem_comp.group
_chem_comp.number_atoms_all
_chem_comp.number_atoms_nh
_chem_comp.desc_level
ZQP ZQP 'phosphate' non-polymer 5 5 .

data_comp_ZQP
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
ZQP P P
ZQP O1 O
ZQP O2 O
ZQP O3 O
ZQP O4 O
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
ZQP P O1 DOUBLE
ZQP P O2 SINGLE
ZQP P O3 SINGLE
ZQP P O4 SINGLE
"""


def model_text(*, code=CODE, formula="C2 H4 O2", charge="0",
               atoms=("C1", "C2", "O1", "O2")) -> str:
    """A small mmCIF: three alanines in chain A and the component in
    chain B, with `_chem_comp` stating the component's formula and, unless
    `charge` is None, its formal charge."""
    charge_tag = "_chem_comp.pdbx_formal_charge\n" if charge is not None \
        else ""
    q_ala = " 0" if charge is not None else ""
    q_lig = f" {charge}" if charge is not None else ""
    rows = []
    prot = (("N", "N", 0.0), ("CA", "C", 1.46), ("C", "C", 2.0),
            ("O", "O", 3.2), ("CB", "C", 1.0))
    i = 0
    for seq in (1, 2, 3):
        for name, el, x in prot:
            i += 1
            rows.append(f"ATOM {i} {el} {name} . ALA A 1 {seq} {x:.3f} "
                        f"{3.8 * (seq - 1):.3f} 0.000 1.00 20.00 {seq} "
                        f"ALA A {name} 1")
    for k, name in enumerate(atoms):
        i += 1
        el = "".join(ch for ch in name if ch.isalpha())[:1]
        if name.startswith(("CL", "BR")):
            el = name[:2]
        rows.append(f"HETATM {i} {el} {name} . {code} B 2 . "
                    f"{8.0 + 1.3 * k:.3f} 8.000 8.000 1.00 25.00 2 "
                    f"{code} B {name} 1")
    return (
        "data_t\n_entry.id t\n"
        "_cell.length_a 40\n_cell.length_b 40\n_cell.length_c 40\n"
        "_cell.angle_alpha 90\n_cell.angle_beta 90\n_cell.angle_gamma 90\n"
        "_symmetry.space_group_name_H-M 'P 1'\n"
        "loop_\n_entity.id\n_entity.type\n1 polymer\n2 non-polymer\n"
        "loop_\n_chem_comp.id\n_chem_comp.type\n_chem_comp.formula\n"
        + charge_tag
        + f"ALA 'L-peptide linking' 'C3 H7 N O2'{q_ala}\n"
        + f"{code} non-polymer '{formula}'{q_lig}\n"
        "loop_\n_atom_site.group_PDB\n_atom_site.id\n"
        "_atom_site.type_symbol\n_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n_atom_site.label_entity_id\n"
        "_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n"
        "_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n"
        "_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n"
        + "\n".join(rows) + "\n")


def write(tmp_path, name, txt) -> pathlib.Path:
    p = tmp_path / name
    p.write_text(txt)
    return p


def check(tmp_path, model_txt, dict_txt, *, ccd=None):
    """The check, called directly on a context built the way
    `run.build_context` builds one. The dictionary is set through the
    single-path attribute the check has always read, so these arms test
    the comparison and not the wiring."""
    mp = write(tmp_path, "model.cif", model_txt)
    dp = write(tmp_path, "restraints.cif", dict_txt)
    ctx = Context(model_path=str(mp), st=gemmi.read_structure(str(mp)),
                  cif=Cif(str(mp)), ccd=ccd)
    ctx.restraint_dictionary = str(dp)
    return L.bond_order_consistency(ctx)


def sev(found) -> set:
    return {str(f.severity).upper() for f in found}


def text(found) -> str:
    return " | ".join(f"{f.severity}: {f.summary} [{f.evidence}]"
                      for f in found)


# --------------------------------------------- the comparison itself

def test_a_charged_dictionary_matches_the_neutral_formula_at_equal_charge(
        tmp_path):
    """The carboxylate at -1 against the neutral acid's formula, charge 0
    stated. 3 at -1 and 4 at 0 are one molecule, so this is a match.
    Compared as given it is a one-hydrogen difference."""
    found = check(tmp_path, model_text(formula="C2 H4 O2", charge="0"),
                  acetate_dictionary())
    assert "INFO" in sev(found), text(found)
    assert not sev(found) & {"BLOCKER", "WARNING"}, text(found)
    assert any("at equal formal charge" in f.summary for f in found), \
        text(found)


def test_a_wrong_bond_order_survives_equal_charge_and_warns(tmp_path):
    """The negative control for the reduction. The same anion with C=O
    written as single: 6 at charge 0 against 4. The reduction moves
    charge, not hydrogens, so the difference stays, and it is a WARNING,
    never a BLOCKER."""
    found = check(tmp_path, model_text(formula="C2 H4 O2", charge="0"),
                  acetate_dictionary(c2_o1="single"))
    assert "WARNING" in sev(found), text(found)
    assert "BLOCKER" not in sev(found), text(found)
    w = [f for f in found if str(f.severity).upper() == "WARNING"]
    assert any("at equal formal charge" in f.summary
               and "6" in f.summary and "4" in f.summary for f in w), \
        text(found)
    assert any("1 bond order(s)" in (f.evidence or "") for f in w), \
        text(found)


def test_the_check_never_blocks_on_any_fixture_here(tmp_path):
    """Every arm of the comparison, at once: none returns a BLOCKER."""
    cases = [
        (model_text(formula="C2 H4 O2", charge="0"), acetate_dictionary()),
        (model_text(formula="C2 H4 O2", charge="0"),
         acetate_dictionary(c2_o1="single")),
        (model_text(formula="C2 H4 O2", charge=None), acetate_dictionary()),
        (model_text(formula="C2 H9 O2", charge=None),
         acetate_dictionary(c2_o1="single")),
    ]
    for i, (m, d) in enumerate(cases):
        sub = tmp_path / f"c{i}"
        sub.mkdir()
        found = check(sub, m, d)
        assert "BLOCKER" not in sev(found), (i, text(found))


def test_with_no_charge_known_the_counts_are_compared_as_given(tmp_path):
    """No charge in the file and no CCD located: the comparison is NOT at
    equal charge, the finding says so, and the hint names the protonation
    reading because the difference equals the dictionary's net charge."""
    found = check(tmp_path, model_text(formula="C2 H4 O2", charge=None),
                  acetate_dictionary(), ccd=None)
    assert "WARNING" in sev(found) and "BLOCKER" not in sev(found), \
        text(found)
    w = [f for f in found if str(f.severity).upper() == "WARNING"]
    assert any("compared as given" in f.summary for f in w), text(found)
    assert any("equals the dictionary's net formal charge"
               in (f.evidence or "") for f in w), text(found)


def test_a_formula_with_no_hydrogen_is_a_stated_count_of_zero(tmp_path):
    """'O4 P' at -3 is the phosphate trianion: 0 hydrogens at -3 is 3 at
    charge 0, which neutral phosphoric acid implies. A formula with no
    hydrogen token is compared, not reported as a formula never
    stated."""
    found = check(tmp_path,
                  model_text(code="ZQP", formula="O4 P", charge="-3",
                             atoms=("P", "O1", "O2", "O3", "O4")),
                  PHOSPHORIC)
    assert "INFO" in sev(found), text(found)
    assert not sev(found) & {"BLOCKER", "WARNING", "UNCHECKED"}, \
        text(found)


# ------------------------------------- the formula's charge from the CCD

class _FakeComp:
    def __init__(self, formula, charge):
        self.formula, self.formal_charge = formula, charge


class _FakeCCD:
    def __init__(self, entries):
        self.entries = entries

    def get(self, code):
        return self.entries.get(code)


def test_the_ccd_supplies_the_charge_only_for_the_formula_it_states(
        tmp_path, monkeypatch):
    """Neutral acetic acid in the dictionary (4 at 0) against the anion's
    formula C2 H3 O2 with no charge in the file. A stand-in CCD stating
    that formula at -1 supplies the charge, and the two match at equal
    charge. A CCD entry stating a different formula supplies nothing,
    and the counts are compared as given."""
    neutral = acetate_dictionary(carboxylate_charge=0)
    m = model_text(formula="C2 H3 O2", charge=None)

    monkeypatch.setattr(L.ccdmod, "shared", lambda *a, **k: _FakeCCD(
        {CODE: _FakeComp("C2 H3 O2", -1)}))
    found = check(tmp_path, m, neutral, ccd="a located copy")
    assert "INFO" in sev(found), text(found)
    assert not sev(found) & {"BLOCKER", "WARNING"}, text(found)
    assert any("the CCD entry for" in (f.evidence or "") for f in found), \
        text(found)

    monkeypatch.setattr(L.ccdmod, "shared", lambda *a, **k: _FakeCCD(
        {CODE: _FakeComp("C2 H4 O2", 0)}))
    found = check(tmp_path, m, neutral, ccd="a located copy")
    assert "WARNING" in sev(found), text(found)
    assert any("compared as given" in f.summary for f in found), \
        text(found)
    assert any("describes a different species" in (f.evidence or "")
               for f in found), text(found)

    # The charge the file states outranks the CCD's.
    monkeypatch.setattr(L.ccdmod, "shared", lambda *a, **k: _FakeCCD(
        {CODE: _FakeComp("C2 H3 O2", +5)}))
    found = check(tmp_path, model_text(formula="C2 H3 O2", charge="-1"),
                  neutral, ccd="a located copy")
    assert "INFO" in sev(found), text(found)
    assert any("_chem_comp.pdbx_formal_charge" in (f.evidence or "")
               for f in found), text(found)


def test_the_real_ccd_supplies_acetate_its_charge(tmp_path):
    """The same comparison against this machine's CCD, for ACT."""
    try:
        from depverdict.ligand import ccd as ccdmod
        path = ccdmod.find_ccd()
        comp = ccdmod.shared().get("ACT") if path else None
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"NOT RUN, not a pass: the CCD could not be read: "
                    f"{type(exc).__name__}: {exc}")
    if not path or comp is None:
        pytest.skip("NOT RUN, not a pass: no Chemical Component "
                    "Dictionary with an ACT entry is located here")
    # Parsed here rather than by the package, so the arm depends only on
    # the comparison it is about.
    counts = {}
    for tok in (comp.formula or "").split():
        el = "".join(c for c in tok if c.isalpha()).upper()
        counts[el] = counts.get(el, 0) + int(
            "".join(c for c in tok if c.isdigit()) or 1)
    q = int(round(float(comp.formal_charge or 0)))
    assert counts and q != 0, (
        f"ACT in this CCD is {comp.formula!r} at {q}; the arm needs a "
        f"charged entry to separate the two comparisons")
    neutral = acetate_dictionary(carboxylate_charge=0, code="ACT")
    found = check(tmp_path,
                  model_text(code="ACT", formula=comp.formula, charge=None),
                  neutral, ccd=path)
    want = "INFO" if counts.get("H", 0) - q == 4 else "WARNING"
    assert want in sev(found), text(found)
    assert "BLOCKER" not in sev(found), text(found)


# ------------------------------------------------- the runner and routes

def _finding(result: dict) -> list:
    return [f for f in result.get("findings", []) if f["check"] == CHECK]


def test_the_runner_takes_the_dictionary_and_registers_it(tmp_path):
    from depverdict import run as run_mod
    mp = write(tmp_path, "model.cif", model_text())
    dp = write(tmp_path, "restraints.cif", acetate_dictionary())
    with_d = _finding(run_mod.run(str(mp),
                                  restraint_dictionaries=[str(dp)]))
    assert with_d and {f["severity"] for f in with_d} == {"INFO"}, with_d
    assert any(str(dp.resolve()) in f["evidence"] or CODE in f["summary"]
               for f in with_d), with_d
    without = _finding(run_mod.run(str(mp)))
    assert {f["severity"] for f in without} == {"UNCHECKED"}, without
    assert any("no restraint dictionary was supplied" in f["summary"]
               for f in without), without
    with pytest.raises(FileNotFoundError):
        run_mod.run(str(mp),
                    restraint_dictionaries=[str(tmp_path / "absent.cif")])


def test_the_command_line_default_action_reaches_the_comparison(tmp_path):
    """The real command line, as a user runs it."""
    mp = write(tmp_path, "model.cif", model_text())
    dp = write(tmp_path, "restraints.cif", acetate_dictionary())
    env = dict(os.environ, PYTHONPATH=str(ROOT),
               PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-m", "depverdict.cli",
                        str(mp), "--libin", str(dp), "--json"],
                       cwd=str(ROOT), env=env, capture_output=True,
                       text=True, timeout=600)
    doc = json.loads(p.stdout)
    got = _finding(doc)
    assert got and {f["severity"] for f in got} == {"INFO"}, (
        got, p.stderr[-800:])


def _capture(monkeypatch, target, attr):
    seen = {}

    class Stop(Exception):
        pass

    def fake(*a, **kw):
        seen.update(kw)
        seen["_args"] = a
        raise Stop("captured")
    monkeypatch.setattr(target, attr, fake)
    return seen, Stop


def test_every_command_line_route_forwards_the_dictionary(tmp_path,
                                                          monkeypatch):
    from depverdict import cli
    from depverdict.ligand import report as ligrep
    mp = write(tmp_path, "model.cif", model_text())
    dp = write(tmp_path, "restraints.cif", acetate_dictionary())

    seen, Stop = _capture(monkeypatch, cli, "run")
    with pytest.raises(Stop):
        cli.main([str(mp), "--what-do-i-need", "--libin", str(dp)])
    assert seen.get("restraint_dictionaries") == [str(dp)], seen

    seen, Stop = _capture(monkeypatch, ligrep, "full_report")
    with pytest.raises(Stop):
        cli.main([str(mp), "--ligands", "--libin", str(dp), "--json"])
    assert seen.get("restraint_dictionary") == str(dp), seen

    # full_report passes it to the runner.
    import depverdict.run as run_mod
    monkeypatch.undo()
    seen, Stop = _capture(monkeypatch, run_mod, "run")
    with pytest.raises(Stop):
        ligrep.full_report(str(mp), restraint_dictionary=str(dp))
    assert seen.get("restraint_dictionaries") == [str(dp)], seen


def test_the_delivery_gate_passes_on_the_dictionary_it_holds(tmp_path,
                                                             monkeypatch):
    import depverdict.run as run_mod
    from depverdict import deliver
    mp = write(tmp_path, "model.cif", model_text())
    dp = write(tmp_path, "restraints.cif", acetate_dictionary())
    seen, Stop = _capture(monkeypatch, run_mod, "run")
    with pytest.raises(Stop):
        deliver.check_before_delivery(str(mp), restraint_dictionary=str(dp),
                                      require_geometry=False)
    assert seen.get("restraint_dictionaries") == [str(dp)], seen


def test_every_server_tool_that_runs_the_checks_forwards_it(tmp_path,
                                                            monkeypatch):
    pytest.importorskip("mcp")
    from depverdict import server
    import depverdict.run as run_mod
    mp = write(tmp_path, "model.cif", model_text())
    dp = write(tmp_path, "restraints.cif", acetate_dictionary())

    for tool in ("check_deposition", "check_deposition_json",
                 "what_do_i_need"):
        seen, Stop = _capture(monkeypatch, server, "_run")
        try:
            getattr(server, tool)(str(mp), restraint_dictionary=str(dp))
        except Stop:
            pass
        assert seen.get("restraint_dictionaries") == [str(dp)], (tool, seen)
        monkeypatch.undo()

    seen, Stop = _capture(monkeypatch, run_mod, "run")
    server.check_ligands(str(mp), restraint_dictionary=str(dp))
    assert seen.get("restraint_dictionaries") == [str(dp)], seen


def test_the_runner_is_never_called_without_the_dictionaries(tmp_path):
    """Source control: every call in the package to `depverdict.run.run`
    or `build_context` passes `restraint_dictionaries`, apart from the
    declared exemptions. A route added later without it fails here
    whether or not any test exercises that route.

    Calls are found by resolving each module's own imports of
    `depverdict.run`, so `run`, `_run` and `run_mod.run` are all seen and a
    function of the same name from another module is not.
    """
    #: (module, enclosing function): why that call has no dictionary.
    EXEMPT = {
        ("depverdict/setup_cmd.py", "*"):
            "the installation self-test, run on a bundled fixture that "
            "carries no ligand dictionary",
        ("depverdict/cli.py", "main:build_context"):
            "--advise-unsupported builds a context for the density "
            "decision, which reads no dictionary",
        ("depverdict/server.py", "advise_unsupported"):
            "the server form of --advise-unsupported, for the same reason",
    }
    pkg = ROOT / "depverdict"
    calls, missing = [], []
    for path in sorted(pkg.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel == "depverdict/run.py":
            continue
        tree = ast.parse(path.read_text())
        names, mods = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                m = node.module or ""
                frm = (m == "run" and node.level >= 1) or m == "depverdict.run"
                for al in node.names:
                    if frm and al.name in ("run", "build_context"):
                        names.add(al.asname or al.name)
                    if ((m in ("", "depverdict") or m.endswith(".."))
                            and al.name == "run"):
                        mods.add(al.asname or al.name)
            elif isinstance(node, ast.Import):
                for al in node.names:
                    if al.name == "depverdict.run":
                        mods.add(al.asname or "depverdict")
        if not names and not mods:
            continue

        def visit(node, fname):
            # Each call is attributed to its innermost enclosing function.
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fname = node.name
            if isinstance(node, ast.Call):
                f = node.func
                hit = (isinstance(f, ast.Name) and f.id in names) or (
                    isinstance(f, ast.Attribute)
                    and f.attr in ("run", "build_context")
                    and isinstance(f.value, ast.Name)
                    and f.value.id in mods)
                if hit:
                    callee = f.id if isinstance(f, ast.Name) else f.attr
                    calls.append((rel, fname, callee))
                    ok = any(k.arg == "restraint_dictionaries"
                             for k in node.keywords)
                    if not ok and not (
                            (rel, "*") in EXEMPT or (rel, fname) in EXEMPT
                            or (rel, f"{fname}:{callee}") in EXEMPT):
                        missing.append(f"{rel}:{node.lineno} in {fname}()")
            for child in ast.iter_child_nodes(node):
                visit(child, fname)
        visit(tree, "<module>")
    assert len(calls) >= 8, f"the walk found too few calls to judge: {calls}"
    assert not missing, ("calls to the check runner that pass no "
                         "restraint_dictionaries: " + "; ".join(missing))


# ------------------------------------------------------------- the loop

def _sha12(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()[:12]


def _brief(model):
    def node(v):
        return {"status": "MEASURED", "value": v, "measured_by": "a test"}
    return {
        "model": {"path": str(model), "sha256_12": _sha12(model),
                  "n_atoms": 0, "spacegroup": "P 1", "chains": ["A", "B"]},
        "independent_quality": {"clashscore": node(3.0),
                                "rotamer_outlier_percent": node(1.0)},
        "global_fit": {"recalculated": {
            "r_free": node(0.30), "r_work": node(0.25),
            "map_coefficients": node("RECOMPUTED.mtz")}},
        "disordered_regions": {"do_not_fit": []},
        "n_not_measured": 0,
    }


def _stub_call(*, model, out_dir, residue_index=0, **kw):
    """An operation that writes a real model with one protein atom moved,
    so the ligand is untouched and the cycle has something to judge. Each
    cycle moves a different residue, because moving the same one twice is
    the driver's oscillation stop."""
    st = gemmi.read_structure(str(model))
    for ch in st[0]:
        if ch.name == "A":
            a = ch[int(residue_index)][0]
            a.pos = gemmi.Position(a.pos.x + 0.3, a.pos.y, a.pos.z)
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "moved.cif"
    st.make_mmcif_document().write_file(str(dest))
    return {"output": str(dest), "atoms_moved": 1}


def _drive(tmp_path, monkeypatch, dict_txt, decisions, name):
    from depverdict.orchestrate import driver
    # Inputs and the run directory are siblings: the driver refuses an
    # output directory that holds, or is held by, an input's directory.
    base = tmp_path / name
    inputs = base / "inputs"
    inputs.mkdir(parents=True)
    mp = write(inputs, "model.cif", model_text())
    dp = write(inputs, "restraints.cif", dict_txt)
    resolved = {
        "operation_id": "stub.op",
        "record": {"asserts": "a stub asserts nothing about a structure.",
                   "claim": "conformation",
                   "cannot": ["mean anything outside a test"],
                   "independently_tested": "unvalidated"},
        "call": {"module": "tests.stub", "function": "_stub_call",
                 "sub_operation": None, "required": ["model", "out_dir"],
                 "optional": {}},
        "callable": _stub_call,
    }
    monkeypatch.setattr(driver, "resolve", lambda oid: resolved)

    def fake_state_of(model, **kw):
        return _brief(model)
    monkeypatch.setattr(driver, "state_of", fake_state_of)
    # The stand-in briefs name map coefficients no refinement wrote: the
    # paired interval stands in for them as the driver suites' does.
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "test_orchestrate_driver",
        pathlib.Path(__file__).resolve().parent / "test_orchestrate_driver.py")
    _h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_h)
    _h.stand_in_interval(monkeypatch)
    seq = [dict(d) for d in decisions]

    def choose(state, history):
        return seq.pop(0) if seq else None
    out = driver.run(str(mp), choose, str(base / "run"),
                     reflections="data.mtz", secondary=False,
                     r_free_interval=0.0030, libin=str(dp),
                     phase_gate=False)
    rows = [json.loads(x) for x in pathlib.Path(
        out["decision_log"]).read_text().splitlines() if x.strip()]
    rows_stop = (out.get("stop_reason"), out.get("stop_detail"))
    return rows, dp, rows_stop


def _decision(**kw):
    d = {"operation_id": "stub.op", "chosen_by": "a test",
         "because": "a ligand route has to be reachable to be wired"}
    d.update(kw)
    return d


def test_every_ligand_route_of_the_loop_carries_the_comparison(
        tmp_path, monkeypatch):
    """Three cycles: a decision on the ligand residue, a decision on the
    `component_identity` route, and a decision on the protein. The two
    ligand-route rows carry the comparison, read with the run's own
    dictionary; the protein row does not."""
    decisions = [_decision(where="B/2", kwargs={"residue_index": 0}),
                 _decision(where="B/2", route="component_identity",
                           kwargs={"residue_index": 1}),
                 _decision(where="A/1", kwargs={"residue_index": 2})]
    rows, dp, why = _drive(tmp_path, monkeypatch, acetate_dictionary(),
                           decisions, "good")
    assert len(rows) == 3, ([r.get("outcome") for r in rows], why)
    for r in rows[:2]:
        chem = r.get("dictionary_chemistry")
        assert chem, sorted(r)
        assert chem["gates_the_cycle"] is False
        assert chem["restraint_dictionary"] == str(dp)
        assert chem["this_row"]["ligand_route"] is True
        assert chem["severities"] == ["INFO"], chem
    assert "dictionary_chemistry" not in rows[2], sorted(rows[2])


def test_the_loop_comparison_gates_nothing(tmp_path, monkeypatch):
    """The same ligand-route cycle with a dictionary whose bond order is
    wrong: the row carries a WARNING and the cycle's outcome is exactly
    the outcome under the correct dictionary."""
    dec = [_decision(where="B/2")]
    good, _, _ = _drive(tmp_path, monkeypatch, acetate_dictionary(), dec,
                        "good")
    bad, _, _ = _drive(tmp_path, monkeypatch,
                       acetate_dictionary(c2_o1="single"), dec, "bad")
    assert bad[0]["dictionary_chemistry"]["severities"] == ["WARNING"], \
        bad[0]["dictionary_chemistry"]
    assert "BLOCKER" not in bad[0]["dictionary_chemistry"]["severities"]
    for k in ("outcome", "kept", "rolled_back"):
        assert bad[0][k] == good[0][k], (k, bad[0][k], good[0][k])
