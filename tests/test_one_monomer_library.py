# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""One monomer library serves the package: the one the refinement program reads.

Three readers ask which monomer library to use: the geometry checks
(`geometry.library.chosen`), the ligand layer's restraint coverage
(`ligand.ccd.find_monomer_library`) and component identification
(`ligand.identify._library_roots`). They give one answer, and the rule is
the library REFMAC reads when this package runs it. REFMAC reads
`CLIBD_MON`; `depverdict.ccp4.run` either passes the environment through,
where the suite's environment is already set, or sources the suite's setup
script first, which sets `CLIBD_MON` itself.

The fixture holds three libraries that each of the other rules would pick:
one named by `CLIBD_MON` in the environment (the first-candidate rule),
one under a search root that defines the most components (the
component-count rule), and one the installation's setup script names
(what REFMAC reads when the script is sourced). Each defines ALA with an
atom name of its own, so an identification read from a library says
which library it read.

The controls:

  With the setup script to be sourced, all three readers answer the
  script's library, the record names the rule, and identification reads
  that library's ALA.

  With the suite's environment already set, REFMAC reads `CLIBD_MON` as
  it stands, and all three readers answer that library, although a
  larger one is installed; `describe()` names the larger one as unused.

On nothing: with no CCP4 installation and no `CLIBD_MON`, what REFMAC
reads is not established, the largest candidate is taken, and the rule
says why.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

from depverdict import ccp4
from depverdict.geometry import library
from depverdict.ligand import ccd, identify


def _library(root: pathlib.Path, marker: str, codes) -> pathlib.Path:
    for code in codes:
        d = root / code[0].lower()
        d.mkdir(parents=True, exist_ok=True)
        atoms = ["N", "CA", "C", "O"] + ([marker] if code == "ALA" else [])
        element = {"N": "N", "O": "O"}
        rows = "".join(f"{code} {a} {element.get(a, 'C')}\n" for a in atoms)
        (d / f"{code}.cif").write_text(
            f"data_comp_{code}\nloop_\n_chem_comp_atom.comp_id\n"
            f"_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n"
            + rows)
    return root


@pytest.fixture
def three(tmp_path, monkeypatch):
    env = _library(tmp_path / "env_monomers", "QENV", ("ALA", "GLY"))
    refmac = _library(tmp_path / "refmac_monomers", "QREF",
                      ("ALA", "GLY", "SER"))
    install = tmp_path / "big_install"
    big = _library(install / "lib" / "data" / "monomers", "QBIG",
                   ("ALA", "GLY", "SER", "THR"))
    suite = tmp_path / "ccp4"
    (suite / "bin").mkdir(parents=True)
    (suite / "bin" / "ccp4.setup-sh").write_text(
        f"export CCP4={suite}\nexport CINCL={suite}/include\n"
        f"export CLIBD_MON={refmac}/\n")
    monkeypatch.setattr(ccp4, "root", lambda: suite)
    monkeypatch.setattr(library, "_ROOTS", (str(install),))
    monkeypatch.setattr(library, "_ENV", ("CLIBD_MON",))
    monkeypatch.setenv("CLIBD_MON", str(env))
    for k in ("CCP4", "CINCL"):
        monkeypatch.delenv(k, raising=False)
    return {"env": env, "refmac": refmac, "big": big, "suite": suite}


def _three_answers():
    roots = identify._library_roots()
    return (pathlib.Path(library.chosen()["path"]).resolve(),
            (ccd.find_monomer_library() or pathlib.Path("/none")).resolve(),
            roots[0][1].resolve() if roots else None)


@pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="sources a POSIX setup script with bash; native Windows CCP4 is "
           "entered through a batch file, which depverdict.ccp4.run declines "
           "(Ccp4NotEnterable), so this configuration does not occur there")
def test_every_reader_takes_the_library_the_sourced_script_names(three):
    got = _three_answers()
    assert got == (three["refmac"].resolve(),) * 3, got
    c = library.chosen()
    assert c["source"] == library.REFINEMENT_SOURCE, c["source"]
    assert "the refinement program reads" in c["rule"], c["rule"]
    assert c["refinement_program_reads"]["how"].startswith(
        "CLIBD_MON after sourcing"), c["refinement_program_reads"]
    assert "QREF" in identify.library_atoms("ALA")
    d = library.describe()
    assert d["path"] == c["path"] and d["rule"] == c["rule"]
    assert "present and unused" in d.get("warning", ""), d


def test_with_the_suite_environment_set_refmac_reads_clibd_mon(three,
                                                               monkeypatch):
    monkeypatch.setenv("CCP4", str(three["suite"]))
    monkeypatch.setenv("CINCL", str(three["suite"] / "include"))
    got = _three_answers()
    assert got == (three["env"].resolve(),) * 3, got
    assert "QENV" in identify.library_atoms("ALA")
    c = library.chosen()
    assert c["refinement_program_reads"]["how"].startswith(
        "CLIBD_MON in the environment"), c


def test_where_refmac_s_library_is_not_established_the_rule_says_so(
        three, monkeypatch):
    monkeypatch.setattr(ccp4, "root", lambda: None)
    monkeypatch.delenv("CLIBD_MON", raising=False)
    c = library.chosen()
    assert pathlib.Path(c["path"]).resolve() == three["big"].resolve(), c
    assert "was not established" in c["rule"], c["rule"]
    assert _three_answers() == (three["big"].resolve(),) * 3
