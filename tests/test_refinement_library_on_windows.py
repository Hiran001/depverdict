# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The monomer library refinement reads is located and verified on Windows,
and `--doctor` reports refinement only where that library can be used.

Every REFMAC process reads the aligned library
(`refine.restraint_library.aligned_library`), built from CCP4's monomer
library and CCP4's own geostd copy. What each arm establishes, on any
platform, because Windows paths are exercised through `ntpath` and a CCP4
tree laid out as a Windows installation is built in a temporary directory:

  * **geostd is found in a Windows layout.** CCP4's Python keeps
    site-packages under `Lib/` on Windows, not `lib/python3.X/`. A tree with
    geostd only there is located, and so is one found only through the
    site-packages CCP4's own Python reports.
  * **The built directory's checks hold with Windows separators.** The
    rebuilt files are compared by a name written with "/", and a link
    target is compared after removing Windows' extended-length prefix and
    folding case, through pure functions given `ntpath`.
  * **A link the platform refuses is a named refusal.** Where a symbolic
    link cannot be created (Windows without Developer Mode or administrator
    rights), the build raises `LibraryUnavailable`, which every refinement
    already reports, rather than an operating-system error.
  * **`--doctor` reports refinement only where the library can be used.**
    With refmac5 present and the suite enterable, a library that cannot be
    built or verified makes both refinement capabilities unavailable, with
    the reason; a usable one leaves them available.
"""
from __future__ import annotations

import ntpath
import pathlib
import pathlib as _p
import sys

import pytest

_HERE = _p.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from depverdict.refine import restraint_library as RL  # noqa: E402

AMINO = RL.AMINO_ACIDS


def _ccp4_tree(root: pathlib.Path, geostd_under: str | None) -> pathlib.Path:
    """A CCP4 root holding a monomer library and, where `geostd_under` is
    given, a geostd copy at that relative directory. Each of the 20 amino
    acid files exists in both, so the sources can be keyed."""
    mon = root / "lib" / "data" / "monomers"
    for code in AMINO:
        d = mon / code[0].lower()
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{code}.cif").write_text(f"data_comp_{code}\n")
    (mon / "list").mkdir(exist_ok=True)
    if geostd_under:
        geo = root / geostd_under
        for code in AMINO:
            d = geo / code[0].lower()
            d.mkdir(parents=True, exist_ok=True)
            (d / f"data_{code}.cif").write_text(f"data_comp_{code}\n")
    (root / "bin").mkdir(parents=True, exist_ok=True)
    return root


# --------------------------------------------- geostd in a Windows layout

def test_geostd_is_found_under_the_windows_site_packages(tmp_path,
                                                         monkeypatch):
    root = _ccp4_tree(tmp_path / "CCP4-9",
                      "Lib/site-packages/chem_data/geostd")
    monkeypatch.setattr(RL.ccp4, "root", lambda: root)
    src = RL.sources()
    assert src["geostd"] == root / "Lib" / "site-packages" / "chem_data" \
        / "geostd", src


def test_geostd_is_found_under_ccp4s_own_windows_python(tmp_path,
                                                        monkeypatch):
    """CCP4 9 on Windows keeps its Python, and so geostd, under
    `Python39/`, beside `bin/`. Its Python is not asked: the copy is found
    on disk, by the library refinement reads and by the provenance report."""
    under = "Python39/Lib/site-packages/chem_data/geostd"
    root = _ccp4_tree(tmp_path / "CCP4-9", under)
    monkeypatch.setattr(RL.ccp4, "root", lambda: root)

    def not_asked(argv, **k):
        raise AssertionError(f"CCP4's Python was asked: {argv}")
    monkeypatch.setattr(RL.ccp4, "run", not_asked)
    assert RL.sources()["geostd"] == root / under
    from depverdict.geometry import geostd as G
    assert any(root / under in root.glob(s) for s in G._SUFFIXES)


def test_ccp4s_python_is_asked_by_its_full_windows_name(tmp_path,
                                                        monkeypatch):
    root = _ccp4_tree(tmp_path / "CCP4-9", None)
    (root / "bin" / "ccp4-python.bat").write_text("@echo off\n")
    monkeypatch.setattr(RL.ccp4, "root", lambda: root)
    asked = []

    class P:
        returncode, stdout, stderr = 1, "", ""

    def run(argv, **k):
        asked.append(argv[0])
        return P(), "direct"
    monkeypatch.setattr(RL.ccp4, "run", run)
    with pytest.raises(RL.LibraryUnavailable):
        RL.sources()
    assert asked == [str(root / "bin" / "ccp4-python.bat")]


def test_the_converter_is_started_by_the_path_it_was_found_at(
        tmp_path, monkeypatch):
    """`pdb_extract` inside a Windows installation is a `.bat` or `.exe`
    that its bare name does not start."""
    from depverdict import ccp4 as C
    from depverdict import convert
    found = tmp_path / "bin" / "pdb_extract.bat"
    monkeypatch.setattr(C, "find_program", lambda name, under=None: found)
    asked = []

    def run(argv, **k):
        asked.append(argv[0])
        raise C.Ccp4NotEnterable("stand-in")
    monkeypatch.setattr(C, "run", run)
    model = tmp_path / "m.pdb"
    model.write_text("CRYST1   50.000   50.000   50.000  90.00  90.00  90.00"
                     " P 1           1\nATOM      1  CA  ALA A   1      "
                     " 0.000   0.000   0.000  1.00 20.00           C  \nEND\n")
    with pytest.raises(C.Ccp4NotEnterable):
        convert.to_mmcif(str(model), out_dir=str(tmp_path / "o"))
    assert asked == [str(found)]


@pytest.mark.parametrize("sep, root", [
    (";", pathlib.PureWindowsPath(r"C:\\Program Files\\CCP4-9")),
    (":", pathlib.PurePosixPath("/opt/ccp4-9"))])
def test_ccp4s_bin_is_added_to_path_with_the_platforms_separator(
        monkeypatch, sep, root):
    """Started directly, a program receives CCP4's `bin` as a directory of
    its own in front of the user's PATH. Each separator is tried with the
    path form of its own platform, because a Windows path holds a ":"."""
    from depverdict import ccp4 as C
    seen = {}

    def run(argv, env=None, **k):
        seen.clear()
        seen.update(env)
        return None
    monkeypatch.setattr(C.os, "pathsep", sep)
    monkeypatch.setattr(C, "already_sourced", lambda: True)
    monkeypatch.setattr(C, "root", lambda: root)
    monkeypatch.setattr(C, "setup_script", lambda: None)
    monkeypatch.setattr(C.process_tree, "run", run)
    C._run_in(["prog"], None, 5, None, {"PATH": f"one{sep}two"}, None)
    assert seen["PATH"].split(sep) == [str(root / "bin"), "one", "two"]
    C._run_in(["prog"], None, 5, None, {}, None)
    assert seen["PATH"] == str(root / "bin")


def test_geostd_is_found_where_ccp4s_python_says(tmp_path, monkeypatch):
    root = _ccp4_tree(tmp_path / "CCP4-9", None)
    elsewhere = tmp_path / "python" / "site-packages"
    for code in AMINO:
        d = elsewhere / "chem_data" / "geostd" / code[0].lower()
        d.mkdir(parents=True, exist_ok=True)
        (d / f"data_{code}.cif").write_text(f"data_comp_{code}\n")
    monkeypatch.setattr(RL.ccp4, "root", lambda: root)

    class P:
        returncode, stdout, stderr = 0, str(elsewhere) + "\n", ""
    monkeypatch.setattr(RL.ccp4, "run", lambda argv, **k: (P(), "direct"))
    assert RL.sources()["geostd"] == elsewhere / "chem_data" / "geostd"


def test_no_geostd_anywhere_is_a_named_refusal(tmp_path, monkeypatch):
    root = _ccp4_tree(tmp_path / "CCP4-9", None)
    monkeypatch.setattr(RL.ccp4, "root", lambda: root)

    class P:
        returncode, stdout, stderr = 1, "", "no such program"
    monkeypatch.setattr(RL.ccp4, "run", lambda argv, **k: (P(), "direct"))
    with pytest.raises(RL.LibraryUnavailable) as e:
        RL.sources()
    assert "geostd" in str(e.value)


def test_the_linux_layout_is_still_preferred(tmp_path, monkeypatch):
    """A tree carrying both layouts resolves to the Linux one, as before."""
    root = _ccp4_tree(tmp_path / "ccp4",
                      "lib/python3.9/site-packages/chem_data/geostd")
    _ccp4_tree(root, "Lib/site-packages/chem_data/geostd")
    monkeypatch.setattr(RL.ccp4, "root", lambda: root)
    assert "python3.9" in str(RL.sources()["geostd"])


# ------------------------------------------- Windows separators in verify

def test_a_rebuilt_file_name_is_compared_with_forward_slashes():
    top = r"C:\Users\u\.cache\depverdict\monomer_library\0123"
    got = RL._relative_key(top + r"\a\ALA.cif", top, ntpath)
    assert got == "a/ALA.cif", got
    # What the check compared before: the platform's own separator, which
    # never equals the expected name on Windows.
    raw = str(_p.PureWindowsPath(top + r"\a\ALA.cif").relative_to(top))
    assert raw == "a\\ALA.cif" and raw != got


def test_a_link_target_is_compared_as_windows_stores_it():
    want = r"C:\Program Files\CCP4-9\lib\data\monomers\b"
    assert RL._link_target_is(r"\\?" + "\\" + want, want, ntpath)
    assert RL._link_target_is(want.lower(), want, ntpath)
    assert RL._link_target_is(want.replace("\\", "/"), want, ntpath)
    share = r"\\server\ccp4\lib\data\monomers\b"
    assert RL._link_target_is(r"\\?\UNC\server\ccp4\lib\data\monomers\b",
                              share, ntpath)
    assert not RL._link_target_is(want + "x", want, ntpath)
    assert not RL._link_target_is(r"D:\other\b", want, ntpath)


def test_the_posix_comparisons_are_unchanged():
    import posixpath
    assert RL._relative_key("/c/lib/a/ALA.cif", "/c/lib", posixpath) \
        == "a/ALA.cif"
    assert RL._link_target_is("/opt/ccp4/lib/data/monomers/b",
                              "/opt/ccp4/lib/data/monomers/b", posixpath)
    # Case is significant on POSIX.
    assert not RL._link_target_is("/opt/CCP4/lib/data/monomers/b",
                                  "/opt/ccp4/lib/data/monomers/b", posixpath)


# --------------------------------------------- a link the platform refuses

def test_a_refused_link_is_a_named_refusal(tmp_path, monkeypatch):
    root = _ccp4_tree(tmp_path / "CCP4-9",
                      "Lib/site-packages/chem_data/geostd")
    monkeypatch.setattr(RL.ccp4, "root", lambda: root)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    def refuse(self, target, target_is_directory=False):
        raise OSError(1314, "A required privilege is not held by the client")
    monkeypatch.setattr(pathlib.Path, "symlink_to", refuse)
    with pytest.raises(RL.LibraryUnavailable) as e:
        RL.aligned_library()
    assert "Developer Mode" in str(e.value), e.value
    assert not list((tmp_path / "cache").rglob(RL.BUILT))


# ---------------------------------------------------------------- doctor

def _doctor_with(monkeypatch, library_raises: Exception | None):
    from depverdict import setup_cmd as S
    monkeypatch.setattr(S, "_find_ccp4", lambda: pathlib.Path("/ccp4/bin"))
    monkeypatch.setattr(S.shutil, "which", lambda prog: "/ccp4/bin/" + prog)
    monkeypatch.setattr(S, "_ccp4_env", lambda: {
        "can_run_ccp4_programs": True})
    monkeypatch.setattr(S, "_program_version", lambda *a, **k: None)
    monkeypatch.setattr(S, "_has_module", lambda m: True)
    monkeypatch.setattr(S, "_module_version", lambda m: None)
    monkeypatch.setattr(S, "_reference_chemistry", lambda: {})
    monkeypatch.setattr(S, "_phenix_environment",
                        lambda: {"usable": False, "why": "a test"})

    def lib():
        if library_raises is not None:
            raise library_raises
        return {"directory": "/cache/lib", "clibd_mon": "/cache/lib/",
                "built_from": {}}
    monkeypatch.setattr(RL, "aligned_library", lib)
    return S.doctor_data()


@pytest.mark.parametrize("cap", ["re-refine after a change",
                                 "refine a ligand covalently linked to the "
                                 "protein"])
def test_doctor_does_not_advertise_refinement_without_the_library(
        monkeypatch, cap):
    d = _doctor_with(monkeypatch, RL.LibraryUnavailable(
        "CCP4's copy of the geostd restraint library was not found"))
    c = d["capabilities"][cap]
    assert c["missing"] == [] and c["unreachable"] is False, c
    assert c["available"] is False, c
    assert "geostd" in str(c.get("aligned_library_unusable")), c
    assert d["can_act_on_recommendations"] is False


def test_doctor_advertises_refinement_with_a_usable_library(monkeypatch):
    d = _doctor_with(monkeypatch, None)
    assert d["capabilities"]["re-refine after a change"]["available"] is True
    assert d["aligned_monomer_library"]["usable"] is True
