# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The monomer library REFMAC refines against: CCP4's own, with the 20
standard amino acids aligned to the restraint targets the wwPDB
validation report judges by.

Why. The wwPDB report scores bonds and angles of the standard amino acids
against Engh and Huber 2001 (the `geostd` library), with the
conformation-dependent library for the backbone. CCP4's monomer library
carries different side-chain targets for some of them (ASP CA-CB-CG
115.44 against 112.6 degrees, THR CA-CB-OG1 105.25 against 109.6) and
looser standard deviations for others (PHE CA-CB-CG 2.05 against 1.0),
and it splits the arginine guanidinium plane in two. A refinement
restrained to that library moves side chains onto targets the report
then lists as outliers.

What is built. A directory REFMAC reads as `CLIBD_MON`: every entry of
CCP4's `$CCP4/lib/data/monomers` linked unchanged, except the 20 amino
acid files, which are rewritten by one rule from CCP4's own file and
CCP4's own copy of geostd (`chem_data/geostd`):

  side-chain rows   a heavy-atom bond or angle with an atom outside N, CA,
                    C, O, OXT and CB: target from geostd, standard
                    deviation the smaller of CCP4's and geostd's
  backbone and CB   target unchanged (the report judges these with the
                    conformation-dependent library); standard deviation
                    the smaller of the two
  arginine          the two planes (CD NE CZ HE) and (NE CZ NH1 NH2) are
                    replaced by one plane of CD NE CZ NH1 NH2 HE at
                    `ARG_PLANE_ESD_A`, because the report's test is the
                    unweighted rms of those five heavy atoms

Hydrogen rows, torsions, chiral centres, every other plane, the peptide
links and every other component are CCP4's, unchanged. No row is held
more loosely than in CCP4's library.

Why a directory and not a LIBIN. Supplying the standard residues as a
user dictionary changes REFMAC's non-bonded treatment of them by itself:
CCP4's own 20 files, unchanged, supplied as LIBIN raised the clashscore in
70 of 96 recorded refinement cycles, while the same 20 files in a library
directory reproduced the refinement exactly in 82 of 96.

The directory is built once per set of inputs, in the package's cache
directory, keyed by a digest of every source file it reads and of this
module's rule version, and checked on every use: the 20 files must read
back with the aligned values (`POSTCONDITIONS`) and every other entry must
link to CCP4's own. Nothing in the CCP4 installation is changed.

ON NOTHING. Where CCP4, its monomer library or its geostd copy cannot be
found, or a file cannot be read or rewritten, `aligned_library` raises
`LibraryUnavailable` naming what is missing. Nothing falls back to the
unaligned library silently.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import tempfile

import gemmi

from .. import ccp4

#: Bumped whenever the rule below changes, so a cached directory built by
#: an earlier rule is not reused.
RULE_VERSION = "1"

AMINO_ACIDS = ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY",
               "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
               "THR", "TRP", "TYR", "VAL")

#: Rows on these atoms only keep CCP4's target.
BACKBONE_AND_CB = frozenset({"N", "CA", "C", "O", "OXT", "CB"})

#: The standard deviation of every atom of the one arginine plane.
ARG_PLANE_ESD_A = 0.020
ARG_PLANE_ATOMS = ("CD", "NE", "CZ", "NH1", "NH2", "HE")

#: Rows the built directory must read back with, as (code, atoms,
#: attribute, value). The first two are the targets that moved most; the
#: third is a standard deviation that tightened.
POSTCONDITIONS = (
    ("ASP", ("CA", "CB", "CG"), "value", 112.6),
    ("THR", ("CA", "CB", "OG1"), "value", 109.6),
    ("PHE", ("CA", "CB", "CG"), "esd", 1.0),
)

#: The name of the record written beside the built files.
BUILT = "ALIGNED_LIBRARY.json"


class LibraryUnavailable(RuntimeError):
    """The aligned library could not be built or verified."""
    #: The aligned library cannot be built from the installed CCP4
    #: (`depverdict.refusal`).
    scope = "ENVIRONMENT"


def _cache_dir() -> pathlib.Path:
    base = (os.environ.get("XDG_CACHE_HOME")
            or str(pathlib.Path.home() / ".cache"))
    return pathlib.Path(base) / "depverdict" / "monomer_library"


#: Where CCP4's own Python keeps geostd, relative to the CCP4 root, in the
#: order they are tried. Linux and macOS installations keep site-packages
#: under `lib/python3.X/`. A Windows installation of CCP4 9 keeps its
#: Python in a directory of its own, `Python39/`, with site-packages under
#: `Python39/Lib/` (CCP4's own `ccp4i2.bat` and `ccp4-python` name both);
#: `Lib/` directly under the root is Python's layout on that platform and
#: is tried after it. The first layout that yields a copy
#: holding `a/data_ALA.cif` is used, and within it the last in sorted
#: order. Where none does, CCP4's Python is asked where its site-packages
#: is (`_geostd_from_ccp4_python`).
GEOSTD_LAYOUTS = ("lib/python3*/site-packages/chem_data/geostd",
                  "Python3*/Lib/site-packages/chem_data/geostd",
                  "Lib/site-packages/chem_data/geostd",
                  "lib/site-packages/chem_data/geostd")


def find_ccp4_python() -> str:
    """CCP4's own Python: its full path where it is found in the
    installation, and otherwise its bare name. On Windows the program is
    `ccp4-python.bat`, which the bare name does not start."""
    return str(ccp4.find_program("ccp4-python") or "ccp4-python")


def _geostd_from_ccp4_python() -> list:
    """geostd under the site-packages CCP4's own Python reports, or [].

    Asked only where no layout in `GEOSTD_LAYOUTS` holds a copy, so an
    installation laid out differently is still found by the interpreter
    that installed it (`find_ccp4_python`).
    """
    exe = find_ccp4_python()
    try:
        proc, _how = ccp4.run(
            [exe, "-c",
             "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            timeout=120)
    except Exception:                                         # noqa: BLE001
        return []
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines()
             if ln.strip()]
    if proc.returncode != 0 or not lines:
        return []
    g = pathlib.Path(lines[-1]) / "chem_data" / "geostd"
    return [g] if (g / "a" / "data_ALA.cif").is_file() else []


def sources() -> dict:
    """CCP4's monomer library and its geostd copy, located on disk."""
    root = ccp4.root()
    if root is None:
        raise LibraryUnavailable(
            "CCP4 could not be located, so its monomer library is not "
            "available and no aligned library can be built")
    mon = root / "lib" / "data" / "monomers"
    if not (mon / "a" / "ALA.cif").is_file():
        raise LibraryUnavailable(
            f"CCP4's monomer library was not found at {mon} (no a/ALA.cif)")
    geo = []
    for layout in GEOSTD_LAYOUTS:
        geo = [g for g in sorted(root.glob(layout))
               if (g / "a" / "data_ALA.cif").is_file()]
        if geo:
            break
    if not geo:
        geo = _geostd_from_ccp4_python()
    if not geo:
        raise LibraryUnavailable(
            f"CCP4's copy of the geostd restraint library (searched "
            f"{', '.join(GEOSTD_LAYOUTS)} under {root}, and the "
            f"site-packages CCP4's Python reports) was not found, so the "
            f"Engh and Huber targets the report uses are not available to "
            f"align the amino acids to")
    return {"ccp4": root, "monomers": mon, "geostd": geo[-1]}


def _files(src: dict) -> list:
    out = []
    for code in AMINO_ACIDS:
        out.append(src["monomers"] / code[0].lower() / f"{code}.cif")
        out.append(src["geostd"] / code[0].lower() / f"data_{code}.cif")
    return out


def _key(src: dict) -> str:
    h = hashlib.sha256(("rule " + RULE_VERSION + "\n").encode())
    for p in _files(src):
        if not p.is_file():
            raise LibraryUnavailable(f"{p} is not on disk")
        h.update(str(p).encode() + b"\n")
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode() + b"\n")
    return h.hexdigest()


def _geostd(path: pathlib.Path, code: str) -> tuple:
    doc = gemmi.cif.read(str(path))
    block = doc.find_block("comp_" + code)
    if block is None:
        raise LibraryUnavailable(f"{path} carries no comp_{code} block")
    cc = gemmi.make_chemcomp_from_block(block)
    heavy = {a.id for a in cc.atoms if not a.is_hydrogen()}
    bonds = {frozenset((x.id1.atom, x.id2.atom)): (x.value, x.esd)
             for x in cc.rt.bonds if {x.id1.atom, x.id2.atom} <= heavy}
    angles = {(x.id1.atom, x.id2.atom, x.id3.atom): (x.value, x.esd)
              for x in cc.rt.angles
              if {x.id1.atom, x.id2.atom, x.id3.atom} <= heavy}
    angles.update({(k[2], k[1], k[0]): v for k, v in list(angles.items())})
    return bonds, angles


def _rewrite(ccp4_file: pathlib.Path, geo_file: pathlib.Path,
             code: str) -> tuple:
    """One amino acid's file under the rule, and what changed."""
    doc = gemmi.cif.read(str(ccp4_file))
    blk = doc.find_block("comp_" + code)
    if blk is None:
        raise LibraryUnavailable(f"{ccp4_file} carries no comp_{code} block")
    gb, ga = _geostd(geo_file, code)
    nb = na = 0
    bt = blk.find("_chem_comp_bond.", [
        "atom_id_1", "atom_id_2", "value_dist_nucleus",
        "value_dist_nucleus_esd", "value_dist", "value_dist_esd"])
    for row in bt:
        k = frozenset((row[0], row[1]))
        if k in gb:
            v, e = gb[k]
            e = min(e, float(row[5]))
            if not set(k) <= BACKBONE_AND_CB:
                row[2] = row[4] = "%.3f" % v
            row[3] = row[5] = "%.4f" % e
            nb += 1
    at = blk.find("_chem_comp_angle.", [
        "atom_id_1", "atom_id_2", "atom_id_3", "value_angle",
        "value_angle_esd"])
    for row in at:
        k = (row[0], row[1], row[2])
        if k in ga:
            v, e = ga[k]
            e = min(e, float(row[4]))
            if not set(k) <= BACKBONE_AND_CB:
                row[3] = "%.3f" % v
            row[4] = "%.2f" % e
            na += 1
    if nb != len(gb):
        raise LibraryUnavailable(
            f"{code}: {nb} of geostd's {len(gb)} heavy-atom bonds were "
            f"found in CCP4's file, so the two libraries do not describe "
            f"the same atoms")
    planes = None
    if code == "ARG":
        tab = blk.find("_chem_comp_plane_atom.",
                       ["comp_id", "plane_id", "atom_id", "dist_esd"])
        rows = [[r[0], r[1], r[2], r[3]] for r in tab]
        # The guanidinium is described by the two planes holding NE.
        split = sorted({r[1] for r in rows if r[2] == "NE"})
        if len(split) != 2:
            raise LibraryUnavailable(
                f"ARG: expected the guanidinium described by two planes in "
                f"CCP4's file and found {split}")
        keep = [r for r in rows if r[1] not in split]
        name = split[0]
        keep += [["ARG", name, a, "%.3f" % ARG_PLANE_ESD_A]
                 for a in ARG_PLANE_ATOMS]
        loop = blk.init_mmcif_loop(
            "_chem_comp_plane_atom.",
            ["comp_id", "plane_id", "atom_id", "dist_esd"])
        for r in keep:
            loop.add_row(r)
        planes = {"replaced": split, "with": name,
                  "atoms": list(ARG_PLANE_ATOMS), "esd_A": ARG_PLANE_ESD_A}
    return doc.as_string(), {"bonds": nb, "angles": na, "arg_plane": planes}


def _angle_row(cc, atoms):
    for x in cc.rt.angles:
        if ((x.id1.atom, x.id2.atom, x.id3.atom) == atoms
                or (x.id3.atom, x.id2.atom, x.id1.atom) == atoms):
            return x
    return None


def _relative_key(path, top, pathmod=os.path) -> str:
    """`path` relative to `top`, written with "/" whatever separator the
    platform uses, so `a\\ALA.cif` on Windows and `a/ALA.cif` elsewhere
    compare equal to the same expected name. `pathmod` is `os.path` here;
    a test passes `ntpath` to exercise Windows paths on any platform."""
    return pathmod.relpath(str(path), str(top)).replace(pathmod.sep, "/")


def _link_target_is(target, expected, pathmod=os.path) -> bool:
    """Whether a link's stored `target` names `expected`.

    Windows can store a link target in its extended-length form, prefixed
    `\\\\?\\` (or `\\\\?\\UNC\\` for a network share); the prefix is removed.
    Both sides are then normalized for separators and, where the platform
    folds it, for case. `pathmod` is as in `_relative_key`.
    """
    def norm(p) -> str:
        p = str(p)
        if p.startswith("\\\\?\\UNC\\"):
            p = "\\\\" + p[8:]
        elif p.startswith("\\\\?\\"):
            p = p[4:]
        return pathmod.normcase(pathmod.normpath(p))
    return norm(target) == norm(expected)


def verify(directory: pathlib.Path, src: dict) -> list:
    """What is wrong with a built directory; an empty list when nothing."""
    bad = []
    for code, atoms, attr, want in POSTCONDITIONS:
        p = directory / code[0].lower() / f"{code}.cif"
        try:
            cc = gemmi.make_chemcomp_from_block(
                gemmi.cif.read(str(p)).find_block("comp_" + code))
        except Exception as exc:                              # noqa: BLE001
            bad.append(f"{p} could not be read ({type(exc).__name__})")
            continue
        row = _angle_row(cc, atoms)
        got = None if row is None else getattr(row, attr)
        if got is None or abs(got - want) > 1e-6:
            bad.append(f"{code} {'-'.join(atoms)} {attr} reads {got}, "
                       f"expected {want}")
    # Walked without following linked directories, so only the files the
    # build wrote are seen, whatever the Python version's rglob does.
    # Each name is written with "/" (`_relative_key`), so the comparison
    # with the expected names holds on a platform whose separator is "\".
    real = []
    for top, _dirs, files in os.walk(directory, followlinks=False):
        for f in files:
            q = pathlib.Path(top) / f
            if f.endswith(".cif") and not q.is_symlink():
                real.append(_relative_key(q, directory))
    real.sort()
    want_real = sorted(f"{c[0].lower()}/{c}.cif" for c in AMINO_ACIDS)
    if real != want_real:
        bad.append(f"the directory holds {len(real)} rewritten file(s) "
                   f"where {len(want_real)} were expected")
    for e in directory.iterdir():
        if e.is_symlink():
            if not _link_target_is(os.readlink(e), src["monomers"] / e.name):
                bad.append(f"{e.name} does not link to CCP4's own entry")
    return bad


def aligned_library() -> dict:
    """The aligned library directory, built if needed, verified always.

    Returns `{"directory": ..., "clibd_mon": directory + "/", "key": ...,
    "built_from": {...}, "changed": {...}}`. Raises `LibraryUnavailable`.
    """
    src = sources()
    key = _key(src)
    dest = _cache_dir() / key[:20]
    record_path = dest / BUILT
    if not record_path.is_file():
        _cache_dir().mkdir(parents=True, exist_ok=True)
        tmp = pathlib.Path(tempfile.mkdtemp(prefix=".building-",
                                            dir=str(_cache_dir())))
        try:
            changed = {}
            subdirs = {c[0].lower() for c in AMINO_ACIDS}
            try:
                for e in src["monomers"].iterdir():
                    if e.name in subdirs and e.is_dir():
                        (tmp / e.name).mkdir()
                        for f in e.iterdir():
                            (tmp / e.name / f.name).symlink_to(f)
                    else:
                        (tmp / e.name).symlink_to(e)
            except OSError as exc:
                # On Windows a symbolic link needs Developer Mode or
                # administrator rights; without them the link is refused
                # and no library directory can be assembled.
                raise LibraryUnavailable(
                    f"the library directory could not be assembled: "
                    f"linking CCP4's entries into {tmp} failed "
                    f"({type(exc).__name__}: {exc}). On Windows, creating "
                    f"symbolic links needs Developer Mode or administrator "
                    f"rights") from exc
            for code in AMINO_ACIDS:
                d = tmp / code[0].lower() / f"{code}.cif"
                d.unlink()
                text, what = _rewrite(
                    src["monomers"] / code[0].lower() / f"{code}.cif",
                    src["geostd"] / code[0].lower() / f"data_{code}.cif",
                    code)
                d.write_text(text)
                changed[code] = what
            bad = verify(tmp, src)
            if bad:
                raise LibraryUnavailable(
                    "the aligned library failed its own postconditions: "
                    + "; ".join(bad[:4]))
            (tmp / BUILT).write_text(json.dumps({
                "key": key, "rule_version": RULE_VERSION,
                "built_from": {k: str(v) for k, v in src.items()},
                "changed": changed}, indent=1))
            try:
                tmp.rename(dest)
            except OSError:
                # Another process built the same key first.
                shutil.rmtree(tmp, ignore_errors=True)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
    try:
        rec = json.loads(record_path.read_text())
    except (OSError, ValueError) as exc:
        raise LibraryUnavailable(
            f"the aligned library at {dest} carries no readable "
            f"{BUILT} ({type(exc).__name__})") from exc
    if rec.get("key") != key:
        raise LibraryUnavailable(
            f"the aligned library at {dest} was built from different "
            f"sources than the CCP4 installation in use")
    bad = verify(dest, src)
    if bad:
        raise LibraryUnavailable(
            f"the aligned library at {dest} fails its postconditions: "
            + "; ".join(bad[:4]))
    return {"directory": str(dest), "clibd_mon": str(dest) + os.sep,
            "key": key, "rule_version": RULE_VERSION,
            "built_from": rec.get("built_from"),
            "changed": rec.get("changed")}
