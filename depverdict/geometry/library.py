# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The restraint library, located and described rather than assumed.

Every ideal value and every standard deviation used to decide that a bond or
an angle is an outlier comes from here. That makes the library reference
data, so it is treated as an input with a version: where it came from, how
many components it defines, and whether a fuller copy sits unused are all
reported rather than assumed, and `describe()` is what `--doctor` prints.

The library is the CCP4 monomer library. A geometry outlier is a statement
about a deviation from an ideal value in units of a standard deviation, and
both numbers have to come from somewhere. The CCP4 monomer library is what
REFMAC restrains against, so a change proposed against it is a change the
refinement that follows will keep rather than pull back. The Chemical
Component Dictionary carries ideal coordinates and no standard deviations, so
it can say what a geometry should be and not how far from it is too far.

The wwPDB validation pipeline does not use this library. Its reports cite
Engh and Huber (1991, 2001) on the page-1 software table for protein
geometry and the CCD for ligands, but the mean and standard deviation a
report prints per row are conformation-dependent and are reproduced only by
a `GeoStd + Monomer Library + CDL v1.2` build: over the 13 distinct
bond-angle outliers two returned reports raised, that build matches all 13
on magnitude of Z, standard deviation applied and target value, while fixed
targets match 8, miss 5 and raise 1. So a Z computed here is not the Z
printed in a validation report, and the agreement between the two is
measured rather than assumed. The measurement is `measure_local_judge.py`,
with the artefact `artefacts/local_judge_agreement.json`; both are kept
with the accompanying paper and not in this repository's bench/.
"""
from __future__ import annotations

import os
import pathlib

import gemmi

# Searched in this order, with an explicitly set environment variable ahead
# of a discovered installation. `chosen()` takes the library the refinement
# program reads, so the order decides only where that library is not
# established and two candidates define the same number of components.
_ENV = ("CLIBD_MON",)
_RELATIVE = ("lib/data/monomers",)
_ROOTS = (
    "/opt/xtal/ccp4-9", "/opt/xtal/ccp4", "/usr/local/ccp4-9",
    "/usr/local/ccp4", "/opt/ccp4-9", "/opt/ccp4",
)


class LibraryUnavailable(RuntimeError):
    """No restraint library was found. Not a geometry verdict of any kind."""
    #: The monomer library every restraint comes from is absent
    #: (`depverdict.refusal`).
    scope = "ENVIRONMENT"


def _looks_like_a_monomer_dir(p: pathlib.Path) -> bool:
    """A monomer library is a directory of single-character subdirectories.

    Checked by content rather than by name, and checked for a component that
    must exist: every library defines ALA. A directory that has the right
    name and no components is marked unusable and is never chosen, because
    every lookup against it would return nothing, which this package treats
    as an error and not as a skip.
    """
    return (p.is_dir() and (p / "a" / "ALA.cif").is_file())


_CANDIDATES_CACHE: dict = {}


def _search_key() -> tuple:
    """What `candidates()` depends on, as a cache key.

    The environment variables, their current values and the compiled search
    roots. A test that empties `_ROOTS` or `_ENV` to reproduce a machine
    with no CCP4 changes this key, so the cache cannot answer from a
    machine that had one. Not covered: a library appearing or disappearing
    on disk inside one process.
    """
    return (tuple(_ENV), tuple(os.environ.get(v) for v in _ENV),
            tuple(_RELATIVE), tuple(_ROOTS))


def candidates() -> list[dict]:
    """Every library on this machine, in search order, with its size.

    Returned in full rather than as a first hit, so that a choice made by
    path order, such as a bundled snapshot sitting ahead of a fuller copy,
    is visible.

    Cached on its own inputs, because counting the components walks every
    subdirectory of a 35,642-file library and `chosen()` is called once per
    residue pair by the link route. Uncached, a whole-structure sweep of 536
    peptide bonds spends most of two minutes in `iterdir`.
    """
    key = _search_key()
    if key in _CANDIDATES_CACHE:
        return _CANDIDATES_CACHE[key]
    seen, out = set(), []
    for var in _ENV:
        raw = os.environ.get(var)
        if raw:
            p = pathlib.Path(raw).expanduser()
            if p.resolve() not in seen:
                seen.add(p.resolve())
                out.append({"path": str(p), "source": f"${var}",
                            "usable": _looks_like_a_monomer_dir(p)})
    for root in _ROOTS:
        for rel in _RELATIVE:
            p = pathlib.Path(root) / rel
            try:
                r = p.resolve()
            except OSError:
                continue
            if r in seen:
                continue
            seen.add(r)
            if p.is_dir():
                out.append({"path": str(p), "source": "discovered",
                            "usable": _looks_like_a_monomer_dir(p)})
    for c in out:
        c["components"] = (
            sum(1 for d in pathlib.Path(c["path"]).iterdir() if d.is_dir()
                for _ in d.glob("*.cif")) if c["usable"] else 0)
        # The library's own version, so every record that names the library
        # says which library. A restraint library is reference data with a
        # version: the ideal values and standard deviations every geometry
        # verdict rests on come from it, and a path alone does not
        # distinguish two machines or two CCP4 releases. Read from the
        # library's own `list/mon_lib_list.cif`, which states the version
        # and the update date, and left absent where that file is missing.
        c.update(_stated_version(pathlib.Path(c["path"])))
    _CANDIDATES_CACHE[key] = out
    return out


def _stated_version(root: pathlib.Path) -> dict:
    """`_lib.version` and `_lib.update` as the library itself states them.

    ON NO LIST FILE: the keys are present and None, with the reason, so a
    consumer can tell "this library states no version" from a version that
    was not looked up. An absent version is a property of the library, and
    the suite's version is not reported in its place.
    """
    f = root / "list" / "mon_lib_list.cif"
    out = {"version": None, "update": None, "list_file": str(f),
           "list_mtime": None, "version_absent_because": None}
    if not f.is_file():
        out["version_absent_because"] = (
            f"{f} is not present, so this library states no version. That "
            f"is a property of the library, not a failure to look.")
        return out
    try:
        import datetime
        out["list_mtime"] = datetime.datetime.fromtimestamp(
            f.stat().st_mtime).isoformat(timespec="seconds")
        for line in f.read_text(errors="replace").splitlines():
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            if parts[0] == "_lib.version":
                out["version"] = parts[1].strip().strip("'\"")
            elif parts[0] == "_lib.update":
                out["update"] = parts[1].strip().strip("'\"")
            if out["version"] and out["update"]:
                break
    except OSError as exc:
        out["version_absent_because"] = (
            f"{f} could not be read: {type(exc).__name__}: {exc}")
    if out["version"] is None and out["version_absent_because"] is None:
        out["version_absent_because"] = (
            f"{f} is present and states no _lib.version")
    return out


_REFINEMENT_CACHE: dict = {}


def refinement_reads() -> dict:
    """The monomer library REFMAC reads when this package runs it.

    REFMAC reads the library `CLIBD_MON` names, and this package starts it
    through `depverdict.ccp4.run`. The value is therefore the one a program
    started by that function sees, which
    `depverdict.ccp4.variable_seen_by_programs` reads the way `run` builds
    the environment: passed through where the suite's environment is
    already set or there is no setup script, and set by the setup script
    where `run` sources one.

    Returns `path`, `how` and `why`. A path that could not be established
    is None with the reason, which is not a statement that REFMAC reads no
    library.

    Cached on the environment and the setup script it depends on. Not
    covered: a setup script edited inside one process.
    """
    from .. import ccp4 as _ccp4
    try:
        key = (str(_ccp4.setup_script()), _ccp4.already_sourced(),
               str(_ccp4.unsourceable_setup_script()),
               tuple(os.environ.get(v)
                     for v in ("CLIBD_MON", "CCP4", "CINCL")))
    except Exception as exc:                                  # noqa: BLE001
        return {"path": None, "how": None,
                "why": (f"the CCP4 installation could not be inspected: "
                        f"{type(exc).__name__}: {exc}")}
    if key not in _REFINEMENT_CACHE:
        got = _ccp4.variable_seen_by_programs("CLIBD_MON")
        raw = (got.get("value") or "").strip()
        _REFINEMENT_CACHE[key] = {
            "path": str(pathlib.Path(raw).expanduser()) if raw else None,
            "how": got.get("how"),
            "why": None if raw else got.get("why")}
    return dict(_REFINEMENT_CACHE[key])


_EXTRA_CANDIDATES: dict = {}


def _one_candidate(path: str, source: str) -> dict:
    """A library outside the search roots, described as `candidates()`
    describes one. Cached on its resolved path."""
    p = pathlib.Path(path)
    try:
        k = (str(p.resolve()), source)
    except OSError:
        k = (str(p), source)
    if k not in _EXTRA_CANDIDATES:
        c = {"path": str(p), "source": source,
             "usable": _looks_like_a_monomer_dir(p)}
        c["components"] = (
            sum(1 for d in p.iterdir() if d.is_dir()
                for _ in d.glob("*.cif")) if c["usable"] else 0)
        c.update(_stated_version(p))
        _EXTRA_CANDIDATES[k] = c
    return dict(_EXTRA_CANDIDATES[k])


def _same_dir(a, b) -> bool:
    try:
        return pathlib.Path(a).resolve() == pathlib.Path(b).resolve()
    except OSError:
        return False


#: The source recorded for the library the refinement program reads
#: where no search root or environment variable listed it.
REFINEMENT_SOURCE = "read by the refinement program"


def chosen() -> dict:
    """The library this run uses: the one the refinement program reads.

    One library serves the restraints REFMAC refines against and every
    check here that reads an ideal value, a standard deviation, a
    component's atoms or its bonds, so a correction proposed against the
    library is one the refinement that follows keeps, and an
    identification is made against the definitions REFMAC will restrain
    to. The rule is the library `refinement_reads` establishes. Where it
    sits outside the search roots it is added as a candidate with source
    `read by the refinement program`. Where it is not established, or is
    not a usable monomer library, the usable candidate defining the most
    components is taken and `rule` says why; then the refinement and the
    checks may read different libraries, and the record says that too.

    The decision, the rule and the alternatives are returned, so the
    choice appears in the record rather than in the code. A fuller
    library left unused is named by `describe()`.
    """
    cs = candidates()
    usable = [c for c in cs if c["usable"]]
    ref = refinement_reads()
    best, rule = None, None
    if ref.get("path"):
        match = [c for c in usable if _same_dir(c["path"], ref["path"])]
        if match:
            best = match[0]
        else:
            extra = _one_candidate(ref["path"], REFINEMENT_SOURCE)
            if extra["usable"]:
                best = extra
                cs = cs + [extra]
        if best is not None:
            rule = (f"the library the refinement program reads, "
                    f"established from {ref.get('how')}")
    if best is None:
        if not usable:
            raise LibraryUnavailable(
                "no CCP4 monomer library was found, so no ideal value and "
                "no standard deviation is available and NO geometry verdict "
                "can be given. This is not a finding that the geometry is "
                "correct. Searched: "
                + ("; ".join(f"{c['path']} ({c['source']})" for c in cs)
                   or "nothing")
                + ". Set CLIBD_MON, or source a CCP4 setup script.")
        best = max(usable, key=lambda c: c["components"])
        rule = ("the usable candidate defining the most components, "
                "because the library the refinement program reads "
                + (f"is {ref['path']}, which is not a usable monomer "
                   f"library" if ref.get("path") else
                   f"was not established: {ref.get('why')}")
                + ". A refinement run here may read a different library "
                  "from the checks")
    # The version travels with the choice, so a record naming the library
    # identifies the release as well as the location.
    return {"path": best["path"], "source": best["source"],
            "components": best["components"],
            "version": best.get("version"),
            "update": best.get("update"),
            "list_file": best.get("list_file"),
            "list_mtime": best.get("list_mtime"),
            "version_absent_because": best.get("version_absent_because"),
            "rule": rule,
            "refinement_program_reads": ref,
            "declined": [c for c in cs
                         if not _same_dir(c["path"], best["path"])]}


def describe() -> dict:
    """For --doctor. Says what is in use and what was passed over."""
    try:
        c = chosen()
    except LibraryUnavailable as exc:
        return {"available": False, "why": str(exc),
                "candidates": candidates()}
    out = {"available": True, "path": c["path"], "selected_by": c["source"],
           "rule": c.get("rule"),
           "refinement_program_reads": c.get("refinement_program_reads"),
           "components": c["components"],
           "version": c.get("version"), "update": c.get("update"),
           "list_file": c.get("list_file"),
           "list_mtime": c.get("list_mtime"),
           "version_absent_because": c.get("version_absent_because"),
           "declined": c["declined"]}
    fuller = [d for d in c["declined"]
              if d.get("usable") and d["components"] > c["components"]]
    if fuller:
        out["warning"] = (
            "a library defining more components is present and unused: "
            + "; ".join(f"{d['path']} ({d['components']})" for d in fuller))
    return out


_CACHE: dict = {}


def restraints(codes) -> dict:
    """{code: gemmi ChemComp} for the codes asked for, from the library.

    A code the library does not define is absent from the result rather than
    silently given empty restraints, because no restraints and no outliers
    look identical and only one of them is a measurement.
    """
    want = sorted({str(c).strip().upper() for c in codes if str(c).strip()})
    missing = [c for c in want if c not in _CACHE]
    if missing:
        path = chosen()["path"]
        ml = gemmi.read_monomer_lib(path, missing,
                                    ignore_missing=True)
        for code in missing:
            # gemmi's ChemCompMap has no .get, and a missing key raises, so
            # membership is tested first. A code the library does not define
            # stays out of the cache and out of the result.
            try:
                if code in ml.monomers:
                    _CACHE[code] = ml.monomers[code]
            except (KeyError, RuntimeError):
                continue
    return {c: _CACHE[c] for c in want if c in _CACHE}


# ---------------------------------------------------------------- the links
#
# Restraints that span two residues. Every function above answers a question
# about one component. A peptide bond's angles belong to neither of the two
# residues it joins, so the library defines them in a separate table, keyed
# by a LINK id, and a per-monomer lookup cannot reach them. These accessors
# are here rather than beside the consumer for the reason the module docstring
# gives: the chosen library, its version and its component count are reference
# data with a provenance, and a second reader would be a second provenance.

_MONLIB_CACHE: dict = {}


def monomer_lib(codes=()) -> "gemmi.MonLib":
    """The gemmi MonLib for the chosen library, with `codes` loaded.

    `codes` decides what `MonLib.test_link` can answer. That method is the
    library reader's own answer to "does this link join these two
    residues", and it returns False for a component the MonLib has not
    loaded: the same False a genuine mismatch gives, with nothing raised. A
    caller therefore loads every residue it will ask about, and
    `loaded_components()` returns the loaded set so that it can confirm
    this before asking.

    Cached per library path. A request naming a code not yet loaded reads
    the library again with every code asked for so far; a request for codes
    already loaded reads nothing, which matters because the link table is a
    4 MB file.
    """
    path = chosen()["path"]
    entry = _MONLIB_CACHE.get(path)
    want = sorted({str(c).strip().upper() for c in codes if str(c).strip()})
    if entry is None:
        ml = gemmi.read_monomer_lib(path, want or ["ALA"], ignore_missing=True)
        _MONLIB_CACHE[path] = entry = {"lib": ml,
                                       "asked": set(want or ["ALA"])}
    missing = [c for c in want if c not in entry["asked"]]
    if missing:
        ml = gemmi.read_monomer_lib(path, sorted(entry["asked"] | set(want)),
                                    ignore_missing=True)
        entry["lib"] = ml
        entry["asked"] |= set(want)
    return entry["lib"]


def loaded_components(ml) -> set:
    """Which component codes this MonLib holds.

    The companion to `monomer_lib`. A caller that is about to ask
    `test_link` about a code uses this to establish that the answer can be
    anything other than False.
    """
    try:
        return {str(c) for c in ml.monomers}
    except (TypeError, RuntimeError):                        # pragma: no cover
        return set()


def links() -> dict:
    """{link_id: gemmi.ChemLink} for every link the chosen library defines.

    Read from the same library `chosen()` selected, so a record naming the
    library by version and component count names the source of these too.
    Returned whole rather than filtered: which links are relevant is the
    consumer's question, and a filter here would hide the ones it dropped.
    """
    ml = monomer_lib()
    out = {}
    for lid in ml.links:
        try:
            out[str(lid)] = ml.links[lid]
        except (KeyError, RuntimeError):                     # pragma: no cover
            continue
    if not out:
        raise LibraryUnavailable(
            f"the library at {chosen()['path']} defines no links at all, so "
            f"no restraint spanning two residues can be looked up. A peptide "
            f"angle is NOT therefore unrestrained; it is unmeasurable here. "
            f"Expected a list/mon_lib_list.cif carrying _chem_link rows.")
    return out


def angle_reference(comp: str, atoms, spans_a_link=None) -> dict:
    """The restraint library's ideal and esd for one angle, or why not.

    `atoms` is the three atom names a validation report names, in the
    report's own order. The middle atom is the vertex and the outer two
    are compared as a set, because a report may name them either way
    round and the library stores one of the two orders.

    Where there is no value the result carries a reason rather than None,
    and the reasons are not interchangeable:

      `not_three_atoms`  `atoms` does not hold three names.
      `no_component`     the library defines no such component, so nothing
                         about this angle can be read from it.
      `no_angle_table`   the library returned an entry for the component
                         with no angle restraints at all.
      `spans_a_link`     the caller states that the three atoms span a
                         link. A per-monomer table does not define an angle
                         across a peptide bond, and the link route governs
                         such a pair.
      `not_in_table`     the component is defined and this angle is not.

    The distinction matters because a caller reading an absent value as
    "the library has no opinion" would treat a link angle, which the
    library does define elsewhere, the same as one it omits.
    """
    want = [str(a).strip() for a in (atoms or []) if str(a).strip()]
    if len(want) != 3:
        return {"found": False, "why": "not_three_atoms",
                "detail": "an angle needs three atom names, got %r" % (atoms,)}
    try:
        lib = restraints([comp])
    except Exception as exc:                                # noqa: BLE001
        return {"found": False, "why": "no_component",
                "detail": "%s: %s" % (type(exc).__name__, exc)}
    if comp not in lib:
        return {"found": False, "why": "no_component",
                "detail": "the restraint library defines no %s" % comp}
    rt = lib[comp].rt
    a_n, b_n, c_n = want
    ref = next((x for x in rt.angles
                if {x.id1.atom, x.id3.atom} == {a_n, c_n}
                and x.id2.atom == b_n), None)
    if ref is not None:
        return {"found": True, "value": float(ref.value),
                "esd": float(ref.esd), "component": comp}
    present = {x.id1.atom for x in rt.angles} | \
              {x.id2.atom for x in rt.angles} | \
              {x.id3.atom for x in rt.angles}
    # An empty table is reported as such. A code the library does not
    # define can come back as an entry carrying no angles, and every atom
    # name would then be absent from the table for a reason that says
    # nothing about these three atoms.
    if not present:
        return {"found": False, "why": "no_angle_table",
                "detail": ("the library returned an entry for %s with no "
                           "angle restraints at all, so it defines no "
                           "angle here and this is not a statement about "
                           "these three atoms" % comp)}
    outside = [n for n in want if n not in present]
    # Only the caller can say that the angle spans a link, because the atom
    # names settle it neither way. A peptide link angle is `CA-C-N` or
    # `C-N-CA`, and each of those names also appears in the component's own
    # table, since the N belongs to the next residue, so present names do
    # not rule a link out. A component that does not carry these atoms
    # gives absent names without any link, so absent names do not rule one
    # in. The caller knows the residue pair, and the result states which
    # question was answered.
    if spans_a_link:
        return {"found": False, "why": "spans_a_link",
                "detail": ("the caller states these three atoms span a "
                           "link, which a per-monomer table cannot "
                           "define however its atom names read")}
    detail = ("%s defines no angle %s-%s-%s" % (comp, a_n, b_n, c_n))
    if outside:
        detail += (", and %s is not in its angle table at all"
                   % ", ".join(outside))
    detail += (". WHETHER THIS SPANS A LINK IS NOT DECIDED HERE: the "
               "atom names settle it neither way, so a caller that "
               "knows the residue pair passes spans_a_link")
    return {"found": False, "why": "not_in_table", "detail": detail,
            "atoms_absent_from_the_table": outside}


#: The two polymer links an angle can span, as the atoms that can only
#: be in one angle together when that angle crosses the link.
_BACKBONE = frozenset({"N", "C"})
_PHOSPHO = frozenset({"P", "O3'"})


def spans_a_peptide_bond(atoms, link=None) -> bool:
    """Does this angle cross a polymer link rather than lie in one residue?

    The archive answers this itself where it can. A wwPDB report's
    `angle-outlier` element carries a `link` attribute naming the LINK
    record that restrains the angle, and `link` is believed whenever it
    is given, because it is the archive's own statement about the row an
    operation is about to act on.

    The name rule is a fallback for a report read from PDF, which carries
    no such attribute. It is a rule on atom names rather than a list of
    framings:

      protein   `N` and `C` both among the three atoms with a vertex
                other than `CA`. Within one residue `N` and `C` are not
                bonded, so an angle holding both cannot lie inside a
                residue unless `CA` is the vertex, which is tau.
      nucleic   `P` and `O3'` both among the three atoms, which are five
                bonds apart inside one nucleotide and so never share an
                angle.

    The rule is measured in `bench/measure_link_angle_rule.py` over `220`
    wwPDB reports and `18020` angle-outlier rows: the archive names `4630`
    of them a link and the rule agrees on every one, with `0` missed and
    `0` invented. The framings present are `CA-C-N`, `C-N-CA`, `O-C-N`,
    `O3'-P-O5'`, `P-O3'-C3'`, `C-N-CD`, `OP1-P-O3'` and `OP2-P-O3'`. A
    link kind absent from that corpus is not covered by the measurement.

    A test on the set of names `{"CA","C","N"}` would not be sufficient.
    It recognises one framing, misses `O-C-N`, which is `1505` of the
    corpus's link rows, and matches `N-CA-C`, which is tau and lies
    wholly inside its residue.
    """
    if link:
        return True
    names = [str(a).strip() for a in (atoms or [])]
    if len(names) != 3:
        return False
    s = frozenset(names)
    if _BACKBONE <= s and names[1] != "CA":
        return True
    return _PHOSPHO <= s


def ceiling_against_report(library_value, report_mean, report_stdev):
    """The report's own Z for an angle sitting exactly on the library ideal.

    The best case an operation can reach, and the quantity that bears on
    whether a correction clears the archive's flag. An operation moves
    toward the restraint library's ideal and scores Z against the
    library's esd; the archive scores the same measurement against its
    own conformation-dependent mean and its own sigma. The two references
    differ, so an angle landing exactly on the library ideal is not at
    Z 0 in the next report, and whether the flag clears is arithmetic on
    the report's two figures:

        (library_value - report_mean) / report_stdev

    It is a ceiling and not a prediction. An operation lands near the
    ideal rather than on it, and a re-refinement moves the atom again, so
    the value a report gives will be worse than this.

    Returns None where any of the three is absent, because a ceiling
    computed from a missing figure is not a ceiling.
    """
    if library_value is None or report_mean is None or not report_stdev:
        return None
    return (float(library_value) - float(report_mean)) / float(report_stdev)
