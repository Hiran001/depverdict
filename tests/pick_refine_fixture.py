#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Choose the deposited entry the end-to-end refinement control runs on.

The selection rule is stated here and applied uniformly to every entry, so
that the fixture is not chosen by how its refinement turns out:

  1. the entry has both a coordinate file and a structure-factor file in
     bench/cohort_files;
  2. the model contains at least one ligand instance whose component is not a
     polymer-linking type, so the ligand-inventory guard is exercised on a
     free-standing heteroligand rather than on a modified chain terminus
     such as an N-terminal pyroglutamate;
  3. every ligand component it contains is in the CCP4 monomer library, so the
     run needs no externally generated dictionary;
  4. the model has at least MIN_ATOMS atoms, so the control runs on a
     macromolecular structure rather than on a short peptide;
  5. of those, in order of fewest atoms first, the first entry whose
     reflections the refinement driver accepts. REFMAC needs an amplitude
     and its sigma. Some depositions, frequent among entries from the early
     1990s, carry amplitudes alone (FP and no SIGFP), and some carry
     intensities alone. The criterion is applied through the driver's own
     `detect_columns` and through the observation type that `refmac.run`
     refuses on, so it means what the refinement requires.

No quantity describing a fit, the resolution or the outcome of a refinement
enters the rule.

A second entry is chosen for the water control from the same candidates: the
one with the most modelled waters, provided it has at least 20 and
`detect_columns` accepts its reflections.

Writes tests/refine_fixture.json.

Run: ./.venv/bin/python -I tests/pick_refine_fixture.py
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import gemmi  # noqa: E402

from depverdict.ligand import inventory as inv  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
COHORT = ROOT / "bench" / "cohort_files"
OUT = ROOT / "tests" / "refine_fixture.json"

# A structure smaller than this is a peptide, not the kind of model this
# program is used on. The bound is about what the control represents; it is
# not a quantity describing any refinement.
MIN_ATOMS = 500

# Component types that mean "this is part of a chain". A component of one of
# these types sitting at a chain terminus is a modified residue, and the
# entity checks own it; the ligand guard is for what is not in a chain.
#
# Two vocabularies, because two dictionaries are consulted. The CCD writes
# `_chem_comp.type` as "L-PEPTIDE LINKING", "DNA LINKING" and so on. The CCP4
# monomer library writes `_chem_comp.group`, inside a loop in its
# `data_comp_list` block, with values such as "peptide", "L-peptide", "DNA"
# and "NON-POLYMER". Matching the CCD's vocabulary against the library's file
# returns nothing for every component, and a filter that matches nothing has
# not been applied.
CCD_POLYMER_TYPES = ("PEPTIDE LINKING", "PEPTIDE-LIKE", "DNA LINKING",
                     "RNA LINKING")
LIB_POLYMER_GROUPS = ("PEPTIDE", "DNA", "RNA")


def library_group(code: str, libdir: pathlib.Path) -> str:
    """`_chem_comp.group` for one component, from the CCP4 monomer library.

    The value sits in a loop in the file's `data_comp_list` block, so
    `find_value` returns nothing for it. Returns "" when the component is
    absent or carries no group, and the caller must not read "" as a type.
    """
    c = (code or "").strip().upper()
    if not c:
        return ""
    f = libdir / c[0].lower() / f"{c}.cif"
    if not f.exists():
        return ""
    try:
        doc = gemmi.cif.read(str(f))
    except Exception:
        return ""
    for blk in doc:
        tab = blk.find(["_chem_comp.id", "_chem_comp.group"])
        for row in tab:
            if row.str(0).strip().upper() == c:
                return row.str(1).strip().upper()
    return ""


def component_class(code: str, libdir: pathlib.Path, ccd) -> tuple:
    """(verdict, source, raw) for one component.

    verdict is "polymer-linking", "free-standing", or "UNKNOWN". UNKNOWN is
    not free-standing: a component whose class could not be established is
    excluded from the selection and counted, rather than passing a filter that
    could not be applied to it.
    """
    c = (code or "").strip().upper()
    if ccd is not None:
        comp = ccd.get(c)
        if comp is not None and comp.type:
            t = comp.type.strip().upper()
            hit = any(k in t for k in CCD_POLYMER_TYPES)
            return ("polymer-linking" if hit else "free-standing",
                    "CCD _chem_comp.type", t)
    g = library_group(c, libdir)
    if g:
        hit = any(k in g for k in LIB_POLYMER_GROUPS)
        return ("polymer-linking" if hit else "free-standing",
                "CCP4 monomer library _chem_comp.group", g)
    return ("UNKNOWN", "neither dictionary gave a type", "")


def monomer_lib_dir() -> pathlib.Path | None:
    from depverdict import ccp4
    r = ccp4.root()
    if not r:
        return None
    d = pathlib.Path(r) / "lib" / "data" / "monomers"
    return d if d.is_dir() else None


def in_monomer_lib(code: str, libdir: pathlib.Path) -> bool:
    c = code.strip().upper()
    if not c:
        return False
    return (libdir / c[0].lower() / f"{c}.cif").exists()


PATH_KEYS = ("model", "sf")


def _relativise(obj):
    """Every model and structure-factor path, relative to the project root.

    Walks the whole record rather than the chosen entry alone, because the
    runners-up and the water fixture carry the same keys.
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in PATH_KEYS and isinstance(v, str) and v:
                q = pathlib.Path(v)
                out[k] = (str(q.relative_to(ROOT)) if q.is_absolute()
                          and q.is_relative_to(ROOT) else v)
            else:
                out[k] = _relativise(v)
        return out
    if isinstance(obj, list):
        return [_relativise(v) for v in obj]
    return obj


def _absolute_under_home(obj, found=None) -> list:
    """Any string in the record that is an absolute path under $HOME.

    The property is stated this way rather than as "no absolute path" because
    one absolute path belongs here: the monomer library consulted is reference
    data outside the tree, and recording which copy was read is provenance.
    What must not appear is a path inside the home directory of the user
    running the script.
    """
    home = str(pathlib.Path.home())
    found = [] if found is None else found
    if isinstance(obj, dict):
        for v in obj.values():
            _absolute_under_home(v, found)
    elif isinstance(obj, list):
        for v in obj:
            _absolute_under_home(v, found)
    elif isinstance(obj, str) and obj.startswith(home + "/"):
        found.append(obj)
    return found


def main() -> int:
    libdir = monomer_lib_dir()
    if libdir is None:
        print("no CCP4 monomer library found, so criterion 3 cannot be "
              "applied. NOT a selection: nothing is written.")
        return 2
    print(f"monomer library: {libdir}")
    try:
        from depverdict.ligand.ccd import CCD
        ccd = CCD()
        print(f"CCD            : {ccd.path} ({len(ccd)} components)")
    except Exception as e:
        ccd = None
        print(f"CCD            : unavailable ({type(e).__name__}: {e}); "
              f"component class falls back to the monomer library's group")

    candidates, rejected = [], {"no_sf": 0, "no_ligand": 0,
                                "ligand_not_in_lib": 0, "unreadable": 0,
                                "only_polymer_linking_ligands": 0,
                                "component_class_unknown": 0,
                                "too_small": 0}
    models = sorted(p for p in COHORT.glob("*.cif")
                    if not p.name.endswith("-sf.cif"))
    for m in models:
        sf = m.with_name(f"{m.stem}-sf.cif")
        if not sf.exists():
            rejected["no_sf"] += 1
            continue
        try:
            st = gemmi.read_structure(str(m))
            st.setup_entities()
            ligs = inv.inventory(st)
        except Exception:
            rejected["unreadable"] += 1
            continue
        if not ligs:
            rejected["no_ligand"] += 1
            continue
        codes = sorted({i.code for i in ligs})
        missing = [c for c in codes if not in_monomer_lib(c, libdir)]
        if missing:
            rejected["ligand_not_in_lib"] += 1
            continue
        classes = {c: component_class(c, libdir, ccd) for c in codes}
        if any(v[0] == "UNKNOWN" for v in classes.values()):
            rejected["component_class_unknown"] += 1
            continue
        free = [c for c, v in classes.items() if v[0] == "free-standing"]
        if not free:
            rejected["only_polymer_linking_ligands"] += 1
            continue
        n_waters = sum(1 for ch in st[0] for r in ch
                       if r.name.strip().upper() in ("HOH", "DOD", "WAT"))
        n_atoms = sum(1 for ch in st[0] for r in ch for _ in r)
        if n_atoms < MIN_ATOMS:
            rejected["too_small"] += 1
            continue
        candidates.append({"entry": m.stem, "model": str(m), "sf": str(sf),
                           "n_atoms": n_atoms, "n_waters": n_waters,
                           "ligand_codes": codes,
                           "component_classes": {c: {"verdict": v[0],
                                                     "source": v[1],
                                                     "raw": v[2]}
                                                 for c, v in classes.items()},
                           "free_standing_ligands": free,
                           "n_ligand_instances": len(ligs)})

    print(f"models examined     : {len(models)}")
    print(f"candidates          : {len(candidates)}")
    for k, v in rejected.items():
        print(f"  rejected, {k:<20s}: {v}")
    if not candidates:
        print("\nNO CANDIDATE. The rule is unchanged and nothing is written. "
              "An empty selection is a fact about this cohort, not a pass.")
        return 1

    candidates.sort(key=lambda c: (c["n_atoms"], c["entry"]))

    # Criterion 5, applied through the driver's own detection and through
    # the one field the refinement refuses on, so that "readable" means what
    # the refinement requires.
    import tempfile
    from depverdict.refine import refmac
    chosen, column_rejects = None, []
    with tempfile.TemporaryDirectory() as td:
        for cand in candidates:
            try:
                mtz, _ = refmac._ensure_mtz(pathlib.Path(cand["sf"]),
                                            pathlib.Path(td))
                cols = refmac.detect_columns(str(mtz))
            except Exception as e:
                column_rejects.append({"entry": cand["entry"],
                                       "why": f"{type(e).__name__}: {e}"})
                continue
            # The field `refmac.run` refuses on is read here. `detect_columns`
            # returns a column map for an intensities-only file (IMEAN and
            # SIGIMEAN, no amplitude column) and raises nothing, while `run`
            # refuses it. Such an entry is therefore rejected at selection
            # rather than failing later in the refinement tier.
            if cols.get("_observation") == "intensity":
                column_rejects.append(
                    {"entry": cand["entry"],
                     "why": "states intensities and no amplitude column, "
                            "which refmac.run refuses: LABIN IP/SIGIP works "
                            "only with the twin keyword, a different "
                            "protocol. Converting is a data-reduction choice "
                            "and is not made here"})
                continue
            cand["columns"] = {k: v for k, v in cols.items()
                               if not k.startswith("_")}
            chosen = cand
            break
    rejected["reflection_columns_unusable"] = len(column_rejects)
    if chosen is None:
        print("\nNO CANDIDATE survived criterion 5. Nothing is written.")
        return 1
    # A second fixture, for the water control, from the same candidate pool
    # and by its own rule: the most ordered waters, because
    # `waters._ediam_floor` needs at least 20 waters carrying the metric
    # before it forms a distribution, so a structure with few waters does
    # not exercise the density criterion. The threshold of 20 is the one in
    # that function, and no quantity describing a fit enters this choice.
    water_pool = sorted(candidates, key=lambda c: (-c["n_waters"], c["entry"]))
    chosen_waters = None
    with tempfile.TemporaryDirectory() as td:
        for cand in water_pool:
            if cand["n_waters"] < 20:
                break
            try:
                mtz, _ = refmac._ensure_mtz(pathlib.Path(cand["sf"]),
                                            pathlib.Path(td))
                refmac.detect_columns(str(mtz))
            except Exception:
                continue
            chosen_waters = cand
            break

    rec = {
        "rule": ["model and structure factors both present",
                 "at least one ligand instance whose component is not a "
                 "polymer-linking type, established from the CCD's "
                 "_chem_comp.type or the monomer library's _chem_comp.group; "
                 "a component whose class could not be established excludes "
                 "the entry rather than passing",
                 "every ligand component present in the CCP4 monomer library",
                 f"at least {MIN_ATOMS} atoms",
                 "fewest atoms first, then the first whose reflections the "
                 "driver's own detect_columns accepts (REFMAC needs an "
                 "amplitude and its sigma)"],
        "min_atoms": MIN_ATOMS,
        "not_in_the_rule": "no quantity describing the fit, the resolution or "
                           "the outcome of a refinement enters this choice",
        "monomer_library": str(libdir),
        "models_examined": len(models),
        "n_candidates": len(candidates),
        "rejected": rejected,
        "chosen": chosen,
        "water_rule": ["the same candidate pool as `chosen`",
                       "the most ordered waters, so the relative EDIAm floor "
                       "has at least the 20 waters it requires",
                       "reflections the driver's detect_columns accepts"],
        "chosen_for_waters": chosen_waters,
        "rejected_on_columns": column_rejects[:10],
        "n_rejected_on_columns": len(column_rejects),
        "runners_up": [c for c in candidates if c is not chosen][:6],
    }
    # Paths are stored relative to the project root. This file is committed
    # and the cohort it names is not: bench/cohort_files holds .cif files that
    # a blanket *.cif rule keeps out of the repository. A relative path
    # resolves in any clone and carries no home directory. A consumer
    # resolves these against its own root, through tests/fixture.py.
    rec = _relativise(rec)
    leaked = _absolute_under_home(rec)
    assert not leaked, (
        f"{len(leaked)} path(s) under the home directory would be written "
        f"into a tracked file: {leaked[:5]}")
    OUT.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"\nchosen: {chosen['entry']}, {chosen['n_atoms']} atoms, "
          f"ligands {', '.join(chosen['ligand_codes'])}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
