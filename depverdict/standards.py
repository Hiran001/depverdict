# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The standard programs a validation report is built from, and when to
run each.

A deposited structure gets a validation report from the archive. A
partially refined one does not, so for that case the list of what to
address comes from this package's own measurements.

Measured here without a report: `independent_quality.clashscore` from
`molprobity.clashscore`, `rotamer_outlier_percent` from
`molprobity.rotalyze`, `density.per_residue_fit` from this package's
own sampling, and `standard_geometry.n_above_bar` from the monomer
library. On one structure, with no report, these four licensed `26` of
`101` close contacts and found `151` partly unsupported side chains.

Taken from a report where one exists: the flag list, that is, which
residues the archive singled out. That is targeting rather than
measurement.

Each entry declares its own preconditions, so the engine can decide
whether to invoke a program rather than running it and reading the
failure. A program that cannot run is reported against its condition
instead of raising from inside an operation.
"""
from __future__ import annotations

import shutil

#: When each standard measurement can be made, and what it yields.
#:
#: `needs` is read by the engine before invoking anything:
#:   model            coordinates, always present
#:   map_coefficients FWT/PHWT, which a refinement produces
#:   observations     merged amplitudes or intensities
#:   ccp4             the CCP4 environment, sourced
#:   standard_labels  mmCIF label identifiers in the form
#:                    `density-fitness` reads. See
#:                    `LABEL_IDS_NOT_STANDARD` below.
#:   ccd_codes        every modelled component present in the CCD
#:
#: `yields` names the state keys the measurement fills, so a branch
#: that needs one can be told which program to ask for.
MEASUREMENTS = {
    "molprobity.clashscore": {
        "program": "molprobity.clashscore",
        "needs": ("model", "ccp4"),
        "yields": ("independent_quality.clashscore",
                   "independent_quality.clashing_pairs"),
        "wired": True,
        "what_it_is": "all-atom contacts after adding riding hydrogens",
        "the_archive_uses": "MolProbity, the same program",
    },
    "molprobity.rotalyze": {
        "program": "molprobity.rotalyze",
        "needs": ("model", "ccp4"),
        "yields": ("independent_quality.rotamer_outlier_percent",),
        "wired": True,
        "what_it_is": "side-chain conformations against the rotamer "
                      "library",
        "the_archive_uses": "MolProbity, the same program",
    },
    "molprobity.ramalyze": {
        "program": "molprobity.ramalyze",
        "needs": ("model", "ccp4"),
        # Read by `refine.cycle.ramachandran_outliers`, the Ramachandran
        # part of the outlier total a refinement is judged on.
        "yields": ("cycle.ramachandran_outliers",),
        "wired": True,
        "what_it_is": "backbone conformations against the Ramachandran "
                      "distribution",
        "the_archive_uses": "MolProbity, the same program",
    },
    "library.standard_geometry": {
        "program": None,
        "needs": ("model",),
        "yields": ("standard_geometry.n_above_bar",
                   "standard_geometry.outliers"),
        "wired": True,
        "what_it_is": "bond lengths and angles against the monomer "
                      "library's own targets",
        "the_archive_uses": "Engh & Huber (2001) via its own "
                            "dictionary, which the report declares on "
                            "its first page and not in its XML",
    },
    "density.per_residue_fit": {
        "program": None,
        "needs": ("model", "map_coefficients"),
        "yields": ("density.per_residue_fit",
                   "density.unmodelled_positive_density"),
        "wired": True,
        "what_it_is": "how each residue and each side chain sits in "
                      "its own density, sampled by this package",
        "the_archive_uses": "density-fitness, which reports RSRZ and "
                            "RSCC rather than this sampling",
    },
    "density-fitness": {
        "program": "density-fitness",
        "needs": ("model", "map_coefficients", "standard_labels",
                  "ccd_codes"),
        "yields": ("validation_flags.rsrz",),
        "wired": False,
        "what_it_is": "RSRZ, RSCC and EDIA per residue, in the "
                      "archive's own units",
        "the_archive_uses": "density-fitness. Version 1.0.12 is the "
                            "version one measured report declares, so "
                            "a local run of that version is the same "
                            "program rather than a comparable one",
    },
    "mogul": {
        "program": "mogul",
        "needs": ("model", "ccd_codes"),
        "yields": ("validation_flags.mogul",),
        "wired": False,
        "what_it_is": "ligand bond and angle geometry against the CSD",
        "the_archive_uses": "CSD Mogul, which is commercial. Where it "
                            "is not installed this measurement is "
                            "unavailable and is not approximated",
    },
}

#: Why `standard_labels` is a declared precondition.
#:
#: `density-fitness 1.0.12` stops with `Could not find residue
#: Ax1/901-901` on an mmCIF whose label identifiers take these forms,
#: which this package's PDB-to-mmCIF conversion writes when it carries
#: the source's connections across:
#:
#:   label_entity_id   a name with a trailing `!` (`ZN!`, `EDO!`,
#:                     `GOL!`) or `water`, rather than an integer
#:   label_seq_id      the author number on a non-polymer (`901` for
#:                     a zinc), rather than `.`
#:
#: Declaring the condition lets the engine report it against the
#: measurement instead of invoking the program and reading the
#: failure. The cause of the stop is not established: with integer
#: entity ids and `.` on every non-polymer residue the program still
#: stops, with `Could not find residue Ax1-901`. Measured again on
#: 2026-11-27 with a model whose labels were rewritten to both forms and
#: with `--use-auth-ids` or `--compounds` given: the same stop, `Could
#: not find residue Ax1-900`, so relabelling does not satisfy this
#: precondition and the program stays unwired.
#:
#: The program also stops on a component code that is not in the CCD
#: (`missing information for compound` and the code). That is the separate
#: `ccd_codes` precondition, which the component correction in this
#: package supplies.
LABEL_IDS_NOT_STANDARD = (
    "this package's PDB-to-mmCIF conversion writes `label_entity_id` "
    "as a name and `label_seq_id` as the author number on a "
    "non-polymer, and `density-fitness` refuses the result")


def available(name: str) -> dict:
    """Whether one measurement's program is on this machine.

    Presence is detected on PATH and then under a located CCP4. A
    `None` program means the measurement is made by this package itself
    rather than by an external one.
    """
    spec = MEASUREMENTS.get(name)
    if spec is None:
        return {"known": False, "why": f"{name!r} is not a declared "
                                       f"measurement"}
    prog = spec.get("program")
    if prog is None:
        return {"known": True, "program": None, "path": None,
                "available": True,
                "why": "measured by this package, so there is no "
                       "external program to find"}
    path = shutil.which(prog)
    if path is None:
        from . import ccp4
        try:
            root = ccp4.root()
            cand = root / "bin" / prog
            path = str(cand) if cand.is_file() else None
        except Exception:                                     # noqa: BLE001
            path = None
    return {"known": True, "program": prog, "path": path,
            "available": path is not None,
            "why": ("found" if path else
                    f"{prog!r} is not on PATH and not under a located "
                    f"CCP4, which is a claim about this machine and "
                    f"not about the world")}


def what_can_be_measured(have: dict) -> dict:
    """Which measurements this state can make, and which it cannot.

    `have` names the preconditions that hold, for example
    `{"model": True, "map_coefficients": True, "ccp4": True}`.

    A measurement that cannot be made names the condition it is
    missing, so a branch needing its output can say what would supply
    it rather than reporting the absence as a property of the
    structure. A measurement whose program is present and whose
    preconditions hold, and which nothing in this package calls, is
    listed under `not_wired`.
    """
    out = {"can": [], "cannot": [], "not_wired": []}
    for name, spec in sorted(MEASUREMENTS.items()):
        missing = [n for n in spec["needs"] if not have.get(n)]
        av = available(name)
        if not av.get("available"):
            out["cannot"].append(
                {"measurement": name, "because": av.get("why"),
                 "kind": "the program is not here"})
            continue
        if missing:
            out["cannot"].append(
                {"measurement": name, "because": missing,
                 "kind": "a precondition does not hold",
                 "what_would_supply_it": (
                     LABEL_IDS_NOT_STANDARD
                     if "standard_labels" in missing else None)})
            continue
        if not spec.get("wired"):
            out["not_wired"].append(
                {"measurement": name, "yields": spec["yields"],
                 "note": ("the program is here and the preconditions "
                          "hold, and nothing in this package calls "
                          "it yet")})
            continue
        out["can"].append({"measurement": name,
                           "yields": spec["yields"]})
    return out
