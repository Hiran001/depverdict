# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""The standards a validation report declares, read rather than inferred.

A wwPDB validation report states on its first page the standard its
protein geometry is scored against,

    Ideal geometry (proteins)  :  Engh & Huber (2001)

along with the version of every program and dataset that produced it.

The XML form of the report does not carry these declarations. It declares
eight programs with versions and omits the data standards: no
ideal-geometry reference, no CCP4 version, no density-fitness version. The
declaration that decides whether a local refinement can reach the
archive's targets is therefore in the PDF alone, and this module reads
the PDF.

Refinement and validation must share a geometry model or a class of
outlier becomes unreachable: a library targeting `THR CA-CB-OG1` at
`105.245` cannot clear an outlier scored against `109.600`. `read` returns
what the archive used and `compare_with_local` compares it with what is
installed, so that a mismatch is named before a refinement is run.

Extraction. `pdftotext` emits the label column, then the colons, then the
value column, so labels and values are paired by position and the pairing
is checked: a count mismatch is reported as unreadable rather than
paired. An absent `pdftotext` gives `not_assessed`, which is not a pass.
"""
from __future__ import annotations

import re
import shutil
import subprocess

#: The labels the front matter uses. Order is not assumed; presence is.
KNOWN_LABELS = (
    "MolProbity", "Mogul", "Xtriage (Phenix)", "EDS",
    "Percentile statistics", "CCP4", "Density-Fitness",
    "Ideal geometry (proteins)", "Ideal geometry (DNA, RNA)",
    "Validation Pipeline (wwPDB-VP)",
)

#: The declaration that decides whether a local refinement can reach the
#: archive's protein geometry targets at all.
GEOMETRY_LABEL = "Ideal geometry (proteins)"


def read(pdf_path: str, timeout: int = 120) -> dict:
    """The declared standards, as {label: value}, from a report PDF.

    `state` is `read`, with the pairs under `declared`, or `not_assessed`
    with the reason under `why`.
    """
    out: dict = {"source": pdf_path}
    if shutil.which("pdftotext") is None:
        out.update({"state": "not_assessed",
                    "why": "pdftotext is not installed, so the report's "
                           "front matter could not be read. The XML does "
                           "NOT carry these declarations, so there is no "
                           "fallback."})
        return out
    try:
        r = subprocess.run(["pdftotext", "-f", "1", "-l", "1", pdf_path, "-"],
                           capture_output=True, text=True, timeout=timeout)
    except Exception as exc:                              # noqa: BLE001
        out.update({"state": "not_assessed",
                    "why": f"{type(exc).__name__}: {exc}"})
        return out
    if r.returncode != 0:
        out.update({"state": "not_assessed",
                    "why": f"pdftotext exited {r.returncode}"})
        return out

    lines = [ln.strip() for ln in (r.stdout or "").splitlines()]
    labels = [ln for ln in lines if ln in KNOWN_LABELS]
    if not labels:
        out.update({"state": "not_assessed",
                    "why": "no known front-matter label was found on page "
                           "1, so this may not be a wwPDB validation "
                           "report or its layout has changed"})
        return out

    # Values follow the colon column. Take every non-empty line after the
    # last colon, in order, and pair by position.
    try:
        last_colon = max(i for i, ln in enumerate(lines) if ln == ":")
    except ValueError:
        out.update({"state": "not_assessed",
                    "why": "the front matter's colon column was not found, "
                           "so labels and values cannot be paired"})
        return out
    values = [ln for ln in lines[last_colon + 1:] if ln][:len(labels)]

    if len(values) != len(labels):
        out.update({"state": "not_assessed",
                    "why": f"{len(labels)} label(s) and {len(values)} "
                           f"value(s) on page 1, so pairing them by "
                           f"position would be a guess. Nothing is "
                           f"reported rather than something plausible."})
        return out

    out["declared"] = dict(zip(labels, values))
    out["state"] = "read"
    out["geometry_standard"] = out["declared"].get(GEOMETRY_LABEL)
    return out


#: The programs that satisfy each declared standard, in the order they
#: are preferred. A row reports the first that is present. The local
#: value is detected at call time rather than held as a constant, so that
#: it stays true when a program is installed later.
LOCAL_PROGRAMS = {
    "Density-Fitness": ("density-fitness",),
    "Mogul": ("mogul",),
    "EDS": ("edstats",),
}

#: How to ask each for its version. A program present but unversionable
#: is reported as present with its version unknown, which is a different
#: statement from absent.
VERSION_ARGS = {
    "density-fitness": ("--version",),
    "edstats": (),
}


def local_program(standard: str, timeout: int = 20) -> dict:
    """Find a declared standard's program here, and read its version.

    The program is looked for on PATH and under a located CCP4.
    `program` is None when it is in neither, which describes that search
    and not the whole machine: a copy installed elsewhere is not found.
    """
    from .. import ccp4
    names = LOCAL_PROGRAMS.get(standard, ())
    root = None
    try:
        root = ccp4.root()
    except Exception:                                     # noqa: BLE001
        root = None
    for name in names:
        path = shutil.which(name)
        if path is None and root is not None:
            cand = root / "bin" / name
            path = str(cand) if cand.is_file() else None
        if path is None:
            continue
        args = VERSION_ARGS.get(name)
        version = None
        if args:
            try:
                out = subprocess.run([path, *args], capture_output=True,
                                     text=True, timeout=timeout)
                blob = (out.stdout or "") + (out.stderr or "")
                m = re.search(r"(\d+\.\d+(?:\.\d+)?)", blob)
                version = m.group(1) if m else None
            except Exception:                              # noqa: BLE001
                version = None
        return {"program": name, "path": path, "version": version}
    return {"program": None, "path": None, "version": None}


def compare_with_local(declared: dict) -> dict:
    """What the archive used, against what is installed here.

    Each row carries the archive's value, the local value and `agrees`,
    which is None where the two are not compared. `mismatches` lists the
    rows where it is False. Nothing is decided: which toolchain to run is
    the depositor's choice, made with the archive's known.
    """
    from .. import phenix, ccp4
    rows = []

    d = declared.get("declared", {})

    arch_mp = d.get("MolProbity", "")
    m = re.search(r"Phenix\s*([\d.]+)", arch_mp)
    arch_phenix = m.group(1) if m else None
    env = phenix.describe()
    local_phenix = env.get("version")
    rows.append({
        "standard": "MolProbity / Phenix",
        "archive": arch_mp or None,
        "local": local_phenix,
        "agrees": bool(arch_phenix and local_phenix
                       and local_phenix.startswith(arch_phenix)),
        "why": ("the same major version reproduces the archive's "
                "standard-geometry verdict; a different one is untested "
                "here"),
    })

    arch_ccp4 = d.get("CCP4", "")
    local_ccp4 = None
    try:
        root = ccp4.root()
        if root is not None:
            mm = re.search(r"ccp4-(\d+)", str(root))
            local_ccp4 = str(root)
    except Exception:                                     # noqa: BLE001
        pass
    rows.append({
        "standard": "CCP4",
        "archive": arch_ccp4 or None,
        "local": local_ccp4,
        "agrees": None,
        "why": "reported for the record; the archive does not use CCP4 for "
               "protein standard geometry",
    })

    rows.append({
        "standard": GEOMETRY_LABEL,
        "archive": d.get(GEOMETRY_LABEL),
        "local": "whatever library the refinement was given",
        "agrees": None,
        "why": ("THE DECLARATION THAT MATTERS. A refinement library whose "
                "targets differ from this cannot clear an outlier scored "
                "against it, however well it converges. CCP4's monomer "
                "library is not this reference: it targets THR CA-CB-OG1 "
                "at 105.245 where the archive scores 109.600."),
    })

    arch_df = d.get("Density-Fitness", "")
    loc_df = local_program("Density-Fitness")
    m = re.search(r"(\d+\.\d+(?:\.\d+)?)", arch_df or "")
    arch_df_v = m.group(1) if m else None
    rows.append({
        "standard": "Density-Fitness",
        "archive": arch_df or None,
        "local": (f"{loc_df['program']} {loc_df['version']}"
                  if loc_df["program"] and loc_df["version"]
                  else loc_df["program"]),
        "agrees": (bool(arch_df_v and loc_df["version"]
                        and loc_df["version"] == arch_df_v)
                   if loc_df["program"] else False),
        "why": ("per-residue RSCC, RSR and EDIAm in a validation report are "
                "computed by this program. depverdict computes its own "
                "correlation in `ligand.density`, so a density verdict here "
                "is measured against a DIFFERENT instrument from the one a "
                "depositor is judged by, whether or not the two agree. "
                "Supplying a component this program has no definition for "
                "makes it refuse rather than guess, so a novel ligand needs "
                "its definition passed in"),
    })

    loc_mog = local_program("Mogul")
    rows.append({
        "standard": "Mogul",
        "archive": d.get("Mogul"),
        "local": loc_mog["program"],
        "agrees": bool(loc_mog["program"]) or None,
        "why": ("ligand bond and angle outliers are scored against the CSD "
                "through Mogul. Where it is absent the ligand class CANNOT "
                "be anticipated locally, and its absence here is a statement "
                "about this machine: a copy outside PATH and outside a "
                "located CCP4 is not found"),
    })

    return {"rows": rows,
            "mismatches": [r for r in rows if r["agrees"] is False]}
