# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Crystallization additives the validation report flags, as removal
candidates for the decision loop.

An additive is a component of the crystallization or cryoprotection
conditions with no part in the protein's chemistry: the non-metal salts,
cryoprotectants, precipitants and buffers of `ADDITIVES`. A monatomic ion
is not one of them here; ions are reviewed against their own difference
density by the policy's ion branch.

A modelled additive is a removal CANDIDATE where the validation report
flags it (`CANDIDATE_RULE`). A candidate is a selection and not a verdict:
deleting it asserts that nothing belongs at its site, so the decision loop
keeps the deletion only where every vacated atom's site is empty in the map
recomputed without it (`orchestrate.driver.vacated_water_sites`), and only
where nothing the cycle judge guards gets worse.

THE VETO. A component the file declares the SUBJECT OF INVESTIGATION in
`_pdbx_entity_instance_feature` is never a candidate, whatever its code: an
additive code can name the compound a study is about. A file that carries
no such declaration cannot say which component is studied, so no additive
of it is a candidate (`subject_of_investigation`). A biological ligand
outside `ADDITIVES` is never a candidate.
"""
from __future__ import annotations

#: The crystallization additives that may be removal candidates: the
#: non-metal salts, cryoprotectants and precipitants, and buffers of
#: `depverdict.components`, monatomic halides excepted.
ADDITIVES = frozenset((
    # salts
    "SO4", "PO4", "NO3", "ACT", "FMT", "CIT", "FLC", "TLA", "MLI", "SCN",
    "AZI",
    # cryoprotectants and precipitants
    "GOL", "EDO", "PEG", "PG4", "P6G", "1PE", "2PE", "PGE", "MPD", "BU1",
    "BU2", "BU3", "PDO", "IPA", "EOH", "MOH", "DMS", "ACN", "ACM", "URE",
    "GAI",
    # buffers
    "EPE", "MES", "TRS", "BTB", "B3P", "IMD", "CAC", "PIN", "MPO", "TAR",
    "ADA"))

#: Below this report RSCC a clashing additive is a candidate.
RSCC_FLAGGED = 0.80
#: Below this report RSCC an additive is a candidate whatever its contacts.
RSCC_POOR = 0.60

CANDIDATE_RULE = (
    "an additive (ADDITIVES) the validation report lists in a clash with a "
    "polymer residue and scores below RSCC %.2f, or scores below RSCC %.2f "
    "whatever its contacts; never a component the file declares the subject "
    "of investigation, and none in a file that declares no subject"
    % (RSCC_FLAGGED, RSCC_POOR))

SOI = "SUBJECT OF INVESTIGATION"


def subject_of_investigation(block) -> dict:
    """The components an mmCIF block declares the subject of investigation
    in `_pdbx_entity_instance_feature`. `declared: False` where the block
    carries no such category, which is not a declaration that no component
    is studied."""
    t = block.find("_pdbx_entity_instance_feature.",
                   ["feature_type", "?comp_id", "?auth_comp_id"])
    if not t or not len(t):
        return {"declared": False, "components": []}
    comps = set()
    for row in t:
        if SOI in (row.str(0) or "").upper():
            for i in (1, 2):
                if row.has(i) and row.str(i):
                    comps.add(row.str(i).strip().upper())
    return {"declared": True, "components": sorted(comps)}


def candidates(rows: list, soi: dict) -> dict:
    """The report-flagged additives of `rows` (the report's own residue
    rows, `ValidationReport.rows()`), under `CANDIDATE_RULE` and the veto
    `soi` (`subject_of_investigation`).

    Returns `candidates` (each `chain/resnum`, the component, its grounds
    and RSCC), `vetoed` (the flagged additives the declaration kept) and
    `why_none` where the file's declaration stops every candidate.
    """
    by_cid: dict = {}
    for r in rows or []:
        for cid in r.get("clash_ids") or []:
            by_cid.setdefault(cid, []).append(r)
    out = {"rule": CANDIDATE_RULE, "candidates": [], "vetoed": [],
           "why_none": None}
    flagged = []
    for r in rows or []:
        comp = (r.get("resname") or "").strip().upper()
        if comp not in ADDITIVES or (r.get("seq") not in (None, "", ".")):
            continue
        rscc = r.get("rscc")
        poly = any(p is not r and p.get("seq") not in (None, "", ".")
                   for cid in r.get("clash_ids") or []
                   for p in by_cid.get(cid, []))
        grounds = []
        if r.get("n_clashes") and poly and rscc is not None \
                and rscc < RSCC_FLAGGED:
            grounds.append("clash_with_polymer_and_rscc_below_flagged")
        if rscc is not None and rscc < RSCC_POOR:
            grounds.append("rscc_below_poor")
        if grounds:
            flagged.append({"where": f"{r.get('chain')}/{r.get('resnum')}",
                            "chain": r.get("chain"),
                            "resnum": r.get("resnum"), "comp": comp,
                            "grounds": grounds, "rscc": rscc})
    if not soi.get("declared"):
        out["vetoed"] = flagged
        out["why_none"] = (
            "the file declares no subject of investigation "
            "(_pdbx_entity_instance_feature), so it cannot say which "
            "component is studied, and no additive is a candidate")
        return out
    studied = set(soi.get("components") or ())
    for f in flagged:
        (out["vetoed"] if f["comp"] in studied
         else out["candidates"]).append(f)
    return out
