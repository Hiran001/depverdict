# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Local clash detection, so water triage works before deposition.

The wwPDB validation report is the authority on clashes, but it is issued only
after submission, and unpublished work is not always free to leave the
machine. This computes the same quantity locally, so that waters can be
triaged before anything is submitted.

A clash here is a van der Waals overlap: how far two non-bonded atoms are inside
the sum of their radii. That is the same definition the validation report uses,
so the numbers are comparable, but they are not identical: the report uses
MolProbity with explicit hydrogens, and this works on heavy atoms, so it is
expected to be the more conservative of the two.

Hydrogen bonds are excluded, otherwise every well-placed water counts as a clash
against the residue it is bonded to.
"""
from __future__ import annotations

import gemmi

from .. import symmetry

# Heavy-atom van der Waals radii, Angstrom.
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
       "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98,
       "NA": 2.27, "MG": 1.73, "K": 2.75, "CA": 2.31, "ZN": 1.39,
       "MN": 1.61, "FE": 1.56, "CU": 1.40, "SE": 1.90}
DEFAULT_VDW = 1.70

# A water donating or accepting an H bond sits well inside the vdW sum by
# design. Contacts between a water O and a polar partner closer than this are
# treated as bonding, not clashing.
HBOND_MAX = 3.5
POLAR = {"N", "O", "S"}
WATER_NAMES = {"HOH", "DOD", "WAT"}

# Overlap below this is a close contact, not a clash, and is not counted.
#
# Without a floor, n_clashes counts chemically normal geometry. A water
# hydrogen-bonded to a backbone carbonyl oxygen necessarily sits about 2.9 A
# from that same carbonyl carbon, which is 0.35 A inside the C plus O van der
# Waals sum. Excluding the hydrogen bond itself does not help, because the
# contact is with a different atom of the same residue. In one 2.73 A
# structure, 43 of 108 waters would count as clashing on such contacts
# alone.
#
# 0.4 A is MolProbity's clash convention, so the count stays comparable with
# the number in a wwPDB validation report.
CLASH_FLOOR = 0.4


def _radius(atom) -> float:
    return VDW.get(atom.element.name.upper(), DEFAULT_VDW)


def water_clashes(st, search_radius: float = 4.0) -> dict:
    """Map (chain, resnum) -> clash summary for every water in the model.

    Returns the same shape the validation-report path produces, so triage can
    consume either source without knowing which it got.
    """
    st = st.clone()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    model = st[0]
    ns = symmetry.neighbor_search(st, search_radius)

    out = {}
    for chain in model:
        for res in chain:
            if res.name.strip().upper() not in WATER_NAMES:
                continue
            worst, n, partners = 0.0, 0, []
            for atom in res:
                for mark in ns.find_atoms(atom.pos, "\0", radius=search_radius):
                    cra = mark.to_cra(model)
                    if cra.residue.seqid.num == res.seqid.num \
                            and cra.chain.name == chain.name:
                        continue                      # itself
                    # The distance is taken through the symmetry image the
                    # search found. `cra.atom.pos` is the asymmetric-unit
                    # position, so a raw distance for a symmetry contact is
                    # the distance to a different place. Measured over
                    # 3,167 waters in 13 deposited entries, the raw distance
                    # misses 4 of 4 symmetry-mediated water clashes and
                    # produces no false positives.
                    d = st.cell.find_nearest_pbc_image(
                        atom.pos, cra.atom.pos, mark.image_idx).dist()
                    if d <= 0.0:
                        continue
                    other_is_water = cra.residue.name.strip().upper() in WATER_NAMES
                    # Hydrogen bonding, not clashing.
                    if d <= HBOND_MAX and cra.atom.element.name.upper() in POLAR:
                        continue
                    overlap = (_radius(atom) + _radius(cra.atom)) - d
                    if overlap >= CLASH_FLOOR:
                        n += 1
                        partners.append({
                            "partner": f"{cra.chain.name}/{cra.residue.name}"
                                       f"{cra.residue.seqid.num}/{cra.atom.name}",
                            "distance_A": round(d, 2),
                            "overlap_A": round(overlap, 2),
                            "partner_is_water": other_is_water,
                        })
                        worst = max(worst, overlap)
            partners.sort(key=lambda p: -p["overlap_A"])
            out[(chain.name, res.seqid.num)] = {
                "n_clashes": n,
                "worst_clash": round(worst, 2),
                "partners": partners[:4],
            }
    return out


from ..diagnose.density import UncheckedFrame as _UncheckedFrame


def as_report_residues(st, clashes: dict | None = None,
                       maps=None) -> list[dict]:
    """Build records in the shape `waters.triage` expects, from local data only.

    This is the no-validation-report path. Density fields are populated from
    maps when supplied, and left as None otherwise, so triage simply does not
    apply the criteria it has no evidence for.
    """
    clashes = clashes if clashes is not None else water_clashes(st)
    rows = []
    for chain in st[0]:
        for res in chain:
            if res.name.strip().upper() not in WATER_NAMES:
                continue
            c = clashes.get((chain.name, res.seqid.num),
                            {"n_clashes": 0, "worst_clash": 0.0, "partners": []})
            row = {
                "chain": chain.name, "resnum": res.seqid.num,
                "resname": res.name, "altcode": "",
                "rsrz": None, "rscc": None, "rsr": None, "ediam": None,
                "owab": round(sum(a.b_iso for a in res) / max(len(res), 1), 2),
                "rama": "", "rota": "",
                "n_clashes": c["n_clashes"], "worst_clash": c["worst_clash"],
                "clash_partners": c["partners"],
                "bonds_rmsz": None, "angles_rmsz": None,
            }
            if maps is not None:
                try:
                    b, d = maps.at(res[0].pos)
                    row["_map_2fofc"] = b
                    row["_map_fofc"] = d
                except _UncheckedFrame:
                    # An unchecked frame is a caller error and not a data
                    # condition, so it is raised rather than recorded.
                    # Recording it would turn a map that was never matched
                    # to this model into a column of `None`s, which a
                    # caller reading the rows could not tell from a map
                    # that carried no density there.
                    raise
                except Exception as e:
                    # Recorded rather than dropped, for the same reason as in
                    # waters.triage: a caller who passed maps did so to have
                    # the density used, and silence here is indistinguishable
                    # from a density value that said nothing.
                    row["_map_error"] = f"{type(e).__name__}: {e}"
            rows.append(row)
    return rows
