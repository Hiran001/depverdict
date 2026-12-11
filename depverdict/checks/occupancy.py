# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Occupancy, over every atom in the model.

`ligand.occupancy` walks ligand instances and reads their heavy atoms, so
hydrogens, protein residues and waters are outside it. This check reads
every atom. REFMAC writes occupancy 0 for a polar hydrogen on SER, THR,
TYR, CYS or HIS, where the data does not determine which way a hydroxyl
points, and those atoms are carried into a deposition package unless a
check reports them.

An atom at occupancy zero is a BLOCKER here, not a WARNING. Its
contribution to Fcalc is scaled by its occupancy, so it contributes
exactly nothing: it is a coordinate with no experimental support in a
file that will be read as a measurement. Removing it cannot change R or
R-free, so deleting it has no cost and no refinement is owed afterwards.

The same argument does not extend to the other hydrogens. An atom at
occupancy 1 does contribute, so stripping all hydrogens would move R
away from the refined value. This check says nothing about them.
"""
from __future__ import annotations

import collections

from .registry import (check, Finding, Context, BLOCKER, WARNING, INFO,
                       UNCHECKED)

#: An altloc group whose occupancies sum this far from 1.0 is reported.
#: Not a blocker: a partially occupied site is legitimate and common.
_ALTLOC_SUM_TOLERANCE = 0.02


def _atoms(ctx):
    """Every atom, with enough identity to name it in a finding."""
    st = getattr(ctx, "st", None) or getattr(ctx, "structure", None)
    if st is None:
        return None
    try:
        model = st[0]
    except Exception:                                    # noqa: BLE001
        return None
    out = []
    for ch in model:
        for res in ch:
            for at in res:
                out.append((ch.name, res.seqid.num, res.name, at))
    return out


def _summarise(rows, limit=8):
    """Name the first few, and count the rest by residue name.

    A long list of atom names is summarised so that the finding stays
    readable.
    """
    named = ", ".join(f"{c}/{n} {rn} {at.name}" for c, n, rn, at in rows[:limit])
    if len(rows) > limit:
        kinds = collections.Counter(rn for _, _, rn, _ in rows)
        named += ("; and " + str(len(rows) - limit) + " more, by residue: "
                  + ", ".join(f"{k} {v}" for k, v in kinds.most_common(6)))
    return named


#: The words that end the summary of the zero-occupancy finding. The check
#: writes them and `is_zero_occupancy_finding` reads them, so the finding
#: is told apart from the negative and above-one findings the same check
#: emits under the same name.
ZERO_OCCUPANCY_SUMMARY = ("atom(s) at occupancy 0, which contribute "
                          "nothing to the structure factors")


def is_zero_occupancy_finding(f) -> bool:
    """Whether a finding (a `Finding` or its dict) is this check's
    zero-occupancy BLOCKER."""
    d = f if isinstance(f, dict) else getattr(f, "__dict__", {})
    return (d.get("check") == "format.occupancy"
            and str(d.get("severity", "")).upper() == "BLOCKER"
            and str(d.get("summary", "")).endswith(ZERO_OCCUPANCY_SUMMARY))


@check("format.occupancy")
def occupancy(ctx: Context) -> list[Finding]:
    """Occupancies that are not physical, over the whole model."""
    rows = _atoms(ctx)
    if rows is None:
        return [Finding(
            "format.occupancy", UNCHECKED,
            "no structure was available, so occupancies were not read",
            evidence="the model did not parse into coordinates here",
            fix="`format.parses` reports why. Nothing about occupancy is "
                "established either way by this run.",
            where=getattr(ctx, "model_path", ""))]
    if not rows:
        # NOT A PASS. An empty model is not a model with good
        # occupancies, so it is reported at UNCHECKED.
        return [Finding(
            "format.occupancy", UNCHECKED,
            "the model holds no atoms, so no occupancy was examined",
            evidence="0 atoms",
            fix="Nothing is established about occupancy here. Check the "
                "model is the one you meant to pass.",
            where=getattr(ctx, "model_path", ""))]

    out = []
    zero = [r for r in rows if r[3].occ == 0.0]
    negative = [r for r in rows if r[3].occ < 0.0]
    over = [r for r in rows if r[3].occ > 1.0]

    if zero:
        n_h = sum(1 for r in zero if r[3].element.name in ("H", "D"))
        out.append(Finding(
            "format.occupancy", BLOCKER,
            f"{len(zero)} {ZERO_OCCUPANCY_SUMMARY}",
            evidence=_summarise(zero)
                     + f" | {n_h} hydrogen(s), {len(zero) - n_h} other",
            fix="Remove them. An atom's contribution to Fcalc is scaled "
                "by its occupancy, so an atom at 0 contributes exactly "
                "nothing and deleting it cannot change R or R-free: no "
                "re-refinement is owed. Refinement programs write "
                "occupancy 0 for a hydroxyl hydrogen whose orientation "
                "the data does not determine, and those are carried into "
                "the deposition unless they are taken out. This does NOT "
                "argue for stripping the other hydrogens: at occupancy 1 "
                "they do contribute, and removing them would move R away "
                "from the refined value.",
            where=getattr(ctx, "model_path", "")))

    if negative:
        out.append(Finding(
            "format.occupancy", BLOCKER,
            f"{len(negative)} atom(s) at negative occupancy",
            evidence=_summarise(negative),
            fix="Negative occupancy is not physical. It is usually an "
                "unrestrained refinement or a conversion artefact.",
            where=getattr(ctx, "model_path", "")))

    if over:
        out.append(Finding(
            "format.occupancy", BLOCKER,
            f"{len(over)} atom(s) with occupancy above 1.0",
            evidence=_summarise(over),
            fix="Occupancy above unity is not physical and OneDep "
                "rejects it.",
            where=getattr(ctx, "model_path", "")))

    # Alternative conformations whose occupancies do not close.
    groups: dict = collections.defaultdict(list)
    for c, n, rn, at in rows:
        alt = (at.altloc or "").replace("\x00", "").strip()
        if alt:
            groups[(c, n, rn, at.name)].append(at.occ)
    # The sum is tested only over groups of two or more conformers that
    # each scatter. Two cases are left out:
    #
    #   a single conformer below 1.0 is a partially occupied site,
    #   legitimate and common, above all for a water;
    #
    #   a group whose alternates are all at occupancy 0 is already the
    #   blocker above.
    def _real(v):
        nz = [o for o in v if o > 0.0]
        return (len(nz) >= 2
                and abs(sum(nz) - 1.0) > _ALTLOC_SUM_TOLERANCE)

    bad = {k: [o for o in v if o > 0.0]
           for k, v in groups.items() if _real(v)}
    if bad:
        worst = sorted(bad.items(), key=lambda kv: abs(sum(kv[1]) - 1.0),
                       reverse=True)[:6]
        out.append(Finding(
            "format.occupancy", WARNING,
            f"{len(bad)} group(s) of two or more alternative "
            f"conformations whose occupancies do not sum to 1.0",
            evidence="; ".join(
                f"{c}/{n} {rn} {an} sums to {sum(v):g}"
                for (c, n, rn, an), v in worst),
            fix="Not a blocker. A single partially occupied conformer is "
                "legitimate and is NOT reported here; this is two or more "
                "conformers that each scatter and do not close, which "
                "usually means one was deleted without its partners being "
                "re-refined, or a third conformer is missing.",
            where=getattr(ctx, "model_path", "")))

    if not out:
        # The count reported is the number of groups tested. `groups`
        # holds every atom carrying an altloc, while `_real` above tests
        # only the groups with two or more scattering conformers, so the
        # sentence says how many of the groups were summed.
        tested = sum(1 for v in groups.values()
                     if len([o for o in v if o > 0.0]) >= 2)
        out.append(Finding(
            "format.occupancy", INFO,
            f"every one of {len(rows)} atom(s) carries a physical "
            f"occupancy",
            evidence=f"none at 0, none negative, none above 1.0, and the "
                     f"{tested} of {len(groups)} altloc group(s) carrying "
                     f"two or more scattering conformers all sum to 1.0 "
                     f"within {_ALTLOC_SUM_TOLERANCE}; a single partial "
                     f"conformer is legitimate and is not summed",
            fix="",
            where=getattr(ctx, "model_path", "")))
    return out
