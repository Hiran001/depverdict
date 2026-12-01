#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Offer the unsupported-atom treatments as a decision the depositor owns.

`depverdict` does not decide what is done with an atom the density does
not support, because the action depends on what the component is. A
crystallisation additive may be removed. A ligand the depositor
introduced must be corrected or no longer claimed. A polymer residue is
truncated to its last ordered atom, so the sequence the file declares is
unchanged. These are different operations, and a severity does not
express the difference.

This module builds a choice record, the package's form for a decision
presented to a depositor with its costs, from a density measurement.
`--advise-unsupported` on the command line and `advise_unsupported` on
the server both produce it.

Scope: the options are neither ranked nor recommended. The costs stated
are measured. Not measured locally: what the next validation report
will say about the real-space fit, which the record declares as a gap
so that it is not read as zero.
"""
from __future__ import annotations

from ..checks.density_support import measure
from ..diagnose.density import Maps
from ..geometry.sidechain import plan_truncations
from ..ligand.density import (SOLVENT_QUANTILE, atom_threshold,
                              solvent_baseline)
from .present import choice, cost, fact, option

#: The percentile `ligand.density.atom_threshold` takes the bar at. It
#: is derived from that module's `SOLVENT_QUANTILE`, so the figure this
#: record attributes to that function is the one the function uses.
SOLVENT_PERCENTILE = round(SOLVENT_QUANTILE * 100.0, 2)


def unsupported_choice(ctx, rsrz_outliers: int | None = None):
    """A Choice over what to do with the unsupported atoms, or None.

    `rsrz_outliers` is the count of real-space outliers a validation
    report gives, usually the figure a depositor is responding to. It is
    optional. The contrast between that count and the measured counts is
    stated only when it is supplied.

    Returns None when `measure` places no residue in any of its three
    classes: no unobserved main chain and no unsupported side-chain atom.
    """
    m = measure(ctx)
    dele = sorted(m["unobserved"])
    whole = sorted(m["whole_sidechain"])
    part = sorted(m["partial_sidechain"])
    if not (dele or whole or part):
        return None

    side_atoms = sum(m["rows"][k]["sidechain_atoms"] for k in whole)
    main_atoms = sum(len(m["rows"][k]["mainchain_unsupported"])
                     for k in dele)
    by_chain: dict = {}
    for c, _r, _n in dele + whole:
        by_chain[c] = by_chain.get(c, 0) + 1

    why = []
    if rsrz_outliers is not None:
        why.append(
            f"A real-space outlier and an unsupported atom are "
            f"different measurements. The report gives {rsrz_outliers} "
            f"real-space outliers on this model; measured against this "
            f"map's own empty space, {len(dele)} residues have no "
            f"main-chain density and {len(whole)} have a wholly "
            f"unsupported side chain.")
    else:
        why.append(
            f"{len(dele)} residues have no main-chain density and "
            f"{len(whole)} have a wholly unsupported side chain, "
            f"measured against this map's own empty space.")
    why.append(
        "Removing an atom the experiment does not support is honest. "
        "Removing one it does support is a loss of information, and the "
        "two are told apart only by the measurement.")
    why.append(
        "What to do depends on what the component is, and this package "
        "does not distinguish a crystallisation additive from a ligand "
        "the depositor introduced. That distinction is yours to apply.")

    facts = [
        fact("the bar for an atom being unsupported", round(m["bar"], 4),
             "depverdict.checks.density_support.measure", unit="sigma",
             means=m["how"]),
        fact("the solvent percentile the bar is taken at",
             SOLVENT_PERCENTILE,
             "depverdict.ligand.density.atom_threshold", unit="per cent",
             means="an atom below the level this fraction of genuinely "
                   "empty points falls below is indistinguishable from "
                   "solvent in this map"),
        fact("residues with no main-chain density", len(dele),
             "depverdict.checks.density_support.measure",
             means="three or more of N, CA, C, O below the bar"),
        fact("residues with a wholly unsupported side chain",
             len(whole), "depverdict.checks.density_support.measure"),
        fact("residues with a partly unsupported side chain", len(part),
             "depverdict.checks.density_support.measure"),
        fact("side-chain atoms in the wholly unsupported set",
             side_atoms, "depverdict.checks.density_support.measure"),
        fact("chains they fall in",
             ", ".join(f"{k}: {v}" for k, v in sorted(by_chain.items()))
             or "none",
             "depverdict.checks.density_support.measure"),
    ]
    if rsrz_outliers is not None:
        facts.insert(0, fact(
            "real-space outliers the report gives", rsrz_outliers,
            "the wwPDB validation report",
            means="fits worse than residues of its kind at this "
                  "resolution; NOT a statement that nothing is there"))

    unmeasured = [
        {"label": "the real-space fit of any of these options",
         "reason": "nothing local predicts what the next report will "
                   "say about it.",
         "what_would_supply_it": "submitting the chosen model, which "
                                 "is the only instrument for it"},
        {"label": "whether an unsupported atom is absent, partly "
                  "occupied or misplaced",
         "reason": "the three call for different actions and a single "
                   "density value does not separate them.",
         "what_would_supply_it": "an omit map at each site"},
    ]

    opts = [
        option("leave", "change nothing",
               what_it_asserts="that every modelled atom is worth "
                               "keeping, including those below the bar",
               costs=[
                   cost("residues still carrying unsupported atoms",
                        len(dele) + len(whole) + len(part),
                        by="depverdict.checks.density_support.measure",
                        direction="lower"),
               ],
               reviewer_may_say="that atoms below the solvent level are "
                                "being carried as observations"),
        option("truncate",
               "shorten each wholly unsupported side chain to its last "
               "ordered atom, leaving the main chain alone",
               what_it_asserts="that the backbone was observed and the "
                               "tip was not, which is what the per-atom "
                               "measurement says",
               costs=[
                   cost("side-chain atoms removed", side_atoms,
                        by="depverdict.checks.density_support.measure",
                        direction="lower"),
                   cost("residues affected", len(whole),
                        by="depverdict.checks.density_support.measure",
                        direction="lower"),
                   cost("declared sequence", "unchanged",
                        by="atoms are removed and residues are not, so "
                           "SEQRES is untouched",
                        direction="unchanged is better"),
               ],
               reviewer_may_say="nothing: truncating to the last "
                                "ordered atom is the conventional "
                                "treatment and leaves the sequence "
                                "claim intact"),
    ]

    # Trimming the partly unsupported side chains is a third action,
    # offered whenever a truncation plan has entries. It is the action
    # the measurement most often supports, because a side chain whose
    # tip is absent while its stem is observed is commoner than one
    # absent throughout. When the plan cannot be built the option is
    # still listed: its cost carries the text `not measured` as its
    # value and the reason the plan failed as its source.
    trim = None
    if part:
        try:
            maps = Maps(ctx.maps_path)
            maps.assert_matches_model(ctx.st)
            bar, _step, _how = atom_threshold(solvent_baseline(ctx.st, maps))
            trim = plan_truncations(ctx.st, maps, bar)
        except Exception as exc:                            # noqa: BLE001
            opts.append(option(
                "trim",
                "shorten each partly unsupported side chain at the "
                "deepest atom whose branch covers its unsupported atoms",
                what_it_asserts="NOT MEASURED on this run",
                costs=[cost("atoms removed", "not measured",
                            by="the plan could not be built: %s: %s"
                               % (type(exc).__name__, exc),
                            direction="unknown")],
                reviewer_may_say="that this option was offered without "
                                 "its cost, which is why the cost says "
                                 "so rather than reading as zero"))
    if trim is not None and trim["plan"]:
        opts.append(option(
            "trim",
            "shorten each partly unsupported side chain at the deepest "
            "atom whose branch covers its unsupported atoms, leaving the "
            "main chain alone",
            what_it_asserts="that the stem of each side chain was "
                            "observed and its tip was not, which is "
                            "what the per-atom measurement says",
            costs=[
                cost("side-chain atoms removed", trim["atoms_to_remove"],
                     by="depverdict.geometry.sidechain.plan_truncations",
                     direction="lower"),
                cost("residues affected", len(trim["plan"]),
                     by="depverdict.geometry.sidechain.plan_truncations",
                     direction="lower"),
                cost("supported atoms removed with them",
                     trim["supported_atoms_removed"],
                     by="the cut removes a branch, so where two branches "
                        "are weak their common ancestor is CB and both "
                        "go",
                     direction="lower"),
                cost("residues no cut could express",
                     len(trim["skipped"]),
                     by="depverdict.geometry.sidechain.plan_truncations",
                     direction="lower"),
                cost("declared sequence", "unchanged",
                     by="atoms are removed and residues are not, so "
                        "SEQRES is untouched",
                     direction="unchanged is better"),
            ],
            reviewer_may_say="that a branch cut can remove a supported "
                             "atom sharing a stem with an unsupported "
                             "one, which is counted above rather than "
                             "absorbed"))
    if dele:
        opts.append(option(
            "truncate_and_delete",
            "truncate as above, and additionally delete the residues "
            "with no main-chain density",
            what_it_asserts="that those residues were not observed at "
                            "all",
            costs=[
                cost("side-chain atoms removed", side_atoms,
                     by="depverdict.checks.density_support.measure",
                     direction="lower"),
                cost("whole residues removed", len(dele),
                     by="depverdict.checks.density_support.measure",
                     direction="lower"),
                cost("main-chain atoms removed with them", main_atoms,
                     by="depverdict.checks.density_support.measure",
                     direction="lower"),
                cost("chain breaks introduced", len(dele),
                     by="one per deleted residue unless it is terminal",
                     direction="lower"),
            ],
            reviewer_may_say="that a gap mid-chain is a stronger claim "
                             "than a truncated side chain and wants the "
                             "density shown"))

    return choice(
        "What should be done with the atoms the density does not "
        "support?",
        whose="the depositor",
        why_asked=why, facts=facts, options=opts,
        not_measured_but_bears_on_it=unmeasured,
        default_if_unanswered="leave, because removing an atom is not "
                              "reversible by the reader of a deposited "
                              "file")
