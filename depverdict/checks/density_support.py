#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Which modelled atoms the experiment does not support, over every
class of atom in the model.

This is a different question from the one a real-space outlier answers.
A real-space Z outlier says a residue fits its density worse than
residues of its kind at this resolution. It does not say there is
nothing there. On one two-chain model the archive reports more than a
hundred such residues, most of them in one chain, in a few contiguous
runs covering a large part of a chain whose partner is ordered
throughout. The same model carries a few residues whose main chain is
unsupported and more whose side chain is unsupported entirely.

The two questions are therefore kept apart, and this one is measured
per atom, so that a residue with an ordered backbone and a disordered
tip is reported as a tip and not as a residue.

The bar is measured from the map's own empty space, through
`ligand.density.solvent_baseline` and `atom_threshold`. It is not the
0.6 sigma constant that the polymer and water paths use. That module's
own measurement finds that the fraction of genuinely empty points
exceeding 0.6 sigma varies fifty-fold across six entries and is not
predicted by resolution. On the two maps examined the measured bar is
0.8283 and 0.7928 sigma, so the constant understates what is
unsupported: at 0.6 the model above has 2 unsupported main chains where
the measured bar gives 5.

Where the bar cannot be measured the constant is used, and the evidence
of the finding says which was applied, because a verdict against a
borrowed constant and a verdict against this map's own solvent are
different claims.

This check reports and does not decide. What to do about an unsupported
atom depends on what the component is, and the three classes take
different actions: a crystallisation additive may be removed, a ligand
the depositor introduced must be corrected or no longer claimed, and
a polymer residue is truncated to its last ordered atom rather than
deleted, so the sequence it declares is unchanged. That decision is the
depositor's, and `depverdict.advise` is where it is offered.
"""
from __future__ import annotations

from ..diagnose.density import Maps
from .registry import Context, Finding, INFO, WARNING, check

#: Backbone atom names. A residue is a candidate for removal only when
#: these are unsupported, because a residue with no backbone density was
#: not observed at all.
MAINCHAIN = frozenset({"N", "CA", "C", "O", "OXT"})
#: How many main-chain atoms must be unsupported before the residue is
#: reported as unobserved rather than as a weak one. Three of five is a
#: majority of what a residue has, and a single weak carbonyl is common
#: and is not reported as an unobserved residue.
MAINCHAIN_MIN = 3
#: Fallback, used only when this map's own solvent cannot be
#: characterised, and named in the evidence wherever it is used.
WEAK_FALLBACK = 0.6
WATERS = frozenset({"HOH", "DOD", "WAT"})


def _bar(st, maps) -> tuple:
    """(threshold in sigma, how it was obtained).

    When the fallback constant is used, the second element says so and
    gives the reason.
    """
    try:
        from ..ligand.density import atom_threshold, solvent_baseline
        t = atom_threshold(solvent_baseline(st, maps))
        return float(t[0]), f"measured from this map's own empty space: {t[2]}"
    except Exception as exc:                            # noqa: BLE001
        return (WEAK_FALLBACK,
                f"the {WEAK_FALLBACK} sigma CONSTANT, because this map's "
                f"solvent could not be characterised "
                f"({type(exc).__name__}: {exc}). A verdict against a "
                f"borrowed constant is a different claim from one "
                f"against this map")


def measure(ctx: Context) -> dict:
    """Per-residue unsupported atoms, classified, with the bar applied.

    A residue is `unobserved` when at least `MAINCHAIN_MIN` of its
    main-chain atoms are below the bar, `whole_sidechain` when every
    side-chain atom is, and `partial_sidechain` when some are. The
    classes are exclusive and are assigned in that order. Hydrogens are
    not sampled. Raises when the map is not of this model.
    """
    st, maps = ctx.st, Maps(ctx.maps_path)
    maps.assert_matches_model(st, model_path=ctx.model_path or None)
    bar, how = _bar(st, maps)
    rows, skipped = {}, []
    for ch in st[0]:
        for res in ch:
            main, side, n_side = [], [], 0
            for at in res:
                if at.element.name in ("H", "D"):
                    continue
                sig2, _d = maps.at(at.pos)
                if at.name in MAINCHAIN:
                    if sig2 < bar:
                        main.append(at.name)
                else:
                    n_side += 1
                    if sig2 < bar:
                        side.append(at.name)
            if not n_side and not main and not side:
                skipped.append(f"{ch.name}/{res.seqid.num} {res.name}")
                continue
            if main or side:
                rows[(ch.name, res.seqid.num, res.name)] = {
                    "mainchain_unsupported": main,
                    "sidechain_unsupported": side,
                    "sidechain_atoms": n_side,
                    "is_water": res.name in WATERS,
                }
    unobserved = {k: v for k, v in rows.items()
                  if len(v["mainchain_unsupported"]) >= MAINCHAIN_MIN}
    whole_side = {k: v for k, v in rows.items()
                  if k not in unobserved and v["sidechain_atoms"]
                  and len(v["sidechain_unsupported"])
                  == v["sidechain_atoms"]}
    partial = {k: v for k, v in rows.items()
               if k not in unobserved and k not in whole_side
               and v["sidechain_unsupported"]}
    return {"bar": bar, "how": how, "rows": rows,
            "unobserved": unobserved, "whole_sidechain": whole_side,
            "partial_sidechain": partial,
            "residues_with_no_sampleable_atom": skipped}


@check("density.unsupported_atoms", requires=("maps",))
def unsupported_atoms(ctx: Context) -> list[Finding]:
    """Atoms the map does not support, counted and never acted on."""
    if ctx.st is None:
        return []
    try:
        m = measure(ctx)
    except Exception as exc:                            # noqa: BLE001
        # A map that could not be sampled is the same state as no map, so
        # it is reported as UNCHECKED. `measured=False` alone would not
        # place this check in the could-not-run list: the coverage line is
        # built from `severity == "UNCHECKED"`, and the flag has one
        # consumer in the package, gated on MODEL_AWARE_CHECKS, which this
        # check is not in. An INFO finding would be left out of the default
        # report and of that list, so a map of another crystal would count
        # as better coverage than no map at all.
        from .registry import UNCHECKED
        return [Finding(
            "density.unsupported_atoms", UNCHECKED,
            "did not run: the density could not be sampled, so no atom was "
            "assessed",
            evidence=f"{type(exc).__name__}: {exc}",
            measured=False,
            fix="supply map coefficients computed from THIS model",
            where=ctx.model_path)]

    n_un, n_whole = len(m["unobserved"]), len(m["whole_sidechain"])
    n_part = len(m["partial_sidechain"])
    if not (n_un or n_whole or n_part):
        return [Finding(
            "density.unsupported_atoms", INFO,
            f"every modelled atom is supported at {m['bar']:.4f} sigma",
            evidence=f"the bar is {m['how']}",
            measured=True, where=ctx.model_path)]

    def _list(d, n=8):
        return ", ".join(f"{c}/{r} {nm}" for (c, r, nm) in list(d)[:n])

    out = [Finding(
        "density.unsupported_atoms", WARNING,
        f"{n_un} residue(s) have no main-chain density, {n_whole} have "
        f"a wholly unsupported side chain and {n_part} a partly "
        f"unsupported one",
        evidence=(f"the bar is {m['how']}. "
                  f"unobserved: {_list(m['unobserved']) or 'none'}. "
                  f"whole side chain: "
                  f"{_list(m['whole_sidechain']) or 'none'}."),
        measured=True,
        fix="this is a REPORT and not an instruction. What to do "
            "depends on what the component is: a crystallisation "
            "additive may be removed, a ligand the depositor "
            "introduced must be corrected or its claim withdrawn, and "
            "a polymer residue is truncated to its last ordered atom "
            "so the declared sequence is unchanged. Run --advise-"
            "unsupported for the options with their measured costs.",
        where=ctx.model_path)]
    return out
