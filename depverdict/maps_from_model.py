# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Map coefficients from a model and its observations, with no library.

Every density-gated route needs a map. The usual source is a zero-cycle
REFMAC run, and REFMAC refuses a model containing a component that is
absent from the monomer library ("New ligand has been encountered").
With no other source of map coefficients, an undefined ligand would make
every density-gated protein route unreachable, including a geometry
correction far from the ligand. This module is the other source.

The design rule is that a blocker on a later part of the work does not
block an earlier one. The protein is treated before the ligands, so a
protein route is not stopped by anything a ligand needs.

A component definition cannot stop this route. Structure factors are
computed from element form factors with gemmi's density calculator. An
unknown ligand is a set of atoms with elements, and that is all the
calculation reads: no monomer library, no restraint dictionary, no CCD
entry and no component code.

Limits. These are not the archive's maps and not what a refinement
program writes:

  * No sigma-A weighting. A refinement program writes `2mFo-DFc` with
    `m` and `D` estimated from the free set. This writes `Fo` and
    `Fo-Fc`, both phased by the model. Where the model is good the two
    are close. Where it is poor the unweighted map carries more model
    bias, and that is the regime in which a correction is judged.
  * No bulk solvent correction, so the low-resolution terms are in
    error, most of all at the surface.
  * No scaling beyond a single overall factor.

The route is a fallback and its output says so: the result carries
`route: computed_without_refinement` and the limits, and every record
that consumes it carries them on. A verdict taken on this map is a
weaker statement than the same verdict taken on the archive's map.
"""
from __future__ import annotations

import pathlib

#: Which route produced a map, carried in every record that uses one.
#:
#: Two named values rather than a boolean: the two routes are different
#: measurements, and a flag named `fallback` would read as a difference
#: of degree.
ROUTE_REFINEMENT = "written_by_a_refinement_program"
ROUTE_COMPUTED = "computed_without_refinement"

#: What the computed route lacks, stated once here and quoted by every
#: consumer.
COMPUTED_LIMITS = (
    "no sigma-A weighting: this is Fo and Fo-Fc phased by the model, "
    "not 2mFo-DFc, so it carries more model bias exactly where the "
    "model is poor",
    "no bulk solvent correction, so low-resolution terms are wrong "
    "and the error is largest at the surface",
    "no scaling beyond a single overall factor",
    "it needs no monomer library and no component definition, which "
    "is why it is available when a refinement program refuses the "
    "model",
)


def compute(model: str, observations: str, out_path: str, *,
            observation_kind: str = "amplitude",
            guard=None) -> dict:
    """Write `FWT/PHWT` and `DELFWT/PHDELWT` from the model and data.

    `FWT` is the observed amplitude and `DELFWT` is the observed minus
    the scaled calculated amplitude, both with the model's phase. The
    model is reduced to its first conformer, without hydrogens, before
    the calculation. The cell and space group are the data's.

    Raises rather than returning a partial result: a map is either
    usable by the density gates or it is not, and the written file is
    read back to confirm that it carries all four columns.
    """
    import gemmi

    # Intensities are refused before any file is opened. The refusal
    # concerns the method and not the file, so its message does not
    # depend on which columns a file carries.
    #
    # Converting intensities needs a French-Wilson treatment for weak
    # and negative values. A plain square root biases the weak
    # reflections a difference map is most sensitive to, and no gate in
    # this package would detect that.
    if observation_kind != "amplitude":
        raise RuntimeError(
            f"{observation_kind!r} is not phased by this route: only "
            f"amplitudes are. Supply an amplitude column, or run a "
            f"conversion that applies a French-Wilson treatment. A "
            f"naive square root biases the weak reflections a "
            f"difference map depends on, and nothing here would "
            f"detect it")

    mp = pathlib.Path(model)
    op = pathlib.Path(observations)
    for p, what in ((mp, "model"), (op, "observations")):
        if not p.is_file():
            raise FileNotFoundError(f"{what}: {p}")

    st = gemmi.read_structure(str(mp))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()

    # The observations are read as an MTZ or as the archive's
    # structure-factor mmCIF, through the conversion `refine.refmac`
    # uses, so this route reads whatever the refinement route reads.
    from .run import read_reflections
    mtz, observations_format, read_errors = read_reflections(op)
    if mtz is None:
        raise RuntimeError(
            f"{op} is neither an MTZ nor a readable structure-factor "
            f"mmCIF, so there are no observations to phase: "
            + " | ".join(read_errors))

    # The observation kind is the caller's, amplitude by default, and
    # is not inferred from the file. A file stating both amplitudes and
    # intensities is the ordinary case, and phasing against one is a
    # different measurement from phasing against the other.
    # `depverdict.refine` likewise leaves the choice to the caller. Only
    # amplitudes reach this point, so the list below holds spellings of
    # one quantity and is not a choice between two.
    wanted = (("F", "SIGF"), ("FP", "SIGFP"), ("FOBS", "SIGFOBS"))
    labels = {c.label.upper(): c.label for c in mtz.columns}
    pair = None
    for a, b in wanted:
        if a in labels and b in labels:
            pair = (labels[a], labels[b])
            break
    # A file that states observed amplitudes only as one Friedel pair is
    # read through their mean, as the refinement reads it
    # (`refine.refmac.mean_of_friedel_pairs_in`).
    mean_of_pairs = None
    if pair is None:
        from .refine.refmac import (MEAN_OF_PAIRS_LABELS,
                                    mean_of_friedel_pairs_in)
        mean_of_pairs = mean_of_friedel_pairs_in(mtz)
        if mean_of_pairs is not None:
            pair = tuple(MEAN_OF_PAIRS_LABELS)
    if pair is None:
        raise RuntimeError(
            f"no {observation_kind} column pair was found in "
            f"{op.name}. Looked for "
            + " or ".join("/".join(w) for w in wanted)
            + f". The file states: {sorted(labels)}")


    # Fcalc comes from element form factors, which is the step that
    # needs no library: `DensityCalculatorX` reads each atom's element,
    # position, occupancy and B factor and no component definition.
    #
    # The space group and cell come from the data, not the model.
    # `DensityCalculatorX` needs a space group on the structure, and a
    # model read from mmCIF may carry none, which raises "Missing space
    # group" from inside the grid setup. The data's cell and space group
    # are the ones the map has to be on, so they are taken from there.
    # The model's space group is compared with the data's rather than
    # used: a model and an MTZ that disagree describe different
    # crystals, and no map is written for such a pair.
    if st.spacegroup_hm and mtz.spacegroup is not None:
        _m = gemmi.find_spacegroup_by_name(st.spacegroup_hm)
        if _m is not None and _m.number != mtz.spacegroup.number:
            raise RuntimeError(
                f"the model states space group {st.spacegroup_hm} "
                f"(number {_m.number}) and the data states "
                f"{mtz.spacegroup.hm} (number "
                f"{mtz.spacegroup.number}). These are different "
                f"crystals and no map is written")
    if mtz.spacegroup is None:
        raise RuntimeError(
            f"{op.name} states no space group, so no map can be "
            f"computed from it")
    st.spacegroup_hm = mtz.spacegroup.hm
    if mtz.cell is not None and mtz.cell.is_crystal():
        st.cell = mtz.cell
    st.setup_cell_images()

    dc = gemmi.DensityCalculatorX()
    dc.d_min = mtz.resolution_high()
    dc.rate = 1.5
    # The grid carries its own cell and space group, which are set
    # explicitly. Three details of the gemmi 0.7.5 interface are relied
    # on in this function:
    #
    #   * observations are read with `Mtz.get_value_sigma`, since `Mtz`
    #     has no `get_f_sigf`;
    #   * a structure read from mmCIF needs its cell and space group
    #     set before the grid accepts it;
    #   * the grid's cell and space group are separate from the
    #     structure's, and without them `prepare_asu_data` raises
    #     "Missing space group" even when the structure's are correct.
    dc.set_grid_cell_and_spacegroup(st)
    dc.set_refmac_compatible_blur(st[0])
    dc.put_model_density_on_grid(st[0])
    sf = gemmi.transform_map_to_f_phi(dc.grid, half_l=True)
    calc = sf.prepare_asu_data(dmin=dc.d_min)

    obs = mtz.get_value_sigma(pair[0], pair[1])

    # One overall scale, by least squares on the common reflections.
    # Resolution-dependent scaling is left to a refinement program.
    import math
    cal = {tuple(r.hkl): abs(r.value) for r in calc}
    num = den = 0.0
    n_common = 0
    for r in obs:
        c = cal.get(tuple(r.hkl))
        if c is None or not math.isfinite(r.value.value):
            continue
        num += r.value.value * c
        den += c * c
        n_common += 1
    if n_common < 100:
        raise RuntimeError(
            f"only {n_common} reflection(s) are common to the model's "
            f"calculated set and the observations, which is too few to "
            f"scale. The cell or the resolution range probably do not "
            f"match")
    scale = (num / den) if den else 1.0

    # FWT = Fo phased by the model. DELFWT = (Fo - Fc) phased likewise.
    out = gemmi.Mtz(with_base=True)
    out.spacegroup = mtz.spacegroup
    out.cell = mtz.cell
    out.add_dataset("computed")
    for lab, typ in (("FWT", "F"), ("PHWT", "P"),
                     ("DELFWT", "F"), ("PHDELWT", "P")):
        out.add_column(lab, typ)

    rows = []
    phases = {tuple(r.hkl): r for r in calc}
    for r in obs:
        pc = phases.get(tuple(r.hkl))
        if pc is None or not math.isfinite(r.value.value):
            continue
        fo = r.value.value
        fc = abs(pc.value) * scale
        ph = math.degrees(math.atan2(pc.value.imag, pc.value.real))
        rows.append(list(r.hkl) + [fo, ph, fo - fc, ph])
    if not rows:
        raise RuntimeError(
            "no reflection survived the join between the observations "
            "and the calculated set, so no map was written")
    # `set_data` takes a numpy array. A list of lists raises a
    # `TypeError` that names `ComplexAsuData`, a different overload. The
    # dtype is float32, the MTZ format's own precision, so that the
    # narrowing from float64 is explicit rather than left to the writer.
    import numpy as _np
    out.set_data(_np.asarray(rows, dtype=_np.float32))
    outp = pathlib.Path(out_path)
    outp.parent.mkdir(parents=True, exist_ok=True)
    out.write_to_file(str(outp))

    # Postcondition. The density gates open the file by column label,
    # so the labels are read back from the written file.
    back = gemmi.read_mtz_file(str(outp))
    have = {c.label for c in back.columns}
    need = {"FWT", "PHWT", "DELFWT", "PHDELWT"}
    if not need.issubset(have):
        raise RuntimeError(
            f"the written map lacks {sorted(need - have)}, so the "
            f"density gates cannot open it: {outp}")

    return {
        "output": str(outp),
        "route": ROUTE_COMPUTED,
        "n_reflections": len(rows),
        "n_common_for_scale": n_common,
        "overall_scale": round(scale, 4),
        "d_min": round(dc.d_min, 3),
        "observation_kind": observation_kind,
        "observation_columns": list(pair),
        "mean_amplitude_from_friedel_pairs": mean_of_pairs,
        "observations_format": observations_format,
        "needs_no_library": True,
        "limits": list(COMPUTED_LIMITS),
        "what_this_does_not_say": (
            "that this is equivalent to the archive's map or to one a "
            "refinement program writes. It is Fo and Fo-Fc phased by "
            "the model, with no sigma-A weighting and no bulk solvent "
            "correction, so a verdict taken on it is a verdict on a "
            "cruder map: a WEAKER statement than the same verdict on "
            "the archive's, not an equivalent one"),
    }
