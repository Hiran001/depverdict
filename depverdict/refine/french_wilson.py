# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Intensities converted to amplitudes by the French-Wilson procedure.

The archive asks a depositor for merged intensities, and many reflection
files carry nothing else. REFMAC refines against amplitudes on its ordinary
path (`refine.refmac.run` refuses a file of intensities and says why), so a
run given intensities only converts them once, here, before anything reads
them, and every refinement and every state measurement of the run then reads
the converted file.

The conversion is CCP4's `ctruncate`, which applies the French and Wilson
(1978) treatment: a weak or negative intensity becomes a positive amplitude
estimated under a Wilson prior, or under a flat prior where the program finds
translational NCS or twinning. A plain square root would bias exactly the
weak reflections a difference map is most sensitive to, and nothing
downstream would detect it, so no other conversion is offered.

What is checked on the output, not on the program's exit status:

  * every reflection carrying a measured intensity carries an amplitude,
    up to `MAX_LOST_FRACTION`, and the count lost is recorded;
  * no reflection appears that the input did not carry;
  * the free-set flag of every reflection is the input's own, compared per
    index, and the flag designates a test set (at least two values);
  * the written file carries exactly H, K, L, the free flag, F and SIGF, so
    no later reader can take an intensity column for the observation;
  * the written file, read back by the refinement's own reader of a test
    flag, yields `FreeR_flag` with every reflection's flag equal to the
    input's at the same index, and the same count per flag value.

The free-set flag is found by the refinement's own rule,
`refine.refmac.free_flag_column`: the refinement's labels in its order,
exact and case-sensitive, then the one integer column in the observation's
dataset whose values look like a flag. A file the refinement would read a
free set from is a file this conversion carries one from, whatever the
column is called. Where two or more integer columns could each be the flag
and none carries a recognized label, the conversion refuses, as the
refinement does for the same file, rather than write a file with no free
set.

The record names the program, its version, the command, the prior the
program reports using, its twinning and translational-NCS statements (read,
never acted on), the input and output digests, and the counts. The
conversion is a data-reduction step with its own choices, which is why it is
recorded rather than done silently.

ON NOTHING: a file that already states observed amplitudes, and a caller who
chose amplitudes, are SILENT (`needs_conversion` returns None and nothing is
written). A file carrying neither amplitudes nor intensities is not this
module's to judge and is left to the refinement's own refusal.
"""
from __future__ import annotations

import hashlib
import pathlib
import re

import gemmi

from .. import ccp4
from ..safety import ReadOnlyGuard, safe_destination
from .refmac import free_flag_column

#: Where a run writes the conversion, inside its own directory.
DIRNAME = "reflections_converted"

#: The program and the published procedure.
PROGRAM = "ctruncate"
PROCEDURE = ("French and Wilson (1978) Acta Cryst. A34, 517-525, as "
             "implemented by CCP4 ctruncate")

#: The largest fraction of measured reflections the conversion may lose.
#: ctruncate returns an amplitude for every measured intensity it accepts;
#: a few extreme negative intensities can be rejected. More than this means
#: the output is not a conversion of the input, and the run does not use it.
MAX_LOST_FRACTION = 0.005

#: The labels written for the converted observation.
OUT_LABELS = ("F", "SIGF")
FREE_LABEL = "FreeR_flag"

#: Column labels by MTZ type: J mean intensity, K anomalous intensity, Q and
#: M their sigmas, F and G amplitudes (G anomalous), I an integer flag.
_MEAN_I = ("J", "Q")
_ANOM_I = ("K", "M")

#: The map-coefficient labels that carry type F and are never an observation.
_NOT_OBSERVED_F = frozenset({
    "FWT", "DELFWT", "2FOFCWT", "FOFCWT", "FC", "FC_ALL", "FC_ALL_LS",
    "FCALC", "F-model", "FMODEL", "2FOFCWT_no_fill", "FWT_no_fill"})


class ConversionFailed(RuntimeError):
    """The intensities could not be converted, or the output failed a
    postcondition. Nothing is used from a failed conversion."""


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _read(path):
    from ..run import read_reflections
    mtz, fmt, errors = read_reflections(path)
    if mtz is None:
        raise ConversionFailed(
            f"{path} is neither an MTZ nor a readable structure-factor "
            f"mmCIF: " + " | ".join(errors))
    return mtz, fmt


def _read_for_conversion(path):
    """`(mtz, format, test_set)`: `_read`, with the deposited test set of a
    structure-factor mmCIF carried in the convention the refinement reads
    (`refine.refmac.reflections_for_refinement`), since the converted file
    carries the input's flag to every refinement of the run."""
    from .refmac import TestSetNotIdentified, reflections_for_refinement
    try:
        mtz, fmt, errors, test_set = reflections_for_refinement(path)
    except TestSetNotIdentified as exc:
        raise ConversionFailed(str(exc)) from exc
    if mtz is None:
        raise ConversionFailed(
            f"{path} is neither an MTZ nor a readable structure-factor "
            f"mmCIF: " + " | ".join(errors))
    return mtz, fmt, test_set


def columns(mtz) -> dict:
    """The observation and flag columns of `mtz`, by kind.

    `amplitudes` lists observed amplitude columns (type F, not a map
    coefficient, or a G pair); `mean_intensity` is (I, SIGI) or None;
    `anomalous_intensity` is (I(+), SIGI(+), I(-), SIGI(-)) or None; `free`
    is the flag label or None, found by `refmac.free_flag_column` within the
    dataset of the intensity column; `free_how` says how, and
    `free_ambiguous` lists the candidates where more than one column could
    be the flag and none was taken.
    """
    types = {c.label: c.type for c in mtz.columns}
    amps = [lab for lab, t in types.items()
            if (t == "F" and lab not in _NOT_OBSERVED_F) or t == "G"]
    mean = None
    for lab, t in types.items():
        if t == _MEAN_I[0]:
            if types.get("SIG" + lab) == _MEAN_I[1]:
                mean = (lab, "SIG" + lab)
                break
    anom = None
    for lab, t in types.items():
        if t == _ANOM_I[0] and "(+)" in lab:
            m = lab.replace("(+)", "(-)")
            sp, sm = "SIG" + lab, "SIG" + m
            if types.get(m) == _ANOM_I[0] and types.get(sp) == _ANOM_I[1] \
                    and types.get(sm) == _ANOM_I[1]:
                anom = (lab, sp, m, sm)
                break
    obs = mean[0] if mean else (anom[0] if anom else None)
    ds = mtz.column_with_label(obs).dataset_id if obs else None
    fr = free_flag_column(mtz, ds)
    return {"amplitudes": amps, "mean_intensity": mean,
            "anomalous_intensity": anom, "free": fr["label"],
            "free_how": fr["how"], "free_ambiguous": fr["ambiguous"]}


def needs_conversion(reflections, observation: str | None = None):
    """Why this run's reflections must be converted, or None.

    A conversion is needed where the file states intensities and no
    observed amplitude, or where the caller chose `observation='intensity'`
    and the file states intensities. A file that also carries amplitudes,
    with no choice made, is refined against its amplitudes as before.
    """
    if not reflections or observation == "amplitude":
        return None
    mtz, fmt = _read(reflections)
    cols = columns(mtz)
    have_i = bool(cols["mean_intensity"] or cols["anomalous_intensity"])
    if not have_i:
        return None
    if observation == "intensity":
        return {"why": "the caller chose the intensities", "format": fmt,
                "columns": cols}
    if cols["amplitudes"]:
        return None
    return {"why": "the file states intensities and no observed amplitude",
            "format": fmt, "columns": cols}


def _log_fields(text: str) -> dict:
    ver = re.search(r"ctruncate\s+version\s+([0-9.]+)", text)
    prior = re.findall(r"Calculation using (\w+) prior", text)
    lstat = re.search(r"L statistic =\s*([0-9.]+)", text)
    tncs = [ln.strip() for ln in text.splitlines()
            if "translational NCS" in ln and ("detected" in ln.lower()
                                              or "no " in ln.lower())][:2]
    warn = [ln.strip() for ln in text.splitlines()
            if "WARNING" in ln.upper()][:6]
    return {"program_version": ver.group(1) if ver else None,
            "prior_used": sorted(set(prior)) or None,
            "l_statistic": float(lstat.group(1)) if lstat else None,
            "translational_ncs_statement": tncs,
            "warnings": warn}


def convert(reflections, out_dir, *, guard: ReadOnlyGuard | None = None,
            timeout: int = 1800) -> dict:
    """Convert the intensities in `reflections` and write an MTZ of F, SIGF
    and the input's free flag into `out_dir`. Returns the record.

    Raises `ConversionFailed` where the file carries no intensities, where
    the program fails or writes nothing, or where the output fails a
    postcondition (see the module docstring). Raises
    `ccp4.Ccp4NotEnterable` where CCP4 cannot be entered.
    """
    import numpy as np

    guard = guard or ReadOnlyGuard()
    src = guard.register(reflections)
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if ccp4.find_program(PROGRAM) is None:
        raise ConversionFailed(
            f"CCP4 {PROGRAM} was not found (CCP4 root: {ccp4.root()}), so "
            f"the intensities were not converted and nothing was written")
    mtz, fmt, test_set = _read_for_conversion(src)
    cols = columns(mtz)
    mean, anom, free = (cols["mean_intensity"], cols["anomalous_intensity"],
                        cols["free"])
    if not (mean or anom):
        raise ConversionFailed(
            f"{src} carries no intensity column (a type-J mean intensity "
            f"with its sigma, or a type-K Friedel pair with theirs), so "
            f"there is nothing to convert")
    if cols["free_ambiguous"]:
        raise ConversionFailed(
            f"{src} carries {len(cols['free_ambiguous'])} integer columns "
            f"that could each be its free-set flag "
            f"({', '.join(cols['free_ambiguous'])}) and none carries a label "
            f"the refinement recognizes, so which one is the free set is "
            f"not decided here and the refinement refuses the same file "
            f"for the same reason. Nothing was converted. Rename the "
            f"free-set column to FreeR_flag")
    keep = ["H", "K", "L"] + ([free] if free else []) + \
        (list(mean) if mean else list(anom))
    hkl_in = np.asarray(mtz.make_miller_array(), dtype=int)
    arr = np.array(mtz, copy=True)
    labels = [c.label for c in mtz.columns]
    if mean:
        i_cols = [arr[:, labels.index(mean[0])]]
    else:
        i_cols = [arr[:, labels.index(anom[0])], arr[:, labels.index(anom[2])]]
    measured_in = np.zeros(len(arr), dtype=bool)
    for c in i_cols:
        measured_in |= np.isfinite(c)
    flags_in = (arr[:, labels.index(free)] if free else None)

    hklin = safe_destination(out, "french_wilson_in.mtz", guard)
    sub = gemmi.Mtz(with_base=True)
    sub.spacegroup = mtz.spacegroup
    sub.set_cell_for_all(mtz.cell)
    sub.add_dataset("converted")
    # The flag goes to the program under the label this module writes,
    # whatever the input called it, so the program is never given a label
    # of the input's choosing to retain.
    for lab in keep[3:]:
        sub.add_column(FREE_LABEL if lab == free else lab,
                       mtz.column_with_label(lab).type)
    sub.set_data(np.column_stack([arr[:, labels.index(lab)] for lab in keep]))
    sub.write_to_file(str(hklin))

    raw = safe_destination(out, "french_wilson_ctruncate_out.mtz", guard)
    # The program is named literally, so the catalogue's census of external
    # processes reads which binary this runs.
    argv = ["ctruncate", "-hklin", str(hklin), "-hklout", str(raw)]
    assert argv[0] == PROGRAM
    if mean:
        argv += ["-colin", f"/*/*/[{mean[0]},{mean[1]}]"]
    else:
        argv += ["-colano", f"/*/*/[{','.join(anom)}]"]
    if free:
        argv += ["-freein", f"/*/*/[{FREE_LABEL}]"]
    proc, how = ccp4.run(argv, timeout=timeout, cwd=str(out))
    log = safe_destination(out, "french_wilson_ctruncate.log", guard)
    log.write_text((proc.stdout or "") + "\n--- stderr ---\n"
                   + (proc.stderr or ""))
    if proc.returncode != 0 or not raw.is_file():
        raise ConversionFailed(
            f"{PROGRAM} exited {proc.returncode} ({how}) and "
            + ("wrote no output" if not raw.is_file() else "wrote a file")
            + f"; nothing from it is used. Log: {log}. "
            + (proc.stderr or proc.stdout or "")[-400:])

    res = gemmi.read_mtz_file(str(raw))
    rl = [c.label for c in res.columns]
    f_lab = next(((a, b) for a, b in (("F", "SIGF"), ("FMEAN", "SIGFMEAN"))
                  if a in rl and b in rl), None)
    if f_lab is None:
        raise ConversionFailed(
            f"{PROGRAM} wrote {raw} with no F/SIGF or FMEAN/SIGFMEAN column "
            f"(columns: {rl}); nothing from it is used")
    ra = np.array(res, copy=True)
    hkl_out = np.asarray(res.make_miller_array(), dtype=int)
    f = ra[:, rl.index(f_lab[0])]
    s = ra[:, rl.index(f_lab[1])]

    # Postconditions, per index.
    key_in = {tuple(h): i for i, h in enumerate(hkl_in)}
    idx = np.array([key_in.get(tuple(h), -1) for h in hkl_out])
    if (idx < 0).any():
        raise ConversionFailed(
            f"{PROGRAM} wrote {int((idx < 0).sum())} reflection(s) the input "
            f"does not carry (first {hkl_out[idx < 0][0].tolist()}), so the "
            f"output is not a conversion of the input; nothing is used")
    has_f = np.isfinite(f) & np.isfinite(s)
    covered = np.zeros(len(arr), dtype=bool)
    covered[idx[has_f]] = True
    # A systematically absent reflection carries no information about the
    # structure. The program writes it with no amplitude and a free flag
    # of -1, so absences are counted apart and excluded from both the loss
    # and the flag comparison; every other reflection is held to them.
    ops = mtz.spacegroup.operations()
    absent_in = np.array([ops.is_systematically_absent([int(x) for x in h])
                          for h in hkl_in], dtype=bool)
    absent_out = absent_in[idx]
    n_absent_measured = int((measured_in & absent_in).sum())
    n_meas = int((measured_in & ~absent_in).sum())
    lost = int((measured_in & ~absent_in & ~covered).sum())
    if (has_f & absent_out).any():
        has_f = has_f & ~absent_out
    if n_meas == 0:
        raise ConversionFailed(f"{src} carries no measured intensity")
    if lost / n_meas > MAX_LOST_FRACTION:
        raise ConversionFailed(
            f"{lost} of {n_meas} measured intensities have no amplitude in "
            f"{PROGRAM}'s output, more than {MAX_LOST_FRACTION:.1%}; nothing "
            f"from it is used")
    free_rec = None
    if free:
        fo_lab = FREE_LABEL if FREE_LABEL in rl else None
        if fo_lab is None:
            raise ConversionFailed(
                f"{PROGRAM} was told to retain {FREE_LABEL} (the input's "
                f"{free}) and its output carries no such column; nothing "
                f"from it is used")
        fo = ra[:, rl.index(fo_lab)]
        fi = flags_in[idx]
        same = (np.isnan(fo) & np.isnan(fi)) | (fo == fi) | absent_out
        if not same.all():
            raise ConversionFailed(
                f"the free flag of {int((~same).sum())} reflection(s) that "
                f"are not systematic absences differs between the input and "
                f"{PROGRAM}'s output; nothing from it is used")
        vals = {int(v) for v in fi[has_f] if v == v}
        if len(vals) < 2:
            raise ConversionFailed(
                f"the free flag carried over takes {len(vals)} value(s) "
                f"over the converted reflections, so it designates no test "
                f"set; nothing is used")
        counts = {int(v): int(((fi == v) & has_f).sum()) for v in vals}
        free_rec = {"label": free, "identical_per_index": True,
                    "values_and_counts": counts,
                    "found_by": cols["free_how"],
                    "written_as": FREE_LABEL}

    dest = safe_destination(out, "reflections_french_wilson.mtz", guard)
    fin = gemmi.Mtz(with_base=True)
    fin.spacegroup = mtz.spacegroup
    fin.set_cell_for_all(mtz.cell)
    fin.add_dataset("french_wilson")
    cols_out = [hkl_out[has_f, 0], hkl_out[has_f, 1], hkl_out[has_f, 2]]
    if free:
        fin.add_column(FREE_LABEL, "I")
        cols_out.append(flags_in[idx][has_f])
    fin.add_column(OUT_LABELS[0], "F")
    fin.add_column(OUT_LABELS[1], "Q")
    cols_out += [f[has_f], s[has_f]]
    fin.set_data(np.column_stack(cols_out).astype(np.float32))
    fin.write_to_file(str(dest))
    back = gemmi.read_mtz_file(str(dest))
    written = [c.label for c in back.columns]
    want = ["H", "K", "L"] + ([FREE_LABEL] if free else []) + list(OUT_LABELS)
    if written != want or back.nreflections != int(has_f.sum()):
        raise ConversionFailed(
            f"the written file carries {written} and {back.nreflections} "
            f"reflection(s), where {want} and {int(has_f.sum())} were "
            f"written; it is not used")
    if free:
        _check_written_free_set(back, hkl_in, flags_in, free_rec)

    text = log.read_text(errors="replace")
    return {
        "converted": True,
        "procedure": PROCEDURE,
        "program": PROGRAM,
        **_log_fields(text),
        "command": argv,
        "how_ccp4_was_entered": how,
        "input": str(src), "input_format": fmt,
        "input_sha256": _sha256(src),
        "input_columns": {"mean_intensity": mean,
                          "anomalous_intensity": anom, "free": free},
        "written": str(dest), "written_sha256": _sha256(dest),
        "written_columns": written,
        "reflections_in": int(len(arr)),
        "measured_intensities_in": n_meas,
        "measured_intensities_in_counts": (
            "reflections carrying a measured intensity that are not "
            "systematically absent in the space group"),
        "amplitudes_out": int(has_f.sum()),
        "measured_intensities_without_amplitude": lost,
        "systematic_absences_measured_and_not_written": n_absent_measured,
        "free_flag": free_rec or {
            "label": None,
            "note": ("the input carries no free-set flag, so none was "
                     "carried; a refinement then has no free set")},
        # The deposited test set of a structure-factor mmCIF input, as
        # identified and carried before the conversion; None for an MTZ.
        "test_set": test_set,
        "log": str(log),
        "what_this_does_not_establish": (
            "that the deposited amplitudes, where any exist, would be "
            "reproduced: the prior and the scaling are the program's. The "
            "twinning and translational-NCS statements are the program's "
            "and are recorded, not acted on"),
    }


def _check_written_free_set(back, hkl_in, flags_in, free_rec) -> None:
    """The written file's free set, as the refinement will read it, is the
    input's: the refinement's reader takes `FREE_LABEL`, every written
    reflection carries the input's flag at the same index, and each flag
    value is carried the number of times the record states. Raises
    `ConversionFailed` otherwise; sets `free_rec["written_file_checked"]`.
    """
    import numpy as np

    fb = free_flag_column(back)
    if fb["label"] != FREE_LABEL:
        raise ConversionFailed(
            f"the refinement's reader takes {fb['label']!r} as the free set "
            f"of the written file, where {FREE_LABEL} was written; it is "
            f"not used")
    key_in = {tuple(h): i for i, h in enumerate(hkl_in)}
    hb = np.asarray(back.make_miller_array(), dtype=int)
    vb = np.asarray(back.column_with_label(FREE_LABEL).array)
    idx = np.array([key_in.get(tuple(h), -1) for h in hb])
    if (idx < 0).any():
        raise ConversionFailed(
            f"the written file carries {int((idx < 0).sum())} reflection(s) "
            f"the input does not; it is not used")
    vi = np.asarray(flags_in)[idx]
    same = (np.isnan(vb) & np.isnan(vi)) | (vb == vi)
    if not same.all():
        raise ConversionFailed(
            f"the free flag of {int((~same).sum())} reflection(s) in the "
            f"written file differs from the input's at the same index; it "
            f"is not used")
    counts = {int(v): int((vb == v).sum()) for v in set(vb[~np.isnan(vb)])}
    if counts != free_rec["values_and_counts"]:
        raise ConversionFailed(
            f"the written file carries the flag values {counts} where "
            f"{free_rec['values_and_counts']} were converted; it is not "
            f"used")
    free_rec["written_file_checked"] = (
        "read back by refine.refmac.free_flag_column: label, flag per "
        "index and count per value equal the input's")


def for_the_run(reflections, out_dir, *, observation: str | None = None,
                guard: ReadOnlyGuard | None = None) -> dict:
    """The conversion a run makes before anything reads its reflections.

    Returns `{"needed": False, ...}` where none is needed (SILENT), the
    `convert` record with `needed` True where one was made, and
    `{"needed": True, "could_not_run": reason}` where one was needed and
    failed, in which case the run proceeds with its file as given and the
    refinement's own refusal of intensities stands. Never raises.
    """
    try:
        why = needs_conversion(reflections, observation)
    except Exception as exc:                                  # noqa: BLE001
        return {"needed": None,
                "could_not_run": (f"the reflection file could not be read "
                                  f"to decide: {type(exc).__name__}: "
                                  f"{exc}")[:600]}
    if why is None:
        return {"needed": False,
                "why": ("the file states observed amplitudes, or the "
                        "caller chose them, so nothing was converted")}
    try:
        rec = convert(reflections, out_dir, guard=guard)
    except Exception as exc:                                  # noqa: BLE001
        return {"needed": True, "why_needed": why["why"],
                "could_not_run": f"{type(exc).__name__}: {exc}"[:800]}
    rec["needed"] = True
    rec["why_needed"] = why["why"]
    return rec
