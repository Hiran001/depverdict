# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Run REFMAC, safely, and report what changed.

Design constraints:

* Inputs are never written to. REFMAC is given an output directory the
  caller names, and `safety.ReadOnlyGuard.assert_outside_inputs` refuses if
  that directory sits under an input. After the run, `verify_unchanged`
  confirms the inputs are byte-identical.

* Column labels are detected, not assumed. MTZ columns are named differently
  from site to site, and a refinement given the wrong columns still runs.

* R-free is reported with its direction, and its direction alone does not
  establish an improvement. R-work is the fitted objective, so added
  parameters can lower it without the model being closer to the truth.
  R-free is computed on reflections withheld from refinement. The result's
  `free_set_verdict` records which way each moved: a rise in R-free marks
  the model as not accepted, and a fall is recorded as consistent with an
  improvement, to be read with the local evidence.

* Ligands are counted before and after, and a loss raises. A refinement with
  no restraint dictionary for a component refines it unrestrained, or drops
  it, depending on the program and the keywords, and the run still exits
  zero. The ligand inventory is diffed across every run and `LigandLost` is
  raised when an instance or an atom did not survive. The exception carries
  the full result, so the output files can still be found. A loss is an
  exception and not a line in a report, so that it cannot go unread.
"""
from __future__ import annotations
import contextlib
import contextvars
import os
import pathlib
import re
import shutil

from .. import ccp4
from ..safety import ReadOnlyGuard, safe_destination, InputCorrupted
from ..wording import R_FACTOR_LIMITS


class RefmacNotFound(RuntimeError):
    #: The refinement program the whole loop needs is absent
    #: (`depverdict.refusal`).
    scope = "ENVIRONMENT"
    pass


#: The longest path, in characters, that REFMAC reads as a file name. A
#: coordinate file reached by a 256-character path is read as holding no
#: atoms ("No Scatterers") while the same file at 255 characters is read
#: in full.
REFMAC_PATH_MAX = 255

#: The digits a process identifier can take on Linux (`pid_max` is at most
#: 4194304), which refmacat writes into the name of the coordinate file it
#: prepares for refmac5: `<out_dir>/gemmi_<model stem>_<pid>.crd`.
PID_DIGITS_MAX = 7


class RefmacFailed(RuntimeError):
    """REFMAC did not complete. `no_restraint_dictionary_for` lists the
    components REFMAC's own log names as lacking a restraint dictionary
    where it stopped on one (`no_restraint_dictionary_for()`), and
    `library_description_mismatch_for` the components it names as not
    matching its library's description of their code where it stopped on
    that (`library_description_mismatch_for()`). Each is empty otherwise."""

    no_restraint_dictionary_for: tuple = ()
    library_description_mismatch_for: tuple = ()


class CovalentLinkNotApplied(RefmacFailed):
    """The model declares a covalent link between a ligand and a polymer
    residue, and the link could not be described so that its
    modifications apply, or was not applied by the program. Raised
    before anything runs where refmacat or AceDRG is absent or the link
    cannot be described, and after the run where the program's own
    record shows the link unapplied. `links` carries the per-link
    record. A subclass of `RefmacFailed`, so a caller that handles a
    refinement that did not complete handles this as well."""

    links: tuple = ()


#: REFMAC's own statement about a component it has no complete restraint
#: dictionary for, in the form REFMAC 5.8 writes it:
#: "WARNING : residue: <code> <seqid>  chain:<chain>    - is not in the
#: library", or "- has the minimal description". Both precede the stop
#: below and are read only where the log carries that stop.
_REFMAC_NAMES_A_COMPONENT = re.compile(
    r"WARNING\s*:\s*residue:\s*(?P<code>\S+)\s+(?P<seqid>\S+)\s+"
    r"chain:\s*(?P<chain>\S*)\s*-\s*"
    r"(?P<said>is not in the library|has the minimal description)")

#: The stop REFMAC makes on such a component. The banner line "For new
#: ligands "ideal restraint" values will be taken from ..." is printed on
#: every run and is not this.
_REFMAC_NEW_LIGAND_STOP = re.compile(
    r"New ligand has been encountered\.\s*Stopping now")


#: REFMAC's statement that the atoms modelled for a component do not match
#: its library's description of that code, in the form REFMAC 5.8 writes
#: it: "WARNING : residue: <code> <seqid>  chain:<chain>    - rename". It
#: precedes the stop below and is read only where the log carries that
#: stop.
_REFMAC_RENAMES_A_COMPONENT = re.compile(
    r"WARNING\s*:\s*residue:\s*(?P<code>\S+)\s+(?P<seqid>\S+)\s+"
    r"chain:\s*(?P<chain>\S*)\s*-\s*rename\b")

#: The stop REFMAC makes on such a component.
_REFMAC_NAME_CLASH_STOP = re.compile(
    r"Problem with ligand name:\s*name clash with existing library entries")


def no_restraint_dictionary_for(log: str) -> list:
    """The components REFMAC stopped on for want of a restraint dictionary,
    as REFMAC's own log names them.

    One entry per component code, in the order REFMAC names them:
    `{"code", "where", "refmac_said"}`, `where` being the first
    `chain/seqid` named and `refmac_said` REFMAC's line. Read only where
    the log carries REFMAC's stop "New ligand has been encountered.
    Stopping now"; a run that did not stop there returns an empty list,
    as does one that stopped there and named no component, which this
    reader does not then name for it.
    """
    return _components_named(log, _REFMAC_NEW_LIGAND_STOP,
                             _REFMAC_NAMES_A_COMPONENT)


def library_description_mismatch_for(log: str) -> list:
    """The components REFMAC stopped on because the atoms modelled for them
    do not match its library's description of their code, as REFMAC's own
    log names them.

    The entries are those of `no_restraint_dictionary_for`. Read only where
    the log carries REFMAC's stop "Problem with ligand name: name clash
    with existing library entries"; otherwise, and where that stop names
    no component, the list is empty.
    """
    return _components_named(log, _REFMAC_NAME_CLASH_STOP,
                             _REFMAC_RENAMES_A_COMPONENT)


def _components_named(log: str, stop, line) -> list:
    """One entry per component code `line` names, where `stop` is in the
    log."""
    log = log or ""
    if not stop.search(log):
        return []
    out, seen = [], set()
    for m in line.finditer(log):
        code = m.group("code").strip().upper()
        if code in seen:
            continue
        seen.add(code)
        out.append({"code": code,
                    "where": f"{m.group('chain')}/{m.group('seqid')}",
                    "refmac_said": " ".join(m.group(0).split())})
    return out


def find_refmacat() -> str | None:
    """Locate refmacat (servalcat's REFMAC wrapper), or None.

    It is used for a model declaring a covalent link between a ligand
    and a polymer residue (`depverdict.refine.covalent`)."""
    found = ccp4.find_program("refmacat") or shutil.which("refmacat")
    return str(found) if found else None


def find_refmac() -> str:
    """Locate refmac5, sourcing CCP4 only if it is not already on PATH."""
    w = shutil.which("refmac5")
    if w:
        return w
    # The variable is not named `ccp4`: that name is the module imported at
    # the top of this file, and assigning it here would make it local to the
    # whole function.
    ccp4_root = os.environ.get("CCP4", "")
    for cand in ([pathlib.Path(ccp4_root) / "bin" / "refmac5"]
                 if ccp4_root else []) + [
            pathlib.Path("/opt/xtal/ccp4-9/bin/refmac5")]:
        if cand.exists():
            return str(cand)
    raise RefmacNotFound(
        "refmac5 not on PATH and CCP4 is not set. Source the CCP4 setup script, "
        "for example: source /opt/xtal/ccp4-9/bin/ccp4.setup-sh")


# Column roles and the labels in common use for them, in preference order.
_WANTED = {
    "FP":     ["FP", "F", "FOBS", "F-obs", "FOSC", "FMEAN", "F_XDSdataset"],
    "SIGFP":  ["SIGFP", "SIGF", "SIGFOBS", "SIGF-obs", "SIGFMEAN",
               "SIGF_XDSdataset"],
    # Intensities are recognised as a role, because they are what the
    # archive asks a depositor to submit and a file may carry nothing else.
    # `run` does not refine against them (see there). The sigma of a type-J
    # mean intensity is type Q, like an amplitude's. The anomalous pairs are
    # types K and M and are not candidates, because refining against one
    # Friedel mate is not refining against the merged data.
    "IP":     ["IMEAN", "I", "IOBS", "I-obs", "INTENSITY", "IMEAN_XDSdataset"],
    "SIGIP":  ["SIGIMEAN", "SIGI", "SIGIOBS", "SIGI-obs",
               "SIGIMEAN_XDSdataset"],
    "FREE":   ["FREE", "FreeR_flag", "FREER", "R-free-flags", "RFREE",
               "FreeRflag", "TEST"],
}
# MTZ column types: F = amplitude, J = mean intensity, Q = sigma,
# I = integer flag.
_TYPE_FOR = {"FP": "F", "SIGFP": "Q", "IP": "J", "SIGIP": "Q", "FREE": "I"}

#: The two ways a reflection file can state the observations. An operation
#: refines against one of them, and which one is a property of the file
#: unless the file offers both.
OBSERVATION_ROLES = (("FP", "SIGFP"), ("IP", "SIGIP"))

#: Map coefficients and calculated amplitudes, which carry MTZ type F like
#: an observed amplitude and are never one. They are not candidates for the
#: observed amplitude by type.
MAP_COEFFICIENT_LABELS = frozenset({
    "FWT", "DELFWT", "2FOFCWT", "FOFCWT", "FC", "FC_ALL", "FC_ALL_LS",
    "FCALC", "F-model", "FMODEL", "2FOFCWT_no_fill", "FWT_no_fill"})

#: The labels a mean amplitude computed from Friedel pairs is written under.
MEAN_OF_PAIRS_LABELS = ("FMEAN", "SIGFMEAN")


def mean_of_friedel_pairs(mtz_path, out: pathlib.Path,
                          guard: ReadOnlyGuard | None = None):
    """A copy of `mtz_path` carrying a mean amplitude, where the file holds
    observed amplitudes only as one Friedel pair, or None where it does not
    need one.

    The archive distributes some entries with `F(+)`/`F(-)` (MTZ types G
    and L) and no merged amplitude. Refining against one mate is not
    refining against the merged data, so the mean is computed per
    reflection: `(F(+) + F(-)) / 2` with sigma `sqrt(s(+)^2 + s(-)^2) / 2`
    where both were measured, and the one measured mate and its sigma where
    only one was. Returns `(path, record)`.
    """
    import gemmi
    mtz = gemmi.read_mtz_file(str(mtz_path))
    got = mean_of_friedel_pairs_in(mtz)
    if got is None:
        return None
    rec = got
    dest = safe_destination(out, "reflections_mean_of_friedel_pairs.mtz",
                            guard=guard)
    mtz.write_to_file(str(dest))
    return dest, {"written": str(dest), **rec}


def mean_of_friedel_pairs_in(mtz) -> dict | None:
    """`mean_of_friedel_pairs` on an MTZ held in memory: adds `FMEAN` and
    `SIGFMEAN` to `mtz` where it states observed amplitudes only as one
    Friedel pair, and returns the record without `written`; None, with
    `mtz` unchanged, where it does not need one. The route that computes
    maps without a refinement (`maps_from_model`) uses it, so it reads the
    same files the refinement reads."""
    import numpy as np
    types = {c.label: c.type for c in mtz.columns}
    observed_f = [lab for lab, t in types.items()
                  if t == "F" and lab not in MAP_COEFFICIENT_LABELS]
    if observed_f or any(t == "J" for t in types.values()):
        return None
    plus = [lab for lab, t in types.items() if t == "G" and "(+)" in lab]
    pairs = []
    for p in plus:
        m = p.replace("(+)", "(-)")
        sp, sm = "SIG" + p, "SIG" + m
        if types.get(m) == "G" and types.get(sp) == "L" \
                and types.get(sm) == "L":
            pairs.append((p, sp, m, sm))
    if len(pairs) != 1 or any(lab in types for lab in MEAN_OF_PAIRS_LABELS):
        return None
    p, sp, m, sm = pairs[0]
    fp, sfp = mtz.column_with_label(p).array, mtz.column_with_label(sp).array
    fm, sfm = mtz.column_with_label(m).array, mtz.column_with_label(sm).array
    has_p, has_m = ~np.isnan(fp), ~np.isnan(fm)
    both = has_p & has_m
    f = np.where(both, 0.5 * (fp + fm), np.where(has_p, fp, fm))
    s = np.where(both, 0.5 * np.sqrt(sfp ** 2 + sfm ** 2),
                 np.where(has_p, sfp, sfm))
    ds = mtz.column_with_label(p).dataset_id
    data = np.array(mtz, copy=True)
    mtz.add_column(MEAN_OF_PAIRS_LABELS[0], "F", dataset_id=ds)
    mtz.add_column(MEAN_OF_PAIRS_LABELS[1], "Q", dataset_id=ds)
    data = np.column_stack([data, f, s])
    mtz.set_data(data)
    return {
        "from": [p, sp, m, sm],
        "labels": list(MEAN_OF_PAIRS_LABELS),
        "reflections_with_both_mates": int(both.sum()),
        "reflections_with_one_mate": int((has_p ^ has_m).sum()),
        "method": ("mean of the two Friedel mates' amplitudes, sigma the "
                   "root of the summed squared sigmas over two; the one "
                   "measured mate where only one was"),
        "why": ("the file states observed amplitudes only as a Friedel "
                "pair, and refining against one mate is not refining "
                "against the merged data")}


def _ensure_mtz(path: pathlib.Path, out: pathlib.Path,
                guard: ReadOnlyGuard | None = None) -> tuple:
    """(path to an MTZ, whether a conversion happened).

    REFMAC reads MTZ. The archive's structure-factor mmCIF, which OneDep
    returns and every released entry distributes, is accepted as well and
    converted. The conversion goes through `depverdict.run.read_reflections`,
    which asserts that the converted object carries reflections, a cell and
    a usable resolution, and the MTZ is written inside `out` rather than
    beside the input.
    """
    try:
        import gemmi
        gemmi.read_mtz_file(str(path))
        return path, False
    except Exception:
        pass
    from ..run import read_reflections
    mtz, fmt, errors = read_reflections(path)
    if mtz is None:
        raise RefmacFailed(
            f"{path} is neither an MTZ nor a readable structure-factor "
            f"mmCIF, so there is nothing to refine against. "
            + " | ".join(errors))
    conv = safe_destination(out, "reflections_from_mmcif.mtz", guard=guard)
    mtz.write_to_file(str(conv))
    return conv, True


# How far a column of integers may stray before it stops looking like a test
# flag. A free set is a small set of small non-negative integers, usually
# 0..19 and most often two values. A batch number, an image number and a run
# index are type I as well, so the type alone does not identify the flag.
_FLAG_MAX_DISTINCT = 32
_FLAG_MAX_VALUE = 99


def _looks_like_a_flag(mtz, label: str) -> tuple:
    """(is it a plausible test flag, why not) from the column's own values."""
    try:
        col = mtz.column_with_label(label)
        vals = {int(v) for v in col.array if v == v}
    except Exception as exc:                                # noqa: BLE001
        return False, f"its values could not be read ({exc})"
    if not vals:
        return False, "it holds no values"
    if min(vals) < 0:
        return False, f"it holds negative values (lowest {min(vals)})"
    if len(vals) < 2:
        return False, (f"every reflection carries the same value "
                       f"({vals.pop()}), so it designates no test set")
    if len(vals) > _FLAG_MAX_DISTINCT:
        return False, (f"it takes {len(vals)} distinct values, and a test "
                       f"flag takes a few")
    if max(vals) > _FLAG_MAX_VALUE:
        return False, (f"its largest value is {max(vals)}, which is a "
                       f"counter rather than a flag")
    return True, ""


def free_flag_column(mtz, dataset_id=None, *, fallback: bool = True) -> dict:
    """The column of `mtz` that holds the test-set flag, by the one rule
    the refinement (`detect_columns`), the French-Wilson conversion
    (`refine.french_wilson`) and the free-set carry
    (`data.reflections.carry_free_set`) all apply.

    1. By label: the first label of `_WANTED["FREE"]`, in that order, that
       is present with MTZ type I. The comparison is exact and
       case-sensitive.
    2. Otherwise, where `fallback` is true, by values: among the type-I
       columns, in `dataset_id` where one is given, those whose values
       look like a test flag (`_looks_like_a_flag`). Exactly one is taken.
       Two or more are ambiguous and none is taken.

    Returns `{"label", "how", "rejected", "ambiguous"}`. `label` is None
    where no column was taken; `ambiguous` then lists the candidates in
    file order, and `rejected` names every type-I column the values
    excluded, with the reason.
    """
    present = [(c.label, c.type, c.dataset_id) for c in mtz.columns]
    types = {lab: typ for lab, typ, _d in present}
    for lab in _WANTED["FREE"]:
        if types.get(lab) == _TYPE_FOR["FREE"]:
            return {"label": lab, "how": "matched by label",
                    "rejected": [], "ambiguous": []}
    if not fallback:
        return {"label": None, "how": "", "rejected": [], "ambiguous": []}
    keep, rejected = [], []
    for lab, typ, d in present:
        if typ != _TYPE_FOR["FREE"] or (dataset_id is not None
                                        and d != dataset_id):
            continue
        ok, reason = _looks_like_a_flag(mtz, lab)
        (keep if ok else rejected).append(lab if ok else f"{lab} ({reason})")
    if len(keep) == 1:
        return {"label": keep[0],
                "how": (f"the only unused column of type "
                        f"{_TYPE_FOR['FREE']}"
                        + ("" if dataset_id is None
                           else f" in dataset {dataset_id}")),
                "rejected": rejected, "ambiguous": []}
    return {"label": None, "how": "", "rejected": rejected,
            "ambiguous": keep}


def as_the_model_names_it(text: str, restore: dict) -> str:
    """`text` with every substitute component code (`refine.longcode`)
    replaced by the code the model carries, the substitute named beside it,
    so a message asks the depositor about a code in their own file."""
    for short, long_ in (restore or {}).items():
        text = re.sub(rf"\b{re.escape(short)}\b",
                      f"{long_} (named {short} for refmac5)", str(text))
    return text


def _restore_named(entries: list, restore: dict) -> list:
    """Entries of `no_restraint_dictionary_for` and its kin with `code` the
    model's own and `refmac_code` the name REFMAC read, where they differ."""
    out = []
    for n in entries or ():
        n = dict(n)
        if n.get("code") in (restore or {}):
            n["refmac_code"] = n["code"]
            n["code"] = restore[n["code"]]
        out.append(n)
    return out


def _restore_links(links, restore: dict) -> tuple:
    """Link records with each side's `code` the model's own."""
    out = []
    for k in links or ():
        k = dict(k)
        for side in ("polymer", "ligand"):
            if isinstance(k.get(side), dict) and \
                    k[side].get("code") in (restore or {}):
                k[side] = {**k[side], "code": restore[k[side]["code"]],
                           "refmac_code": k[side]["code"]}
        out.append(k)
    return tuple(out)


class TLSRestartNotReproduced(RefmacFailed):
    """The TLS restart was written and failed its own check on the files
    it wrote (`tls_restart.prepare`), so the model was not refined or
    measured through it. A measurement can still be made on the atom
    records as they stand (`state.recalculated_fit` does so)."""


class TestSetNotIdentified(RefmacFailed):
    """The test set of a structure-factor mmCIF cannot be identified from
    the file, or cannot be written so that REFMAC reads it. Nothing is
    refined or measured against the file, because an R-free computed on a
    set that is not the depositor's test set is computed on reflections the
    model was refined against, and reads like a valid one."""


class TestSetNotRead(RefmacFailed):
    """REFMAC's log states a test-flag value other than the one the
    reflection file was written for, so the R-free it reports is not on
    the deposited test set. The result is not used."""


#: The two descriptions of a test set a structure-factor mmCIF can carry:
#: `_refln.status`, which marks a test reflection 'f', and the free-flag
#: column (`_refln.pdbx_r_free_flag`). Where they name different test sets
#: the caller names one of them (`free_set_choice`).
FREE_SET_CHOICES = ("status", "flag")

#: The choice in force for every reader of a test set in this context
#: (`free_set_choice`). None: no choice was given.
_FREE_SET: contextvars.ContextVar = contextvars.ContextVar(
    "depverdict_free_set", default=None)


class FreeSetsDisagree(TestSetNotIdentified):
    """A structure-factor mmCIF's status column and its free-flag column
    name different test sets, and no choice between them was given
    (`free_set_choice`). Nothing is refined or measured against the file.
    `record` holds the size of each set over the reflections with an
    observation."""

    def __init__(self, message: str, record: dict):
        super().__init__(message)
        self.record = record


def resolve_free_set(value) -> str | None:
    """`value` as a free-set choice: None (no choice) or one of
    `FREE_SET_CHOICES`. Anything else raises `ValueError`, an empty string
    included, since an empty value may equally be an unset variable."""
    if value is None:
        return None
    if value in FREE_SET_CHOICES:
        return value
    raise ValueError(
        f"free_set={value!r} is not one of {list(FREE_SET_CHOICES)}: "
        f"'status' uses the test set `_refln.status` marks 'f', 'flag' the "
        f"test set the free-flag column names, and omitting it makes a "
        f"file whose two columns name different test sets stop the run")


@contextlib.contextmanager
def free_set_choice(choice):
    """Apply `choice` to every reader of a test set inside the block.

    `test_set_for_refinement` reads it, and so does everything that reads
    a structure-factor mmCIF for a refinement through it: `run`, the
    French-Wilson conversion, the paired refinement, the hand diagnosis
    and the free-set carry. It is used only where a file's status column
    and free-flag column name different test sets: 'status' takes the
    reflections `_refln.status` marks 'f', 'flag' the test set the
    free-flag column names on its own. With None such a file raises
    `FreeSetsDisagree`. A file whose two columns agree, or which carries
    only one of them, is read exactly as without a choice.
    """
    token = _FREE_SET.set(resolve_free_set(choice))
    try:
        yield _FREE_SET.get()
    finally:
        _FREE_SET.reset(token)


def free_set_in_force() -> str | None:
    """The free-set choice in force here (`free_set_choice`), or None."""
    return _FREE_SET.get()


#: MTZ types that state an observation: an amplitude, a mean intensity and
#: the two members of an anomalous pair of either.
_OBSERVATION_TYPES = ("F", "J", "G", "K")


def refmac_test_value(flags) -> int:
    """The flag value REFMAC takes as the test set when it is given no FREE
    keyword: 0, or 1 where flag 0 is on more than half of the reflections
    in the file. REFMAC states the switch in its log ("Switching to free
    flag = 1"), which `refine.paired.free_flag_used` reads."""
    import numpy as np
    f = np.asarray(flags, dtype=float)
    return 1 if int((f == 0).sum()) > len(f) / 2 else 0


def _rows_with_an_observation(mtz, data):
    """Per reflection, whether any observed amplitude or intensity is
    present. A reflection with none takes no part in R or R-free whatever
    its flag."""
    import numpy as np
    idx = [i for i, c in enumerate(mtz.columns)
           if c.type in _OBSERVATION_TYPES
           and c.label not in MAP_COEFFICIENT_LABELS]
    if not idx:
        return np.zeros(len(data), dtype=bool)
    return np.isfinite(data[:, idx]).any(axis=1)


def _repeated(miller) -> int:
    seen, n = set(), 0
    for h, k, l in miller:
        key = (int(h), int(k), int(l))
        n += key in seen
        seen.add(key)
    return n


#: Why a free-flag column names no test set on its own, by the key
#: `_flag_column_test_set` returns.
_FLAG_NAMES_NO_TEST_SET = {
    "no_flag_column": "the file carries no free-flag column",
    "fewer_than_two_values": "it takes fewer than two values",
    "more_than_two_values": ("it takes more than two values, and which of "
                             "them marks the test set is the convention of "
                             "the program that wrote it"),
    "equal_counts": "its two values are on equal numbers of reflections",
}


def _flag_column_test_set(flags) -> dict:
    """The test set the flag column `flags` names on its own: the less
    frequent value of a flag taking exactly two values, which is the test
    set under every convention in use.

    Returns `{"values", "counts", "value", "why"}`: the values the flag
    takes, the reflections carrying each where there are two, the value
    marking the test set, and where none is named, the key of
    `_FLAG_NAMES_NO_TEST_SET` saying why (`value` is then None).
    """
    import numpy as np
    if flags is None:
        return {"values": [], "counts": {}, "value": None,
                "why": "no_flag_column"}
    vals = sorted({int(v) for v in flags[np.isfinite(flags)]})
    if len(vals) > 2:
        return {"values": vals, "counts": {}, "value": None,
                "why": "more_than_two_values"}
    if len(vals) < 2:
        return {"values": vals, "counts": {}, "value": None,
                "why": "fewer_than_two_values"}
    counts = {v: int((flags == v).sum()) for v in vals}
    if counts[vals[0]] == counts[vals[1]]:
        return {"values": vals, "counts": counts, "value": None,
                "why": "equal_counts"}
    return {"values": vals, "counts": counts,
            "value": min(vals, key=lambda v: counts[v]), "why": None}


def _free_sets_message(path, label, d: dict) -> str:
    """The message `FreeSetsDisagree` carries: both test sets, each with
    its size over the reflections with an observation, and how to
    choose."""
    head = (f"{path}: the file's status column (`_refln.status`) and its "
            f"free-flag column ({label}) name different test sets. Of the "
            f"{d['reflections_with_an_observation']} reflections with a "
            f"measured amplitude or intensity, the status column marks "
            f"{d['status_column_test_set']} as the test set ('f')")
    if d["flag_column_test_set"] is not None:
        head += (f", and the free-flag column marks "
                 f"{d['flag_column_test_set']} (flag value "
                 f"{d['flag_column_test_value']}).")
        how = ("Choose which test set to use: --free-set status or "
               "--free-set flag with --improve or --end-to-end, or "
               "free_set='status' or free_set='flag' for the improve and "
               "end_to_end tools.")
    else:
        head += (f"; the free-flag column does not name a test set on its "
                 f"own, because "
                 f"{d['flag_column_names_no_test_set_because']}.")
        how = ("The status column's test set can be used: --free-set "
               "status with --improve or --end-to-end, or "
               "free_set='status' for the improve and end_to_end tools.")
    return f"{head} Nothing was refined against it. {how}"


def test_set_for_refinement(mtz, path, *, rewrite: bool = True) -> dict:
    """The deposited test set of the structure-factor mmCIF at `path`, of
    which `mtz` is the conversion (`run.read_reflections`), carried in
    `mtz` in the convention REFMAC reads.

    The test set is identified from the file:

      1. where `_refln.status` marks any reflection `f`, from the
         archive's own statement of the test set. Where every observed
         reflection marked `f` carries one value of the flag column and no
         observed reflection marked `o` carries it, the test set is every
         reflection carrying that value: a status holds one code per
         reflection, so a weak test reflection is marked `<` and only its
         flag says it is in the test set. An observed reflection marked `f`
         whose flag is missing is in the test set with them: a missing flag
         states nothing, and the status does. Where the file carries no
         flag, the reflections marked `f`. Where the two columns name different
         test sets, the one the caller chose (`free_set_choice`): 'status'
         takes the reflections marked `f`, 'flag' the test set the flag
         column names on its own by rule 2; with no choice
         `FreeSetsDisagree` is raised, carrying the size of each set, and
         'flag' raises `TestSetNotIdentified` where the flag names none.
         A reflection with no observation takes no part in this
         comparison;
      2. otherwise, from the flag column (`free_flag_column`, the one
         reader of a test flag in the package) where it takes exactly two
         values: the less frequent of them, which is the test set under
         every convention in use;
      3. otherwise it is not identified. A flag taking more than two values
         does not say which of them marks the test set (the PDBx dictionary
         leaves that to the program that wrote it: 0 in CCP4's convention,
         another value in some files), so `TestSetNotIdentified` is raised.
         A file with neither a status `f` nor a flag of two or more values
         carries no test set, and the record says so.

    REFMAC's reading of the flag (`refmac_test_value`) is then compared,
    reflection by reflection and matched on Miller index, with the
    identified set over the reflections that carry an observation. Where
    they agree the conversion is left exactly as it is. Where they do not,
    and `rewrite` is true, the flag column is rewritten: 0 on the test set
    and 1 on every other reflection that carried a flag or an observation,
    which REFMAC reads as the test set by its default. It is rewritten as
    well where an observed reflection carries no flag, so that REFMAC is
    never left to place one. The comparison is repeated on the
    result, and anything but agreement raises `TestSetNotIdentified`, as
    does a repeated Miller index in either file, a test set on more than
    half of the reflections, and, where `rewrite` is false, a file that
    would need rewriting.

    Returns the record: where the set came from, its size, whether the
    file's flag and status agree, and where they do not, both sets and the
    choice applied, the observed reflections whose flag is missing, the
    flag value REFMAC reads, whether the column was rewritten and that the
    result was verified per index, against the set identified here and,
    unless the flag column was chosen over it, against the status column.
    """
    import gemmi
    import numpy as np
    blocks = gemmi.as_refln_blocks(gemmi.cif.read(str(path)))
    if not blocks:
        raise TestSetNotIdentified(
            f"{path} carries no reflection block, so no test set was read")
    block = blocks[0]
    status = [gemmi.cif.as_string(x).strip()
              for x in block.block.find_values("_refln.status")]
    cif_hkl = np.asarray(block.make_miller_array(), dtype=int)
    data = np.array(mtz, copy=True)
    hkl = np.asarray(mtz.make_miller_array(), dtype=int)
    for what, miller in (("the structure-factor file", cif_hkl),
                         ("its conversion", hkl)):
        n_rep = _repeated(miller)
        if n_rep:
            raise TestSetNotIdentified(
                f"{path}: {what} repeats {n_rep} Miller index(es), so the "
                f"test set cannot be matched reflection by reflection. "
                f"Nothing was refined against it.")
    if status and len(status) != len(cif_hkl):
        raise TestSetNotIdentified(
            f"{path}: `_refln.status` has {len(status)} value(s) for "
            f"{len(cif_hkl)} reflection(s), so the test set it marks cannot "
            f"be placed")
    status_of = ({(int(h), int(k), int(l)): s
                  for (h, k, l), s in zip(cif_hkl, status)}
                 if status else {})
    row_status = np.array([status_of.get((int(h), int(k), int(l)), "")
                           for h, k, l in hkl]) if status else None
    obs = _rows_with_an_observation(mtz, data)
    fr = free_flag_column(mtz)
    if fr["ambiguous"]:
        raise TestSetNotIdentified(
            f"{path}: {len(fr['ambiguous'])} integer columns could each be "
            f"the test flag ({sorted(fr['ambiguous'])}), so the test set "
            f"is not identified. Nothing was refined against it.")
    labels = [c.label for c in mtz.columns]
    col = labels.index(fr["label"]) if fr["label"] else None
    flags = data[:, col] if col is not None else None
    rec = {"source": None, "flag_label": fr["label"],
           "reflections_with_an_observation": int(obs.sum()),
           "rewritten": False, "verified_per_index": False,
           "rule": ("the test set is the flag value `_refln.status` 'f' "
                    "marks; where the status column and the flag column "
                    "name different test sets, the one the caller chose "
                    "with free_set ('status': the reflections marked 'f'; "
                    "'flag': the flag column's own test set), and no "
                    "refinement without a choice; without a status 'f', "
                    "the less frequent value of a two-valued flag; a "
                    "measured reflection whose flag is missing is in the "
                    "test set where its status is 'f' and in the working "
                    "set otherwise, because a missing flag names no set; "
                    "REFMAC "
                    "reads "
                    "flag 0 as the test set, or 1 where flag 0 is on more "
                    "than half of the reflections, and the file is "
                    "rewritten 0 on the test set and 1 elsewhere where "
                    "that reading is not the identified set")}
    n_f = int((row_status == "f").sum()) if row_status is not None else 0
    no_flag = (obs & ~np.isfinite(flags) if flags is not None
               else np.zeros(len(data), dtype=bool))
    # The observed reflections the file itself marks `f`: what the written
    # flag is checked against, beside `test`, which is derived.
    stated = (obs & (row_status == "f") if n_f
              else np.zeros(len(data), dtype=bool))
    if n_f:
        marked = row_status == "f"
        test = marked
        rec["source"] = "`_refln.status` 'f'"
        if flags is not None:
            on_test = sorted({int(v) for v in flags[marked & obs]
                              if np.isfinite(v)})
            on_o = int(np.isin(flags[(row_status == "o") & obs],
                               on_test).sum())
            agree = len(on_test) == 1 and on_o == 0
            rec["flag_value_on_the_test_set"] = on_test
            rec["flag_and_status_agree"] = agree
            if agree:
                test = (flags == on_test[0]) | (marked & no_flag)
                rec["source"] = (f"`_refln.status` 'f', which marks flag "
                                 f"value {on_test[0]} of {fr['label']}")
                rec["reflections_carrying_it_not_marked_f"] = int(
                    (test & ~marked).sum())
            else:
                # The two columns name different test sets over the
                # reflections with an observation. Which one is used is
                # the caller's choice, and without one nothing is refined.
                own = _flag_column_test_set(flags)
                flag_test = (flags == own["value"]
                             if own["value"] is not None else None)
                choice = _FREE_SET.get()
                rec["disagreement"] = {
                    "flag_values_on_status_f": on_test,
                    "observed_reflections_marked_o_carrying_them": on_o,
                    "reflections_with_an_observation": int(obs.sum()),
                    "status_column_test_set": int((marked & obs).sum()),
                    "flag_column_test_set": (
                        int((flag_test & obs).sum())
                        if flag_test is not None else None),
                    "flag_column_test_value": own["value"],
                    "flag_column_names_no_test_set_because": (
                        _FLAG_NAMES_NO_TEST_SET[own["why"]]
                        if own["why"] else None),
                    "chosen": choice}
                if choice is None:
                    raise FreeSetsDisagree(
                        _free_sets_message(path, fr["label"],
                                           rec["disagreement"]),
                        dict(rec["disagreement"], flag_label=fr["label"]))
                if choice == "flag":
                    if flag_test is None:
                        raise TestSetNotIdentified(
                            f"{path}: free_set='flag' was chosen, and the "
                            f"free-flag column {fr['label']} does not name "
                            f"a test set on its own, because "
                            f"{_FLAG_NAMES_NO_TEST_SET[own['why']]}. "
                            f"Nothing was refined against it. "
                            f"free_set='status' uses the test set "
                            f"`_refln.status` marks 'f'.")
                    # A missing flag names no set, so an observed
                    # reflection marked 'f' without one is held out under
                    # this choice as under the other.
                    test = flag_test | (marked & no_flag)
                    stated = test & obs
                    rec["source"] = (
                        f"{fr['label']}, the less frequent of its two "
                        f"values ({own['value']}), chosen over "
                        f"`_refln.status` with free_set='flag'")
                    rec["disagreement"]["followed"] = (
                        f"the free-flag column {fr['label']}, as chosen")
                else:
                    rec["source"] = (f"`_refln.status` 'f', chosen over "
                                     f"{fr['label']} with free_set='status'")
                    rec["disagreement"]["followed"] = (
                        "the status column `_refln.status`, as chosen")
    else:
        own = _flag_column_test_set(flags)
        vals = own["values"]
        if own["why"] == "more_than_two_values":
            raise TestSetNotIdentified(
                f"{path} marks no reflection `f` in `_refln.status` and its "
                f"flag {fr['label']} takes {len(vals)} values ({vals[:6]}"
                f"{' ...' if len(vals) > 6 else ''}). Which value marks the "
                f"test set is the convention of the program that wrote it "
                f"(0 in CCP4's, another value in some files), and the file "
                f"does not state it, so the test set is not identified and "
                f"nothing was refined against it. Supply the structure-"
                f"factor file the archive returns, which marks the test set "
                f"`f` in `_refln.status`, or an MTZ whose flag column the "
                f"refinement reads in its own convention.")
        if len(vals) < 2:
            rec.update(source=None, identified=False, why=(
                "the file marks no reflection `f` and carries no flag "
                "taking two or more values, so it states no test set"))
            return rec
        counts = own["counts"]
        if own["why"] == "equal_counts":
            raise TestSetNotIdentified(
                f"{path} marks no reflection `f` and its flag "
                f"{fr['label']} takes two values on equal numbers of "
                f"reflections ({counts}), so neither is identified as the "
                f"test set. Nothing was refined against it.")
        t = own["value"]
        test = flags == t
        rec["source"] = (f"{fr['label']}, the less frequent of its two "
                         f"values ({t})")
    rec["identified"] = True
    if no_flag.any():
        rec["observed_reflections_without_a_flag"] = {
            "n": int(no_flag.sum()),
            "in_the_test_set_by_status_f": int((no_flag & test).sum()),
            "in_the_working_set": int((no_flag & ~test).sum())}
    rec["test_reflections_with_an_observation"] = int((test & obs).sum())
    rec["test_fraction_of_observed"] = (
        round(float((test & obs).sum()) / float(obs.sum()), 4)
        if obs.sum() else None)
    current = (flags == refmac_test_value(flags)) if flags is not None \
        else np.zeros(len(data), dtype=bool)
    if (flags is not None and not no_flag.any()
            and np.array_equal(current & obs, test & obs)
            and not (stated & ~current).any()):
        rec.update(refmac_reads_value=refmac_test_value(flags),
                   verified_per_index=True)
        return rec
    if not rewrite:
        raise TestSetNotIdentified(
            f"{path}: the written reflection file does not carry the "
            f"identified test set as REFMAC reads it")
    if int(test.sum()) > len(data) / 2:
        raise TestSetNotIdentified(
            f"{path}: the test set it marks holds {int(test.sum())} of "
            f"{len(data)} reflections, more than half, and REFMAC reads a "
            f"flag on more than half of the reflections as the working "
            f"set. Nothing was refined against it.")
    new = np.where(test, 0.0,
                   np.where(np.isfinite(flags) | obs, 1.0, np.nan)
                   if flags is not None else 1.0)
    if col is None:
        ds = next((c.dataset_id for c in mtz.columns
                   if c.type in _OBSERVATION_TYPES), 0)
        mtz.add_column("FreeR_flag", "I", dataset_id=ds)
        data = np.column_stack([data, new])
        rec["flag_label"] = "FreeR_flag"
    else:
        data[:, col] = new
    mtz.set_data(data)
    back = np.array(mtz, copy=True)
    written = back[:, [c.label for c in mtz.columns].index(
        rec["flag_label"])]
    reads = refmac_test_value(written)
    if reads != 0 or not np.array_equal(
            (written == reads) & obs, test & obs) or (
            stated & (written != reads)).any() or not np.array_equal(
            np.asarray(mtz.make_miller_array(), dtype=int), hkl):
        raise TestSetNotIdentified(
            f"{path}: the rewritten flag does not carry the identified test "
            f"set as REFMAC reads it, so nothing was refined against it")
    rec.update(rewritten=True, refmac_reads_value=0,
               verified_per_index=True,
               written_as=(f"{rec['flag_label']}: 0 on the test set, 1 on "
                           f"every other reflection carrying a flag or an "
                           f"observation"))
    return rec


def free_reflections_the_model_reports(model) -> int | None:
    """The number of free reflections the model file's own header states
    (`_refine.ls_number_reflns_R_free`, or REMARK 3's test set count), or
    None where it states none or cannot be read. It describes the
    refinement the header reports, not the reflection file."""
    import gemmi
    try:
        for r in gemmi.read_structure(str(model)).meta.refinement:
            if r.rfree_set_count > 0:
                return int(r.rfree_set_count)
    except Exception:                                         # noqa: BLE001
        return None
    return None


def free_set_question(path) -> dict | None:
    """Whether the reflection file at `path` is a structure-factor mmCIF
    whose status column and free-flag column name different test sets.

    Returns the record `FreeSetsDisagree` carries, with its message under
    "message", or None where there is no such question: an MTZ, a file
    whose two columns agree or which carries only one of them, and a file
    that cannot be read or whose test set is not identified for another
    reason, which is refused where the file is read for a refinement, as
    it would be without this question. Read only: nothing is written.
    """
    token = _FREE_SET.set(None)
    try:
        reflections_for_refinement(path)
    except FreeSetsDisagree as exc:
        return {**exc.record, "message": str(exc)}
    except Exception:                                         # noqa: BLE001
        return None
    finally:
        _FREE_SET.reset(token)
    return None


def reflections_for_refinement(path) -> tuple:
    """`(mtz, format, errors, test_set)` for a reflection file a refinement
    will read. An MTZ is returned as read and `test_set` is None: its flag
    is read in REFMAC's own convention. A structure-factor mmCIF is
    converted by `run.read_reflections` and its deposited test set carried
    in REFMAC's convention by `test_set_for_refinement`, whose record is
    `test_set`; that function's refusal is raised."""
    from ..run import read_reflections
    mtz, fmt, errors = read_reflections(path)
    if mtz is None or fmt != "sf-mmcif":
        return mtz, fmt, errors, None
    return mtz, fmt, errors, test_set_for_refinement(mtz, path)


def _ensure_mtz_for_refinement(path: pathlib.Path, out: pathlib.Path,
                               guard: ReadOnlyGuard | None = None) -> tuple:
    """`(path to an MTZ, whether a conversion happened, test_set)`.

    As `_ensure_mtz`, with the deposited test set of a structure-factor
    mmCIF carried in REFMAC's convention (`reflections_for_refinement`).
    The written file is read back and identified again with no rewrite
    allowed, so what REFMAC opens is what was checked.
    """
    try:
        import gemmi
        gemmi.read_mtz_file(str(path))
        return path, False, None
    except Exception:
        pass
    mtz, fmt, errors, test_set = reflections_for_refinement(path)
    if mtz is None:
        raise RefmacFailed(
            f"{path} is neither an MTZ nor a readable structure-factor "
            f"mmCIF, so there is nothing to refine against. "
            + " | ".join(errors))
    conv = safe_destination(out, "reflections_from_mmcif.mtz", guard=guard)
    mtz.write_to_file(str(conv))
    if test_set and test_set.get("identified"):
        import gemmi
        test_set_for_refinement(gemmi.read_mtz_file(str(conv)), path,
                                rewrite=False)
        test_set["written_file_checked"] = str(conv)
    return conv, True, test_set


#: The two observations a refinement can be run against. Naming them here
#: rather than in a message means a caller can pass one.
OBSERVATION_CHOICES = ("amplitude", "intensity")


def detect_columns(mtz_path: str, observation: str = "") -> dict:
    """Map role -> actual column label in this MTZ, and refuse when unclear.

    Three rules go beyond matching on the column type.

    An amplitude and its uncertainty come from one dataset. An MTZ may hold
    several, and pairing an amplitude from one with a sigma from another
    weights every reflection by an uncertainty that does not belong to it,
    while the refinement still completes.

    A free-set flag is recognised from its values, not from its type. A
    batch number, an image number and a run index are all type `I`, and a
    refinement against a free set that is really a batch number has no
    held-out statistic.

    Where the choice is not forced, the function refuses and names the
    candidates, and the caller resolves it with one argument.
    """
    import gemmi
    mtz = gemmi.read_mtz_file(str(mtz_path))
    cols = [(c.label, c.type, c.dataset_id) for c in mtz.columns]
    present = {lab: typ for lab, typ, _d in cols}
    dataset_of = {lab: d for lab, _t, d in cols}
    out, used, why = {}, set(), {}

    # 1. By name, in preference order, with the type required to agree.
    #    The free flag is resolved by `free_flag_column`, the one reader
    #    of a test flag in the package; here its label pass only, and its
    #    value pass below once the observation's dataset is known.
    for role, candidates in _WANTED.items():
        if role == "FREE":
            _fr = free_flag_column(mtz, fallback=False)
            if _fr["label"]:
                out[role] = _fr["label"]
                used.add(_fr["label"])
                why[role] = _fr["how"]
            continue
        for lab in candidates:
            if lab in present and lab not in used \
                    and present[lab] == _TYPE_FOR[role]:
                out[role] = lab
                used.add(lab)
                why[role] = "matched by label"
                break

    # 2. The sigma follows its amplitude's dataset. A named match that
    #    crosses datasets is rejected and not repaired, because a label
    #    that names the wrong dataset is not a reliable one.
    if "FP" in out and "SIGFP" in out and \
            dataset_of[out["SIGFP"]] != dataset_of[out["FP"]]:
        used.discard(out["SIGFP"])
        why["SIGFP"] = (f"the labelled sigma {out['SIGFP']!r} is in dataset "
                        f"{dataset_of[out['SIGFP']]} and the amplitude is in "
                        f"{dataset_of[out['FP']]}")
        del out["SIGFP"]

    # 3. Fall back within one dataset, and only when the choice is forced.
    #    Each observation kind is resolved as a unit, so a sigma cannot be
    #    taken from the other kind: an amplitude's sigma and a mean
    #    intensity's are both type Q, and a type-only fallback could hand
    #    REFMAC `SIGFP=SIGIMEAN`, which weights amplitudes by an
    #    intensity's uncertainty and completes without complaint.
    def _fallback(role, ds, exclude=()):
        want = _TYPE_FOR[role]
        pool = [lab for lab, typ, d in cols
                if typ == want and lab not in used and lab not in exclude
                and (ds is None or d == ds)
                and not (role == "FP" and lab in MAP_COEFFICIENT_LABELS)]
        if len(pool) == 1:
            out[role] = pool[0]
            used.add(pool[0])
            why[role] = (f"the only unused column of type {want}"
                         + ("" if ds is None else f" in dataset {ds}"))
            return True
        if len(pool) > 1:
            raise RefmacFailed(
                f"{mtz_path}: {role} is ambiguous. {len(pool)} columns of "
                f"type {want} could be it: {sorted(pool)}. This refuses "
                f"rather than choosing, because choosing wrongly completes "
                f"a refinement against the wrong data and reports nothing. "
                f"Pass the column explicitly.")
        return False

    # The sigma of whichever observation kind was not named must not be
    # eligible for the other's sigma role.
    other_sigma = {"SIGFP": "SIGIP", "SIGIP": "SIGFP"}
    for obs, sig in OBSERVATION_ROLES:
        if obs not in out:
            _fallback(obs, None)
        ds_obs = dataset_of.get(out[obs]) if obs in out else None
        if obs in out and sig not in out:
            claimed = {out[other_sigma[sig]]} if other_sigma[sig] in out \
                else set()
            _fallback(sig, ds_obs, exclude=claimed)

    ds = (dataset_of.get(out.get("FP")) if "FP" in out
          else dataset_of.get(out.get("IP")))
    if "FREE" not in out:
        _fr = free_flag_column(mtz, ds)
        why["FREE_rejected"] = _fr["rejected"]
        if _fr["ambiguous"]:
            raise RefmacFailed(
                f"{mtz_path}: FREE is ambiguous. {len(_fr['ambiguous'])} "
                f"columns of type {_TYPE_FOR['FREE']} could be it: "
                f"{sorted(_fr['ambiguous'])}. This refuses rather than "
                f"choosing, because choosing wrongly completes a refinement "
                f"against the wrong data and reports nothing. Pass the "
                f"column explicitly.")
        if _fr["label"]:
            out["FREE"] = _fr["label"]
            used.add(_fr["label"])
            why["FREE"] = _fr["how"]

    # Which observation the refinement uses. A file may state amplitudes,
    # intensities, or both, and refining against one is a different
    # measurement from refining against the other. Where both are complete
    # the file does not force the choice, so the function refuses and names
    # both, which is its third rule.
    complete = [(obs, sig) for obs, sig in OBSERVATION_ROLES
                if obs in out and sig in out]
    defaulted = False
    # The caller resolves that refusal with `observation`. The message below
    # names the argument for the command line, the library and the MCP
    # server.
    if observation:
        if observation not in OBSERVATION_CHOICES:
            raise RefmacFailed(
                f"observation={observation!r} is not one of "
                f"{OBSERVATION_CHOICES}")
        want = "IP" if observation == "intensity" else "FP"
        chosen = [(o, sg) for o, sg in complete if o == want]
        if not chosen:
            have = ", ".join(o for o, _ in complete) or "neither"
            raise RefmacFailed(
                f"{mtz_path}: {observation} was asked for and the file does "
                f"not state a complete pair for it. Complete pairs present: "
                f"{have}. Nothing was chosen.")
        complete = chosen
    elif len(complete) > 1:
        # Both kinds are complete and the caller chose neither. The
        # amplitudes are used and the record says the default chose them,
        # because refining against one kind is a different measurement
        # from refining against the other.
        complete = [(o, sg) for o, sg in complete if o == "FP"]
        defaulted = True
    if False:
        raise RefmacFailed(
            f"{mtz_path}: the file states BOTH amplitudes "
            f"({out['FP']}/{out['SIGFP']}) and intensities "
            f"({out['IP']}/{out['SIGIP']}). Refining against one is a "
            f"different measurement from refining against the other and "
            f"the file does not say which is meant, so this refuses "
            f"rather than choosing. On the command line pass "
            f"--observation amplitude or --observation intensity; from the "
            f"library or the MCP server pass observation='amplitude' or "
            f"observation='intensity' to choose, and record which was "
            f"chosen beside any number that comes out.")
    if not complete:
        named = ", ".join(
            f"{r}: {why[r]}" for r in ("FP", "SIGFP", "IP", "SIGIP")
            if r in why and r not in out)
        raise RefmacFailed(
            f"{mtz_path}: could not identify an observation to refine "
            f"against. Neither an amplitude and its sigma (FP, SIGFP) nor "
            f"a mean intensity and its sigma (IP, SIGIP) could be resolved. "
            + (named + ". " if named else "")
            + f"Columns present: "
            + ", ".join(f"{lab} (type {typ}, dataset {d})"
                        for lab, typ, d in cols))
    out["_observation"] = "intensity" if complete[0][0] == "IP" \
        else "amplitude"
    out["_observation_chosen_by"] = (
        "the caller" if observation else
        ("the default: the file states both amplitudes and intensities "
         "and no choice was given, so the amplitudes are used")
        if defaulted else "the file, which states only one")
    # The roles of the kind not being used are dropped, so no caller can
    # read a column it is not refining against as though it were.
    for obs, sig in OBSERVATION_ROLES:
        if (obs, sig) != complete[0]:
            out.pop(obs, None)
            out.pop(sig, None)
    out["_all_columns"] = sorted(present)
    out["_datasets"] = {lab: dataset_of[lab] for lab in present}
    out["_how"] = why
    return out


def parse_r_factors(log_text: str) -> dict:
    """Initial and final R and R-free, from REFMAC's "Final results" block.

    The block is laid out as two columns, initial then final, one row per
    statistic:

                          Initial    Final
               R factor    0.2346   0.2317
                 R free    0.2751   0.2737

    The two numbers on the "R factor" row are the same statistic at two time
    points, not R and R-free at one. Read the other way, R-free would come
    back unchanged with a delta of exactly 0.0000.

    The per-cycle table is also read, which gives a check: its last row must
    agree with the final column of the summary block.
    """
    out, rows = {}, []
    # The cycle table is entered only after its own header. Matching any line
    # of the shape "int float float float" also matches rows of unrelated
    # integer tables earlier in the log, and the cross-check against the
    # summary can then agree by coincidence rather than by reading the right
    # table.
    in_cycles = False
    for line in log_text.splitlines():
        s = line.strip()
        if "Ncyc" in s and "Rfact" in s and "Rfree" in s:
            in_cycles = True
            continue
        nums = re.findall(r"-?[0-9]*\.[0-9]+", s)
        if s.startswith("R factor") and len(nums) >= 2:
            in_cycles = False
            out["r_initial"], out["r_final"] = float(nums[0]), float(nums[1])
        elif s.startswith("R free") and len(nums) >= 2:
            out["rfree_initial"], out["rfree_final"] = float(nums[0]), float(nums[1])
        elif in_cycles:
            m = re.match(r"^(\d+)\s+(0\.\d+)\s+(0\.\d+)\s", s)
            if m:
                rows.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
            elif rows and (s.startswith("$$") or not s):
                # A "$$" line also sits between the header and the first data
                # row, so only a terminator that follows data rows ends the
                # table.
                in_cycles = False

    if rows:
        out["cycles"] = [{"ncyc": n, "r": r, "rfree": rf} for n, r, rf in rows]
        # Cross-check the two independent sources rather than trusting either.
        if "rfree_final" in out and abs(rows[-1][2] - out["rfree_final"]) > 5e-4:
            out["parse_warning"] = (
                f"summary R-free {out['rfree_final']} disagrees with the last "
                f"cycle row {rows[-1][2]}; treat both as unverified")
    if "rfree_initial" in out and "rfree_final" in out:
        out["delta_rfree"] = round(out["rfree_final"] - out["rfree_initial"], 4)
    if "r_initial" in out and "r_final" in out:
        out["delta_r"] = round(out["r_final"] - out["r_initial"], 4)
    return out


#: A move in R-free smaller than this is not read as a direction. It is
#: the precision a wwPDB report states R-free to, so a smaller move is
#: below what anyone downstream can see.
RFREE_NOISE = 0.001


def _free_set_verdict(res: dict) -> dict:
    """Which way the cross-validated statistic moved, and what that permits.

    R-work is the fitted objective, and added parameters lower it without
    the model coming closer to the truth. R-free is computed on reflections
    withheld from the fit, so it is the statistic that can refuse a
    refinement.

    Four cases are distinguished, each with its own reading: a rise, a
    fall, a move inside the noise, and a log that does not carry the values.
    """
    ri, rf = res.get("r_initial"), res.get("r_final")
    fi, ff = res.get("rfree_initial"), res.get("rfree_final")
    if None in (ri, rf, fi, ff):
        return {"decided": False, "moved": "unknown",
                "accept": False,
                "reading": "the log did not carry both R and R-free at both "
                           "ends, so the refinement is UNJUDGED. That is not "
                           "a statement that it was harmless."}
    d_work, d_free = rf - ri, ff - fi
    gap_before, gap_after = fi - ri, ff - rf
    common = {"decided": True,
              "delta_r_work": round(d_work, 4),
              "delta_r_free": round(d_free, 4),
              "gap_before": round(gap_before, 4),
              "gap_after": round(gap_after, 4),
              "noise": RFREE_NOISE}
    if d_free > RFREE_NOISE:
        # Each sign is read separately. Overfitting is a specific pattern,
        # the fitted objective falling while the cross-validated one
        # rises, and the advice for it is specific too. Where both rise,
        # the refinement did not converge, which is a different reading
        # with different advice.
        if d_work < -RFREE_NOISE:
            return {**common, "moved": "rose", "accept": False,
                    "reading": (
                        f"R-FREE ROSE by {d_free:+.4f} while R-WORK FELL "
                        f"by {d_work:+.4f}, and the gap widened from "
                        f"{gap_before:.4f} to {gap_after:.4f}. The fitted "
                        f"objective improved and the cross-validated one "
                        f"got worse, which is what overfitting looks "
                        f"like. **DO NOT TAKE THIS MODEL AS AN "
                        f"IMPROVEMENT.** Refine with fewer free "
                        f"parameters or a tighter restraint weight before "
                        f"trying again: a lower weight on the X-ray term, "
                        f"jelly-body restraints for a model that fits its "
                        f"density poorly, or grouped rather than "
                        f"individual displacement parameters. Running "
                        f"more cycles of the same block will make this "
                        f"worse.")}
        if d_work > RFREE_NOISE:
            return {**common, "moved": "rose", "accept": False,
                    "reading": (
                        f"BOTH ROSE: R-work by {d_work:+.4f} and R-free "
                        f"by {d_free:+.4f}, with the gap moving from "
                        f"{gap_before:.4f} to {gap_after:.4f}. The fitted "
                        f"objective got WORSE, so this is not "
                        f"overfitting: overfitting lowers the quantity "
                        f"being minimised. A refinement that worsens its "
                        f"own target usually means a wrong or mismatched "
                        f"input rather than too many parameters. Check "
                        f"that the reflections match the model's cell and "
                        f"symmetry, that the resolution range and the "
                        f"free set are the intended ones, that the "
                        f"restraint dictionary covers every component, "
                        f"and that the starting coordinates are the ones "
                        f"you meant to refine. **DO NOT TAKE THIS MODEL "
                        f"AS AN IMPROVEMENT**, and do not respond by "
                        f"changing the restraint weight until the inputs "
                        f"are confirmed.")}
        return {**common, "moved": "rose", "accept": False,
                "reading": (
                    f"R-FREE ROSE by {d_free:+.4f} while R-work moved "
                    f"{d_work:+.4f}, inside the {RFREE_NOISE} noise band, "
                    f"so the fitted objective is unchanged within it and "
                    f"the gap moved from {gap_before:.4f} to "
                    f"{gap_after:.4f}. A cross-validated statistic "
                    f"worsening while the fitted one stands still is not "
                    f"the overfitting signature, which needs R-work to "
                    f"fall. **DO NOT TAKE THIS MODEL AS AN "
                    f"IMPROVEMENT**, and read the local evidence at the "
                    f"atoms that moved before deciding what it is.")}
    if d_free < -RFREE_NOISE:
        return {**common, "moved": "fell", "accept": True,
                "reading": (
                    f"R-free fell by {d_free:+.4f} while R-work moved "
                    f"{d_work:+.4f}. That is consistent with a real "
                    f"improvement and does not establish one: read it with "
                    f"the local evidence at the atoms that moved, because a "
                    f"global statistic cannot say whether any individual "
                    f"atom is better placed.")}
    return {**common, "moved": "unchanged", "accept": False,
            "reading": (
                f"R-free moved {d_free:+.4f}, inside {RFREE_NOISE}, while "
                f"R-work moved {d_work:+.4f}. The refinement changed the "
                f"fitted objective and the withheld reflections did not "
                f"notice, so it is NOT evidence of an improvement. Whether "
                f"the model is better is decided by the local evidence, not "
                f"here.")}


#: What the default keywords do not reproduce.
#:
#: `refi bref ISOT` refines one isotropic B per atom. A model refined
#: under TLS, or carrying anisotropic displacement parameters, is
#: described by more than that, and re-refining it isotropically
#: without the groups gives a different model (see `run`).
#:
#: Measured on one package: the model carries TLS groups and
#: anisotropic parameters for nearly every atom, and a
#: 10-cycle run under these keywords raised
#: R-work by `0.0203` and R-free by `0.0277`. A control on the same
#: coordinates with the report's restraints added raised them by
#: `0.0191` and `0.0269`, so the restraints were not the cause. A
#: preceding geometry correction was not the cause either: its
#: starting R-free was `0.2628` against `0.2627` without it.
#:
#: Supplying the groups is not a safe default. `diagnose.tls` returns
#: UNDECIDED on whether such a file's parameters are residual or
#: total, because the file states neither, so supplying the groups
#: could double-count a contribution of `4.77` to `9.73` square
#: Angstrom instead of restoring it. Such a refinement is therefore
#: refused.
B_MODEL_THIS_CANNOT_REPRODUCE = (
    "a model refined under TLS, or carrying anisotropic displacement "
    "parameters, is not described by the one isotropic B per atom "
    "these keywords refine")


def b_model_mismatch(model: str) -> dict:
    """Whether these keywords can reproduce this model's B treatment.

    Returns a record and not a boolean, so that the caller can state
    why a run was refused and what would let it proceed.

    A model with no TLS categories and no anisotropic parameters is one
    these keywords describe, and its record is `mismatch: False`. A
    model that cannot be read gives `undecided: True`.
    """
    out = {"mismatch": False, "n_tls_groups": 0,
           "n_anisotropic_atoms": 0, "why": "", "what_would_allow_it": ""}
    try:
        import gemmi as _g
        from ..diagnose import tls as _tls
        try:
            out["n_tls_groups"] = len(_tls.groups(str(model)))
        except Exception:                                     # noqa: BLE001
            out["n_tls_groups"] = 0
        st = _g.read_structure(str(model))
        n_aniso = sum(
            1 for ch in st[0] for r in ch for a in r
            if any(abs(v) > 1e-9 for v in (a.aniso.u11, a.aniso.u22,
                                           a.aniso.u33, a.aniso.u12,
                                           a.aniso.u13, a.aniso.u23)))
        out["n_anisotropic_atoms"] = n_aniso
        out["n_atoms"] = st[0].count_atom_sites()
    except Exception as exc:                                  # noqa: BLE001
        out["why"] = (f"the model's B treatment could not be read "
                      f"({type(exc).__name__}: {exc}), so this says "
                      f"nothing either way")
        out["undecided"] = True
        return out

    bits = []
    if out["n_tls_groups"]:
        bits.append(f"{out['n_tls_groups']} TLS group(s)")
    if out["n_anisotropic_atoms"]:
        bits.append(f"anisotropic parameters for "
                    f"{out['n_anisotropic_atoms']} of "
                    f"{out.get('n_atoms', '?')} atom(s)")
    if not bits:
        out["why"] = ("the model carries no TLS categories and no "
                      "anisotropic parameters, so one isotropic B per "
                      "atom describes it")
        return out

    out["mismatch"] = True
    out["why"] = (
        f"this model carries {' and '.join(bits)}, and "
        f"{B_MODEL_THIS_CANNOT_REPRODUCE}. Refining it under them "
        f"discards that treatment, which raised R-free by 0.0277 on a "
        f"measured package, and whether this file's parameters are "
        f"residual or total is UNDECIDED from the file, so supplying "
        f"the groups could double-count rather than restore them")
    out["what_would_allow_it"] = (
        "pass `tlsin` with the groups in REFMAC's own format AND "
        "establish from the refinement record whether the deposited "
        "parameters are residual or total, or pass "
        "`b_model_mismatch_is_accepted=True` to proceed anyway and "
        "have the record say the B treatment was not reproduced")
    # WHETHER THE MODEL CAN BE RESTARTED AS WHAT IT IS. Where the
    # anisotropic records equal the stated TLS contribution plus an
    # isotropic residual, the residual is recoverable by arithmetic and
    # a TLS refinement can be restarted from the stated tensors. That
    # is decided from the file's numbers, not from its header.
    try:
        from . import tls_restart as _tr
        out["restart"] = _tr.decompose(str(model))
    except Exception as exc:                                  # noqa: BLE001
        out["restart"] = {"decided": False, "restartable": False,
                          "why": (f"the restart check could not run: "
                                  f"{type(exc).__name__}: {exc}")}
    if out["restart"].get("restartable"):
        out["what_would_allow_it"] = (
            "nothing further: `run` restarts the TLS refinement from the "
            "stated groups and the recovered residual B. Pass "
            "`restart_tls=False` to have it refuse instead, or "
            "`b_model_mismatch_is_accepted=True` to run the keywords on "
            "the model as it stands")
    return out


DEFAULT_KEYWORDS = [
    "make hydrogen ALL hout NO",
    "refi bref ISOT",
    "solvent YES",                      # bulk solvent scaling, not water picking
    "solvent vdwprobe 1.3 ionprobe 1.0 rshrink 1.0",
    "weight AUTO",
    "ncyc 10",
]


#: The X-ray weight a refinement with cycles runs at, as a fraction of
#: the matrix weight REFMAC's own `weight AUTO` reaches on the same model
#: and keywords. A refinement whose keywords say `weight AUTO` runs twice:
#: once as written, to read the matrix weight AUTO settles on from the
#: program's log, and again with `weight MATRIX` at this fraction of it.
#: The second run is the result. Measured on 96 recorded whole-model
#: refinement cycles, re-run from their exact inputs: at half the AUTO
#: weight the clashscore was worse than the cycle's input in 16 cycles
#: against 47 at AUTO, the rotamer outlier percentage in 32 against 49,
#: and the median R-free change was -0.0018 against -0.0015. AUTO's
#: matrix weight varies 300-fold between structures, so no fixed matrix
#: weight stands in for it. Only this one factor was measured, and only
#: on whole-model refinement with refmac5.
AUTO_WEIGHT_FACTOR = 0.5

def halved_weight_applies(*, positions_only: bool, tls_restart: bool,
                          tlsin: bool, named_hold: bool,
                          refmacat: bool) -> bool:
    """Whether a refinement runs at `AUTO_WEIGHT_FACTOR` of AUTO's weight:
    whole-model refinement by refmac5, the form the factor was measured on.
    A coordinates-only refinement, a TLS restart or supplied TLSIN, a
    refinement holding named residues (a hand correction's local route) and
    refmacat's route run once, at the keywords' own weight."""
    return not (positions_only or tls_restart or tlsin or named_hold
                or refmacat)


#: A `weight` keyword line that asks for REFMAC's automatic weighting
#: and nothing else.
_WEIGHT_AUTO = re.compile(r"^\s*weig\w*\s+auto\s*$", re.I)

#: The matrix weight REFMAC reports for each cycle of an AUTO run.
_WEIGHT_MATRIX = re.compile(r"Weight matrix\s+([0-9.Ee+-]+)")

#: The lines in which REFMAC (refmac5: "Dictionary files for restraints")
#: and servalcat's refmacat ("Reading monomers from") name the monomer
#: library they read. One of them must name the aligned library.
_LIBRARY_LINES = (re.compile(r"Dictionary files for restraints\s*:\s*(\S+)"),
                  re.compile(r"Reading monomers from\s+(\S+)"))


#: The largest fraction of a model's hydrogens a refinement may fail to
#: write back before its result is refused. REFMAC writes back the
#: hydrogens its library places on each residue in its chain context, so a
#: hydrogen the library does not describe there (a 5'-terminal HO5' on a
#: nucleotide, measured on one entry: 4 of 2223) is not written. Such a
#: hydrogen is named in the record, a hydrogen added is never accepted, and
#: a loss past this fraction is a refinement that did not carry the model's
#: hydrogens and is refused.
HYDROGENS_NOT_WRITTEN_BACK_MAX_FRACTION = 0.02


#: REFMAC's sparse solver prints its iterations as `iters N ...`; a NaN
#: there means the normal matrix could not be solved and the shifts that
#: follow are not a refinement.
_SOLVER_NAN = re.compile(r"^\s*iters\s+\d+\s+.*\bNaN\b", re.M)


class RefmacPathTooLong(RefmacFailed):
    """A path REFMAC would open is longer than it can read, so nothing was
    started. The length comes from the output directory and the model's
    name, which every later call in the same run shares, so the scope is
    ENVIRONMENT."""
    scope = "ENVIRONMENT"


#: The path class whose rule decides whether a command-line argument is an
#: absolute path: `pathlib.PurePath`, which is this platform's.
_PATH_FLAVOR = pathlib.PurePath


def paths_too_long(argv: list, out_dir, model, *, refmacat: bool,
                   extra_dirs=()) -> list:
    """Every path REFMAC would open that is longer than `REFMAC_PATH_MAX`,
    as `(length, path)`: the absolute paths in `argv`, the same file names
    under each of `extra_dirs` (a second pass writes there), and, for
    refmacat, the coordinate file it prepares for refmac5, with the longest
    process identifier.

    A path is absolute by the platform's own rule (`_PATH_FLAVOR`,
    `pathlib.PurePath`): rooted on POSIX, and on Windows carrying a drive
    or a UNC share and a root, so `C:\\work\\refined.mmcif` is measured
    there. The same rule holds on every supported Python version."""
    paths = [str(a) for a in argv[1:]
             if _PATH_FLAVOR(str(a)).is_absolute()]
    for d in extra_dirs:
        paths += [str(pathlib.Path(d) / pathlib.Path(p).name)
                  for p in paths if pathlib.Path(p).parent
                  == pathlib.Path(out_dir)]
    if refmacat:
        paths.append(str(pathlib.Path(out_dir)
                         / ("gemmi_" + pathlib.Path(str(model)).stem + "_"
                            + "9" * PID_DIGITS_MAX + ".crd")))
    return [(len(p), p) for p in paths if len(p) > REFMAC_PATH_MAX]


#: What REFMAC's log says when its mmCIF reader cannot match a model's
#: anisotropic rows to its atoms (`rdaniso_cif: auth auth_seq_id mismatch`,
#: then "Problem in read aniso"). The same coordinates in PDB format, where
#: each ANISOU record follows its ATOM record, are read in full.
ANISOTROPIC_ROWS_UNREADABLE = ("Problem in read aniso",
                               "auth_seq_id mismatch")

#: The largest atom serial the PDB format holds.
PDB_ATOM_SERIAL_MAX = 99999


def anisotropic_rows_refused(failed_run_dir) -> str | None:
    """The line of `ANISOTROPIC_ROWS_UNREADABLE` the log of the REFMAC run
    in `failed_run_dir` carries, or None."""
    try:
        text = (pathlib.Path(failed_run_dir) / "refmac.log").read_text(
            errors="replace")
    except OSError:
        return None
    return next((m for m in ANISOTROPIC_ROWS_UNREADABLE if m in text), None)


def fits_pdb_format(st) -> str | None:
    """Why the structure `st` does not fit the PDB format as REFMAC reads
    it, or None where it does: at most `PDB_ATOM_SERIAL_MAX` atoms,
    one-character chain names, residue names of at most three characters,
    and no two residues of one chain under one number and insertion code
    (microheterogeneity, which REFMAC's PDB reader refuses as "different
    residues have the same number")."""
    if st[0].count_atom_sites() > PDB_ATOM_SERIAL_MAX:
        return f"more than {PDB_ATOM_SERIAL_MAX} atoms"
    if any(len(ch.name) > 1 for ch in st[0]):
        return "a chain name longer than one character"
    if any(len(r.name.strip()) > 3 for ch in st[0] for r in ch):
        return "a residue name longer than three characters"
    for ch in st[0]:
        names: dict = {}
        for r in ch:
            names.setdefault((r.seqid.num, (r.seqid.icode or " ").strip()),
                             set()).add(r.name.strip())
        shared = sorted((k, sorted(v)) for k, v in names.items()
                        if len(v) > 1)
        if shared:
            (num, ic), v = shared[0]
            return (f"chain {ch.name} residue {num}{ic} is modelled as "
                    f"{' and '.join(v)} (microheterogeneity), which the "
                    f"program's PDB reader refuses as two residues with one "
                    f"number")
    return None


#: Why a PDB-format copy is read with a `cell` keyword: see `run`.
PDB_COPY_CELL_KEYWORD = (
    "the program takes its cell from the reflection file and, reading PDB "
    "format, keeps fractional coordinates; the copy's own CRYST1 cell, "
    "given as the keyword, leaves no difference to reconcile, so no "
    "coordinate moves")


def pdb_copy_cell(path) -> tuple:
    """The six cell fields of the first CRYST1 record of the PDB file at
    `path`, as the text the record holds (columns 7-54). Raises
    `RefmacFailed` where there is none, so a copy whose cell cannot be
    stated is not used."""
    with open(path) as fh:
        for line in fh:
            if line.startswith("CRYST1"):
                fields = [line[6:15], line[15:24], line[24:33],
                          line[33:40], line[40:47], line[47:54]]
                vals = [f.strip() for f in fields]
                try:
                    [float(v) for v in vals]
                except ValueError as exc:
                    raise RefmacFailed(
                        f"the CRYST1 record of {path} does not hold six "
                        f"numbers: {line.rstrip()}") from exc
                return tuple(vals)
    raise RefmacFailed(f"{path} carries no CRYST1 record, so the cell the "
                       f"program would read it in cannot be stated")


class RefinementDiverged(RefmacFailed):
    """REFMAC's solver returned NaN. The same refinement of this model
    would do the same, so the scope is ROUTE."""
    scope = "ROUTE"


def diverged(log: str) -> str | None:
    """Why a refinement's log shows its solver failed, or None. An R-free
    that rises is not read here: that is the judge's to weigh."""
    n_nan = len(_SOLVER_NAN.findall(log or ""))
    if n_nan:
        return (f"REFMAC's solver returned NaN in {n_nan} iteration "
                f"line(s), so the normal matrix was not solved")
    return None


class RestraintLibraryNotUsed(RefmacFailed):
    """The refinement program did not read the aligned monomer library, or
    it could not be built. The run's environment, not the model, is at
    fault, so nothing it wrote is used."""
    scope = "ENVIRONMENT"


def library_named_in_log(log: str) -> list:
    """Every monomer-library location REFMAC or refmacat names in `log`."""
    found = []
    for rx in _LIBRARY_LINES:
        found += [m.group(1) for m in rx.finditer(log or "")]
    return found


#: Why held hydrogens the program did not write back are not counted
#: among the restraints it had to impose.
HELD_HYDROGENS_DROPPED = (
    "held hydrogen(s) the program did not write back: it dropped them, so "
    "it could neither restrain nor refine them; each is put back riding "
    "its parent (`restore_hydrogens_not_written_back`), and they are not "
    "counted among the restraints the program had to impose")


def held_hydrogens_not_written_back(model_in, model_out, hold,
                                    zero_atoms) -> list:
    """The hydrogens a hold covers (every atom of a residue in `hold`, as
    `(chain, number)`, and each of `zero_atoms`, as `(chain, number,
    insertion code, atom name, altloc)`) that `model_in` carries and
    `model_out` does not, as `(chain, number, insertion code, atom name,
    altloc)`, sorted."""
    held_res = {(str(c), int(n)) for c, n in (hold or [])}
    zero = {(str(c), int(n), str(i or ""), str(a), str(al or ""))
            for c, n, i, a, al in (zero_atoms or [])}
    gone = hydrogen_atoms(model_in) - hydrogen_atoms(model_out)
    out = set()
    for c, n, i, r, a, al in gone:
        if (c, n) in held_res or (c, n, i, a, al) in zero:
            out.add((c, n, i, a, al))
    return sorted(out)


def hydrogen_atoms(path) -> set:
    """The hydrogen atoms of model 0, by chain, residue, atom name and
    alternate location."""
    import gemmi
    st = gemmi.read_structure(str(path))
    out = set()
    for ch in st[0]:
        for r in ch:
            for a in r:
                if a.is_hydrogen():
                    out.add((ch.name, r.seqid.num, (r.seqid.icode or "")
                             .strip(), r.name, a.name,
                             a.altloc if a.altloc != "\0" else ""))
    return out


#: How far, in Angstrom, a hydrogen's parent may be: the heavy atom of the
#: same residue and conformation nearest to it, within a bond.
HYDROGEN_PARENT_MAX_A = 1.3


def restore_hydrogens_not_written_back(model_in, model_out,
                                       missing) -> list:
    """Put back into `model_out` (mmCIF, edited in place) each hydrogen of
    `model_in` named in `missing` (keys as `hydrogen_atoms` gives them)
    that the refinement did not write.

    A hydrogen rides on its parent, the nearest heavy atom of its residue
    and conformation within `HYDROGEN_PARENT_MAX_A`: it is written at its
    input position moved by its parent's shift, so its bond to the parent
    keeps its length. A hydrogen at occupancy zero is written at its input
    position, because such an atom is held fixed. The row is the input's
    own `_atom_site` row with a new id and those coordinates. Returns one
    record per hydrogen; raises where one has no parent in both files or
    its row cannot be found, so nothing is restored by guess.
    """
    import gemmi
    from ..ligand.edit import AtomSiteEditor, _as_cif
    if not missing:
        return []

    def by_key(st):
        out = {}
        for ch in st[0]:
            for r in ch:
                for a in r:
                    out[(ch.name, r.seqid.num, (r.seqid.icode or "").strip(),
                         r.name, a.name,
                         a.altloc if a.altloc != "\0" else "")] = (r, a)
        return out

    st_in = gemmi.read_structure(str(model_in))
    st_out = gemmi.read_structure(str(model_out))
    a_in, a_out = by_key(st_in), by_key(st_out)
    from .tls_restart import _coordinate_block
    doc_in = gemmi.cif.read(str(model_in))
    doc_out = gemmi.cif.read(str(model_out))
    # The block that holds the coordinates: a refinement program's output
    # can carry further blocks (restraint dictionaries) beside it.
    ed_in = AtomSiteEditor(_coordinate_block(doc_in))
    ed_out = AtomSiteEditor(_coordinate_block(doc_out))
    next_id = ed_out.next_atom_id()
    done = []
    for k, key in enumerate(sorted(missing)):
        if key not in a_in:
            raise RefmacFailed(f"hydrogen {key} is not in the input")
        r_in, h = a_in[key]
        alt = key[5]
        heavy = [a for a in r_in if not a.is_hydrogen()
                 and (a.altloc if a.altloc != "\0" else "") in ("", alt)]
        parent = min(heavy, key=lambda a: a.pos.dist(h.pos), default=None)
        if parent is None or parent.pos.dist(h.pos) > HYDROGEN_PARENT_MAX_A:
            raise RefmacFailed(
                f"hydrogen {key} has no heavy atom of its residue within "
                f"{HYDROGEN_PARENT_MAX_A} A, so it is not restored")
        pkey = key[:4] + (parent.name,
                          parent.altloc if parent.altloc != "\0" else "")
        if pkey not in a_out:
            raise RefmacFailed(
                f"the parent {pkey} of hydrogen {key} is not in the refined "
                f"model, so the hydrogen is not restored")
        p_out = a_out[pkey][1].pos
        if h.occ <= 0:
            new = h.pos
            how = "at its input position, being at occupancy zero"
        else:
            new = gemmi.Position(h.pos.x + p_out.x - parent.pos.x,
                                 h.pos.y + p_out.y - parent.pos.y,
                                 h.pos.z + p_out.z - parent.pos.z)
            how = f"moved with its parent {parent.name}"
        rows = [i for i in ed_in.select(key[0], key[1], key[3],
                                        icode=key[2])
                if ed_in._clean(ed_in.value(i, "label_atom_id")
                                .strip('"')) == key[4]
                and ed_in._clean(ed_in.value(i, "label_alt_id")) == alt]
        if len(rows) != 1:
            raise RefmacFailed(
                f"hydrogen {key}: {len(rows)} input rows match, so it is not "
                f"restored")
        vals = {t: ed_in.value(rows[0], t) for t in ed_in.tags
                if t in ed_out.index}
        vals.update({"id": str(next_id + k),
                     "Cartn_x": "%.3f" % new.x, "Cartn_y": "%.3f" % new.y,
                     "Cartn_z": "%.3f" % new.z})
        # Written directly after its parent's row, so the residue's rows
        # stay together and a reader does not take the hydrogen for a
        # second residue of the same number.
        prow = [i for i in ed_out.select(key[0], key[1], key[3],
                                         icode=key[2])
                if ed_out._clean(ed_out.value(i, "label_atom_id")
                                 .strip('"')) == parent.name
                and ed_out._clean(ed_out.value(i, "label_alt_id"))
                == pkey[5]]
        if len(prow) != 1:
            raise RefmacFailed(
                f"the parent of hydrogen {key} matches {len(prow)} rows of "
                f"the refined model, so the hydrogen is not restored")
        ed_out.loop.add_row([_as_cif(vals.get(t, "?")) for t in ed_out.tags],
                            prow[0] + 1)
        ed_out._refresh()
        done.append({"atom": f"{key[0]}/{key[1]}{key[2]} {key[3]} {key[4]}"
                             + (f" alt {alt}" if alt else ""),
                     "parent": parent.name, "how": how,
                     "parent_shift_A": round(p_out.dist(parent.pos), 3)})
    doc_out.write_file(str(model_out))
    return done


def keep_hydrogens_keywords(kw: list) -> tuple:
    """The keywords with every `make` line set to use the model's own
    hydrogens and write them out (`make hydrogen YES hout YES`).

    REFMAC's default here is `make hydrogen ALL hout NO`: riding hydrogens
    are generated for the refinement and none is written. On a model that
    carries hydrogens the output then carries none, and the model it would
    replace loses every one of them. `YES` uses the hydrogens the model
    has, as riding hydrogens, and `hout YES` writes them back, so the
    refined model holds the same hydrogens as its input. Returns the new
    keywords and the lines changed.
    """
    out, changed, seen = [], [], False
    for line in kw:
        parts = str(line).split()
        if parts and parts[0].lower().startswith("make"):
            seen = True
            new, i = [parts[0]], 1
            got_h = got_out = False
            while i < len(parts):
                t = parts[i]
                if t.lower().startswith("hydr") and i + 1 < len(parts):
                    new += [t, "YES"]
                    got_h = True
                    i += 2
                    continue
                if t.lower() == "hout" and i + 1 < len(parts):
                    new += [t, "YES"]
                    got_out = True
                    i += 2
                    continue
                new.append(t)
                i += 1
            if not got_h:
                new += ["hydrogen", "YES"]
            if not got_out:
                new += ["hout", "YES"]
            text = " ".join(new)
            if text != str(line):
                changed.append({"from": str(line), "to": text})
            out.append(text)
        else:
            out.append(line)
    if not seen:
        out = ["make hydrogen YES hout YES"] + out
        changed.append({"from": None, "to": "make hydrogen YES hout YES"})
    return out, changed


def _cycles_run_here(kw: list) -> int | None:
    """The cycle count the program takes from `kw`: its last ncyc line."""
    return cycles_asked_for(None, list(reversed(kw)))


def cycles_asked_for(ncyc, keywords) -> int | None:
    """How many cycles this call asks the program to run, or None.

    The argument where it is given, and otherwise the keywords. A call
    that states no cycle count runs whatever its keywords say, and the
    default keywords say ten, so an unstated count is not zero. None
    means neither states one and the program's own default applies,
    which refines. Only an explicit zero, from either place, is a run
    that refines nothing.
    """
    if ncyc is not None:
        return int(ncyc)
    for line in (keywords or DEFAULT_KEYWORDS):
        parts = str(line).split()
        if len(parts) >= 2 and parts[0].lower() == "ncyc":
            try:
                return int(parts[1])
            except ValueError:
                return None
    return None


def keywords_for_measurement(model: str,
                             keywords: list[str] | None = None) -> tuple:
    """Keywords for a zero-cycle calculation that describe this model.

    A zero-cycle run refines nothing: it computes structure factors
    from the model as it stands and returns R factors and map
    coefficients. For those to describe the model, the displacement
    keyword has to match what the file carries. The default keyword
    refines one isotropic parameter per atom, and at zero cycles reads
    one, which discards the anisotropic parameters of a model that
    carries them.

    Measured on one structure carrying anisotropic parameters for
    nearly every atom, at zero cycles, against the archive's own
    recalculation of R and R-free: `refi bref MIXED` and `refi bref
    ANIS` give the same pair, and `refi bref ISOT` a different one.
    Reading the anisotropic parameters reproduces the archive's
    figures to 0.0017 and 0.0025, and discarding them misses by 0.0138
    and 0.0144, on the same coordinates.

    The keyword is derived from the file by `b_model_mismatch`, which
    counts the anisotropic atoms it carries. `MIXED` is used where any
    are present, because it treats each atom as the file states it and
    was indistinguishable from `ANIS` on the measured structure.

    The returned keywords are for measurement only. Refining under
    them is a different protocol from the one that produced the model,
    and `run` refuses such a refinement.

    TLS groups are not supplied. A model whose parameters are residual
    to a TLS contribution, with no anisotropic records, is still read
    with less displacement than its refinement gave it, and the state
    record carries that caveat beside the figure.

    Returns `(keywords, note)`. `note` is None where nothing was
    changed, so a record cannot claim an adjustment that was not made.
    """
    kw = list(keywords or DEFAULT_KEYWORDS)
    try:
        bm = b_model_mismatch(model)
    except Exception as exc:                                  # noqa: BLE001
        # The model's treatment could not be read, so nothing is derived
        # and the note says so: the figure that follows is under the
        # unchanged keywords.
        return kw, {"used": None, "derived": False,
                    "why": (f"the displacement treatment could not be "
                            f"read from the model, so the keywords are "
                            f"unchanged: {type(exc).__name__}: {exc}")}
    n_aniso = bm.get("n_anisotropic_atoms") or 0
    if not n_aniso:
        return kw, None
    out, changed = [], False
    for k in kw:
        if k.strip().lower().startswith("refi bref"):
            out.append("refi bref MIXED")
            changed = True
        else:
            out.append(k)
    if not changed:
        out.append("refi bref MIXED")
    return out, {
        "used": "refi bref MIXED", "derived": True,
        "n_anisotropic_atoms": n_aniso,
        "n_tls_groups": bm.get("n_tls_groups"),
        "why": (f"the model carries anisotropic displacement "
                f"parameters for {n_aniso} atom(s), so they are read "
                f"as the file states them rather than as one isotropic "
                f"value per atom. On one measured structure that is "
                f"the difference between missing the archive's "
                f"recalculated R-free by 0.0144 and by 0.0025"),
        "what_this_does_not_do": (
            "supply TLS groups. Parameters that are residual to a TLS "
            "contribution are still read without it"),
    }


#: The restraint sigma that holds a residue during a protein refinement.
#: Measured on one structure with a covalently bound ligand under a
#: stereocentre restraint the model contradicts: at 0.02 A the held atoms
#: moved up to 0.25 A and the ester angle changed by 7 degrees; at 0.005 A
#: they moved up to 0.037 A and that angle did not change.
HOLD_SIGMA_A = 0.005


#: What a positions-only refinement (`run(positions_only=True)`) is told
#: in place of every B-factor and TLS instruction of its keywords: one
#: overall B, which the program reports as "Refinement of one overall
#: Bfactor" and which leaves every atom's own B as it is, and no TLS
#: cycle, so the tensors of a TLS model restarted from its stated groups
#: are applied and not refined.
POSITIONS_ONLY_LINES = ("refi bref OVER", "refi tlsc 0")

#: The program's own statement of the B mode a positions-only run must
#: report, read from its log (`what_the_program_was_told`).
POSITIONS_ONLY_B_MODE = "Refinement of one overall Bfactor"

#: How far a written displacement parameter may lie from the one a
#: positions-only refinement leaves, in Angstrom^2 of U (B divided by
#: 8 pi^2). The program writes U to four decimals, so a parameter it did
#: not refine reads back within about 1e-4 of the input's.
POSITIONS_ONLY_U_TOLERANCE = 5e-4

#: The same for each stated TLS tensor element, written to four decimals.
POSITIONS_ONLY_TLS_TOLERANCE = 2e-4

#: How far a written occupancy may lie from the input's in a
#: positions-only refinement, which refines no occupancy.
POSITIONS_ONLY_OCC_TOLERANCE = 1e-3


def positions_only_keywords(keywords: list) -> tuple:
    """`keywords` with every B-factor and TLS instruction replaced, for a
    refinement of coordinates only.

    The `bref` and `tlsc` terms are taken out of every `refi` line, and
    a line left with nothing else is dropped; every `bfac` line is
    dropped, because its SET form resets atomic B; an `occupancy` line
    carrying `refine` is dropped, because it refines occupancies (the
    group definitions are inert without it and stay); `POSITIONS_ONLY_LINES`
    are appended. Terms are matched on their first four letters, as the
    program reads them. Returns `(keywords, changed)`, `changed` listing
    each line altered or dropped as it was given.
    """
    out, changed = [], []
    for k in keywords:
        toks = str(k).split()
        head = toks[0][:4].lower() if toks else ""
        if head == "bfac":
            changed.append(k)
            continue
        if head == "occu" and any(t[:4].lower() == "refi" for t in toks[1:]):
            # `occupancy refine` refines occupancies; the group
            # definitions are inert without it and stay.
            changed.append(k)
            continue
        if head == "refi":
            keep, i = [toks[0]], 1
            while i < len(toks):
                if toks[i][:4].lower() in ("bref", "tlsc"):
                    i += 2
                    continue
                keep.append(toks[i])
                i += 1
            if len(keep) != len(toks):
                changed.append(k)
                if len(keep) > 1:
                    out.append(" ".join(keep))
                continue
        out.append(k)
    return out + list(POSITIONS_ONLY_LINES), changed


def _tls_cycles_stated(keywords: list) -> int:
    """The TLS cycle count the last `refi ... tlsc N` term states, or 0."""
    n = 0
    for k in keywords:
        toks = str(k).split()
        if not toks or toks[0][:4].lower() != "refi":
            continue
        for i, t in enumerate(toks[:-1]):
            if t[:4].lower() == "tlsc":
                try:
                    n = int(toks[i + 1])
                except ValueError:
                    pass
    return n


def what_the_program_was_told(log: str) -> dict:
    """What the refinement program's own log says it was told and did:
    its echo of each `refi` line it read, the B-factor mode it reports
    refining ("Refinement of ..."), the TLS refinement cycles it ran,
    and the harmonic restraint count it imposed (None where it states
    none). refmac5 and refmacat write the same lines."""
    from . import anchor as _anchor
    lines = (log or "").splitlines()
    return {
        "refi_lines_read": [l.split("---", 1)[1].strip() for l in lines
                            if re.search(r"Data line---\s*refi", l, re.I)],
        "b_mode": sorted({l.strip() for l in lines if re.match(
            r"\s*Refinement of (individual|one overall|mixed)", l)}),
        "tls_cycles_run": sum(1 for l in lines
                              if "***TLS refinement cycle***" in l),
        "harmonic_restraints_imposed": _anchor.restraint_count(log)}


def displacement_parameters_held(model_in: str, model_out: str) -> dict:
    """Whether `model_out` carries `model_in`'s displacement parameters.

    Per heavy atom present in both, keyed by chain, number, insertion
    code, name and alternate location: an atom with an anisotropic record
    inside a TLS group must carry the group's contribution at its OUTPUT
    position plus the input's isotropic residual
    (`tls_restart.follow_move`, the record of an atom whose position alone
    changed); any other anisotropic atom its input record; an isotropic
    atom its input B. Every TLS tensor element the input states must be
    stated unchanged. Within `POSITIONS_ONLY_U_TOLERANCE` (a B compared
    as U) and `POSITIONS_ONLY_TLS_TOLERANCE`. Every atom's occupancy must
    be the input's within `POSITIONS_ONLY_OCC_TOLERANCE`, and every heavy
    atom of the input must be in the output. `held` is False where any
    differs or any is missing, with the worst atom and the missing ones
    named; a comparison that compared no atom is therefore not held.
    Hydrogens are not compared: the refinement does not write them
    back.
    """
    import math
    import gemmi as _g
    import numpy as np
    from . import tls_restart as _tr

    def atoms(p):
        st = _g.read_structure(str(p))
        out = {}
        for ch in st[0]:
            for r in ch:
                for a in r:
                    if a.is_hydrogen():
                        continue
                    alt = a.altloc if a.altloc not in ("\0", " ") else ""
                    out[(ch.name, r.seqid.num, (r.seqid.icode or "").strip(),
                         a.name, alt)] = a
        return out

    def groups(p):
        try:
            return _tr.read_groups(str(p))
        except Exception:                                     # noqa: BLE001
            return []

    g_in, g_out = groups(model_in), groups(model_out)
    tls_dev = None
    if g_in:
        by_out = {g["id"]: g["stated"] for g in g_out}
        devs = [abs(a - b) for g in g_in
                for a, b in zip(g["stated"], by_out.get(g["id"], []))]
        missing = [g["id"] for g in g_in if g["id"] not in by_out]
        tls_dev = None if missing or not devs else max(devs)
    a_in, a_out = atoms(model_in), atoms(model_out)
    worst, n = (0.0, None), 0
    occ_worst, missing = (0.0, None), []
    for k, a0 in a_in.items():
        a1 = a_out.get(k)
        if a1 is None:
            missing.append(k)
            continue
        n += 1
        if abs(a1.occ - a0.occ) > occ_worst[0]:
            occ_worst = (abs(a1.occ - a0.occ), k)
        if a0.aniso.nonzero():
            u0 = _tr._u(a0)
            exp = None
            if g_in:
                try:
                    exp = _tr.follow_move(
                        g_in, k[0], k[1], u0,
                        [a0.pos.x, a0.pos.y, a0.pos.z],
                        [a1.pos.x, a1.pos.y, a1.pos.z])
                except ValueError:
                    exp = None
            d = float(np.abs(_tr._u(a1) - (u0 if exp is None else exp)).max())
        else:
            d = abs(a1.b_iso - a0.b_iso) / (8.0 * math.pi ** 2)
            if a1.aniso.nonzero():
                d = max(d, float(np.abs(_tr._u(a1)).max()))
        if d > worst[0]:
            worst = (d, k)
    held_atoms = (worst[0] <= POSITIONS_ONLY_U_TOLERANCE
                  and occ_worst[0] <= POSITIONS_ONLY_OCC_TOLERANCE
                  and not missing)
    held_tls = (not g_in) or (tls_dev is not None
                              and tls_dev <= POSITIONS_ONLY_TLS_TOLERANCE)
    return {
        "held": bool(held_atoms and held_tls),
        "atoms_compared": n, "atoms_in_input": len(a_in),
        "largest_difference_U_A2": round(worst[0], 6),
        "largest_occupancy_difference": round(occ_worst[0], 4),
        "largest_occupancy_difference_at": (
            "/".join(str(x) for x in occ_worst[1] if str(x) != "")
            if occ_worst[1] else None),
        "input_atoms_not_in_output": [
            "/".join(str(x) for x in k if str(x) != "")
            for k in missing[:10]],
        "n_input_atoms_not_in_output": len(missing),
        "largest_at": ("/".join(str(x) for x in worst[1] if str(x) != "")
                       if worst[1] else None),
        "tls_groups": len(g_in),
        "tls_tensor_largest_difference": tls_dev,
        "tolerance_U_A2": POSITIONS_ONLY_U_TOLERANCE,
        "tolerance_tls": POSITIONS_ONLY_TLS_TOLERANCE,
        "rule": ("each atom's B or anisotropic record as in the input; in "
                 "a TLS group, the group's contribution at the output "
                 "position plus the input's residual; each stated TLS "
                 "tensor unchanged")}


def run(model: str, mtz: str, out_dir: str, keywords: list[str] | None = None,
        ncyc: int | None = None, guard: ReadOnlyGuard | None = None,
        libin: str = "", tlsin: str = "", observation: str = "",
        require_ligands_preserved: bool = True,
        b_model_mismatch_is_accepted: bool = False,
        refinement_script: str = "",
        hold_ligands: bool = False,
        hold: list | None = None,
        restart_tls: bool = True, tls_cycles: int = 5,
        positions_only: bool = False,
        pdb_format_for_refmac: bool = False) -> dict:
    """Refine `model` against `mtz`, writing only inside `out_dir`.

    `positions_only` refines coordinates and nothing else: every B-factor
    and TLS instruction of the keywords is replaced by
    `POSITIONS_ONLY_LINES` (`positions_only_keywords`), so each atom keeps
    its B and a TLS model restarted from its stated groups keeps its
    tensors (no TLS cycle); the overall scale and bulk solvent still
    refine. The program's log must then state the overall-B mode
    (`POSITIONS_ONLY_B_MODE`) and no TLS refinement cycle, and the written
    model must carry the input's displacement parameters
    (`displacement_parameters_held`); `RefmacFailed` otherwise. The
    record carries both under `positions_only`.

    `restart_tls`: a model whose anisotropic records are the stated TLS
    contribution plus an isotropic residual is refined as that, from the
    recovered residual B and a TLSIN written from the stated tensors (see
    `depverdict.refine.tls_restart`). At zero cycles the tensors are applied
    and not refined; otherwise `tls_cycles` cycles of TLS refinement
    precede the individual cycles. The returned `xyzout` then carries the
    contribution added back, and `xyzout_as_refmac_wrote_it` the file the
    program wrote. Set it False to keep the refusal.

    `hold_ligands` holds every ligand and ion, and any residue covalently
    linked to one, in place: per-atom harmonic restraints at
    `HOLD_SIGMA_A` while the rest of the model refines, one restraint per
    held atom and alternate location, the program's own count of imposed
    restraints required to equal the lines written (`RefmacFailed`
    otherwise), and the held atoms returned to their input coordinates
    afterwards; a held hydrogen the refinement does not write back is
    counted and not required. The record carries what was held
    and how far the restraints had let it move. It is how the protein is
    refined before its ligands, which are refined in a later phase.

    `hold` names further residues, as `(chain, residue number)`, to hold
    the same way: the local route of a hand correction (`refine.local`)
    holds every residue outside the corrected site's neighbourhood, so
    the refinement the cycle is judged on is the correction's and not the
    whole model's. B factors, TLS and scale refine everywhere unless
    `positions_only` holds them.

    `libin` is a restraint dictionary (as AceDRG writes, see
    `depverdict.ligand.restraints`). Without one, a component absent from the
    monomer library is the single most common reason a ligand does not survive
    a refinement.

    A model declaring a covalent link between a ligand and a polymer
    residue is refined through refmacat with the link described so that
    its modifications apply (`depverdict.refine.covalent`), and the record
    carries `covalent_links` with what was checked on the program's own
    output. A link AceDRG describes is also kept in the package's cache
    directory, keyed by what it was made from, so a later run reuses it.
    Where refmacat or AceDRG is absent, or the link cannot be described,
    `CovalentLinkNotApplied` is raised and nothing is refined.

    `tlsin` is a TLS group definition file. A model that was refined with
    TLS and is re-refined without it is a different model, not the same
    one refined further: its B factors stop being residual, the
    parameterisation the depositor chose is discarded, and the R factors
    that come back are not comparable with the deposited ones. Supplying it
    writes TLSOUT beside the other outputs, whose path is in the record.
    The keywords still decide whether TLS is refined (`refi tlsc N`); this
    only puts the groups in front of REFMAC.

    `require_ligands_preserved` raises `depverdict.ligand.inventory.LigandLost`
    when a ligand instance or a ligand atom present in the input is absent from
    the output. Set it False only when a ligand was deliberately removed.
    """
    exe = find_refmac()
    guard = guard or ReadOnlyGuard()
    m = guard.register(model)
    d = guard.register(mtz)
    if libin:
        guard.register(libin)
    # The B treatment is checked before anything runs. A model refined
    # under TLS or carrying anisotropic parameters is not described by one
    # isotropic B per atom, and re-refining it that way raised R-free by
    # 0.0277 on a measured package with no error reported. The comment on
    # `B_MODEL_THIS_CANNOT_REPRODUCE` gives the measurement and the reason
    # supplying the groups is not a safe default.
    #
    # `b_model_mismatch_is_accepted=True` proceeds past the refusal. The
    # record then carries `b_model.reproduced` as false and
    # `b_model.accepted_a_mismatch` as true, and the output is not a
    # refinement of the deposited displacement model.
    #
    # The refusal is a refusal to refine, so it does not apply at zero
    # cycles. A zero-cycle run computes structure factors from the model
    # as it stands and returns R factors and map coefficients, which is a
    # measurement and changes nothing. The condition is therefore the
    # number of cycles asked for.
    _bm = b_model_mismatch(model)
    _restart = None
    _restartable = bool(
        restart_tls and (_bm.get("restart") or {}).get("restartable"))
    _unassisted = bool(_bm.get("mismatch") and not tlsin)
    if (_unassisted and not b_model_mismatch_is_accepted
            and not _restartable and cycles_asked_for(ncyc, keywords) != 0):
        raise RefmacFailed(
            f"{model}: {_bm['why']}. Nothing was refined. "
            f"{_bm['what_would_allow_it']}. The restart check said: "
            f"{(_bm.get('restart') or {}).get('why')}.")

    if tlsin:
        guard.register(tlsin)
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _statement_removed = None
    if _unassisted:
        from . import tls_restart as _tr
        if _restartable and not b_model_mismatch_is_accepted:
            # THE RESTART. Derived files, written inside `out` like the
            # component-code substitution below, and never registered as
            # inputs: the inputs are the files the caller named.
            try:
                _restart = _tr.prepare(str(m), str(out))
            except _tr.TLSRestartRefused:
                # The restart's own refusal, with its record and scope.
                raise
            except RuntimeError as exc:
                raise TLSRestartNotReproduced(
                    f"{model}: the TLS restart failed its own check on the "
                    f"files it wrote ({exc}), so nothing was run through "
                    f"it") from exc
            m = pathlib.Path(_restart["model"])
            tlsin = _restart["tlsin"]
        else:
            # THE KEYWORDS ARE RUN ON THE ATOM RECORDS AS THEY STAND. The
            # refinement program acts on the file's statement about its
            # U values when it reads a model, and what it then computes
            # is not what the atom records say.
            _statement_removed = _tr.without_statement(str(m), str(out))
            if _statement_removed:
                m = pathlib.Path(_statement_removed)

    # A component code REFMAC cannot read is substituted, not refused.
    # REFMAC 5.8 stops with "New ligand has been encountered" on any code
    # longer than three characters, whatever dictionary is supplied, and
    # the wwPDB assigns five characters to every newly defined component.
    # The substitution lets such a structure be refined by this route. It
    # renames the component and nothing else, and the output is renamed
    # back with the count asserted in both directions.
    from . import longcode as _longcode
    sub = _longcode.prepare(str(m), str(out), libin=libin)
    if sub["mapping"]:
        m = pathlib.Path(sub["model"])
        libin = sub["libin"]

    # A COVALENT LINK BETWEEN A LIGAND AND A POLYMER RESIDUE is refined
    # through refmacat, with the link described so that its
    # modifications apply: the hydrogen the bond replaces and the
    # residue's own hydrogen on the linked atom are not generated, and
    # the link's bond, angles, torsions and plane are restrained. See
    # `depverdict.refine.covalent`. A model declaring no such link runs as
    # before. Where the route cannot run, nothing is refined: running
    # `refmac5` alone would generate both hydrogens.
    from . import covalent as _covalent
    _links = _covalent.declared_links(str(m))
    covalent = {"links": [], "dictionaries": []}
    route = None
    _undefined = []
    if _links:
        _undefined = sorted({k["ligand"]["code"] for k in _links
                             if not _covalent.has_dictionary(
                                 k["ligand"]["code"], libin)})
    if _undefined:
        # No dictionary defines the ligand, so no link can be described.
        # refmac5 is run as for any model, and it stops on the component
        # and names it, which is the failure a caller already handles
        # and the remedy (the dictionary) is the same.
        _links = []
    if _links:
        route = find_refmacat()
        _named = "; ".join(
            f"{k['polymer']['code']} {k['polymer']['chain']}/"
            f"{k['polymer']['seqid']} {k['polymer']['atom']} to "
            f"{k['ligand']['code']} {k['ligand']['chain']}/"
            f"{k['ligand']['seqid']} {k['ligand']['atom']}"
            for k in _links)
        # Every message and record below names each component by the code
        # the model carries, not by a substitute REFMAC reads it under.
        _named = as_the_model_names_it(_named, sub["restore"])
        if not route:
            _no = CovalentLinkNotApplied(
                f"{model}: the model declares a covalent link between a "
                f"ligand and a polymer residue ({_named}), and refmacat "
                f"(servalcat), which applies a link's modifications when "
                f"it places hydrogens, is not installed here. Nothing was "
                f"refined: refmac5 alone generates the hydrogen the bond "
                f"replaces. This is a could-not-run, not a result. "
                f"refmacat is servalcat's REFMAC wrapper, distributed with "
                f"CCP4.")
            _no.links = _restore_links(_links, sub["restore"])
            _no.cause = "refmacat_not_installed"
            raise _no
        try:
            covalent = _covalent.describe(str(m), str(out), libin=libin)
        except _covalent.LinkNotDescribed as exc:
            _no = CovalentLinkNotApplied(
                f"{model}: "
                + as_the_model_names_it(str(exc), sub["restore"]))
            _no.links = _restore_links(exc.links, sub["restore"])
            _no.cause = "covalent_link_not_described"
            raise _no from exc
        except Exception as exc:                              # noqa: BLE001
            # AceDRG absent, or a dictionary that cannot be read: the
            # link cannot be described, so nothing is refined.
            _no = CovalentLinkNotApplied(
                f"{model}: the model declares a covalent link between a "
                f"ligand and a polymer residue ({_named}), and it could "
                f"not be described so that its modifications apply: "
                f"{type(exc).__name__}: "
                f"{as_the_model_names_it(str(exc), sub['restore'])}. "
                f"Nothing was refined. This is a could-not-run, not a "
                f"result.")
            _no.links = _restore_links(_links, sub["restore"])
            raise _no from exc

    d, converted, _test_set = _ensure_mtz_for_refinement(d, out, guard=guard)
    _pairs = mean_of_friedel_pairs(d, out, guard=guard)
    _mean_of_pairs = None
    if _pairs is not None:
        d, _mean_of_pairs = _pairs
    cols = detect_columns(str(d), observation=observation)
    kw = list(keywords or DEFAULT_KEYWORDS)
    from . import anchor as _anchor
    _named_hold = sorted({(str(c), int(n)) for c, n in (hold or [])})
    _lig_hold = _anchor.ligands_and_linked(str(m)) if hold_ligands else []
    hold = sorted(set(_lig_hold) | set(_named_hold))
    # One line per held atom, in the model's order, each line once: a
    # repeated line is one restraint, so the count the program reports is
    # compared with the lines that can each impose one.
    _hold_lines = (list(dict.fromkeys(
        _anchor.keywords(str(m), hold, HOLD_SIGMA_A))) if hold else [])
    if hold:
        kw += _hold_lines
    # ZERO-OCCUPANCY ATOMS ARE HELD FIXED. The depositor declared them
    # unobserved; they add nothing to the calculated structure factors and
    # are a question for the depositor, not for this refinement. Each is
    # restrained where it is and returned to its input coordinates after
    # the run (asserted below). An atom of a residue held whole is held by
    # that residue's lines already.
    _held_res = {(str(c), int(n)) for c, n in hold}
    _zero = [z for z in _anchor.zero_occupancy_atoms(str(m))
             if (z[0], int(z[1])) not in _held_res]
    _zero_lines = (_anchor.atom_keywords(_zero, HOLD_SIGMA_A)
                   if _zero and cycles_asked_for(ncyc, kw) != 0 else [])
    kw += _zero_lines

    # What this run does differently from the one that made the model.
    #
    # A supplied refinement script states the protocol the depositor
    # used. Comparing it against the keywords about to run lets the
    # record say whether a re-refinement is a different refinement or a
    # repeat, which bears on every comparison of an R factor before and
    # after.
    #
    # The difference is reported and not enforced. A difference is
    # usually legitimate: depverdict refines fewer cycles and without TLS
    # by design. The record states the change of protocol so that a
    # before-and-after figure is read with it.
    protocol_difference = None
    if refinement_script:
        try:
            from . import protocol as _protocol
            _p = _protocol.read(refinement_script)
            protocol_difference = _protocol.differs_from(_p, kw)
        except Exception as exc:                              # noqa: BLE001
            # Not a pass. An unreadable script leaves the comparison
            # unmade, which is a different statement from the protocols
            # agreeing, and the record says which.
            protocol_difference = {
                "compared": False,
                "could_not_read_because": str(exc),
                "what_this_does_not_say": (
                    "that the protocols agree. Nothing was compared"),
            }
    if ncyc is not None:
        kw = [k for k in kw if not k.lower().startswith("ncyc")] + [f"ncyc {ncyc}"]
    _restart_cycles = None
    if _restart is not None:
        from . import tls_restart as _tr
        _n = [int(k.split()[1]) for k in kw
              if k.lower().startswith("ncyc") and len(k.split()) > 1
              and k.split()[1].isdigit()]
        # No cycle count stated means the program's own default, which
        # is not zero.
        _restart_cycles = _n[-1] if _n else 1
        kw = _tr.restart_keywords(
            kw, tls_cycles if _restart_cycles > 0 and not positions_only
            else 0)
    _positions_changed = None
    if positions_only:
        kw, _positions_changed = positions_only_keywords(kw)
    # HYDROGENS ARE CARRIED THROUGH. A model that carries hydrogens is
    # refined with them and written with them, and the written model must
    # hold the same hydrogens by name (asserted after the run).
    _h_in = hydrogen_atoms(m)
    # Keyed by the component code the caller's model carries: the program
    # reads `m` under a substitute code (`refine.longcode`) and its output
    # is renamed back before the postcondition reads it.
    if sub["restore"]:
        _h_in = {(c, n, i, sub["restore"].get(r, r), a, al)
                 for c, n, i, r, a, al in _h_in}
    _h_changed = None
    if _h_in:
        kw, _h_changed = keep_hydrogens_keywords(kw)
    # Intensities are recognised and refused here, with the reason, and are
    # not passed to REFMAC as `IP=`. REFMAC's keyword reference states of
    # that option: "In the current version this option works only with twin
    # keyword". Without it REFMAC reports "No F's in mtz_find_max_reso" and
    # stops at "All observed amplitudes are 0". Adding `twin` would change
    # the refinement protocol, which is the caller's decision.
    if cols.get("_observation") == "intensity":
        raise RefmacFailed(
            f"{d}: this file states intensities ({cols['IP']}, "
            f"{cols['SIGIP']}) and no amplitude column. Intensities are "
            f"what the archive asks a depositor to deposit, so this is a "
            f"normal file to hold, but REFMAC cannot refine against it on "
            f"the ordinary path: its keyword reference states that "
            f"LABIN IP/SIGIP 'works only with twin keyword', which is a "
            f"different refinement protocol. Convert the intensities to "
            f"amplitudes first (CTRUNCATE, or any French-Wilson "
            f"treatment) and pass the converted file, or pass the "
            f"amplitude file the data reduction already produced "
            f"alongside it. The conversion is a data-reduction step with "
            f"its own choices, so it is not done silently here.")
    labin = (f"labin FP={cols['FP']} SIGFP={cols['SIGFP']}"
             + (f" FREE={cols['FREE']}" if "FREE" in cols else ""))

    # mmCIF, not PDB. The wwPDB validation and deposition service requires
    # coordinate files in mmCIF, and REFMAC writes it directly when XYZOUT
    # carries the extension. A PDB file would need a conversion step before
    # upload and carries none of the categories most of this package's
    # checks read. The output of a refinement is what the depositor uploads
    # next, so it is written in the format the destination requires.
    #
    # Every destination this wrapper writes is resolved here. An approved
    # output directory says nothing about a file already inside it: a name
    # there may be a hard link to a registered input, and writing through
    # it would modify the input. Two of these names are handed to an
    # external program, so the check runs before the program is invoked.
    xyzout = safe_destination(out, "refined.mmcif", guard=guard)
    hklout = safe_destination(out, "refined.mtz", guard=guard)
    kwout = safe_destination(out, "refmac_keywords.txt", guard=guard)
    logout = safe_destination(out, "refmac.log", guard=guard)
    # refmac5 writes a PDB beside its mmCIF without being asked, so that
    # destination is resolved here with the rest. The name appears in
    # neither `argv`, `refmac.log` nor the result record, and without this
    # line it would be the one destination the pre-write check does not
    # cover.
    pdbout = safe_destination(out, "refined.pdb", guard=guard)
    if route:
        # refmacat keeps the program's own outputs beside its rewritten
        # ones under `--keep_original_output`, which is what keeps the
        # restraint file it prepared, so those names are resolved too.
        for _org in ("refined.mmcif.org", "refined.pdb.org"):
            safe_destination(out, _org, guard=guard)
    # THE PDB FORMAT, where the caller asks for it
    # (`pdb_format_for_refmac`): the model as prepared above is written in
    # PDB format and that copy is what the program reads. REFMAC's mmCIF
    # reader can refuse a model's anisotropic rows
    # (`ANISOTROPIC_ROWS_UNREADABLE`) where the same coordinates in PDB
    # format, each anisotropic record after its atom, are read in full.
    #
    # THE CELL IS GIVEN AS THE COPY STATES IT. The program takes its cell
    # from the reflection file. Reading mmCIF it keeps the model's
    # Cartesian coordinates; reading PDB format it keeps the fractional
    # ones, so where the reflection file's cell carries a decimal the
    # CRYST1 record rounds away, every atom moves in proportion to its
    # distance from the origin and the map is computed from coordinates
    # the model does not hold. A `cell` keyword equal to the copy's own
    # CRYST1 record leaves nothing to reconcile (`PDB_COPY_CELL_KEYWORD`).
    _pdb_copy = None
    _pdb_cell = None
    if pdb_format_for_refmac:
        import gemmi
        _st = gemmi.read_structure(str(m))
        _unfit = fits_pdb_format(_st)
        if _unfit:
            raise RefmacFailed(
                f"{model} does not fit the PDB format as the program reads "
                f"it ({_unfit}), so it cannot be given to the program in "
                f"that format")
        if any(re.match(r"\s*cell\b", k, flags=re.I) for k in kw):
            raise RefmacFailed(
                f"the keywords carry a `cell` line, and a PDB-format copy is "
                f"read with its own CRYST1 cell given as the keyword so that "
                f"no coordinate moves; the two are not combined, so the "
                f"copy was not used")
        _pdb_copy = safe_destination(
            out, pathlib.Path(str(m)).stem + "_for_refmac.pdb", guard=guard)
        _st.write_pdb(str(_pdb_copy))
        _pdb_cell = pdb_copy_cell(_pdb_copy)
        kw = kw + [f"cell {' '.join(_pdb_cell)}"]
        m = pathlib.Path(_pdb_copy)
    if route:
        # servalcat reads the keywords before the program does and its
        # reader refuses the `exte harmonic first` form; `atinfo` names
        # the same atom and imposes the same restraint under both
        # programs (`depverdict.refine.anchor`). Every caller's lines are
        # rewritten, not only the ones this function adds.
        kw = [re.sub(r"^(\s*exte\w*\s+harm\w*\s+)first\b", r"\1atinfo",
                     k, flags=re.I) for k in kw]
    script = "\n".join([labin] + kw + ["END", ""])
    kwout.write_text(script)

    if route:
        exe = find_refmacat()
    argv = [exe, "XYZIN", str(m), "XYZOUT", str(xyzout),
            "HKLIN", str(d), "HKLOUT", str(hklout)]
    if route:
        argv.insert(1, "--keep_original_output")
    if libin:
        argv += ["LIBIN", str(pathlib.Path(libin).expanduser().resolve())]
    tlsout = None
    if tlsin:
        tlsout = safe_destination(out, "refined.tls", guard=guard)
        argv += ["TLSIN",
                 str(pathlib.Path(tlsin).expanduser().resolve()),
                 "TLSOUT", str(tlsout)]
    if covalent["dictionaries"]:
        # Last, because `--ligand` takes every argument after it.
        argv += ["--ligand"] + [str(pathlib.Path(p).resolve())
                                for p in covalent["dictionaries"]]
    # THE PATH LENGTH. REFMAC reads a file name of at most REFMAC_PATH_MAX
    # characters and treats a longer one as an empty file, so a coordinate
    # file reached by a longer path is refined as holding no atoms. Every
    # path it would open is measured before anything starts.
    _long = paths_too_long(argv, out, m, refmacat=bool(route),
                           extra_dirs=[out / "auto_weight_pass"])
    if _long:
        raise RefmacPathTooLong(
            f"{len(_long)} path(s) REFMAC would open exceed the "
            f"{REFMAC_PATH_MAX} characters it reads as a file name, the "
            f"longest {max(_long)[0]}: "
            f"{max(_long)[1]}. A longer name is read as an empty file, so "
            f"nothing was started. Use a shorter output directory or "
            f"model file name.")
    # Through CCP4's own setup script. refmac5 is a binary, but finding it
    # on disk is not enough to run it: it reads `environ.def` through $CINCL
    # and otherwise stops with "refmac5: Cannot open environ.def", a message
    # naming neither CCP4 nor the variable. See depverdict/ccp4.py.
    # THE MONOMER LIBRARY. Every REFMAC and refmacat process reads the
    # aligned library (`depverdict.refine.restraint_library`) through
    # CLIBD_MON, passed in `extra_env` because CCP4's setup script, which
    # `ccp4.run` sources, sets CLIBD_MON itself and only `extra_env` is
    # re-exported after it. The log must name the library afterwards.
    from . import restraint_library as _rl
    try:
        _lib = _rl.aligned_library()
    except _rl.LibraryUnavailable as exc:
        raise RestraintLibraryNotUsed(
            f"the aligned monomer library could not be built: {exc}. "
            f"Nothing was refined.") from exc
    _env = {"CLIBD_MON": _lib["clibd_mon"]}

    # THE X-RAY WEIGHT. A refinement with cycles whose keywords ask for
    # REFMAC's automatic weight runs first as written, and then at
    # `AUTO_WEIGHT_FACTOR` of the matrix weight that run reached.
    _weight = None
    _first_pass_failed = None
    _auto = [i for i, k in enumerate(kw) if _WEIGHT_AUTO.match(str(k))]
    # The halved weight was measured on whole-model refinement by refmac5
    # and applies there only: not to a coordinates-only refinement, a TLS
    # restart or a supplied TLSIN, a refinement holding named residues (the
    # local route of a hand correction), or refmacat's route.
    _halved_applies = halved_weight_applies(
        positions_only=positions_only, tls_restart=_restart is not None,
        tlsin=bool(tlsin), named_hold=bool(_named_hold), refmacat=bool(route))
    if _auto and not _halved_applies:
        _weight = {
            "rule": ("as the keywords state, one pass: the halved weight "
                     "applies to whole-model refinement by refmac5 only, "
                     "the form it was measured on"),
            "auto_matrix_weight": None, "matrix_weight_used": None}
    if _auto and _halved_applies \
            and cycles_asked_for(None, list(reversed(kw))) != 0:
        _wdir = out / "auto_weight_pass"
        _wdir.mkdir(exist_ok=True)
        _w_xyz = safe_destination(_wdir, "refined.mmcif", guard=guard)
        _w_hkl = safe_destination(_wdir, "refined.mtz", guard=guard)
        _w_log = safe_destination(_wdir, "refmac.log", guard=guard)
        safe_destination(_wdir, "refined.pdb", guard=guard)
        _argv1 = [exe] + [str(_wdir / "refined.mmcif") if a == str(xyzout)
                          else str(_wdir / "refined.mtz") if a == str(hklout)
                          else a for a in argv[1:]]
        _p1, _how1 = ccp4.run(_argv1, input=script, timeout=7200,
                              extra_env=_env)
        _log1 = (_p1.stdout or "") + "\n" + (_p1.stderr or "")
        _w_log.write_text(_log1)
        _ws = _WEIGHT_MATRIX.findall(_log1)
        if _p1.returncode != 0:
            # The program failed on this model as asked, which no weight
            # changes: the failure is reported below as for any run, with
            # the program's own words and the dictionary diagnosis.
            _first_pass_failed = (_p1, _how1)
        elif not _ws:
            raise RefmacFailed(
                f"the first pass at weight AUTO, which sets the X-ray "
                f"weight of this refinement, exited {_p1.returncode} and "
                f"reported {len(_ws)} matrix weight(s), so no weight could "
                f"be derived and nothing was refined. See {_w_log}.")
    if _auto and _halved_applies and _first_pass_failed is None \
            and cycles_asked_for(None, list(reversed(kw))) != 0:
        _w_auto = float(_ws[-1])
        _w_used = AUTO_WEIGHT_FACTOR * _w_auto
        kw_run = list(kw)
        for i in _auto:
            kw_run[i] = "weight MATRIX %.6g" % _w_used
        script = "\n".join([labin] + kw_run + ["END", ""])
        safe_destination(out, "refmac_keywords_run.txt",
                         guard=guard).write_text(script)
        _weight = {
            "rule": (f"{AUTO_WEIGHT_FACTOR} of the matrix weight REFMAC's "
                     f"weight AUTO reached in a first pass on the same "
                     f"model, reflections and keywords"),
            "auto_matrix_weight": _w_auto,
            "matrix_weight_used": _w_used,
            "factor": AUTO_WEIGHT_FACTOR,
            "first_pass_log": str(_w_log),
            "keywords_run": str(out / "refmac_keywords_run.txt"),
            "keyword_file_states": (
                "refmac_keywords.txt holds the keywords as asked, with "
                "weight AUTO; refmac_keywords_run.txt holds those the "
                "second pass ran, with the matrix weight")}


    if _first_pass_failed is not None:
        proc, how = _first_pass_failed
    else:
        proc, how = ccp4.run(argv, input=script, timeout=7200,
                             extra_env=_env)
    log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    logout.write_text(log)
    if _weight is not None and _weight.get("auto_matrix_weight"):
        # THE HALVED WEIGHT, WHERE IT DIVERGES. On one model (protein and
        # DNA refined with its own hydrogens) REFMAC's solver returned NaN
        # from the sixth cycle at half the AUTO weight,
        # while the first pass at AUTO, on the same keywords otherwise,
        # converged. Where that happens on refmac5's route the first pass
        # is the result: its outputs replace the halved pass's, the record
        # says why, and the halved pass's log is kept beside them.
        _why_div = diverged(log) if proc.returncode == 0 else None
        if _why_div and not route and _p1.returncode == 0 \
                and diverged(_log1) is None \
                and pathlib.Path(_w_xyz).is_file() \
                and pathlib.Path(_w_hkl).is_file():
            _kept = safe_destination(out, "refmac_halved_weight_diverged.log",
                                     guard=guard)
            _kept.write_text(log)
            shutil.copyfile(_w_xyz, xyzout)
            shutil.copyfile(_w_hkl, hklout)
            if (_wdir / "refined.pdb").is_file():
                shutil.copyfile(_wdir / "refined.pdb", pdbout)
            proc, how, log = _p1, _how1, _log1
            logout.write_text(log)
            _weight.update({
                "fell_back_to_the_auto_pass": True,
                "fell_back_because": _why_div,
                "matrix_weight_used": None,
                "halved_pass_log": str(_kept),
                "rule_as_run": (
                    "the refinement at half the AUTO weight diverged, so "
                    "the first pass at weight AUTO, which converged, is the "
                    "result")})
        for _f in (_w_xyz, _w_hkl, _wdir / "refined.pdb"):
            pathlib.Path(_f).unlink(missing_ok=True)
    _named = library_named_in_log(log)
    _library_used = {
        "directory": _lib["directory"], "key": _lib["key"],
        "rule_version": _lib["rule_version"],
        "named_in_the_log": _named,
        "what_this_is": (
            "CCP4's monomer library with the 20 standard amino acids "
            "aligned to Engh and Huber 2001 (depverdict.refine."
            "restraint_library), read through CLIBD_MON")}
    if proc.returncode != 0 and "environ.def" in log:
        raise RefmacFailed(
            f"refmac5 could not read its own environment (environ.def). It was "
            f"run {how}; CCP4 is at {ccp4.root()}, setup script "
            f"{ccp4.setup_script()}. Source CCP4 in your shell and try again. "
            f"See {logout}.")

    unchanged = guard.verify_unchanged()
    # An integrity failure is terminal. It raises, so that a run which
    # modified an input cannot return normally and be taken for a clean
    # one. The record travels on the exception.
    if not unchanged["intact"]:
        raise InputCorrupted(unchanged, "the refinement")
    if proc.returncode == 0 and (
            not _named or any(not str(n).startswith(_lib["directory"])
                              for n in _named)):
        raise RestraintLibraryNotUsed(
            f"the refinement program's log names the monomer library "
            f"{_named or 'nowhere'}, not the aligned library at "
            f"{_lib['directory']}, so the refinement was not restrained "
            f"to the targets it was meant to be. The output is not used. "
            f"See {logout}.")
    if proc.returncode != 0 or not xyzout.exists():
        hint = ""
        # The components REFMAC itself names as lacking a dictionary, or
        # as not matching its library's description of their code, carried
        # on the exception so a caller can name them without parsing this
        # message.
        # Named by the code the model carries, with REFMAC's own name for a
        # substituted component kept as `refmac_code`, so a remedy asks for
        # a dictionary under a code in the depositor's file.
        named = _restore_named(no_restraint_dictionary_for(log),
                               sub["restore"])
        mismatched = _restore_named(library_description_mismatch_for(log),
                                    sub["restore"])
        # The log's own error lines are always included, whatever else is
        # diagnosed below.
        said = [ln.strip() for ln in log.splitlines()
                if ln.strip().startswith("Refmac:")
                or "The program cannot continue" in ln
                or ln.strip().startswith("===> Error")]
        if said:
            hint += ("\n\nWHAT REFMAC ITSELF SAID, which is the failure "
                     "rather than this package's reading of it:\n  "
                     + "\n  ".join(dict.fromkeys(said[-6:])))
        # The dictionary hint is keyed on REFMAC refusing a monomer, not on
        # the phrase "new ligand" appearing in the log: REFMAC prints that
        # phrase in its ordinary banner ("For new ligands \"ideal
        # restraint\" values will be taken from ...ener_lib.cif") on every
        # run.
        if named or re.search(r"(new ligand|monomer).{0,80}(not (found|"
                              r"present)|no (library|dictionary|"
                              r"description))", log, re.I) \
                or "Please create" in log \
                or re.search(r"is absent in the library", log, re.I):
            # REFMAC's default is to stop on a monomer it has no dictionary
            # for, which is the visible failure. Under `make newligand
            # noexit`, and in some other programs, the ligand is dropped or
            # refined with invented geometry without an error, and the
            # ligand inventory diff below detects that case.
            # REFMAC's own naming where it gives one, and otherwise the
            # monomer-library coverage of the model.
            missing = [n["code"] for n in named]
            if not missing:
                try:
                    from ..ligand import restraints as _restr
                    import gemmi as _g
                    _st = _g.read_structure(str(m))
                    _st.setup_entities()
                    missing = _restr.coverage(_st).get("needs_restraints",
                                                       [])
                except Exception:
                    pass
            hint += (
                "\n\nREFMAC stopped because it has no restraint dictionary for "
                "a component. That is the LOUD version of this failure and it "
                "is the good one: the quiet version refines the ligand with "
                "invented geometry or drops it.\n"
                + (f"Components with no dictionary: {', '.join(missing)}"
                   + (", as REFMAC names them" if named else "") + ".\n"
                   if missing else "")
                + "Supply a restraint dictionary for each, the one the "
                  "model was refined with or one generated from the "
                  "compound's chemistry, and pass it with --libin "
                  "(restraint_dictionary on the server). To generate "
                  "one and pass it as libin=:\n"
                  "    from depverdict.ligand import restraints\n"
                  "    r = restraints.generate('out/', code='XXX')\n"
                  "    refmac.run(model, mtz, 'out/', libin=r['dictionary'])\n"
                  "Do NOT reach for 'make newligand noexit' instead: it makes "
                  "the failure quiet without making it go away.")
        if mismatched:
            _codes = ", ".join(n["code"] for n in mismatched)
            hint += (
                f"\n\nREFMAC stopped because the atoms modelled for "
                f"{_codes} do not match its library's description of that "
                f"code, as REFMAC names them. Either the atom names are not "
                f"the library's or the component is not the compound the "
                f"code defines. Rename the atoms to the library's names "
                f"(fix_ligands with rename_atoms derives them from the CCD "
                f"entry for the code), correct the code, or supply a "
                f"restraint dictionary for the component as modelled with "
                f"--libin (restraint_dictionary on the server), which is "
                f"the remedy REFMAC itself names.")
        _failed = RefmacFailed(
            f"refmac5 exited {proc.returncode}. See {out/'refmac.log'}. "
            f"Last lines:\n" + "\n".join(log.strip().splitlines()[-12:])
            + hint)
        _failed.no_restraint_dictionary_for = named
        _failed.library_description_mismatch_for = mismatched
        raise _failed

    # THE TEST SET REFMAC USED, from its own log, against the one the
    # reflection file was written for. A disagreement means the R-free it
    # reports is on reflections the deposited test set does not hold.
    # The log is read by `refine.paired.free_flag_used`, the package's one
    # reader of it; a log that does not state the value is recorded as
    # such and is not a refusal.
    if _test_set and _test_set.get("identified"):
        from . import paired as _paired
        try:
            _used = _paired.free_flag_used(logout)
        except _paired.FreeFlagUnread as exc:
            _test_set["refmac_log_states"] = {"unread": str(exc)}
        else:
            _test_set["refmac_log_states"] = {
                k: _used[k] for k in ("value", "told", "switched_to")}
            if _used["value"] != _test_set["refmac_reads_value"]:
                raise TestSetNotRead(
                    f"REFMAC's log states test flag {_used['value']}, and "
                    f"the reflection file was written for flag "
                    f"{_test_set['refmac_reads_value']} on the deposited "
                    f"test set, so the R-free it reports is not on that "
                    f"set. The result is not used. See {logout}.")

    covalent_record = None
    if _undefined:
        _undefined = [sub["restore"].get(c, c) for c in _undefined]
        _no = CovalentLinkNotApplied(
            f"refmac5 completed on a model declaring a covalent link to "
            f"{', '.join(_undefined)}, which no dictionary defines, so the "
            f"link was not described and its leaving hydrogens were not "
            f"removed. The output at {xyzout} is not used. Supply a "
            f"dictionary for {', '.join(_undefined)} with libin.")
        _no.no_restraint_dictionary_for = [{"code": c} for c in _undefined]
        raise _no
    if route:
        # THE POSTCONDITION, on what the program wrote: its log confirms
        # each link, and the restraint file it prepared carries no atom
        # the link deletes and no leaving hydrogen.
        _crd = sorted(out.glob("gemmi_*.crd"),
                      key=lambda p: p.stat().st_mtime)
        _prepared = None
        if _crd:
            _prepared = out / "refmacat_prepared.crd"
            _crd[-1].replace(_prepared)
        for _org in ("refined.mmcif.org", "refined.pdb.org"):
            if (out / _org).is_file():
                (out / _org).unlink()
        _check = _covalent.verify(covalent["links"], log,
                                  str(_prepared) if _prepared else None,
                                  written=str(xyzout))
        _restored = _covalent.restore_output(str(xyzout), str(m))
        covalent_record = {
            "route": "refmacat",
            "refmacat": str(route),
            "links": covalent["links"],
            "link_dictionaries": list(covalent["dictionaries"]),
            "restraints_prepared": (str(_prepared) if _prepared else None),
            "applied": _check["applied"],
            "checked": _check["links"],
            "output_restored": _restored,
            "what_was_checked": (
                "the program's log confirms each link by its id for the "
                "two atoms; the distance it reports for them and their "
                "distance in the model it wrote are within their covalent "
                "radii plus %.1f A; and the restraint file it prepared "
                "carries no atom the link deletes and no hydrogen of either "
                "residue within %.1f A of the other's linked atom"
                % (_covalent.LINK_BONDED_SLACK_A,
                   _covalent.LEAVING_HYDROGEN_A))}
        if not _check["applied"]:
            _no = CovalentLinkNotApplied(
                f"refmacat ran and the covalent link was not applied as "
                f"described: " + "; ".join(_check["problems"])
                + f". The output at {xyzout} is not used. See {logout}.")
            _no.links = tuple(covalent["links"])
            _no.result = {"covalent_links": covalent_record,
                          "xyzout": str(xyzout), "log": str(logout)}
            raise _no

    result = {
        # The file the program read, where it was a PDB-format copy of
        # the prepared model (`pdb_format_for_refmac`); None otherwise.
        "read_as_pdb_format": (None if _pdb_copy is None else {
            "path": str(_pdb_copy),
            "cell_keyword": " ".join(_pdb_cell or ()),
            "cell_keyword_why": PDB_COPY_CELL_KEYWORD,
            "why": "the caller asked for the PDB format, the form in which "
                   "REFMAC reads anisotropic records its mmCIF reader can "
                   "refuse"}),
        "refmac": exe,
        "ran_via": how,
        # Which program refined, and why. A model declaring a covalent
        # link between a ligand and a polymer residue is refined through
        # refmacat; every other model through refmac5 as before.
        "ran_as": ("refmacat, because the model declares a covalent link "
                   "between a ligand and a polymer residue"
                   if route else "refmac5"),
        "covalent_links": covalent_record,
        "keywords": list(kw),
        "keywords_are": ("supplied by the caller" if keywords
                         else "this wrapper's default block"),
        "restraint_library": _library_used,
        "x_ray_weight": _weight or {
            "rule": ("as the keywords state: no weight AUTO line, or no "
                     "cycles, so one pass ran")},
        "hydrogens": {
            "in_input": len(_h_in),
            "keywords_changed": _h_changed,
            "kept": (None if not _h_in else
                     "every hydrogen of the input is in the written model, "
                     "by name (asserted)")},
        "keyword_file": str(kwout),
        "reflections_used": str(d),
        "converted_from_mmcif": converted,
        # The deposited test set of a structure-factor mmCIF, as
        # identified and carried (`test_set_for_refinement`); None for an
        # MTZ, whose flag REFMAC reads in its own convention.
        "test_set": _test_set,
        "mean_amplitude_from_friedel_pairs": _mean_of_pairs,
        "columns": cols,
        "xyzout": str(xyzout),
        "hklout": str(hklout),
        "log": str(logout),
        "libin": str(libin) if libin else None,
        "tlsin": str(tlsin) if tlsin else None,
        # THE RESTART, when one was made: what was written for it and
        # what licensed it. `None` means the model was run as given.
        "tls_restart": _restart,
        "tls_statement_removed_from_the_copy_refined": _statement_removed,
        # A run that proceeded past the B-model refusal is not a
        # refinement of the deposited displacement model, and the record
        # says so here.
        "b_model": {
            "reproduced": not _bm.get("mismatch") or bool(tlsin),
            "n_tls_groups": _bm.get("n_tls_groups"),
            "n_anisotropic_atoms": _bm.get("n_anisotropic_atoms"),
            "accepted_a_mismatch": bool(
                _bm.get("mismatch") and not tlsin
                and b_model_mismatch_is_accepted),
            "why": _bm.get("why") or None},
        # Whether this run's protocol differs from the one that made the
        # model, when a refinement script was supplied. `None` means none
        # was supplied, which is not the same as the protocols agreeing,
        # so the key is present either way.
        "protocol_difference": protocol_difference,
        # The script the run was compared with, by path, so the record
        # names which depositor's protocol applied.
        "refinement_script": (str(refinement_script)
                              if refinement_script else None),
        "protocol_not_compared_because": (
            None if refinement_script else
            "no refinement script was supplied, so nothing states the "
            "protocol that produced this model. A before-and-after R "
            "factor is then being quoted across an unknown change of "
            "protocol"),
        "tlsout": (str(tlsout) if tlsout and pathlib.Path(tlsout).exists()
                   else None),
        # Stated either way, so that a caller comparing two runs does not
        # have to infer from an absent key whether TLS was in play.
        "tls_refined": bool(tlsin) and _tls_cycles_stated(kw) > 0,
        "inputs_unchanged": unchanged,
        **parse_r_factors(log),
        "caveat": R_FACTOR_LIMITS,
    }
    _div = diverged(log) if _cycles_run_here(kw) != 0 else None
    if _div:
        _no = RefinementDiverged(
            f"the refinement diverged: {_div}. The model it wrote is not "
            f"a refinement and is not used. See {logout}"
            + (f"; the matrix weight was {_weight['matrix_weight_used']:.4g},"
               f" half of the {_weight['auto_matrix_weight']:.4g} weight "
               f"AUTO reached in its first pass"
               if _weight and _weight.get("matrix_weight_used") else "")
            + ".")
        _no.result = {"xyzout": str(xyzout), "log": str(logout),
                      "x_ray_weight": _weight}
        raise _no
    # A HELD HYDROGEN THE PROGRAM DID NOT WRITE BACK was not restrained,
    # and it did not refine either: the program dropped it (a hydrogen
    # its dictionary does not define), so the count it reports is short by
    # exactly those atoms. Each is put back riding its parent below
    # (`restore_hydrogens_not_written_back`), which raises where it cannot
    # be, and a held parent does not move. They are counted out of the
    # number of restraints required and recorded.
    _held_h_dropped = (held_hydrogens_not_written_back(
        str(m), str(xyzout), hold, _zero if _zero_lines else [])
        if (hold or _zero_lines) else [])
    if _held_h_dropped:
        result["held_hydrogens_not_written_back"] = {
            "atoms": [f"{c}/{n}{i} {a}" + (f" alt {al}" if al else "")
                      for c, n, i, a, al in _held_h_dropped],
            "why": HELD_HYDROGENS_DROPPED}
    if _zero_lines:
        _imposed = _anchor.restraint_count(log)
        _expected = (len(_hold_lines) + len(_zero_lines)
                     - len(_held_h_dropped))
        if not _imposed or _imposed < _expected:
            raise RefmacFailed(
                f"{len(_zero_lines)} zero-occupancy atom(s) were to be held "
                f"(with {len(_hold_lines)} other held atom(s)) and the "
                f"program reports imposing {_imposed} harmonic "
                f"restraint(s)"
                + (f", {len(_held_h_dropped)} of the held atoms being "
                   f"hydrogens it did not write back"
                   if _held_h_dropped else "")
                + ", so the hold did not take effect. The refined model is "
                  "not used.")
        result["zero_occupancy_held"] = {
            "atoms": len(_zero), "sigma_A": HOLD_SIGMA_A,
            "restraints_imposed": _imposed,
            # A held hydrogen the program dropped is not in the file to be
            # moved back; it is put back at its input position by the
            # hydrogen restore below, being at occupancy zero.
            **_anchor.restore_atoms(
                str(m), str(xyzout),
                [z for z in _zero
                 if (str(z[0]), int(z[1]), str(z[2] or ""), str(z[3]),
                     str(z[4] or "")) not in set(_held_h_dropped)]),
            "what_this_means": (
                "every atom at occupancy zero was restrained where it was "
                "and written back at its input coordinates, so the "
                "refinement did not move an atom the depositor declared "
                "unobserved")}
    if hold:
        _imposed = _anchor.restraint_count(log)
        if not _imposed:
            raise RefmacFailed(
                f"{len(hold)} residue(s) were to be held and the program "
                f"reports imposing {_imposed} harmonic restraint(s), so the "
                f"hold did not take effect. The refined model is not used.")
        _h_res = [k for k in _held_h_dropped
                  if (k[0], int(k[1])) in {(str(c), int(n)) for c, n in hold}]
        if _imposed < len(_hold_lines) - len(_h_res):
            raise RefmacFailed(
                f"{len(_hold_lines)} atom(s) of {len(hold)} held residue(s) "
                f"were to be restrained and the program reports imposing "
                f"{_imposed}"
                + (f" ({len(_h_res)} held hydrogen(s) it did not write back "
                   f"are not counted)" if _h_res else "")
                + f", so {len(_hold_lines) - len(_h_res) - _imposed} held "
                  f"atom(s) refined freely. The refined model is not used.")
        result["held"] = {
            "residues": [list(h) for h in hold],
            "sigma_A": HOLD_SIGMA_A,
            "restraints_imposed": _imposed,
            "restraints_emitted": len(_hold_lines),
            "ligands_held": bool(_lig_hold),
            "named_held": len(_named_hold),
            **_anchor.restore_positions(str(m), str(xyzout), hold),
            "what_this_means": (
                ("every ligand and ion, and each residue covalently linked "
                 "to one, " if _lig_hold else "")
                + ("and " if _lig_hold and _named_hold else "")
                + ("every residue the caller named to hold, "
                   if _named_hold else "")
                + "was held while the rest of the model refined, and was "
                  "returned to its input coordinates afterwards. "
                + ("Only coordinates were refined: every atom's "
                   "isotropic residual B and occupancy and the TLS tensors "
                   "were held (`positions_only`)"
                   if positions_only else
                   "B factors were refined with the model"))}
    result["ligands"] = _ligand_diff(str(m), str(xyzout))
    result["free_set_verdict"] = _free_set_verdict(result)
    lig = result["ligands"]
    # Restored before any check reads the output. The ligand-preservation
    # check compares component codes against the input, so it must see the
    # original name, and a caller receives a file naming the component the
    # depositor named.
    if sub["mapping"]:
        _longcode.restore_output(str(xyzout), sub["restore"],
                                 sub["n_renamed"])
        result["component_code_substituted"] = {
            "mapping": sub["mapping"],
            "residues_renamed": sub["n_renamed"],
            "dictionary_values_renamed": sub["n_dictionary_values"],
            "why": sub["reason"],
            "what_this_touched": "the component NAME only. No coordinate, "
                                 "occupancy, B factor or atom name was "
                                 "changed by the substitution, and the "
                                 "count renamed in was asserted equal to "
                                 "the count renamed back.",
        }
    else:
        result["component_code_substituted"] = {
            "mapping": {}, "why": sub["reason"]}

    if _restart is not None:
        from . import tls_restart as _tr
        if _restart_cycles and _restart_cycles > 0:
            # THE MODEL HANDED BACK CARRIES THE CONTRIBUTION, as the one
            # handed in did, so every later reader and the archive see
            # full B factors with anisotropic records. The file the
            # program wrote holds the residual and is kept beside it.
            _fin = _tr.finish(str(xyzout), str(out))
            result["xyzout_as_refmac_wrote_it"] = str(xyzout)
            result["xyzout"] = _fin["output"]
            result["tls_restart_finish"] = {
                "how": _fin["how"], "renumbered": _fin["renumbered"],
                "holds": _fin["decomposition"].get("holds")}
        else:
            result["xyzout_note"] = (
                "a zero-cycle output: the program writes the total B and "
                "anisotropic rows there under a statement that says "
                "residual, so it is a by-product of a measurement and is "
                "not a model to carry forward")

    if _h_in and _cycles_run_here(kw) != 0:
        # THE HYDROGEN POSTCONDITION: the written model carries every
        # hydrogen of the input, by chain, residue, atom name and
        # alternate location. A refinement that dropped or renamed them
        # would replace a model with hydrogens by one without.
        _h_out = hydrogen_atoms(result["xyzout"])
        _lost, _new = sorted(_h_in - _h_out), sorted(_h_out - _h_in)
        # A held hydrogen the program dropped is accounted for above
        # (`held_hydrogens_not_written_back`) and is put back below at its
        # held parent, so it is not counted against the fraction; every
        # other missing hydrogen is.
        _held_keys = {(str(c), int(n), str(i or ""), str(a), str(al or ""))
                      for c, n, i, a, al in _held_h_dropped}
        _lost_unheld = [k for k in _lost
                        if (str(k[0]), int(k[1]), str(k[2] or ""), str(k[4]),
                            str(k[5] or "")) not in _held_keys]
        if _new or len(_lost_unheld) > (HYDROGENS_NOT_WRITTEN_BACK_MAX_FRACTION
                                        * len(_h_in)):
            _no = RefmacFailed(
                f"the input carries {len(_h_in)} hydrogen(s) and the "
                f"refined model does not carry the same set: {len(_lost)} "
                f"missing and {len(_new)} not in the input (first "
                f"{(_lost or _new)[0]}). The refined model would replace "
                f"the input's hydrogens, so it is not used.")
            _no.scope = "ROUTE"
            raise _no
        result["hydrogens"]["kept"] = (
            f"{len(_h_out)} of the input's {len(_h_in)} hydrogen(s) are in "
            f"the written model by name, and none was added")
        result["hydrogens"]["not_written_back"] = [
            f"{c}/{n}{i} {r} {a}" + (f" alt {al}" if al else "")
            for c, n, i, r, a, al in _lost]
        # THE HYDROGENS THE PROGRAM DID NOT WRITE BACK ARE PUT BACK, each
        # riding its parent's shift, so the written model holds the input's
        # atoms and the annotation can be carried onto it. A hydrogen that
        # cannot be placed that way raises, and the model is not used.
        if _lost:
            try:
                result["hydrogens"]["restored"] = \
                    restore_hydrogens_not_written_back(
                        str(model), str(result["xyzout"]), _lost)
            except RefmacFailed as exc:
                # The same refinement of this model would leave the same
                # hydrogens unplaced, so the scope is the route.
                exc.scope = "ROUTE"
                raise
            _still = sorted(_h_in - hydrogen_atoms(result["xyzout"]))
            if _still:
                _no = RefmacFailed(
                    f"{len(_still)} hydrogen(s) are still missing after "
                    f"restoring those the program did not write back "
                    f"(first {_still[0]}), so the refined model is not "
                    f"used.")
                _no.scope = "ROUTE"
                raise _no

    if positions_only:
        # THE POSTCONDITION, on what the program says it was told and on
        # what it wrote: the overall-B mode and no TLS cycle in its own
        # log, and the input's displacement parameters in the model.
        _told = what_the_program_was_told(log)
        # The program takes the last `ncyc` line, so the count is read
        # from the keywords it was given, last first.
        _cyc = cycles_asked_for(None, list(reversed(kw)))
        if _cyc == 0:
            _params = {"held": None, "why_not": (
                "a zero-cycle run refines nothing, so nothing is compared")}
        else:
            _params = displacement_parameters_held(str(model),
                                                   str(result["xyzout"]))
        _problems = []
        if _cyc != 0 and _told["b_mode"] != [POSITIONS_ONLY_B_MODE]:
            _problems.append(
                f"the program reports the B mode {_told['b_mode'] or 'nowhere'}"
                f", not {POSITIONS_ONLY_B_MODE!r}")
        if _told["tls_cycles_run"]:
            _problems.append(f"the program ran {_told['tls_cycles_run']} TLS "
                             f"refinement cycle(s)")
        if _params.get("held") is False:
            _problems.append(
                f"the written model does not carry the input's displacement "
                f"parameters or occupancies "
                f"({_params.get('n_input_atoms_not_in_output')} input "
                f"atom(s) not compared; largest occupancy difference "
                f"{_params.get('largest_occupancy_difference')}): largest "
                f"difference "
                f"{_params['largest_difference_U_A2']} A^2 of U at "
                f"{_params['largest_at']}, TLS tensors "
                f"{_params['tls_tensor_largest_difference']}")
        result["positions_only"] = {
            "refines": "coordinates only",
            "lines_told": list(POSITIONS_ONLY_LINES),
            "keyword_lines_replaced": list(_positions_changed or []),
            "program_says": _told,
            "displacement_parameters": _params,
            "what_this_means": (
                "every atom kept its isotropic residual B and its "
                "occupancy, and every stated TLS tensor its value; an atom "
                "in a TLS group carries the group's contribution at its "
                "refined position, so a moved atom's written B follows it. "
                "The overall scale and bulk solvent refine as in any "
                "run")}
        if _problems:
            _failed = RefmacFailed(
                f"a positions-only refinement did not hold the displacement "
                f"parameters: {'; '.join(_problems)}. The refined model is "
                f"not used. See {logout}.")
            _failed.result = result
            raise _failed

    if require_ligands_preserved:
        from ..ligand.inventory import LigandLost
        # None is neither False nor True: the comparison could not run.
        # When the caller asked for the guarantee, an undetermined result
        # raises, with a message that says the outcome is unknown and
        # names no loss.
        if lig.get("preserved") is None:
            err = LigandLost(
                "REFMAC ran, but whether the ligands survived COULD NOT BE "
                "DETERMINED: " + str(lig.get("why", "")) + " This is not a "
                f"pass. The output is at {xyzout}. Either it could not be "
                f"read, in which case the refinement did not produce a usable "
                f"model, or this is a bug in depverdict. Pass "
                f"require_ligands_preserved=False only if you intend to "
                f"accept an unchecked result, and record that you did.")
            err.result = result
            raise err
        if lig.get("preserved") is False:
            err = LigandLost(
                "REFMAC ran and the ligands did not survive it. "
                + lig.get("summary", "")
                + f" Output is still at {xyzout}. The usual cause is a "
                  f"component with no restraint dictionary: check "
                  f"depverdict.ligand.restraints.coverage(), generate what is "
                  f"missing with AceDRG, and pass it as libin=.")
            err.result = result
            raise err
    return result


def _ligand_diff(model_in: str, model_out: str) -> dict:
    """Ligand inventory across the run. Never raises on its own account.

    A failure to compute the diff must not look like a diff showing no change,
    so an error here is reported as `preserved: None` with the reason, which is
    distinct from False and from True.
    """
    try:
        import gemmi
        from ..ligand import inventory as inv
        a = gemmi.read_structure(model_in)
        a.setup_entities()
        b = gemmi.read_structure(model_out)
        b.setup_entities()
        before, after = inv.inventory(a), inv.inventory(b)
        # A STANDARD RESIDUE THE INPUT CARRIES AS A LIGAND, such as a free
        # amino acid, can come back written as polymer (ATOM, the polymer
        # entity), which the inventory does not list. Matched by chain,
        # number, insertion code and name, it is the same instance and is
        # compared atom for atom as one; the change of flag is recorded.
        missing = {i.key for i in before} - {i.key for i in after}
        reflagged = []
        if missing:
            for ch in b[0]:
                for res in ch:
                    inst = inv.Instance(
                        chain=ch.name, seqid=res.seqid.num,
                        icode=(res.seqid.icode or " "), code=res.name,
                        het_flag=res.het_flag,
                        entity_id=str(getattr(res, "subchain", "") or ""))
                    if inst.key not in missing:
                        continue
                    for at in res:
                        inst.atoms.append(inv.Atom(
                            name=at.name, element=at.element.name.upper(),
                            occ=float(at.occ), b_iso=float(at.b_iso),
                            altloc=(at.altloc or "").strip(),
                            x=at.pos.x, y=at.pos.y, z=at.pos.z))
                    if inst.atoms:
                        after.append(inst)
                        reflagged.append(inst.key)
        d = inv.diff(before, after)
        d["summary"] = inv.summarise_diff(d)
        d["written_back_as_polymer"] = sorted(reflagged)
        return d
    except Exception as e:
        return {"preserved": None,
                "why": f"could not compare ligand inventories: "
                       f"{type(e).__name__}: {e}",
                "note": "This is not a pass. The comparison did not run."}
