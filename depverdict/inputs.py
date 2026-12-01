# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""What the supplied files are, and what is missing.

Every check in this package declares what it needs. This layer inspects
what was given. A reflection file that carries the whole output of a
refinement can be read as a deposition's structure factors, a map
computed from a different model can be read as this model's density, and
a coordinate file stripped of its sequence can be read as a deposition.
Each is usable enough not to raise, and each makes the work that follows
wrong without any report.

Three questions are asked, in this order, because each depends on the
one before:

  1. What is this file? Decided by content, never by extension or by
     the flag it arrived under.
  2. Is it right for the purpose? A refinement's MTZ is a valid MTZ and
     the wrong thing to deposit.
  3. What is missing, and what exactly should be supplied? The answer
     is an ask naming the file.

Every finding here is about the inputs, and none is a verdict on the
structure. An input problem is reported before any check runs, because
a check run on the wrong file answers a different question.

Nothing supplied is not a pass. An absent input is reported with the
ask that would supply it, never skipped.
"""
from __future__ import annotations

import pathlib

#: Columns a refinement writes and a deposition does not want. They are
#: computed from the model, so depositing them states as observation
#: what was derived from the thing being validated.
_CALCULATED = {
    "FC", "PHIC", "FC_ALL", "PHIC_ALL", "FWT", "PHWT",
    "DELFWT", "PHDELWT", "FOM", "FAN", "PHAN", "DELFAN",
    "FC_ALL_LS", "PHIC_ALL_LS", "2FOFCWT", "PH2FOFCWT",
    "FOFCWT", "PHFOFCWT",
}

#: Observed amplitudes and intensities, which a deposition does want.
#:
#: The labels are taken from the table `refine/refmac.py` maintains as
#: `_WANTED`, so that the two modules accept the same conventions:
#: `IOBS/SIGIOBS`, `I-obs/SIGI-obs`, `INTENSITY`, `IMEAN_XDSdataset`,
#: `FOBS/SIGFOBS`, `FMEAN/SIGFMEAN` and `F-obs/SIGF-obs` among them.
#:
#: The anomalous pairs are added here and are deliberately absent from
#: `_WANTED`: a file carrying only Friedel mates does state
#: observations, whereas refining against one mate is not refining
#: against the merged data. One released cohort entry carries
#: `F(+)/SIGF(+)/F(-)/SIGF(-)` as its only observed columns.
#:
#: Labels are used in preference to MTZ column types. Over the 174
#: cohort reflection files a type test disagrees with this one on 10:
#: `F-model` is type F and is not a `_CALCULATED` label, so a type test
#: reads a calculated amplitude as an observation on 5 of them, and the
#: anomalous columns are types K and G, so it misses them on the rest.
#: None of these labels intersects `_CALCULATED`.
from .refine.refmac import _WANTED as _REFMAC_LABELS

_OBSERVED_F = (set(_REFMAC_LABELS["FP"]) | set(_REFMAC_LABELS["SIGFP"])
               | {"F(+)", "SIGF(+)", "F(-)", "SIGF(-)"})
_OBSERVED_I = (set(_REFMAC_LABELS["IP"]) | set(_REFMAC_LABELS["SIGIP"])
               | {"I(+)", "SIGI(+)", "I(-)", "SIGI(-)"})

#: The free-set labels of the same table, which `classify_reflections`
#: does not consult: it recognises the flag by label prefix, so
#: `FREER_FLAG` is read and the bare labels `FREE` and `TEST` are not.
_FREE_LABELS = set(_REFMAC_LABELS["FREE"])


#: What each purpose needs.
#:
#: Each purpose names what it requires and what it would use, and
#: nothing else is asked for: a ligand fit, for example, is not asked
#: for the construct's sequence.
#:
#: `declinable` lists the inputs a caller may waive, such as the
#: sequence for a depositor who will enter it in OneDep. A decline is
#: recorded, so the record says the input was asked for and waived
#: rather than absent.
PURPOSES = {
    "deposit": {
        "requires": ("observations", "free_set", "sequence"),
        # Used, not required. A package is depositable without the
        # refinement script; with it, a run can state whether the
        # displacement model was reproduced.
        "uses": ("maps", "unmerged", "refinement_script"),
        "declinable": ("sequence", "unmerged", "refinement_script"),
        "what_it_is": "a package to be uploaded to the archive",
    },
    "refine": {
        # The refinement protocol is required here and declinable.
        #
        # A refinement that does not reproduce the model's own protocol
        # produces a different model. Measured on one package, a
        # ten-cycle run under this package's defaults raised R-work by
        # 0.0203 and R-free by 0.0277 against a model refined with TLS,
        # isotropic residual B, `weight MATRIX 0.01` and `temp 0.50`,
        # none of which the coordinate file states.
        #
        # It is declinable because an input the caller can supply
        # themselves is asked for rather than made blocking, and
        # because a model refined by a program this package does not
        # read may have no script at all. A decline is recorded, so a
        # run that re-refined without the protocol can be told from one
        # that matched it.
        "requires": ("observations", "free_set", "refinement_script"),
        # The structural ions are asked for because the refinement loop
        # can delete solvent. Whether an ion coordinates the protein or
        # came from the crystallisation buffer is not recoverable from
        # the coordinates: a coordination distance does not separate a
        # structural zinc from a buffer sodium sitting near three
        # carbonyls. The caller is therefore asked at the start.
        #
        # Declining leaves every ion undeclared: each is reviewed
        # against its own difference density and removed only where the
        # map refutes it. A declared ion is never removed.
        "uses": ("maps", "structural_ions"),
        "declinable": ("refinement_script", "structural_ions"),
        "what_it_is": "a refinement against the data",
    },
    "fit_ligand": {
        "requires": ("maps",),
        "uses": ("observations",),
        "declinable": (),
        "what_it_is": "fitting or refitting a component into density",
    },
    "validate": {
        "requires": (),
        "uses": ("observations", "maps", "unmerged",
                 "refinement_script"),
        "declinable": ("refinement_script",),
        "what_it_is": "reading what the model and its data already say",
    },
}

#: Which purposes each defect matters for.
#:
#: A defect is reported only for the purposes it is a defect for. A
#: reflection file carrying a refinement's output is wrong to deposit
#: and is what a ligand fit wants, because it holds the map
#: coefficients.
#:
#: A defect with no entry here is reported for every purpose, which is
#: the default for a file that cannot be used at all.
_DEFECT_SCOPE = {
    "refinement_output_as_observations": ("deposit",),
    "no_observed_columns": ("deposit", "refine"),
}


#: What each named input is, and the request that would supply it.
_INPUT_ASK = {
    "observations": ("the merged observations",
                     "Supply them with --sf. Intensities are preferred "
                     "to amplitudes."),
    "free_set": ("the free-set flag",
                 "Supply the reflection file carrying FreeR_flag: the "
                 "archive recalculates R-free and needs the same set "
                 "the refinement held back."),
    "sequence": ("the construct's polymer sequence",
                 "Supply the depositor's own coordinate file rather "
                 "than a coordinate-only extract, OR enter the "
                 "sequence at deposition yourself and decline this."),
    "maps": ("map coefficients for THIS model",
             "Supply the refinement's MTZ with --maps, which carries "
             "FWT/PHWT and DELFWT/PHDELWT."),
    "unmerged": ("the unmerged observations",
                 "Supply XDS_ASCII.HKL or the unmerged mmCIF if the "
                 "resolution cut is to be judged here."),
    "structural_ions": (
        "which modelled ions are part of the structure",
        "Name them with --structural-ions as a comma-separated list of "
        "CHAIN/SEQID, for example A/301,B/301. A COORDINATING ion is "
        "part of the protein's chemistry and must never be deleted to "
        "clear a validation flag; a CRYSTALLOGRAPHIC one came out of "
        "the buffer or the cryoprotectant and is a candidate for "
        "removal like any other unsupported solvent. NOTHING HERE CAN "
        "TELL THEM APART: a coordination distance cannot distinguish a "
        "zinc held by three cysteines from a sodium that happens to "
        "sit near three carbonyls, and the depositor knows which is "
        "which. OR decline this, and no ion is declared: each modelled "
        "ion is reviewed against its own difference density and "
        "removed only where the map refutes it."),
    "refinement_script": (
        "the refinement program's own command script or log",
        "Supply the REFMAC script or log from the final round with "
        "--refinement-script. PDB-REDO writes one as `*.refmac`; a "
        "REFMAC log echoes the same keywords at its head; a CCP4i or "
        "CCP4Cloud job keeps the input beside the job. It states four "
        "things no coordinate file does: whether B factors are "
        "isotropic or anisotropic, whether TLS was used, the restraint "
        "weight and the solvent probe radii. Without it, whether the "
        "deposited displacement parameters are residual to a TLS "
        "contribution or total is undecided, and a re-refinement that "
        "guesses wrong cost 0.027 in R-free on a measured package. "
        "OR decline this and nothing here will re-refine the model."),
}


def _labels(path) -> set:
    """Column labels, from an MTZ or from a structure-factor mmCIF.

    The archive distributes reflections as mmCIF, so both formats are
    read. The mmCIF route is the one `depverdict/run.py` uses,
    `as_refln_blocks` followed by `CifToMtz`, so that the two agree on
    what is readable. Returns an empty set for a file neither reader
    can open.
    """
    import gemmi
    try:
        return {c.label for c in gemmi.read_mtz_file(str(path)).columns}
    except Exception:                                         # noqa: BLE001
        pass
    try:
        blocks = gemmi.as_refln_blocks(gemmi.cif.read(str(path)))
        if not blocks:
            return set()
        mtz = gemmi.CifToMtz().convert_block_to_mtz(blocks[0])
        return {c.label for c in mtz.columns}
    except Exception:                                         # noqa: BLE001
        # An empty set, which the caller reads as UNREADABLE: neither
        # reader could open the file.
        return set()


def classify_reflections(path) -> dict:
    """What a reflection file is, from its columns.

    Decided by content. A file named `structure_factors.mtz` that holds
    a refinement's map coefficients is a refinement output, whatever its
    name.

    Returns the state `ABSENT`, `UNREADABLE` or `READ`. A file that was
    read carries its `kind`: `refinement_output` where any calculated
    column is present, otherwise `observations` or `unrecognised`. It
    also carries its columns and whether it holds intensities,
    amplitudes and a free-set flag. The free-set flag is recognised by
    label prefix (`freer`, `free_r`, `r-free`, `rfree`, in any case).
    """
    p = pathlib.Path(path)
    if not p.is_file():
        return {"state": "ABSENT", "path": str(p),
                "why": "no such file"}
    labs = _labels(p)
    if not labs:
        return {"state": "UNREADABLE", "path": str(p),
                "why": ("the file could not be read as an MTZ, so its "
                        "columns are unknown and nothing about it was "
                        "established")}
    calc = sorted(labs & _CALCULATED)
    has_i = bool(labs & _OBSERVED_I)
    has_f = bool(labs & _OBSERVED_F)
    free = any(l.lower().startswith(("freer", "free_r", "r-free", "rfree"))
               for l in labs)
    kind = ("refinement_output" if calc else
            "observations" if (has_i or has_f) else
            "unrecognised")
    return {
        "state": "READ", "path": str(p), "kind": kind,
        "columns": sorted(labs),
        "calculated_columns": calc,
        "has_intensities": has_i, "has_amplitudes": has_f,
        "has_free_set": free,
    }


def _entity_poly(model) -> int:
    """Whether the file declares a polymer sequence, as 1 or 0.

    The test is the one `entity.seqres_present` applies, through the
    same reader, so this view and that check agree on whether a
    sequence was supplied. The `_entity_poly` category alone is not
    counted, because a format conversion can leave the category behind
    with no sequence in it. Over the 200 cohort models this test and a
    count of the category agree on every one.
    """
    try:
        from .cif import Cif
        c = Cif(str(model))
    except Exception:                                         # noqa: BLE001
        # A file this reader cannot open declares nothing. A
        # PDB-format model reaches here and correctly reports none.
        return 0
    return 1 if (c.column("_entity_poly_seq", "mon_id")
                 or c.column("_entity_poly",
                             "pdbx_seq_one_letter_code_can")) else 0


#: Charge spellings a PDB-era writer emits that a current mmCIF parser
#: refuses. `pdb_extract` 3.28, which CCP4 9 ships and which is the
#: route the wwPDB documents for a PDB-format model, writes
#: `_atom_site.pdbx_formal_charge` as `2+` for a zinc. gemmi 0.7.5
#: raises `ValueError: not an integer: 2+` and the whole coordinate
#: file then reads as unparseable, so every geometry check is lost for
#: want of one field on one ion.
_CHARGE_FIELD = "_atom_site.pdbx_formal_charge"


def normalise_formal_charge(text: str) -> tuple[str, int]:
    """Rewrite `2+`/`2-` charges as integers. Returns (text, n_changed).

    The count is returned so that the caller can report the rewrite: a
    reader that repaired a depositor's file without saying so would
    present the file as cleaner than it is. Nothing is written to disk
    here. The rewrite is applied to text held in memory and the
    original is untouched.

    Only the charge column is touched, and only where the value matches
    a digit followed by a sign. A value already an integer, a `?`, a
    `.` or anything else is returned unchanged.
    """
    import re
    if _CHARGE_FIELD not in text:
        return text, 0
    lines = text.splitlines(keepends=True)
    # Find the atom_site loop header and the index of the charge column.
    idx, ncol, start = None, 0, None
    for i, ln in enumerate(lines):
        t = ln.strip()
        if t.startswith("_atom_site."):
            if start is None:
                start = i
            if t == _CHARGE_FIELD:
                idx = ncol
            ncol += 1
        elif start is not None and ncol:
            start = i
            break
    if idx is None or start is None:
        return text, 0
    pat = re.compile(r"^(\d+)([+-])$")
    n = 0
    for i in range(start, len(lines)):
        ln = lines[i]
        if not ln[:1].isalpha():
            continue
        if not (ln.startswith("ATOM") or ln.startswith("HETATM")):
            continue
        f = ln.split()
        if len(f) <= idx:
            continue
        m = pat.match(f[idx])
        if not m:
            continue
        mag, sign = m.group(1), m.group(2)
        f[idx] = mag if sign == "+" else "-" + mag
        lines[i] = " ".join(f) + "\n"
        n += 1
    return "".join(lines), n


def read_structure(path) -> tuple:
    """Read coordinates, tolerating a PDB-era charge spelling.

    Returns `(structure_or_None, note_or_empty)`. The note is to be
    reported: where a file had to be normalised before it could be
    read, a caller that drops the note presents the depositor's file
    as having parsed as written.
    """
    import gemmi
    p = str(path)
    try:
        st = gemmi.read_structure(p)
        st.setup_entities()
        return st, ""
    except Exception as first:                                # noqa: BLE001
        # Python unbinds the exception name at the end of its except
        # block, so the exception is kept under another name for the
        # messages built below.
        _first = first
        if not p.endswith((".cif", ".mmcif")):
            return None, f"could not be read: {_first}"
    try:
        import tempfile
        raw = pathlib.Path(p).read_text(errors="ignore")
        fixed, n = normalise_formal_charge(raw)
        if not n:
            return None, f"could not be read: {_first}"
        with tempfile.NamedTemporaryFile("w", suffix=".cif",
                                         delete=False) as fh:
            fh.write(fixed)
            tmp = fh.name
        st = gemmi.read_structure(tmp)
        st.setup_entities()
        pathlib.Path(tmp).unlink(missing_ok=True)
        return st, (
            f"the coordinate file was read only after {n} formal-charge "
            f"value(s) of the form `2+` were rewritten as integers. "
            f"pdb_extract 3.28 writes that spelling and a current parser "
            f"refuses it. THE FILE ON DISK IS UNCHANGED, and a deposition "
            f"should carry the integer form.")
    except Exception as second:                               # noqa: BLE001
        return None, (f"could not be read: {_first}; and after "
                      f"normalising the charge field: {second}")


def _same_coordinates(a, b) -> bool | None:
    """Do two models hold the same coordinates? None if unreadable.

    Compared atom by atom, in file order, at 3 decimals.
    """
    try:
        import gemmi
        out = []
        for p in (a, b):
            st = gemmi.read_structure(str(p))
            st.setup_entities()
            out.append([(round(at.pos.x, 3), round(at.pos.y, 3),
                         round(at.pos.z, 3))
                        for ch in st[0] for r in ch for at in r])
        if len(out[0]) != len(out[1]):
            return False
        return out[0] == out[1]
    except Exception:                                         # noqa: BLE001
        return None


def _protocol_states_something(path) -> bool:
    """Whether a supplied script actually states a protocol field.

    A path alone does not count. An empty file, a log that cannot be
    parsed, or a script carrying only comments leaves the
    residual-or-total question as open as no file at all, so such a
    file is treated as not supplied and the ask stands.
    """
    if not path:
        return False
    try:
        from .refine import protocol as _proto
        return bool((_proto.read(str(path)) or {}).get("stated"))
    except Exception:                                         # noqa: BLE001
        return False


def inspect(model: str, *, purpose: str = "deposit",
            structure_factors: str = "", maps: str = "",
            unmerged: str = "", maps_model: str = "",
            refinement_script: str = "",
            declined: tuple = ()) -> dict:
    """What was supplied, what is wrong with it, and what to ask for.

    `purpose` scopes the asking: a ligand fit, for example, is not
    asked for the construct's sequence.

    `declined` names inputs the caller will handle themselves. A
    decline is recorded: the result says the input was asked for and
    waived, so a waived input can be told from one that was never
    considered. A declined name that is not a known input is reported
    in `notes`.

    Two kinds of finding are kept apart.

      A problem is a defect in a file that was supplied. It is never
      declinable, and it is reported for the purposes it is a defect
      for: a refinement's output is wrong to deposit as observations
      and is where a ligand fit reads its map coefficients.

      A missing input is an absence. It is scoped by purpose and, where
      the purpose allows it, declinable.

    `ready` is true when there is no problem and no missing input that
    is not declinable. An unknown purpose returns the state `NOT RUN`
    with the known purposes named.
    """
    if purpose not in PURPOSES:
        return {"state": "NOT RUN",
                "why": (f"{purpose!r} is not a known purpose. Known: "
                        f"{', '.join(sorted(PURPOSES))}")}
    spec = PURPOSES[purpose]
    declined = tuple(declined or ())
    problems, missing, waived, notes = [], [], [], []

    # A declined name that is not a known input is reported as a note,
    # so that a mistyped name such as `sequenc` is not taken for a
    # waiver while the input is still being asked for. The names this
    # layer knows are the keys of `_INPUT_ASK`.
    for _d in sorted(set(declined) - set(_INPUT_ASK)):
        notes.append({
            "input": _d,
            "what": f"{_d!r} was declined and is not an input this "
                    f"inspection knows",
            "why_it_matters": ("the decline changed nothing, so whatever "
                               "it was meant to waive is still being "
                               "asked for"),
            "ask": f"Use one of: {', '.join(sorted(_INPUT_ASK))}."})

    sf = classify_reflections(structure_factors) if structure_factors \
        else {"state": "NOT SUPPLIED"}

    # ---- Defects in what was supplied. Never declinable. -------------
    if (sf.get("kind") == "refinement_output"
            and purpose in _DEFECT_SCOPE[
                "refinement_output_as_observations"]):
        problems.append({
            "what": "the reflection file is a refinement's output, not "
                    "a deposition's observations",
            "detail": (f"it carries "
                       f"{', '.join(sf['calculated_columns'][:6])}"
                       f"{' and more' if len(sf['calculated_columns']) > 6 else ''}, "
                       f"computed FROM the model"),
            "why_it_matters": ("depositing these states as observation "
                               "what was derived from the thing being "
                               "validated"),
            "ask": ("Supply the file the scaling produced, not the file "
                    "the refinement wrote."),
            "declinable": False,
        })
    elif (sf.get("kind") == "unrecognised"
          and purpose in _DEFECT_SCOPE["no_observed_columns"]):
        problems.append({
            "what": "the reflection file carries no recognised observed "
                    "columns",
            "detail": f"columns: {', '.join(sf.get('columns', [])[:8])}",
            "ask": "Supply a file carrying I/SIGI or F/SIGF.",
            "declinable": False,
        })
    elif sf.get("state") == "UNREADABLE":
        problems.append({
            "what": "the reflection file could not be read",
            "detail": sf.get("why", ""),
            "ask": "Supply a readable MTZ.",
            "declinable": False,
        })
    elif sf.get("state") == "ABSENT":
        # A path that does not exist is a defect in what was supplied
        # and is reported as one, so that a mistyped reflection path is
        # not answered with a request for the flag it was given under.
        problems.append({
            "what": "the file given as the reflections does not exist",
            "detail": sf.get("path", ""),
            "ask": "Check the path. Nothing was read from it.",
            "declinable": False,
        })

    maps_read = False
    if maps:
        mk = classify_reflections(maps)
        if mk.get("state") in ("ABSENT", "UNREADABLE"):
            # A `maps` path that does not exist or cannot be read is
            # reported as a problem, so a path alone does not make
            # `fit_ligand` ready.
            problems.append({
                "what": ("the file given as maps does not exist"
                         if mk.get("state") == "ABSENT"
                         else "the file given as maps could not be read"),
                "detail": f"{mk.get('path', '')} {mk.get('why', '')}",
                "ask": ("Check the path, then supply the refinement's "
                        "own MTZ, which carries FWT/PHWT and "
                        "DELFWT/PHDELWT."),
                "declinable": False,
            })
        maps_read = mk.get("state") == "READ"
        if mk.get("state") == "READ" and not mk.get("calculated_columns"):
            problems.append({
                "what": "the file given as maps carries no map "
                        "coefficients",
                "detail": f"columns: {', '.join(mk.get('columns', [])[:8])}",
                "ask": ("Supply the refinement's own MTZ, which carries "
                        "FWT/PHWT and DELFWT/PHDELWT."),
                "declinable": False,
            })
        if maps_model and _same_coordinates(model, maps_model) is False:
            problems.append({
                "what": "the maps were computed from a DIFFERENT model",
                "why_it_matters": ("a density judgement on these "
                                   "coordinates would be made against "
                                   "density they did not produce, which "
                                   "is worse than having no map"),
                "ask": ("Supply the maps from the refinement that "
                        "produced THIS model."),
                "declinable": False,
            })

    # ---- What is present, as plain facts the scoping reads -----------
    have = {
        # Whether observations are present is read from the columns
        # and not from the file's `kind`. `kind` is a single label,
        # and a refinement's output carrying `FP` alongside `FC` and
        # `PHIC` is labelled `refinement_output` although it holds
        # observations. Over the 174 paired entries of the released
        # cohort, 65 are classified `refinement_output` and carry
        # observed columns. `has_intensities` and `has_amplitudes` are
        # computed by `classify_reflections` from the columns
        # themselves.
        "observations": bool(sf.get("has_intensities")
                             or sf.get("has_amplitudes")),
        "free_set": bool(sf.get("has_free_set")),
        "sequence": _entity_poly(model) > 0,
        # A refinement's output carries the map coefficients, so it
        # counts as the maps even where it is the wrong file to
        # deposit.
        "maps": bool(maps) or sf.get("kind") == "refinement_output",
        "unmerged": bool(unmerged),
        # Counted only when the script states at least one protocol
        # field. A path to a script that states none leaves the
        # question open, so the ask stands.
        "refinement_script": bool(_protocol_states_something(
            refinement_script)),
    }

    # ---- Absences, scoped by purpose, declinable where allowed -------
    for name in spec["requires"]:
        if have.get(name):
            continue
        label, how = _INPUT_ASK[name]
        if name in declined:
            if name not in spec["declinable"]:
                problems.append({
                    "what": f"{label} was declined, and this purpose "
                            f"does not allow that",
                    "why_it_matters": (f"{purpose!r} cannot proceed "
                                       f"without it"),
                    "ask": how, "declinable": False,
                })
            else:
                waived.append({"input": name, "what": label,
                               "recorded": ("asked for and waived by the "
                                            "caller, who will supply it "
                                            "themselves")})
            continue
        missing.append({"input": name, "what": label, "ask": how,
                        "required_for": purpose,
                        "declinable": name in spec["declinable"]})

    for name in spec["uses"]:
        if have.get(name) or name in declined:
            if name in declined and not have.get(name):
                waived.append({"input": name, "what": _INPUT_ASK[name][0],
                               "recorded": "asked for and waived"})
            continue
        label, how = _INPUT_ASK[name]
        notes.append({"input": name,
                      "what": f"{label} was not supplied",
                      "why_it_matters": (f"{purpose!r} does not require "
                                         f"it, and what it would have "
                                         f"added is not available"),
                      "ask": how})

    blocking = [m for m in missing if not m["declinable"]]
    return {
        "model": model, "purpose": purpose,
        "purpose_is": spec["what_it_is"],
        "reflections": sf,
        "problems": problems,
        "missing": missing,
        "waived": waived,
        "notes": notes,
        "n_problems": len(problems),
        "n_missing": len(missing),
        "ready": not problems and not blocking,
        "what_this_is": (
            "an inspection of the INPUTS for a stated purpose. A "
            "PROBLEM is a defect in a file that was supplied and is "
            "never declinable. A MISSING input is an absence, scoped to "
            "the purpose, and declinable where the caller can supply it "
            "themselves. A decline is recorded, so a waived input can "
            "be told from one nobody considered."),
    }
