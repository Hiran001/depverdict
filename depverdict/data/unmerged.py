# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""CC-half from a scaling log or from the unmerged observations, and the
data-collection annotation an unmerged header carries.

`data.resolution_supported` reads CC-half from
`_reflns_shell.pdbx_CC_half` where the deposition states it and falls back to
a mean I/sigma trend where it does not. A structure that states neither is
reported UPSTREAM with the scaling log named as the next step. Two files the
depositor usually still has answer it directly:

* a **scaling log**. AIMLESS prints a per-shell table with a `CC1/2` column;
  XDS `CORRECT.LP` prints one with `CC(1/2)`. A value there is the number the
  processing program computed on the data it scaled.
* the **unmerged observations**, `XDS_ASCII.HKL` or an unmerged mmCIF. CC-half
  is then computed here, by splitting each unique reflection's observations
  into two halves, averaging each and correlating the half-means within a
  resolution shell.

The sources are ranked, and every record says which source it used. The
stated table outranks a log, a log outranks a computation here, and a
computed value carries the seeds it was computed with. A value read from a
log is the processing program's. A value computed here comes from
differently scaled data with no outlier rejection, so the two can differ for
reasons unrelated to the data's quality. Where the observations give a
computed value beside a higher-ranked source, the two are compared and a
disagreement is reported rather than resolved.

Merging is by asymmetric-unit index, not by the index as written. Two
symmetry-equivalent observations are observations of one reflection, and
treating them as two leaves most reflections with a single observation and no
half-set at all. Where the header says Friedel's law was not applied, Bijvoet
mates are kept apart, because the processing kept them apart.

Shells are equal in reciprocal-space volume, with edges equally spaced in
1/d**3 as in `data.resolution_supported`: a shell whose range
depends on where the reflections happen to be makes a statement about
resolution depend on completeness. Equal volume does not mean equal
population once completeness falls, so a shell holding fewer than
`_SHELL_MIN_N` reflections is reported with its count and no value.

A computed value reproduces from its seeds, and the record carries the
library versions with them. The draw a group receives depends on the order
the groups are visited, the order of their asymmetric-unit representatives,
so a gemmi release choosing a different representative for a class draws
differently for it. The partition of observations into reflections does not
depend on the release, being the equivalence classes of the space group.
`tests/test_unmerged.py` holds that partition exactly under both of the
conventions gemmi offers, and holds the values to the spread across seeds,
because a changed visiting order amounts to another random draw of the
halves.

Scope of a computed value. It is not asserted to equal the processing
program's. The halves are a random partition, so the record carries several
seeds and the spread across them, and a non-monotonic series is read against
that spread before it is read as a property of the data. The shells are
isotropic, so anisotropy is not assessed. No outlier rejection is applied
and the intensities are taken as the file states them.

ON NOTHING. `read_unmerged` and `parse_scaling_log` raise on an input they
cannot read, because an unreadable input is a fact about the input and not a
clean result. `unmerged_evidence` never raises: with no usable source it
returns `state` `UNDECIDED` and names every source it looked for, which is
not a pass. `compare_cc_half` with no overlapping shell reports `matched` 0
and withholds any agreement claim.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import pathlib
import re

import gemmi
import numpy as np

from depverdict.checks.data import (_CC_HALF_FLOOR, _SHELL_MIN_N,
                                  _SIGNAL_SHELLS)

__all__ = ["unmerged_evidence", "render", "read_unmerged", "header_annotations",
           "computed_cc_half", "parse_scaling_log", "compare_cc_half",
           "UnmergedError", "FormatNotRecognised", "NothingMeasurable",
           "DEFAULT_SEEDS", "HEADER_ITEMS"]

#: Seeds for the half-set partition. Five, so the spread across them is
#: reported rather than a single draw, and fixed so a record regenerates.
#: The partition is the only random element here; the grouping, the shell
#: edges and the reflections entering each shell are identical across seeds.
DEFAULT_SEEDS: tuple[int, ...] = (20261110, 1, 7, 424242, 99991)

#: Fraction of each shell's reflections dropped for the trimmed correlation,
#: by their share of the Pearson sum. A correlation that moves when the
#: strongest one per cent is removed was carried by those reflections. The
#: value is a convention, and the measured share is reported beside it so
#: that a reader can apply a different one.
_TRIM_FRACTION = 0.01

#: Observations a unique reflection needs before it can be split at all.
_MIN_OBSERVATIONS_FOR_A_HALF_SET = 2

#: What the module reports when it has no source. Not a pass.
_UNDECIDED = "UNDECIDED"


class UnmergedError(Exception):
    """Base for every refusal in this module."""


class FormatNotRecognised(UnmergedError):
    """The file is not of a kind this module reads.

    Raised rather than returning zeroes, so a log of another kind cannot
    enter a record as a table of absent values.
    """


class NothingMeasurable(UnmergedError):
    """The file was read and carries nothing the statistic can be computed
    from. NOT A PASS: nothing was measured."""


# --------------------------------------------------------------- annotation

@dataclasses.dataclass(frozen=True)
class HeaderItem:
    """One header key, and the mmCIF item it answers where there is one.

    `mmcif_item` is `None` where no item in the released archive carries the
    quantity. `None` is an answer, not an omission: the note says why, and a
    value with no item is reported to the depositor as free text rather than
    written into a category it does not belong to.
    """

    key: str
    mmcif_item: str | None
    also: tuple[str, ...] = ()
    note: str = ""


#: XDS header keys worth carrying into a deposition. The item names are
#: those of categories that released wwPDB entries use;
#: `tests/test_unmerged.py` checks each against the cached cohort and prints
#: the denominator. Keys absent from this table are not dropped:
#: `header_annotations` reports their count.
HEADER_ITEMS: tuple[HeaderItem, ...] = (
    HeaderItem("X-RAY_WAVELENGTH", "_diffrn_source.pdbx_wavelength",
               ("_diffrn_radiation_wavelength.wavelength",),
               "the wavelength the frames were collected at"),
    HeaderItem("DETECTOR", "_diffrn_detector.detector",
               ("_diffrn_detector.type",),
               "the detector family; the archive asks for both a detector "
               "and a type and this names one value for both"),
    HeaderItem("DETECTOR_DISTANCE", None, (),
               "no category in the released archive carries the detector "
               "distance; it belongs in _diffrn_detector.details as text"),
    HeaderItem("OSCILLATION_RANGE", None, (),
               "no category in the released archive carries the oscillation "
               "width; it belongs in _diffrn_detector.details as text"),
    HeaderItem("DATA_RANGE", "_diffrn_detector.pdbx_frames_total", (),
               "the first and last frame. The total is last - first + 1 and "
               "is not the second number on its own"),
    HeaderItem("SPACE_GROUP_NUMBER", "_symmetry.Int_Tables_number",
               ("_symmetry.space_group_name_H-M",),
               "the group the data were scaled in, which is not necessarily "
               "the group the model is refined in"),
    HeaderItem("UNIT_CELL_CONSTANTS", "_cell.length_a",
               ("_cell.length_b", "_cell.length_c", "_cell.angle_alpha",
                "_cell.angle_beta", "_cell.angle_gamma"),
               "six values in the order a b c alpha beta gamma, which are "
               "the integration cell and not the refinement cell"),
    HeaderItem("INCLUDE_RESOLUTION_RANGE", "_diffrn_reflns.pdbx_d_res_low",
               ("_diffrn_reflns.pdbx_d_res_high",),
               "the extent the data were INTEGRATED to, which is a different "
               "quantity from the limit the model was refined at and belongs "
               "in _diffrn_reflns rather than _reflns"),
    HeaderItem("FRIEDEL'S_LAW", None, (),
               "governs whether Bijvoet mates were merged, which this "
               "module's merge key follows. Not itself an annotation"),
    HeaderItem("NAME_TEMPLATE_OF_DATA_FRAMES", None, (),
               "a path on the machine that integrated the data. It may name "
               "a facility, which is a hint and not an annotation: "
               "_diffrn_source.pdbx_synchrotron_site and "
               "pdbx_synchrotron_beamline need a person"),
    HeaderItem("DATE", None, (),
               "the date the processing program wrote this file. It is NOT "
               "the collection date and must not be carried into "
               "_diffrn_detector.pdbx_collection_date"),
)

#: The archive item for the collection temperature, which an unmerged header
#: does not normally carry. `header_annotations` searches the parsed keys for
#: it and states the result, present or absent.
TEMPERATURE_ITEM = "_diffrn.ambient_temp"

#: Key fragments that would carry a collection temperature if one were
#: recorded. Matched against whole words of the key, because the substring
#: `TEMP` occurs in `NAME_TEMPLATE_OF_DATA_FRAMES` and a substring test would
#: report a temperature field that does not exist.
_TEMPERATURE_WORDS = frozenset({"TEMP", "TEMPERATURE"})


def digest(path: pathlib.Path) -> str:
    """The first 16 hex digits of the file's SHA-256, for the record."""
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ reading

@dataclasses.dataclass
class Unmerged:
    """Unmerged observations, with how they were read.

    `read` carries the counts: every observation the file holds, every one
    skipped, and why. A count is a total only where `truncated` is False.
    """

    path: pathlib.Path
    kind: str
    header: dict[str, tuple[str, int]]
    hkl: np.ndarray
    intensity: np.ndarray
    sigma: np.ndarray
    cell: gemmi.UnitCell
    spacegroup: gemmi.SpaceGroup
    friedel_merged: bool
    read: dict


def _header_pairs(line: str) -> list[tuple[str, str]]:
    """Every `KEY=VALUE` pair on one header line.

    XDS writes several pairs on a line: `!FORMAT=XDS_ASCII MERGE=FALSE
    FRIEDEL'S_LAW=TRUE` carries three. The pattern ends each value at the
    next key, so that `MERGE` and `FRIEDEL'S_LAW` on such a line are read as
    keys of their own rather than as part of the first key's value.
    """
    body = line.lstrip("!").rstrip("\n")
    pat = r"([A-Z][A-Z0-9_'()\-/.]*)\s*=\s*(.*?)(?=\s+[A-Z][A-Z0-9_'()\-/.]*\s*=|$)"
    return [(m.group(1), m.group(2).strip()) for m in re.finditer(pat, body)]


def _kind(path: pathlib.Path) -> str:
    """Which reader a file needs, decided from its content.

    The extension is not consulted: an `.hkl` holding an mmCIF and a `.cif`
    holding XDS text both occur. Raises `FormatNotRecognised` for a file of
    neither kind.
    """
    with path.open("r", errors="replace") as f:
        head = f.read(8192)
    if "!FORMAT=XDS_ASCII" in head or head.lstrip().startswith("!FORMAT="):
        return "xds_ascii"
    if "_diffrn_refln." in head:
        return "unmerged_mmcif"
    # A merged mmCIF carries `_refln.` and no `_diffrn_refln.`. The message
    # names it, because it is the file most often supplied in place of
    # unmerged data.
    if "_refln." in head:
        raise FormatNotRecognised(
            f"{path.name} carries a `_refln.` loop, which is MERGED data. "
            f"A half-set cannot be formed from it. The unmerged loop is "
            f"`_diffrn_refln.`")
    raise FormatNotRecognised(
        f"{path.name} is neither an XDS_ASCII file (no `!FORMAT=XDS_ASCII`) "
        f"nor an unmerged mmCIF (no `_diffrn_refln.` category) in its first "
        f"8192 bytes")


def read_unmerged(path, *, max_observations: int | None = None) -> Unmerged:
    """Unmerged observations and the header, from XDS_ASCII or mmCIF.

    `max_observations` bounds the read, for reading the header of a very
    large file. A capped read is a prefix and not a sample: neither format
    guarantees that a prefix is unbiased in resolution, and where the records
    are ordered by increasing 1/d a prefix is the low-resolution end.
    `computed_cc_half` therefore refuses a truncated read.

    ON NOTHING: raises `NothingMeasurable` when the file holds no parsable
    record, and `FormatNotRecognised` when it is not of a kind read here.
    """
    path = pathlib.Path(path)
    kind = _kind(path)
    if kind == "xds_ascii":
        return _read_xds_ascii(path, max_observations)
    return _read_unmerged_mmcif(path, max_observations)


def _read_xds_ascii(path: pathlib.Path,
                    max_observations: int | None) -> Unmerged:
    """XDS_ASCII.HKL, with the column positions taken from the header.

    The header declares the columns: `!ITEM_H=1 ... !ITEM_SIGMA(IOBS)=5`
    states where each quantity sits, and the order is not fixed across XDS
    outputs. Positions 0 to 4 are right for a CORRECT file and not for an
    XSCALE file carrying `ITEM_ISET`, so no position is assumed.
    """
    header: dict[str, tuple[str, int]] = {}
    rows: list[tuple[int, int, int, float, float]] = []
    counts = {"lines": 0, "header_lines": 0, "data_lines": 0,
              "rows_parsed": 0, "skipped_field_count": 0,
              "skipped_unparsable": 0, "skipped_nonfinite": 0,
              "skipped_sigma_not_positive": 0}
    isets: set[str] = set()
    truncated = False
    cols: tuple[int, ...] | None = None
    n_items: int | None = None
    iset_col: int | None = None

    with path.open("r", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            counts["lines"] += 1
            if line.startswith("!"):
                counts["header_lines"] += 1
                for key, value in _header_pairs(line):
                    header.setdefault(key, (value, lineno))
                continue
            if not line.strip():
                continue
            counts["data_lines"] += 1
            if cols is None:
                cols, n_items, iset_col = _xds_columns(path, header)
            if max_observations is not None and len(rows) >= max_observations:
                truncated = True
                break
            parts = line.split()
            if n_items is not None and len(parts) != n_items:
                counts["skipped_field_count"] += 1
                continue
            try:
                h, k, el = (int(parts[cols[0]]), int(parts[cols[1]]),
                            int(parts[cols[2]]))
                i_obs, sig = float(parts[cols[3]]), float(parts[cols[4]])
            except (IndexError, ValueError):
                counts["skipped_unparsable"] += 1
                continue
            if iset_col is not None:
                isets.add(parts[iset_col])
            if not (math.isfinite(i_obs) and math.isfinite(sig)):
                counts["skipped_nonfinite"] += 1
                continue
            # XDS marks a misfit with a negative sigma. Dropping those rows
            # is the format's own convention, and they are counted under a
            # key of their own.
            if sig <= 0:
                counts["skipped_sigma_not_positive"] += 1
                continue
            rows.append((h, k, el, i_obs, sig))
            counts["rows_parsed"] += 1

    if cols is None:
        raise NothingMeasurable(
            f"{path.name} carries no data record outside its `!` header. "
            f"NOT A PASS: nothing was measured.")
    merge = header.get("MERGE", ("", 0))[0].upper()
    if merge == "TRUE":
        raise NothingMeasurable(
            f"{path.name} declares `MERGE=TRUE` (line "
            f"{header['MERGE'][1]}), so each reflection appears once and no "
            f"half-set can be formed. NOT A PASS: nothing was measured.")
    if len(isets) > 1:
        raise NothingMeasurable(
            f"{path.name} carries {len(isets)} data sets in one file "
            f"(`ITEM_ISET` values {sorted(isets)}). Pooling them would make "
            f"CC-half a statement about their agreement with each other. "
            f"NOT A PASS: nothing was measured.")
    if not rows:
        raise NothingMeasurable(
            f"{path.name}: {counts['data_lines']} data line(s) and none "
            f"parsed. Skipped: {counts['skipped_field_count']} on field "
            f"count, {counts['skipped_unparsable']} unparsable, "
            f"{counts['skipped_nonfinite']} non-finite, "
            f"{counts['skipped_sigma_not_positive']} with sigma <= 0. "
            f"NOT A PASS: nothing was measured.")

    cell = _xds_cell(path, header)
    sg = _xds_spacegroup(path, header)
    friedel = header.get("FRIEDEL'S_LAW", ("TRUE", 0))[0].upper() != "FALSE"
    arr = np.array(rows, dtype=np.float64)
    counts["truncated"] = truncated
    counts["cap"] = max_observations
    counts["observations_in_file"] = (None if truncated
                                      else counts["data_lines"])
    counts["iset_values"] = sorted(isets)
    return Unmerged(path=path, kind="xds_ascii", header=header,
                    hkl=arr[:, :3].astype(np.int64),
                    intensity=arr[:, 3], sigma=arr[:, 4],
                    cell=cell, spacegroup=sg, friedel_merged=friedel,
                    read=counts)


def _xds_columns(path: pathlib.Path, header: dict) -> tuple:
    """(h, k, l, I, sigma) column indices from the `!ITEM_*` declarations.

    A missing declaration raises `FormatNotRecognised`. No default position
    is used, because positions 0 to 4 hold whatever the writing program put
    there.
    """
    wanted = ("ITEM_H", "ITEM_K", "ITEM_L", "ITEM_IOBS", "ITEM_SIGMA(IOBS)")
    missing = [w for w in wanted if w not in header]
    if missing:
        raise FormatNotRecognised(
            f"{path.name} declares no column position for {missing}. The "
            f"XDS_ASCII header states each with a `!ITEM_<name>=<column>` "
            f"line and the order is not fixed across XDS outputs, so no "
            f"position is assumed.")
    try:
        cols = tuple(int(header[w][0]) - 1 for w in wanted)
    except ValueError as exc:
        raise FormatNotRecognised(
            f"{path.name}: an `!ITEM_` declaration is not an integer "
            f"({exc})") from exc
    n_items = None
    if "NUMBER_OF_ITEMS_IN_EACH_DATA_RECORD" in header:
        try:
            n_items = int(header["NUMBER_OF_ITEMS_IN_EACH_DATA_RECORD"][0])
        except ValueError:
            n_items = None
    iset_col = None
    if "ITEM_ISET" in header:
        try:
            iset_col = int(header["ITEM_ISET"][0]) - 1
        except ValueError:
            iset_col = None
    return cols, n_items, iset_col


def _xds_cell(path: pathlib.Path, header: dict) -> gemmi.UnitCell:
    if "UNIT_CELL_CONSTANTS" not in header:
        raise FormatNotRecognised(
            f"{path.name} states no `!UNIT_CELL_CONSTANTS`, so no resolution "
            f"can be computed for any reflection")
    parts = header["UNIT_CELL_CONSTANTS"][0].split()
    if len(parts) != 6:
        raise FormatNotRecognised(
            f"{path.name}: `!UNIT_CELL_CONSTANTS` carries {len(parts)} "
            f"value(s), not six")
    return gemmi.UnitCell(*[float(x) for x in parts])


def _xds_spacegroup(path: pathlib.Path, header: dict) -> gemmi.SpaceGroup:
    if "SPACE_GROUP_NUMBER" not in header:
        raise FormatNotRecognised(
            f"{path.name} states no `!SPACE_GROUP_NUMBER`, so symmetry-"
            f"equivalent observations cannot be merged")
    number = int(header["SPACE_GROUP_NUMBER"][0])
    sg = gemmi.find_spacegroup_by_number(number)
    if sg is None:
        raise FormatNotRecognised(
            f"{path.name}: `!SPACE_GROUP_NUMBER={number}` is not a space "
            f"group number the symmetry tables define")
    return sg


#: Column names an unmerged mmCIF uses for the intensity and its uncertainty,
#: in the order tried. A file carrying none of them is refused with the list;
#: no column is chosen by position.
_MMCIF_INTENSITY = ("intensity_net", "intensity_meas", "intensity_calc_net")
_MMCIF_SIGMA = ("intensity_sigma", "intensity_sigma_net",
                "intensity_standard_uncertainty")


def _read_unmerged_mmcif(path: pathlib.Path,
                         max_observations: int | None) -> Unmerged:
    """An unmerged mmCIF `_diffrn_refln.` loop.

    Tested against a constructed fixture only: 0 of the 174 cached
    structure-factor files carry a `_diffrn_refln.` loop, every one of them
    being merged `_refln.` data. The column names are therefore taken from
    the mmCIF category, and a loop whose intensity or uncertainty column is
    not recognised is refused rather than read by position.
    """
    doc = gemmi.cif.read(str(path))
    for block in doc:
        tags = [t for t in block.get_mmcif_category_names()
                if t == "_diffrn_refln."]
        if not tags:
            continue
        cat = block.get_mmcif_category("_diffrn_refln.")
        i_key = next((k for k in _MMCIF_INTENSITY if k in cat), None)
        s_key = next((k for k in _MMCIF_SIGMA if k in cat), None)
        if i_key is None or s_key is None:
            raise FormatNotRecognised(
                f"{path.name} has a `_diffrn_refln.` loop whose columns are "
                f"{sorted(cat)}. An intensity column named one of "
                f"{list(_MMCIF_INTENSITY)} and an uncertainty named one of "
                f"{list(_MMCIF_SIGMA)} are needed; no column is read by "
                f"position.")
        for axis in ("index_h", "index_k", "index_l"):
            if axis not in cat:
                raise FormatNotRecognised(
                    f"{path.name}: `_diffrn_refln.{axis}` is absent, so no "
                    f"reflection can be identified")
        counts = {"lines": 0, "header_lines": 0,
                  "data_lines": len(cat["index_h"]),
                  "rows_parsed": 0, "skipped_field_count": 0,
                  "skipped_unparsable": 0, "skipped_nonfinite": 0,
                  "skipped_sigma_not_positive": 0}
        rows = []
        truncated = False
        for n, (h, k, el, i_obs, sig) in enumerate(
                zip(cat["index_h"], cat["index_k"], cat["index_l"],
                    cat[i_key], cat[s_key])):
            if max_observations is not None and n >= max_observations:
                truncated = True
                break
            try:
                vals = (int(h), int(k), int(el), float(i_obs), float(sig))
            except (TypeError, ValueError):
                counts["skipped_unparsable"] += 1
                continue
            if not (math.isfinite(vals[3]) and math.isfinite(vals[4])):
                counts["skipped_nonfinite"] += 1
                continue
            if vals[4] <= 0:
                counts["skipped_sigma_not_positive"] += 1
                continue
            rows.append(vals)
            counts["rows_parsed"] += 1
        if not rows:
            raise NothingMeasurable(
                f"{path.name}: {counts['data_lines']} `_diffrn_refln.` row(s) "
                f"and none usable. Skipped: {counts['skipped_unparsable']} "
                f"unparsable, {counts['skipped_nonfinite']} non-finite, "
                f"{counts['skipped_sigma_not_positive']} with sigma <= 0. "
                f"NOT A PASS: nothing was measured.")
        cell = _mmcif_cell(path, block)
        sg = _mmcif_spacegroup(path, block)
        arr = np.array(rows, dtype=np.float64)
        counts["truncated"] = truncated
        counts["cap"] = max_observations
        counts["observations_in_file"] = (None if truncated
                                          else counts["data_lines"])
        counts["iset_values"] = []
        # An unmerged mmCIF carries no instrument header of the kind an XDS
        # file does, so `header` is empty and `header_annotations` reports
        # every item absent with `header_carries_no_keys` true.
        return Unmerged(path=path, kind="unmerged_mmcif", header={},
                        hkl=arr[:, :3].astype(np.int64),
                        intensity=arr[:, 3], sigma=arr[:, 4], cell=cell,
                        spacegroup=sg, friedel_merged=True, read=counts)
    raise FormatNotRecognised(
        f"{path.name} has no block carrying a `_diffrn_refln.` category")


def _mmcif_cell(path: pathlib.Path, block) -> gemmi.UnitCell:
    cat = block.get_mmcif_category("_cell.")
    keys = ("length_a", "length_b", "length_c",
            "angle_alpha", "angle_beta", "angle_gamma")
    if not cat or any(k not in cat for k in keys):
        raise FormatNotRecognised(
            f"{path.name} states no complete `_cell` category, so no "
            f"resolution can be computed for any reflection")
    return gemmi.UnitCell(*[float(cat[k][0]) for k in keys])


def _mmcif_spacegroup(path: pathlib.Path, block) -> gemmi.SpaceGroup:
    sym = block.get_mmcif_category("_symmetry.")
    sg = None
    if sym:
        if "Int_Tables_number" in sym and sym["Int_Tables_number"][0]:
            sg = gemmi.find_spacegroup_by_number(
                int(sym["Int_Tables_number"][0]))
        if sg is None and "space_group_name_H-M" in sym:
            sg = gemmi.find_spacegroup_by_name(sym["space_group_name_H-M"][0])
    if sg is None:
        raise FormatNotRecognised(
            f"{path.name} states neither `_symmetry.Int_Tables_number` nor a "
            f"readable `_symmetry.space_group_name_H-M`, so symmetry-"
            f"equivalent observations cannot be merged")
    return sg


def header_annotations(u: Unmerged) -> dict:
    """Deposition annotation the header carries, with the line of each.

    Every entry in `HEADER_ITEMS` appears, present or absent, so an absence
    is stated rather than skipped. Keys the header carries that this table
    does not name are counted and listed, so the table's coverage of the
    header is visible.

    ON NOTHING: a file with no header (an unmerged mmCIF) returns every item
    with `present` false and `header_carries_no_keys` true. That states that
    this file does not record the quantities, not that they are unrecorded.
    """
    items = []
    for item in HEADER_ITEMS:
        raw = u.header.get(item.key)
        items.append({
            "key": item.key,
            "present": raw is not None,
            "value": None if raw is None else raw[0],
            "line": None if raw is None else raw[1],
            "mmcif_item": item.mmcif_item,
            "mmcif_item_also": list(item.also),
            "note": item.note,
        })
    named = {i.key for i in HEADER_ITEMS}
    other = sorted(k for k in u.header if k not in named)

    # The parsed keys are searched for a temperature. The match is on whole
    # words, because the substring TEMP occurs in
    # NAME_TEMPLATE_OF_DATA_FRAMES.
    temp_keys = [k for k in u.header
                 if _TEMPERATURE_WORDS & set(re.split(r"[_'()\-/.]+", k))]
    if temp_keys:
        temperature = {
            "stated": True,
            "keys": sorted(temp_keys),
            "values": {k: u.header[k][0] for k in sorted(temp_keys)},
            "mmcif_item": TEMPERATURE_ITEM,
            "reading": (f"the header carries {sorted(temp_keys)}, which "
                        f"{TEMPERATURE_ITEM} can be written from"),
        }
    elif not u.header:
        # A file with no header of this kind is not searched, and is reported
        # differently from a header that is searched and carries no
        # temperature.
        temperature = {
            "stated": False,
            "keys": [],
            "values": {},
            "mmcif_item": TEMPERATURE_ITEM,
            "reading": (f"this file carries no instrument header, so it was "
                        f"not searched for a temperature and says nothing "
                        f"about {TEMPERATURE_ITEM} either way"),
        }
    else:
        temperature = {
            "stated": False,
            "keys": [],
            "values": {},
            "mmcif_item": TEMPERATURE_ITEM,
            "reading": (f"no key of the {len(u.header)} this header carries "
                        f"names a temperature, so {TEMPERATURE_ITEM} cannot "
                        f"be answered from this file and remains a question "
                        f"for a person"),
        }
    return {
        "source_file": str(u.path),
        "source_kind": u.kind,
        "header_carries_no_keys": not u.header,
        "items": items,
        "items_present": sum(1 for i in items if i["present"]),
        "items_in_table": len(items),
        "header_keys_total": len(u.header),
        "header_keys_not_in_this_table": other,
        "header_keys_not_in_this_table_count": len(other),
        "collection_temperature": temperature,
    }


# ------------------------------------------------------------------ merging

@dataclasses.dataclass
class Grouping:
    """Observations grouped into unique reflections, once, for every seed."""

    asu: np.ndarray
    starts: np.ndarray
    intensity: np.ndarray
    d: np.ndarray
    multiplicity: np.ndarray
    friedel_separated: bool
    systematically_absent_groups: int


def _group(u: Unmerged) -> Grouping:
    """Group observations by asymmetric-unit index.

    Symmetry-equivalent observations are observations of one reflection. The
    index as written is not that reflection's name: merging on it leaves most
    reflections with a single observation and no half-set.

    Where the header says Friedel's law was not applied, Bijvoet mates are
    kept in separate groups, because the processing kept them separate and
    merging them here would average a difference the experiment retained.

    Within a group the observations are ordered by intensity, so the result
    does not depend on the order of the rows in the file. A sort on the index
    alone would leave the members of a group in file order, and the random
    partition would then draw different members from two copies of one file
    whose rows are ordered differently. Ordering a group by its own values
    does not constrain which half any member lands in.
    """
    ops = u.spacegroup.operations()
    asu = gemmi.ReciprocalAsu(u.spacegroup)
    n = len(u.hkl)
    folded = np.empty((n, 3), dtype=np.int64)
    friedel_flag = np.zeros(n, dtype=np.int64)
    for i in range(n):
        h, k, el = u.hkl[i]
        idx, isym = asu.to_asu((int(h), int(k), int(el)), ops)
        folded[i] = idx
        # gemmi numbers the symmetry operations from 1 and gives an even
        # number to the Friedel mate. Separating on that parity keeps I+ and
        # I- apart.
        friedel_flag[i] = isym % 2

    separate = not u.friedel_merged
    flag = friedel_flag if separate else np.zeros(n, dtype=np.int64)
    order = np.lexsort((u.intensity, flag, folded[:, 2], folded[:, 1],
                        folded[:, 0]))
    folded, flag = folded[order], flag[order]
    inten = u.intensity[order]
    key = np.column_stack((folded, flag))
    changed = np.any(key[1:] != key[:-1], axis=1)
    starts = np.concatenate(([0], np.nonzero(changed)[0] + 1, [n]))
    reps = folded[starts[:-1]]
    multiplicity = np.diff(starts)

    absent = np.array([ops.is_systematically_absent((int(a), int(b), int(c)))
                       for a, b, c in reps], dtype=bool)
    if absent.any():
        keep = ~absent
        # A systematically absent index cannot be an observation of a
        # reflection, so its group is dropped and the number of such groups
        # is recorded.
        new_starts = [0]
        kept_inten = []
        for gi in np.nonzero(keep)[0]:
            a, b = starts[gi], starts[gi + 1]
            kept_inten.append(inten[a:b])
            new_starts.append(new_starts[-1] + (b - a))
        inten = (np.concatenate(kept_inten) if kept_inten
                 else np.empty(0, dtype=float))
        starts = np.array(new_starts, dtype=np.int64)
        reps = reps[keep]
        multiplicity = multiplicity[keep]

    d = (u.cell.calculate_d_array(reps.astype(np.int32)) if len(reps)
         else np.empty(0, dtype=float))
    return Grouping(asu=reps, starts=starts, intensity=inten, d=np.asarray(d),
                    multiplicity=multiplicity, friedel_separated=separate,
                    systematically_absent_groups=int(absent.sum()))


# ------------------------------------------------------------- correlations

def _pearson(y1: np.ndarray, y2: np.ndarray):
    """(r, per-point contributions, why there is no value).

    The contributions are the standardised products whose mean is r, so a
    single reflection's share of the correlation can be read off them.
    """
    n = len(y1)
    if n < 2:
        return None, None, f"{n} reflection(s), so no correlation is defined"
    s1, s2 = float(y1.std(ddof=0)), float(y2.std(ddof=0))
    if s1 == 0.0 or s2 == 0.0:
        return None, None, ("one half-set is constant across the shell, so "
                            "no correlation is defined")
    contrib = ((y1 - y1.mean()) / s1) * ((y2 - y2.mean()) / s2)
    return float(contrib.mean()), contrib, ""


def _spearman(y1: np.ndarray, y2: np.ndarray):
    """Pearson over ordinal ranks. Exact ties are broken by position, which
    matters only where two half-means are bit-identical."""
    r1 = np.argsort(np.argsort(y1)).astype(float)
    r2 = np.argsort(np.argsort(y2)).astype(float)
    return _pearson(r1, r2)[0]


def _shell_edges(inv3: np.ndarray, shells: int) -> np.ndarray:
    """Edges equally spaced in 1/d**3, so every shell holds the same volume
    of reciprocal space.

    This mirrors the binning in `depverdict.checks.data.resolution_supported`,
    whose constants are imported above rather than repeated.
    `tests/test_unmerged.py` reads that function's source and fails if its
    binning changes, which keeps the two in step.
    """
    return np.linspace(float(inv3.min()), float(inv3.max()), shells + 1)


def computed_cc_half(u: Unmerged, *, shells: int = _SIGNAL_SHELLS,
                     seeds: tuple[int, ...] = DEFAULT_SEEDS) -> dict:
    """CC-half per shell from a random half-split, over several seeds.

    The grouping and the shell edges are computed once and are identical for
    every seed, so the spread reported per shell is the noise of the
    partition alone.

    ON NOTHING: raises `NothingMeasurable` where no unique reflection has two
    observations, and where the read was truncated, because a prefix of the
    file is not a resolution-unbiased sample. A shell with fewer than
    `_SHELL_MIN_N` reflections is reported with its count and no value.
    """
    if u.read.get("truncated"):
        raise NothingMeasurable(
            f"{u.path.name} was read with a cap of {u.read.get('cap')} "
            f"observation(s), so the reflections held are a prefix of the "
            f"file and not a resolution-unbiased sample. NOT A PASS: no "
            f"CC-half is computed over a capped read.")
    g = _group(u)
    multi = np.nonzero(g.multiplicity >= _MIN_OBSERVATIONS_FOR_A_HALF_SET)[0]
    if len(multi) == 0:
        raise NothingMeasurable(
            f"{u.path.name}: {len(g.multiplicity)} unique reflection(s) and "
            f"none with {_MIN_OBSERVATIONS_FOR_A_HALF_SET} or more "
            f"observations, so no half-set can be formed. NOT A PASS: "
            f"nothing was measured.")

    d_multi = g.d[multi]
    inv3 = 1.0 / d_multi ** 3
    edges = _shell_edges(inv3, shells)
    masks = []
    for i in range(shells):
        lo, hi = edges[i], edges[i + 1]
        masks.append((inv3 >= lo) & (inv3 < hi) if i < shells - 1
                     else (inv3 >= lo) & (inv3 <= hi))

    per_seed: dict[int, list] = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        y1 = np.empty(len(multi), dtype=float)
        y2 = np.empty(len(multi), dtype=float)
        for j, gi in enumerate(multi):
            a, b = int(g.starts[gi]), int(g.starts[gi + 1])
            m = b - a
            pick = a + rng.permutation(m)
            cut = m // 2
            y1[j] = g.intensity[pick[:cut]].mean()
            y2[j] = g.intensity[pick[cut:]].mean()
        rows = []
        for i, sel in enumerate(masks):
            n = int(sel.sum())
            row = {"n": n, "cc_half": None, "spearman": None,
                   "cc_half_trimmed": None, "max_leverage_share": None,
                   "leverage_ratio": None, "why_no_value": ""}
            if n < _SHELL_MIN_N:
                row["why_no_value"] = (
                    f"{n} unique reflection(s) with "
                    f"{_MIN_OBSERVATIONS_FOR_A_HALF_SET} or more "
                    f"observations, below the floor of {_SHELL_MIN_N}, so a "
                    f"correlation here would describe those reflections")
                rows.append(row)
                continue
            a1, a2 = y1[sel], y2[sel]
            r, contrib, why = _pearson(a1, a2)
            if r is None:
                row["why_no_value"] = why
                rows.append(row)
                continue
            share = np.abs(contrib) / np.abs(contrib).sum()
            drop = max(1, int(math.ceil(_TRIM_FRACTION * n)))
            keep = np.argsort(np.abs(contrib))[:-drop]
            trimmed, _, _ = _pearson(a1[keep], a2[keep])
            row.update({
                "cc_half": r,
                "spearman": _spearman(a1, a2),
                "cc_half_trimmed": trimmed,
                "trimmed_dropped": drop,
                "max_leverage_share": float(share.max()),
                "leverage_ratio": float(share.max() * n),
            })
            rows.append(row)
        per_seed[seed] = rows

    shells_out = []
    for i in range(shells):
        lo, hi = edges[i], edges[i + 1]
        vals = [per_seed[s][i]["cc_half"] for s in seeds]
        got = [v for v in vals if v is not None]
        row = {
            "shell": i + 1,
            "d_edge_low": round(float(lo ** (-1 / 3)), 3),
            "d_edge_high": round(float(hi ** (-1 / 3)), 3),
            "n_unique_with_two_observations": per_seed[seeds[0]][i]["n"],
            "cc_half_per_seed": {str(s): per_seed[s][i]["cc_half"]
                                 for s in seeds},
            "cc_half": (round(float(np.mean(got)), 4) if got else None),
            "cc_half_min": (round(min(got), 4) if got else None),
            "cc_half_max": (round(max(got), 4) if got else None),
            "cc_half_spread": (round(max(got) - min(got), 4) if got else None),
            "cc_half_sd": (round(float(np.std(got, ddof=0)), 4)
                           if len(got) > 1 else None),
            "spearman": _median_or_none(
                [per_seed[s][i]["spearman"] for s in seeds]),
            "cc_half_trimmed": _median_or_none(
                [per_seed[s][i]["cc_half_trimmed"] for s in seeds]),
            "max_leverage_share": _median_or_none(
                [per_seed[s][i]["max_leverage_share"] for s in seeds]),
            "leverage_ratio": _median_or_none(
                [per_seed[s][i]["leverage_ratio"] for s in seeds]),
            "why_no_value": per_seed[seeds[0]][i]["why_no_value"] or None,
        }
        shells_out.append(row)

    return {
        "source": "computed_from_unmerged",
        "source_is_ours": True,
        "file": str(u.path),
        "file_kind": u.kind,
        "sha256_16": digest(u.path),
        "seeds": list(seeds),
        "gemmi_version": gemmi.__version__,
        "numpy_version": np.__version__,
        "shells_requested": shells,
        "shells": shells_out,
        "merge_key": ("asymmetric-unit index, Bijvoet mates kept separate"
                      if g.friedel_separated
                      else "asymmetric-unit index, Bijvoet mates merged"),
        "friedel_merged": not g.friedel_separated,
        "observations_used": int(len(g.intensity)),
        "observations_parsed": int(u.read["rows_parsed"]),
        "observations_in_file": u.read.get("observations_in_file"),
        "skipped": {k: v for k, v in u.read.items()
                    if k.startswith("skipped_")},
        "unique_reflections": int(len(g.multiplicity)),
        "unique_with_two_observations": int(len(multi)),
        "mean_multiplicity": round(float(g.multiplicity.mean()), 3),
        "systematically_absent_unique_excluded":
            g.systematically_absent_groups,
        "shell_edges": "equally spaced in 1/d**3, so equal in volume",
        "floor": _CC_HALF_FLOOR,
        "shell_min_n": _SHELL_MIN_N,
        "trim_fraction": _TRIM_FRACTION,
    }


def _median_or_none(values):
    got = [v for v in values if v is not None]
    return round(float(np.median(got)), 4) if got else None


# --------------------------------------------------------------- the readings

def readings(computed: dict) -> list[dict]:
    """Sentences derived from the values in `computed`.

    Each sentence is selected by a computed quantity: a monotonic series, an
    inversion inside the seed spread and an inversion outside it give three
    different readings, and the floor is reported as not crossed, crossed
    between two named shells, or below every shell.
    """
    out = []
    rows = [r for r in computed["shells"] if r["cc_half"] is not None]
    withheld = [r for r in computed["shells"] if r["cc_half"] is None]
    if not rows:
        return [{"topic": "coverage", "state": _UNDECIDED,
                 "text": (f"no shell of {computed['shells_requested']} holds "
                          f"{_SHELL_MIN_N} unique reflection(s) with two or "
                          f"more observations, so no shell has a value")}]
    out.append({
        "topic": "coverage",
        "state": "MEASURED",
        "text": (f"{len(rows)} of {computed['shells_requested']} shell(s) "
                 f"carry a value; {len(withheld)} do not, each with its "
                 f"count and reason"),
    })

    spreads = [r["cc_half_spread"] for r in rows if r["cc_half_spread"]
               is not None]
    if spreads:
        worst = max(spreads)
        out.append({
            "topic": "noise",
            "state": "MEASURED",
            "text": (f"over {len(computed['seeds'])} seed(s) the widest "
                     f"spread in any shell is {worst:.4f}. It is the "
                     f"min-to-max range of {len(computed['seeds'])} draws, "
                     f"so it is a LOWER bound on how far the partition can "
                     f"move a shell and is not a confidence interval"),
        })

    # Each inversion is reported against what could explain it: the seed
    # spread, the rank correlation, the trimmed correlation and the share of
    # the correlation one reflection carries.
    inversions = []
    for a, b in zip(rows[:-1], rows[1:]):
        if b["cc_half"] <= a["cc_half"]:
            continue
        delta = b["cc_half"] - a["cc_half"]
        spread = max(a["cc_half_spread"] or 0.0, b["cc_half_spread"] or 0.0)
        causes = []
        if delta <= spread:
            causes.append(f"the rise of {delta:.4f} is within the seed "
                          f"spread of {spread:.4f}, so the partition alone "
                          f"can produce it")
        else:
            causes.append(f"the rise of {delta:.4f} exceeds the seed spread "
                          f"of {spread:.4f}, so the partition alone does not "
                          f"produce it")
        sa, sb = a["spearman"], b["spearman"]
        if sa is not None and sb is not None:
            if sb > sa:
                causes.append("the rank correlation rises across the same "
                              "pair, so it is not an artefact of a few "
                              "extreme half-means")
            else:
                causes.append(f"the rank correlation does NOT rise "
                              f"({sa:.4f} then {sb:.4f}), so the rise is "
                              f"carried by the magnitude of a few "
                              f"half-means rather than by their order")
        ta, tb = a["cc_half_trimmed"], b["cc_half_trimmed"]
        if ta is not None and tb is not None:
            if tb > ta:
                causes.append("it survives dropping the strongest "
                              f"{_TRIM_FRACTION:.0%} of each shell")
            else:
                causes.append("dropping the strongest "
                              f"{_TRIM_FRACTION:.0%} of each shell removes "
                              "it")
        la, lb = a["leverage_ratio"], b["leverage_ratio"]
        if la is not None and lb is not None:
            causes.append(
                f"one reflection carries {lb:.0f} times its even share of "
                f"the correlation in the higher shell against {la:.0f} in "
                f"the lower")
        inversions.append({
            "shells": [a["shell"], b["shell"]],
            "d_range": [a["d_edge_low"], b["d_edge_high"]],
            "delta": round(delta, 4),
            "seed_spread": round(spread, 4),
            "diagnostics": causes,
        })
    if inversions:
        out.append({
            "topic": "monotonicity",
            "state": "NOT MONOTONIC",
            "text": (f"{len(inversions)} adjacent pair(s) rise with "
                     f"resolution, which CC-half should not do. Each is "
                     f"reported with what does and does not explain it"),
            "inversions": inversions,
        })
    else:
        out.append({
            "topic": "monotonicity",
            "state": "MONOTONIC",
            "text": ("CC-half falls across every adjacent pair that carries "
                     "a value"),
        })

    floor = computed["floor"]
    below = [r for r in rows if r["cc_half"] < floor]
    if not below:
        out.append({
            "topic": "floor",
            "state": "NO CROSSING",
            "text": (f"no shell falls below {floor}; the outermost shell "
                     f"that carries a value, at {rows[-1]['d_edge_high']:.2f} "
                     f"A, reads {rows[-1]['cc_half']:.4f}, so the data "
                     f"measured here extend at least that far"),
        })
    elif len(below) == len(rows):
        out.append({
            "topic": "floor",
            "state": "ALL BELOW",
            "text": (f"every shell carrying a value is below {floor}, the "
                     f"innermost at {rows[0]['d_edge_low']:.2f} A reading "
                     f"{rows[0]['cc_half']:.4f}, so this file does not "
                     f"locate a crossing and the shells may be too coarse "
                     f"or the split too thin"),
        })
    else:
        last_above = [r for r in rows if r["cc_half"] >= floor][-1]
        first_below = below[0]
        out.append({
            "topic": "floor",
            "state": "CROSSES",
            "text": (f"CC-half crosses {floor} between "
                     f"{last_above['d_edge_high']:.2f} A "
                     f"({last_above['cc_half']:.4f}) and "
                     f"{first_below['d_edge_high']:.2f} A "
                     f"({first_below['cc_half']:.4f}). The crossing is "
                     f"located to a shell and not to a value"),
        })
    return out


# ------------------------------------------------------------------ the log

#: The AIMLESS table that carries the isotropic per-shell CC(1/2). Selected
#: by title and by columns, because the same log carries an "Anisotropy
#: analysis of CC(1/2)" table with `CC:d1 CC:d2 CC:d3` and a "Cumulative
#: CC(1/2) ... vs. Batch" table, which the string CC(1/2) alone does not
#: tell apart from the resolution series.
_AIMLESS_TITLE = "Correlations CC(1/2)"
_AIMLESS_REQUIRED_COLUMNS = ("Dmid", "CC1/2")

#: The XDS CORRECT.LP table. Its CC(1/2) column is a percentage and carries a
#: trailing `*` on rows the program judged significant.
_XDS_HEADER_MARKERS = ("RESOLUTION", "CC(1/2)")
_XDS_SUBSET_MARKER = "SUBSET OF INTENSITY DATA WITH SIGNAL/NOISE"


def parse_scaling_log(path, *, dataset: str | None = None) -> dict:
    """Per-shell CC-half as the scaling program computed it.

    AIMLESS and XDS `CORRECT.LP` are both read. The format is decided from
    the file's content, the table is selected by its title and its column
    names, and every row carries the line it was read from.

    A log holding more than one such table is refused unless `dataset` names
    which to read, because picking the first would make the answer depend on
    the order the program wrote its datasets in. The refusal lists what is
    available.

    ON NOTHING: raises `FormatNotRecognised` for a file of neither kind and
    for a file of one kind holding no such table. A table whose rows do not
    parse raises rather than returning a shell list of nulls.
    """
    path = pathlib.Path(path)
    text = path.read_text(errors="replace")
    lines = text.splitlines()
    if any(_AIMLESS_TITLE in ln for ln in lines) or "AIMLESS" in text[:4000]:
        return _parse_aimless(path, lines, dataset)
    if (_XDS_SUBSET_MARKER in text
            or any(all(m in ln for m in _XDS_HEADER_MARKERS)
                   for ln in lines)):
        return _parse_xds_correct(path, lines, dataset)
    raise FormatNotRecognised(
        f"{path.name} is neither an AIMLESS log (no "
        f"'{_AIMLESS_TITLE}' table and no AIMLESS banner) nor an XDS "
        f"CORRECT.LP (no '{_XDS_SUBSET_MARKER}' section and no resolution "
        f"table carrying a CC(1/2) column). No value is read from it.")


def _parse_aimless(path: pathlib.Path, lines: list[str],
                   dataset: str | None) -> dict:
    version = None
    for ln in lines[:60]:
        m = re.search(r"AIMLESS\s+version\s+(\S+)", ln)
        if m:
            version = m.group(1)
            break

    candidates = []
    for i, ln in enumerate(lines):
        if not ln.startswith("$TABLE:"):
            continue
        title = ln.split("$TABLE:", 1)[1].strip().rstrip(":")
        header_at, columns = None, []
        for j in range(i + 1, min(i + 12, len(lines))):
            toks = lines[j].split()
            if toks and toks[-1] == "$$" and "$$" in lines[j]:
                cand = [t for t in toks if t != "$$"]
                if all(c in cand for c in _AIMLESS_REQUIRED_COLUMNS):
                    header_at, columns = j, cand
                    break
        if header_at is not None and _AIMLESS_TITLE in title:
            candidates.append({"title": title, "title_line": i + 1,
                               "header_line": header_at + 1,
                               "columns": columns})
    all_tables = [ln.split("$TABLE:", 1)[1].strip().rstrip(":")
                  for ln in lines if ln.startswith("$TABLE:")]
    if not candidates:
        raise FormatNotRecognised(
            f"{path.name} is an AIMLESS log carrying {len(all_tables)} "
            f"table(s) and none titled '{_AIMLESS_TITLE}' with both "
            f"{list(_AIMLESS_REQUIRED_COLUMNS)} columns. No value is read "
            f"from it.")
    chosen = _choose(path, candidates, dataset, "title")

    i_cc = chosen["columns"].index("CC1/2")
    i_d = chosen["columns"].index("Dmid")
    i_n = (chosen["columns"].index("NCC1/2")
           if "NCC1/2" in chosen["columns"] else None)
    i_v = (chosen["columns"].index("CC1/2v")
           if "CC1/2v" in chosen["columns"] else None)
    shells, unparsed = [], 0
    for j in range(chosen["header_line"], len(lines)):
        raw = lines[j]
        if raw.strip().startswith("$$") or raw.startswith("$TABLE:"):
            break
        toks = raw.split()
        if not toks or not re.fullmatch(r"\d+", toks[0]):
            if toks and toks[0].rstrip(":").lower() != "overall":
                unparsed += 1
            continue
        if len(toks) <= max(x for x in (i_cc, i_d, i_n, i_v)
                            if x is not None):
            unparsed += 1
            continue
        try:
            row = {"d_mid": float(toks[i_d]),
                   "cc_half": float(toks[i_cc]),
                   "line": j + 1}
        except ValueError:
            unparsed += 1
            continue
        if i_n is not None:
            try:
                row["n_unique"] = int(toks[i_n])
            except ValueError:
                row["n_unique"] = None
        if i_v is not None:
            try:
                # CC1/2v is computed from variances and uses no split at all,
                # so it is a second estimate from the same log that does not
                # share the random partition.
                row["cc_half_from_variance"] = float(toks[i_v])
            except ValueError:
                row["cc_half_from_variance"] = None
        shells.append(row)
    if not shells:
        raise FormatNotRecognised(
            f"{path.name}: the table '{chosen['title']}' at line "
            f"{chosen['title_line']} carries no parsable row "
            f"({unparsed} line(s) rejected). No value is read from it.")
    _assert_correlations(path, shells)
    shells.sort(key=lambda r: -r["d_mid"])

    summary = _aimless_summary(lines)
    limits = _aimless_limits(lines)
    return {
        "source": "scaling_log",
        "source_is_ours": False,
        "program": "aimless",
        "program_version": version,
        "file": str(path),
        "sha256_16": digest(path),
        "tables_titled_for_cc_half": [c["title"] for c in candidates],
        "tables_in_log": len(all_tables),
        "table_used": {"title": chosen["title"],
                       "title_line": chosen["title_line"],
                       "header_line": chosen["header_line"],
                       "columns": chosen["columns"]},
        "shells": shells,
        "rows_rejected": unparsed,
        "shell_edges": ("the program's own, equally spaced in 1/d**2 and "
                        "reported as midpoints, so they are not the shells "
                        "computed here and the two compare by d and not by "
                        "row"),
        "value_scale": "a correlation as printed, between -1 and 1",
        "overall": summary,
        "program_limit_estimates": limits,
        "what_the_limit_estimates_are": (
            "the program's own fit to its CC(1/2) curve, not the shell at "
            "which the printed table crosses the threshold"),
    }


def _aimless_summary(lines: list[str]) -> dict | None:
    """Overall, inner and outer shell CC(1/2) from the summary block."""
    for i, ln in enumerate(lines):
        if "half-set correlation CC(1/2)" not in ln:
            continue
        nums = re.findall(r"-?\d+\.\d+", ln)
        if len(nums) < 3:
            continue
        return {"overall": float(nums[0]), "inner_shell": float(nums[1]),
                "outer_shell": float(nums[2]), "line": i + 1}
    return None


def _aimless_limits(lines: list[str]) -> list[dict]:
    """Every `limit = N A` estimate, each with the scope it belongs to.

    Each estimate carries its scope, because the log prints one estimate for
    the data overall and one for each reciprocal-lattice direction, and the
    first match is the overall value only where the log prints it first.
    """
    out, scope = [], None
    for i, ln in enumerate(lines):
        if "Estimates of resolution limits" in ln:
            scope = ("overall" if ln.rstrip().endswith("overall")
                     else ln.strip())
            continue
        if ln.strip().startswith("Along"):
            scope = ln.strip()
            continue
        m = re.search(r"from\s+(.*?):\s*limit\s*=\s*([\d.]+)\s*A", ln)
        if m and scope is not None:
            out.append({"criterion": m.group(1).strip(),
                        "limit_a": float(m.group(2)),
                        "scope": scope, "line": i + 1})
    return out


def _parse_xds_correct(path: pathlib.Path, lines: list[str],
                       dataset: str | None) -> dict:
    """The CORRECT.LP resolution table.

    Columns are taken by character span, not by token index. The header's
    column names span several words ("NUMBER OF REFLECTIONS" heads three
    columns), so a token index does not map to a field, and the set of
    trailing anomalous columns differs with the processing. The field whose
    characters overlap the header word's characters is the field under it,
    and a row with no overlapping field is counted as rejected rather than
    read from a neighbouring column.

    The value is a percentage: XDS prints `99.8*`, meaning 0.998 with the
    star marking significance. It is divided by 100 and the result is
    asserted to lie between -1 and 1.
    """
    candidates = []
    for i, ln in enumerate(lines):
        if "CC(1/2)" not in ln or "RESOLUTION" not in ln:
            continue
        span_cc = _span(ln, "CC(1/2)")
        if span_cc is None:
            continue
        candidates.append({"header_line": i + 1, "header": ln,
                           "title": _xds_title(lines, i)})
    if not candidates:
        raise FormatNotRecognised(
            f"{path.name} looks like an XDS log but carries no header line "
            f"holding both RESOLUTION and CC(1/2). No value is read from it.")
    chosen = _choose(path, candidates, dataset, "title")

    header = chosen["header"]
    span_cc = _span(header, "CC(1/2)")
    span_res = _span(header, "RESOLUTION")
    span_uniq = _span(header, "UNIQUE")
    if span_uniq is None:
        for j in range(chosen["header_line"],
                       min(chosen["header_line"] + 3, len(lines))):
            span_uniq = span_uniq or _span(lines[j], "UNIQUE")
    shells, unparsed, total_row = [], 0, None
    for j in range(chosen["header_line"], len(lines)):
        raw = lines[j]
        if not raw.strip():
            if shells:
                break
            continue
        if "CC(1/2)" in raw or "RESOLUTION" in raw or "LIMIT" in raw:
            continue
        fields = [(m.group(0), m.start(), m.end())
                  for m in re.finditer(r"\S+", raw)]
        if not fields:
            continue
        cc = _field_at(fields, span_cc)
        if cc is None:
            unparsed += 1
            continue
        value = _xds_percent(path, cc, j + 1)
        row = {"cc_half": value, "line": j + 1}
        res = _field_at(fields, span_res) or fields[0][0]
        if res.lower().startswith("total"):
            row["scope"] = "total"
            total_row = row
            continue
        try:
            row["d_high"] = float(res)
        except ValueError:
            unparsed += 1
            continue
        if span_uniq is not None:
            u = _field_at(fields, span_uniq)
            try:
                row["n_unique"] = int(u) if u is not None else None
            except ValueError:
                row["n_unique"] = None
        shells.append(row)
    if not shells:
        raise FormatNotRecognised(
            f"{path.name}: the table at line {chosen['header_line']} carries "
            f"no parsable shell row ({unparsed} line(s) rejected). No value "
            f"is read from it.")
    _assert_correlations(path, shells)
    shells.sort(key=lambda r: -r["d_high"])
    # XDS prints each shell's high-resolution limit. The low edge of a shell
    # is the previous row's limit, stored as `d_low_derived`.
    for prev, row in zip([None] + shells[:-1], shells):
        row["d_low_derived"] = None if prev is None else prev["d_high"]
    return {
        "source": "scaling_log",
        "source_is_ours": False,
        "program": "xds_correct",
        "program_version": _xds_version(lines),
        "file": str(path),
        "sha256_16": digest(path),
        "tables_titled_for_cc_half": [c["title"] for c in candidates],
        "tables_in_log": len(candidates),
        "table_used": {"title": chosen["title"],
                       "header_line": chosen["header_line"]},
        "shells": shells,
        "rows_rejected": unparsed,
        "shell_edges": ("the program's own. Each row states its HIGH "
                        "resolution limit; the low edge is derived from the "
                        "row above and is labelled derived"),
        "value_scale": ("printed as a percentage with a trailing * on "
                        "significant rows, divided by 100 here"),
        "overall": (None if total_row is None
                    else {"overall": total_row["cc_half"],
                          "line": total_row["line"]}),
        "program_limit_estimates": [],
        "what_the_limit_estimates_are": (
            "CORRECT.LP prints no resolution-limit estimate of this kind, so "
            "the list is empty rather than absent"),
    }


def _xds_title(lines: list[str], header_index: int) -> str:
    """The nearest heading above an XDS table, so two tables in one file can
    be told apart by something other than their position."""
    for j in range(header_index - 1, max(header_index - 12, -1), -1):
        text = lines[j].strip()
        if text and not set(text) <= set("-=* "):
            return text
    return f"table at line {header_index + 1}"


def _xds_version(lines: list[str]) -> str | None:
    for ln in lines[:40]:
        m = re.search(r"VERSION\s+([A-Za-z0-9 ,]+?)\s*(?:BUILT|\)|$)", ln)
        if m:
            return m.group(1).strip()
    return None


def _span(line: str, word: str) -> tuple[int, int] | None:
    i = line.find(word)
    return None if i < 0 else (i, i + len(word))


def _field_at(fields, span) -> str | None:
    """The field whose characters overlap a header word's characters."""
    if span is None:
        return None
    lo, hi = span
    best, best_overlap = None, 0
    for text, a, b in fields:
        overlap = min(hi, b) - max(lo, a)
        if overlap > best_overlap:
            best, best_overlap = text, overlap
    return best


def _xds_percent(path: pathlib.Path, token: str, line: int) -> float:
    try:
        return float(token.rstrip("*")) / 100.0
    except ValueError as exc:
        raise FormatNotRecognised(
            f"{path.name} line {line}: {token!r} is not a CC(1/2) "
            f"percentage") from exc


def _assert_correlations(path: pathlib.Path, shells: list[dict]) -> None:
    """A correlation outside -1 to 1 is not a correlation.

    This is the definitional check on the scale: a percentage read as a
    fraction, or a column read from the wrong position, lands outside the
    range and raises here instead of entering a record.
    """
    bad = [r for r in shells if not -1.0 <= r["cc_half"] <= 1.0]
    if bad:
        raise FormatNotRecognised(
            f"{path.name}: {len(bad)} of {len(shells)} parsed value(s) lie "
            f"outside -1 to 1 (first at line {bad[0]['line']}, value "
            f"{bad[0]['cc_half']}), so the column read is not a correlation")


def _choose(path: pathlib.Path, candidates: list[dict], dataset: str | None,
            key: str) -> dict:
    if dataset is not None:
        hit = [c for c in candidates if dataset in (c.get(key) or "")]
        if len(hit) == 1:
            return hit[0]
        raise FormatNotRecognised(
            f"{path.name}: {dataset!r} matches {len(hit)} of "
            f"{len(candidates)} table(s) {[c.get(key) for c in candidates]}")
    if len(candidates) == 1:
        return candidates[0]
    raise FormatNotRecognised(
        f"{path.name} carries {len(candidates)} CC-half tables "
        f"{[c.get(key) for c in candidates]}. Which one the value comes from "
        f"would otherwise depend on the order the program wrote them in, so "
        f"one must be named.")


# ------------------------------------------------------------- the comparison

def _series(shells: list[dict]) -> list[tuple[float, float]]:
    """(d, CC-half) for the rows carrying a value, highest d first.

    The d of a row is read from whichever of the three keys the source uses:
    a computed shell states its edges, an AIMLESS row a midpoint and an XDS
    row its high limit. A row carrying none is skipped.
    """
    out = []
    for r in shells:
        if r.get("cc_half") is None:
            continue
        d = r.get("d_edge_high", r.get("d_mid", r.get("d_high")))
        if d is None:
            continue
        out.append((float(d), float(r["cc_half"])))
    return sorted(out, key=lambda p: -p[0])


def crossing(shells: list[dict], floor: float = _CC_HALF_FLOOR):
    """The tightest d interval a series crosses `floor` within, or None.

    Returns `(d_of_the_highest_resolution_value_above, d_of_the_lowest_
    resolution_value_below)` in Angstroms. Taken as a bracket rather than as
    the first sign change because a real series is not always monotonic: a
    shell above the floor can sit outside the bracket, and the bracket then
    states the interval the crossing is located to.

    ON NOTHING: a series entirely above the floor and a series entirely
    below it both return None. Neither locates a crossing, and None is
    reported as not located rather than as a value at the end of the table.
    """
    series = _series(shells)
    above = [d for d, c in series if c >= floor]
    below = [d for d, c in series if c < floor]
    if not above or not below:
        return None
    return (min(above), max(below))


def compare_cc_half(computed: dict, other: dict, *, label: str) -> dict:
    """Two sources of CC-half, compared on the decision the value feeds.

    The two have different shells: the computation uses edges equally spaced
    in 1/d**3 and a program uses its own, so rows do not correspond and a row
    is matched only where the other source's d falls inside a computed
    shell's range. Rows that match nothing are counted and listed, because
    an agreement measured over a subset is not an agreement over the table.

    The verdict is on the crossing, not on the per-shell values. Two tables
    computed from differently scaled data with different outlier rejection
    differ shell by shell for reasons that are not about the data, so a
    verdict on those differences would report a disagreement for nearly
    every real pair and carry no information. Where the two place the
    crossing of the working floor in overlapping intervals they agree about
    the quantity the value is used for. The largest per-shell difference is
    reported beside it as a number, with the seed spread, and is not a
    verdict.

    ON NOTHING: with no row matched this returns `matched` 0 and `state`
    UNDECIDED, and makes no claim in either direction.
    """
    rows = {r["shell"]: r for r in computed["shells"]
            if r["cc_half"] is not None}
    pairs, unmatched = [], []
    for o in other.get("shells", []):
        d = o.get("d_mid")
        if d is None:
            d = o.get("d_high")
        if d is None:
            unmatched.append({"row": o, "why": "the row states no d value"})
            continue
        hit = None
        for r in rows.values():
            if r["d_edge_high"] <= d <= r["d_edge_low"]:
                hit = r
                break
        if hit is None:
            unmatched.append({"d": d, "cc_half": o["cc_half"],
                              "why": "no computed shell carrying a value "
                                     "spans this d"})
            continue
        pairs.append({
            "d": d,
            "computed": hit["cc_half"],
            "computed_shell": hit["shell"],
            "computed_spread": hit["cc_half_spread"],
            "other": o["cc_half"],
            "difference": round(o["cc_half"] - hit["cc_half"], 4),
        })
    result = {
        "against": label,
        "other_source": other.get("source"),
        "matched": len(pairs),
        "rows_offered": len(other.get("shells", [])),
        "unmatched": unmatched,
        "unmatched_count": len(unmatched),
        "pairs": pairs,
    }
    if not pairs:
        result["state"] = _UNDECIDED
        result["text"] = (
            f"none of {len(other.get('shells', []))} row(s) from {label} "
            f"falls inside a computed shell that carries a value, so the two "
            f"are not compared. Nothing is established either way.")
        return result
    worst = max(pairs, key=lambda p: abs(p["difference"]))
    spread = worst["computed_spread"] or 0.0
    result["largest_difference"] = worst
    floor = computed.get("floor", _CC_HALF_FLOOR)
    mine = crossing(computed["shells"], floor)
    theirs = crossing(other.get("shells", []), floor)
    result["crossing_computed"] = mine
    result["crossing_other"] = theirs
    result["floor"] = floor
    shells_differ = (
        f"The largest per-shell difference is "
        f"{worst['difference']:+.4f} at {worst['d']:.2f} A over "
        f"{len(pairs)} matched shell(s), against a seed spread of "
        f"{spread:.4f} there. Shell-by-shell agreement is not expected: the "
        f"scaling, the outlier rejection and the shell edges all differ. "
        f"{len(unmatched)} row(s) matched no computed shell.")
    if mine is None or theirs is None:
        missing = [n for n, v in (("computed", mine), (label, theirs))
                   if v is None]
        result["state"] = "CROSSING NOT LOCATED BY BOTH"
        result["text"] = (
            f"{' and '.join(missing)} does not cross {floor} inside the "
            f"shells it reports, so the two cannot be compared on where the "
            f"crossing lies. " + shells_differ)
        return result
    overlap = mine[0] >= theirs[1] and theirs[0] >= mine[1]
    if overlap:
        result["state"] = "AGREE ON THE CROSSING"
        result["text"] = (
            f"both place the {floor} crossing in overlapping intervals, "
            f"{mine[0]:.2f}-{mine[1]:.2f} A computed and "
            f"{theirs[0]:.2f}-{theirs[1]:.2f} A from {label}, so they agree "
            f"about the quantity the value is used for. " + shells_differ)
    else:
        result["state"] = "DIFFER ON THE CROSSING"
        result["text"] = (
            f"the {floor} crossing lies at {mine[0]:.2f}-{mine[1]:.2f} A "
            f"computed and at {theirs[0]:.2f}-{theirs[1]:.2f} A from "
            f"{label}, which do not overlap. Neither is adopted over the "
            f"other. " + shells_differ)
    return result


# ------------------------------------------------------------------- the API

def cc_half_from_friedel(mtz_path, *, shells: int = 20,
                        min_n: int = 20) -> dict:
    """A half-set correlation from I(+) and I(-) of a merged file.

    CC-half is the correlation between two random halves of the unmerged
    observations, so a merged file alone does not give it. `I(+)` and
    `I(-)` are each merged from their own observations, and are two
    independent measurements of the same quantity where the anomalous
    signal is negligible. Their correlation is the data-quality figure a
    merged file with anomalous pairs can still provide.

    The figure is not a CC-half and not a bound on one. A random split
    averages over every source of error. This split is by Friedel mate,
    one specific partition, and the mechanisms acting on it differ in
    direction: a real anomalous difference depresses the correlation,
    while error correlated between mates, unequal multiplicity and the
    partition itself can raise it. On constructed observations where
    error is correlated between mates it reads `0.9998` while 50 random
    two-versus-two splits of the same underlying data give `0.167` to
    `0.214`, so it can exceed a random-halves CC-half. The frequency of
    this on real data is not measured, and the figure carries no
    estimate of its own reliability.

    It is therefore reported as a Friedel-mate intensity correlation and
    is not passed to the CC-half threshold or the CC* conversion, both
    of which are calibrated on a random-halves quantity.

    The anomalous difference is measured in the same shells as
    `mean |dI| / sigma(dI)`. For two measurements differing only by
    Gaussian error that statistic is `sqrt(2/pi) = 0.798`, not 1.0, and
    a shell is flagged as anomalous above 1.5 times that value. The
    flag is reported with the shell's correlation.

    Returns `state` `NOT MEASURED`, which is not a pass, when gemmi
    cannot be imported, the file cannot be read, the four columns are
    absent, fewer than `min_n` reflections carry both mates as two
    distinct measurements, or no shell can be correlated.
    """
    import math

    try:
        import gemmi
    except Exception as exc:                                  # noqa: BLE001
        return {"state": "NOT MEASURED",
                "why": "gemmi is unavailable: %s" % exc}
    try:
        m = gemmi.read_mtz_file(str(mtz_path))
    except Exception as exc:                                  # noqa: BLE001
        return {"state": "NOT MEASURED",
                "why": "the reflection file could not be read: %s" % exc}

    want = ("I(+)", "SIGI(+)", "I(-)", "SIGI(-)")
    have = {c.label for c in m.columns}
    if not set(want) <= have:
        return {"state": "NOT MEASURED",
                "why": ("the file carries no anomalous pairs (%s), so a "
                        "half-set cannot be formed from it"
                        % ", ".join(sorted(set(want) - have)))}

    d = m.make_d_array()
    ip = m.column_with_label("I(+)").array
    sp = m.column_with_label("SIGI(+)").array
    im = m.column_with_label("I(-)").array
    sm = m.column_with_label("SIGI(-)").array

    # A row whose two mates are identical in both value and sigma is one
    # merged value written twice, not two measurements, and would enter
    # the Pearson sum as a point on the identity line, so it is excluded.
    # The number excluded is reported when too few distinct pairs remain.
    # This arises at centric reflections, where I(+) and
    # I(-) are symmetry-equivalent and a merging program writes one
    # merged mean into both columns. Over the 15 entries of
    # `bench/cohort_files` whose structure factors convert to a file
    # carrying all four anomalous columns, 39914 of 44133 centric rows
    # are exact ties in both value and sigma, against 117 of 476370
    # acentric rows. Including them raises the outermost shell's
    # correlation on 11 of the 12 entries carrying centrics, by up to
    # 0.1551 (`7LUO`, 0.4568 against 0.3017).
    #
    # The test is on identity rather than on centricity, because one
    # entry (`5AOI`) carries 3002 centric rows with distinct values and
    # sigmas. Those are two independent means: excluding them by
    # symmetry moves that entry's outermost shell from 0.8683 to 0.8738.
    rows, n_one_value = [], 0
    for x, a, b, c, e in zip(d, ip, im, sp, sm):
        if any(v != v for v in (a, b, c, e)) or not (c > 0 and e > 0):
            continue
        if a == b and c == e:
            n_one_value += 1
            continue
        rows.append((float(x), float(a), float(b), float(c), float(e)))
    if len(rows) < min_n:
        return {"state": "NOT MEASURED",
                "why": ("only %d reflection(s) carry both Friedel mates "
                        "as two distinct measurements with positive "
                        "sigmas; a further %d row(s) carry one merged "
                        "value written into both columns"
                        % (len(rows), n_one_value))}

    rows.sort(key=lambda r: -r[0])
    per = max(min_n, len(rows) // max(1, shells))

    def _pearson(xs, ys):
        n = len(xs)
        if n < 3:
            return None
        mx, my = sum(xs) / n, sum(ys) / n
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        sxx = sum((x - mx) ** 2 for x in xs)
        syy = sum((y - my) ** 2 for y in ys)
        if sxx <= 0 or syy <= 0:
            return None
        return sxy / math.sqrt(sxx * syy)

    #: For two measurements differing only by Gaussian error,
    #: E|x|/sigma is sqrt(2/pi). A shell above 1.5 times this is flagged
    #: as carrying an anomalous difference, which depresses the
    #: correlation.
    noise = math.sqrt(2.0 / math.pi)
    out_shells, allx, ally = [], [], []
    for i in range(0, len(rows), per):
        chunk = rows[i:i + per]
        if len(chunk) < min_n:
            continue
        xs = [c[1] for c in chunk]
        ys = [c[2] for c in chunk]
        cc = _pearson(xs, ys)
        if cc is None:
            continue
        ratio = sum(abs(c[1] - c[2]) / math.sqrt(c[3] ** 2 + c[4] ** 2)
                    for c in chunk) / len(chunk)
        allx += xs
        ally += ys
        out_shells.append({
            "d_high": round(chunk[-1][0], 3),
            "d_low": round(chunk[0][0], 3),
            "n": len(chunk),
            "cc_half": round(cc, 4),
            "anomalous_dI_over_sigma": round(ratio, 3),
            "anomalous_above_noise": bool(ratio > noise * 1.5),
        })
    if not out_shells:
        return {"state": "NOT MEASURED",
                "why": "no shell held enough reflections to correlate"}

    overall = _pearson(allx, ally)
    flagged = [sh for sh in out_shells if sh["anomalous_above_noise"]]
    return {
        "state": "MEASURED",
        "source": "computed_from_friedel_mates",
        "source_is_ours": True,
        "overall_cc_half": round(overall, 4) if overall is not None else None,
        "shells": out_shells,
        "noise_expectation_dI_over_sigma": round(noise, 3),
        "n_shells_with_anomalous_signal": len(flagged),
        # Not a bound in either direction: see the docstring.
        "is_lower_bound": False,
        "bound_retracted": (
            "on constructed observations with error correlated "
            "between mates this reads 0.9998 where 50 random "
            "half splits of the same data give 0.167 to 0.214, "
            "so it can exceed a random-halves CC-half and is "
            "not a bound on one"),
        "what_this_is": (
            "a Friedel-mate intensity correlation between I(+) and "
            "I(-) of a merged file. **It is NOT a CC-half and NOT a "
            "bound on one in either direction.** The split is by "
            "Friedel mate rather than at random, and the mechanisms "
            "acting on it do not share a direction: a real anomalous "
            "difference depresses it, while error correlated between "
            "mates, unequal multiplicity and the partition itself can "
            "raise it. %d of %d shell(s) carry an anomalous difference "
            "above the %.3f expected from error alone, and in those "
            "the figure is depressed by signal rather than by data "
            "quality."
            % (len(flagged), len(out_shells), noise)),
    }


#: The sources of CC-half, in the order they are preferred. Rank 1 is read by
#: `data.resolution_supported` and is passed in rather than re-read here.
PREFERENCE = (
    (1, "model_table",
     "_reflns_shell.pdbx_CC_half in the coordinate file, which is the value "
     "the depositor will deposit"),
    (2, "scaling_log",
     "the per-shell table the scaling program printed, which is the value "
     "the processing used"),
    (3, "computed_from_unmerged",
     "a split-half correlation computed here from the unmerged "
     "observations, which is this machine's estimate and carries its seeds"),
    (4, "computed_from_friedel_mates",
     "a Friedel-mate intensity correlation computed here between I(+) "
     "and I(-) of a MERGED file. It is NOT a CC-half and NOT a bound "
     "on one, it does not enter the resolution decision, and it is "
     "reported only because it is the single data-quality figure "
     "available when no unmerged data and no stated value were "
     "supplied"),
)


def unmerged_evidence(observations=None, *, scaling_log=None,
                      log_dataset: str | None = None,
                      stated_shells: list[dict] | None = None,
                      shells: int = _SIGNAL_SHELLS,
                      seeds: tuple[int, ...] = DEFAULT_SEEDS,
                      max_observations: int | None = None) -> dict:
    """CC-half from the best source supplied, and the annotation a header has.

    `observations` is an `XDS_ASCII.HKL` or an unmerged mmCIF; `scaling_log`
    is an AIMLESS log or an XDS `CORRECT.LP`; `stated_shells` is the per-shell
    table already read from the model by
    `depverdict.checks.data._cc_half_shells`, passed in rather than re-read so
    there is one reader for it. All three are optional and the record says
    which were supplied, which was used, and what each of the others gave.

    The stated table outranks a log and a log outranks a computation here.
    Where the observations give a computed value and a higher-ranked source
    is used, the computed value is compared with the source used and a
    disagreement is reported rather than resolved: a computed value does not
    replace a stated one. A stated table and a log are not compared with
    each other.

    ON NOTHING: with no source supplied, or with every source refusing, the
    record's `state` is UNDECIDED and `cc_half.source` is None, each refusal
    named with its reason. That is not a pass and no shell table is returned.
    """
    record = {
        "generator": "depverdict.data.unmerged.unmerged_evidence",
        "inputs": [],
        "refusals": [],
        "preference": [{"rank": r, "source": s, "what_it_is": w,
                        "state": "not supplied"} for r, s, w in PREFERENCE],
        "cc_half": {"source": None, "shells": []},
        "sources": {},
        "annotations": None,
        "comparisons": [],
        "readings": [],
        "state": _UNDECIDED,
        "what_this_does_not_establish": [
            "that a value computed here equals the processing program's: the "
            "halves are a random partition, the intensities are taken as the "
            "file states them, no outlier rejection is applied and the "
            "scaling is not the program's",
            "anything about anisotropy, the shells here being isotropic",
            "that the resolution limit is right. CC-half bears on it; "
            "paired refinement settles a particular case",
        ],
    }

    def mark(source: str, state: str, detail: str = "") -> None:
        for row in record["preference"]:
            if row["source"] == source:
                row["state"] = state
                if detail:
                    row["detail"] = detail

    results: dict[str, dict] = {}

    if stated_shells:
        stated = {"source": "model_table", "source_is_ours": False,
                  "shells": [dict(r) for r in stated_shells]}
        results["model_table"] = stated
        mark("model_table", "available",
             f"{len(stated_shells)} shell(s) stated in the model")
    elif stated_shells is not None:
        mark("model_table", "supplied and empty",
             "the model states a _reflns_shell category carrying no CC-half "
             "value")

    if scaling_log is not None:
        path = pathlib.Path(scaling_log)
        record["inputs"].append({"role": "scaling_log", "path": str(path),
                                 "sha256_16": digest(path),
                                 "bytes": path.stat().st_size})
        try:
            results["scaling_log"] = parse_scaling_log(
                path, dataset=log_dataset)
            mark("scaling_log", "available",
                 f"{len(results['scaling_log']['shells'])} shell(s) read "
                 f"from {results['scaling_log']['program']}")
        except UnmergedError as exc:
            record["refusals"].append({"role": "scaling_log",
                                       "path": str(path), "why": str(exc)})
            mark("scaling_log", "refused", str(exc))

    if observations is not None:
        path = pathlib.Path(observations)
        record["inputs"].append({"role": "observations", "path": str(path),
                                 "sha256_16": digest(path),
                                 "bytes": path.stat().st_size})
        try:
            u = read_unmerged(path, max_observations=max_observations)
            record["annotations"] = header_annotations(u)
            record["read"] = u.read
            try:
                results["computed_from_unmerged"] = computed_cc_half(
                    u, shells=shells, seeds=seeds)
                mark("computed_from_unmerged", "available",
                     f"{len(seeds)} seed(s) over "
                     f"{results['computed_from_unmerged']['unique_with_two_observations']}"
                     f" unique reflection(s) with two or more observations")
            except UnmergedError as exc:
                record["refusals"].append({"role": "cc_half_from_"
                                           "observations",
                                           "path": str(path),
                                           "why": str(exc)})
                mark("computed_from_unmerged", "refused", str(exc))
        except UnmergedError as exc:
            record["refusals"].append({"role": "observations",
                                       "path": str(path), "why": str(exc)})
            mark("computed_from_unmerged", "refused", str(exc))

    used = next((s for _, s, _ in PREFERENCE if s in results), None)
    if used is None:
        record["cc_half"] = {
            "source": None,
            "shells": [],
            "why": ("no source answered. " + ("; ".join(
                r["why"] for r in record["refusals"]) if record["refusals"]
                else "none was supplied: pass a scaling log, the unmerged "
                     "observations, or the model's own _reflns_shell "
                     "table")),
        }
        return record

    record["sources"] = {name: res for name, res in results.items()}
    record["cc_half"] = dict(results[used])
    record["cc_half"]["source"] = used
    for row in record["preference"]:
        if row["source"] == used:
            row["state"] = "used"
    record["state"] = "MEASURED"

    if used == "computed_from_unmerged":
        record["readings"] = readings(results[used])
        for other in ("model_table", "scaling_log"):
            if other in results:
                record["comparisons"].append(
                    compare_cc_half(results[used], results[other],
                                    label=other))
    elif "computed_from_unmerged" in results:
        record["readings"] = readings(results["computed_from_unmerged"])
        record["comparisons"].append(
            compare_cc_half(results["computed_from_unmerged"],
                            results[used], label=used))
    return record


# ------------------------------------------------------------------ printing

def render(record: dict) -> str:
    """The record as text, for a terminal.

    Prints the source used and the sources not used, every count with its
    denominator, and the shells that carry no value with the reason. The
    record's `what_this_does_not_establish` statements are printed on every
    run.
    """
    out: list[str] = []
    cc = record.get("cc_half", {})
    out.append(f"CC-half source: {cc.get('source') or 'NONE'}"
               + ("" if cc.get("source") else f"  [{record['state']}]"))
    if not cc.get("source"):
        out.append(f"  {cc.get('why', '')}")
    for row in record.get("preference", []):
        detail = f"  {row.get('detail', '')}" if row.get("detail") else ""
        out.append(f"  {row['rank']}. {row['source']:26s} "
                   f"{row['state']}{detail}")
    for r in record.get("refusals", []):
        out.append(f"  REFUSED {r['role']}: {r['why']}")

    for name, res in (record.get("sources") or {}).items():
        if name != cc.get("source"):
            out.append("")
            out.append(f"  ALSO READ: {name}")
            out.extend(_render_shells(res))

    shells = cc.get("shells") or []
    if shells:
        out.append("")
        out.extend(_render_shells(cc))
    return "\n".join(out + _render_tail(record))


def _render_shells(cc: dict) -> list[str]:
    """One source's shell table."""
    out: list[str] = []
    shells = cc.get("shells") or []
    if shells:
        if cc.get("source") == "computed_from_unmerged":
            out.append(f"  computed, seeds {cc['seeds']}, merge key: "
                       f"{cc['merge_key']}")
            out.append(f"  {cc['observations_used']} observation(s) of "
                       f"{cc['observations_in_file']} in the file over "
                       f"{cc['unique_reflections']} unique reflection(s), "
                       f"{cc['unique_with_two_observations']} with two or "
                       f"more; mean multiplicity "
                       f"{cc['mean_multiplicity']}")
            named = ", ".join(
                f"{v} {k.replace('skipped_', '').replace('_', ' ')}"
                for k, v in cc.get("skipped", {}).items())
            out.append(f"  skipped: {named or 'no count reported'}")
            if cc.get("systematically_absent_unique_excluded"):
                out.append(f"  {cc['systematically_absent_unique_excluded']} "
                           f"systematically absent unique reflection(s) "
                           f"excluded")
            out.append(f"  {'shell':>5} {'range (A)':>16} {'n':>8} "
                       f"{'CC-half':>9} {'spread':>8} {'Spearman':>9}")
            for r in shells:
                v = "-" if r["cc_half"] is None else f"{r['cc_half']:.4f}"
                sp = ("-" if r["cc_half_spread"] is None
                      else f"{r['cc_half_spread']:.4f}")
                sm = "-" if r["spearman"] is None else f"{r['spearman']:.4f}"
                out.append(f"  {r['shell']:>5} {r['d_edge_low']:>7.2f}-"
                           f"{r['d_edge_high']:<8.2f} "
                           f"{r['n_unique_with_two_observations']:>8} "
                           f"{v:>9} {sp:>8} {sm:>9}")
                if r.get("why_no_value"):
                    out.append(f"        no value: {r['why_no_value']}")
        else:
            out.append(f"  read from {cc.get('program', cc.get('source'))}"
                       + (f" version {cc['program_version']}"
                          if cc.get("program_version") else ""))
            if cc.get("table_used"):
                out.append(f"  table: {cc['table_used'].get('title')}")
            out.append(f"  {'range (A)':>12} {'CC-half':>9} {'line':>7}")
            for r in shells:
                d = r.get("d_mid", r.get("d_high"))
                out.append(f"  {d:>12.2f} {r['cc_half']:>9.4f} "
                           f"{r['line']:>7}")
            if cc.get("overall"):
                ov = cc["overall"]
                out.append("  " + ", ".join(
                    f"{k} {v}" for k, v in ov.items()))
            for lim in cc.get("program_limit_estimates", []):
                out.append(f"  limit {lim['limit_a']:.2f} A from "
                           f"{lim['criterion']}  [{lim['scope']}]")
    return out


def _render_tail(record: dict) -> list[str]:
    """The readings, the comparisons, the annotation and the limits."""
    out: list[str] = []
    for r in record.get("readings", []):
        out.append("")
        out.append(f"  {r['topic'].upper()}: {r['state']}")
        out.append(f"    {r['text']}")
        for inv in r.get("inversions", []):
            out.append(f"    shells {inv['shells'][0]}->{inv['shells'][1]} "
                       f"({inv['d_range'][0]:.2f}-{inv['d_range'][1]:.2f} A) "
                       f"rise {inv['delta']:+.4f}")
            for c in inv["diagnostics"]:
                out.append(f"      - {c}")

    for c in record.get("comparisons", []):
        out.append("")
        out.append(f"  AGAINST {c['against'].upper()}: {c['state']}")
        out.append(f"    {c['text']}")

    ann = record.get("annotations")
    if ann:
        out.append("")
        out.append(f"  data-collection annotation from "
                   f"{pathlib.Path(ann['source_file']).name}: "
                   f"{ann['items_present']} of {ann['items_in_table']} item(s) "
                   f"present, out of {ann['header_keys_total']} header key(s) "
                   f"({ann['header_keys_not_in_this_table_count']} key(s) not "
                   f"in this table)")
        for item in ann["items"]:
            state = item["value"] if item["present"] else "ABSENT"
            where = f"line {item['line']}" if item["present"] else ""
            out.append(f"    {item['key']:32s} {state}  {where}")
            out.append(f"      -> {item['mmcif_item'] or 'no mmCIF item'}"
                       f"   {item['note']}")
        t = ann["collection_temperature"]
        out.append(f"    COLLECTION TEMPERATURE: "
                   f"{'stated' if t['stated'] else 'ABSENT'}")
        out.append(f"      {t['reading']}")

    out.append("")
    out.append("  WHAT THIS DOES NOT ESTABLISH")
    for line in record["what_this_does_not_establish"]:
        out.append(f"    - {line}")
    return out
