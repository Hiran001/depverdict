# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Is this map current for this model?

A density condition decides whether a coordinate operation is applied, so
the map it samples has to be a map of the file being corrected. A map file
does not say which coordinates produced it, and sampling a stale map
returns a value for every atom and no error.

The state key `maps.matches_model` of `depverdict.orchestrate` is defined as
"the map's cell and space group match the model's", and that is what it
tests: the coefficients load and `Maps.assert_matches_model` compares the
cell and the space group name. It does not read the coordinates, so it is
`true` for a map any number of refinement rounds out of date, for example
a map computed from the previous round's coordinates with `16` heavy atoms
differing by up to `0.3137` A. This module compares the coordinates.

What is compared. Two sets of coordinates: the model under assessment, and
a model identified as the one the map's Fc was computed from. Heavy atoms
only, keyed by chain, sequence number, insertion code, residue name, atom
name and alternate-conformation label, matched by name and never by
position in the file.

What a result establishes. A disagreement is decisive: if the two
coordinate sets differ, the coefficients were computed from a conformation
that is not the one under assessment, and a density value sampled from
them describes a different position. Agreement is the weaker statement
that nothing here distinguishes them.

Scope:

  1. **A map file does not carry the coordinates it was computed from.**
     The link between a map and the model named here is an inference from
     where the file sits or from a refinement record beside it, not a
     fact read out of the map. Every route is named in the record with
     what it rests on, including a route that rests on a filename.

  2. **Agreement between the model under assessment and the identified
     map model does not prove the map was computed from either.** If the
     identification is wrong, the comparison is of two files unrelated to
     the coefficients. Only a refinement record that names both outputs
     of one run makes the pairing a record rather than an inference.

  3. **The map is not sampled.** Whether the coefficients can be read is
     the question `depverdict.diagnose.density.Maps` answers, and it
     refuses for reasons this module does not test, among them a label
     occurring twice. A file reported current here may still be unusable.

  4. **B factors, occupancies and the bulk-solvent model are not
     compared.** Two models with identical coordinates and different B
     factors give different Fc and are reported as current. The
     comparison is of conformation.

The map's own Fc columns are not used. A REFMAC MTZ usually carries
`FC`/`PHIC` and `FC_ALL`/`PHIC_ALL`, and recomputing Fc from the model
under assessment and correlating against them would need no sibling
model. That test is not sensitive enough for this question: a difference
of `16` atoms of `1899` moving a median `0.14` A changes Fc by far less
than the mismatch between a locally recomputed bulk-solvent and scaling
model and REFMAC's own, so it would report CURRENT for a stale map.

Usage:

    from depverdict.diagnose.currency import map_currency
    rec = map_currency(model="round7.cif", maps="round6/refined.mtz")
    rec["current"]["status"]   # "MEASURED" or "NOT MEASURED"
    rec["current"]["value"]    # True, False, or None. Never absent.
    rec["verdict"]             # one derived sentence

or from a shell, for a caller that cannot import Python. The exit status
is 0 where the map is current, 1 where it is not, 3 where currency was not
measured and 2 on a usage error:

    python -m depverdict.diagnose.currency MODEL MAPS [MAP_MODEL]

Every measurement in the returned record is

    {"status": "MEASURED",     "value": ..., "measured_by": ...}
    {"status": "NOT MEASURED", "value": None, "reason": ...,
     "what_would_supply_it": ...}

and nothing else, which is the shape `depverdict.orchestrate.state` uses, so
that a reader of one can read the other. No value is bare, and
`not_measured` at the top lists by path every measurement that could not
be made.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import statistics

import gemmi

from ..safety import ReadOnlyGuard
from ..orchestrate.state import (NOT_MEASURED, measured, not_measured,
                                 not_measured_index)

__all__ = ["map_currency", "SAME_POSITION_A", "CELL_TOLERANCE_FRACTION",
           "CELL_ANGLE_TOLERANCE_DEG", "MAP_MODEL_ROUTES",
           "map_coefficient_pairs"]

# ------------------------------------------------------------- the bars
# Every threshold applied here is named, carries where it came from, and is
# printed in the record it produces. None of them is a published standard.

#: Two coordinates agreeing to better than this are the same atom unmoved.
#: A chosen value, not one derived from a measurement. Both `0.001` and
#: `0.0005` A are in use for this comparison and neither is shown to
#: change a verdict: on a measured stale pair every threshold from `0` to
#: `0.005` A returns the same `16` atoms, because the smallest real
#: displacement there is `0.061` A and a current pair differs by exactly
#: zero. The record reports the count at every threshold in
#: `REPORTED_THRESHOLDS_A`, so that a reader can see whether a verdict
#: sits near its bar.
SAME_POSITION_A = 0.001

#: An atom this close to one of its own symmetry images sits near a
#: special position, in Angstrom.
SPECIAL_POSITION_NEAR_A = 0.8

#: How close a displaced atom must lie to the special position to count as
#: projected onto it, in Angstrom: within this of the centroid of its
#: position and its images within `SPECIAL_POSITION_NEAR_A`, and within
#: this of its own nearest image.
SPECIAL_POSITION_ON_A = 0.002

#: A refinement program writes an atom that starts near a special position
#: exactly onto it, even at zero cycles: on nine refined models every
#: atom that differed between a model and the coordinates beside its own
#: zero-cycle map (waters and zinc ions, 1 to 7 per entry, shifts of 0.0010
#: to 0.0991 A, on two-fold and three-fold axes) met all three conditions.
#: Such a displacement is a projection the program applies, not a change of
#: conformation, so it does not make the map stale. Each atom accepted this
#: way is named in the record. An atom at a general position that moves is
#: still a difference, however small.
SPECIAL_POSITION_RULE = (
    "a displaced atom is the same atom where (1) in the model it lies within "
    "%.1f A of one of its own symmetry images, (2) in the map's model it "
    "lies within %.3f A of its own nearest image, and (3) in the map's model "
    "it lies within %.3f A of the centroid of its model position and its "
    "images within %.1f A, which is the special position it is nearest"
    % (SPECIAL_POSITION_NEAR_A, SPECIAL_POSITION_ON_A,
       SPECIAL_POSITION_ON_A, SPECIAL_POSITION_NEAR_A))


def _orbit_centroid(st, pos):
    """The centroid of `pos` and its symmetry images within
    `SPECIAL_POSITION_NEAR_A`, and how many points that is."""
    sg = st.find_spacegroup()
    if sg is None:
        return None, 0
    f0 = st.cell.fractionalize(pos)
    pts = []
    for op in sg.operations():
        f = gemmi.Fractional(*op.apply_to_xyz([f0.x, f0.y, f0.z]))
        best = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    g = gemmi.Fractional(f.x - round(f.x - f0.x) + dx,
                                         f.y - round(f.y - f0.y) + dy,
                                         f.z - round(f.z - f0.z) + dz)
                    q = st.cell.orthogonalize(g)
                    d = q.dist(pos)
                    if best is None or d < best[0]:
                        best = (d, q)
        if best[0] <= SPECIAL_POSITION_NEAR_A:
            pts.append(best[1])
    n = len(pts)
    if n == 0:
        return None, 0
    return gemmi.Position(sum(q.x for q in pts) / n,
                          sum(q.y for q in pts) / n,
                          sum(q.z for q in pts) / n), n


def projected_onto_a_special_position(st, model_xyz, map_xyz) -> dict:
    """Whether the move from `model_xyz` to `map_xyz` only puts the atom on
    the special position it sits near (`SPECIAL_POSITION_RULE`)."""
    a = gemmi.Position(*model_xyz)
    b = gemmi.Position(*map_xyz)
    img_before = st.cell.find_nearest_image(a, a, gemmi.Asu.Different).dist()
    img_after = st.cell.find_nearest_image(b, b, gemmi.Asu.Different).dist()
    cen, n = _orbit_centroid(st, a)
    to_centroid = cen.dist(b) if cen is not None else None
    ok = bool(img_before <= SPECIAL_POSITION_NEAR_A
              and img_after <= SPECIAL_POSITION_ON_A
              and to_centroid is not None
              and to_centroid <= SPECIAL_POSITION_ON_A
              and n >= 2)
    return {"projected": ok,
            "image_distance_before_A": round(img_before, 4),
            "image_distance_after_A": round(img_after, 4),
            "to_the_special_position_A": (round(to_centroid, 4)
                                          if to_centroid is not None
                                          else None),
            "points_in_the_orbit": n}


#: Thresholds the record also reports the count at, so the verdict's
#: sensitivity to its own bar is visible beside it.
REPORTED_THRESHOLDS_A = (0.0, 0.0005, 0.001, 0.005, 0.05)

#: Fractional tolerance on each cell edge, and absolute tolerance on each
#: cell angle. Mirrored from `depverdict.diagnose.density.Maps
#: .assert_matches_model`, whose defaults are `tol=0.02` and one degree,
#: so that a map this module calls a map of this crystal is one that
#: function would also accept. `tests/test_currency.py` asserts that the
#: two agree on a real pair.
CELL_TOLERANCE_FRACTION = 0.02
CELL_ANGLE_TOLERANCE_DEG = 1.0

#: The 2mFo-DFc coefficient label pairs that make a file a map file.
#: Mirrored from `depverdict.diagnose.density.Maps.__init__`, which holds the
#: list inside its constructor, where it cannot be read without computing
#: the two Fourier transforms this function avoids. `tests/test_currency.py`
#: keeps the two definitions in step: it asserts that a file this module
#: calls a map is one `Maps` opens, and that a file it calls
#: amplitudes-only is one `Maps` refuses.
BEST_LABEL_PAIRS = (("FWT", "PHWT"), ("2FOFCWT", "PH2FOFCWT"),
                    ("FWT", "PHIFWT"), ("2FOFCWT", "PHI2FOFCWT"))
DIFF_LABEL_PAIRS = (("DELFWT", "PHDELWT"), ("FOFCWT", "PHFOFCWT"),
                    ("DELFWT", "PHIDELWT"))

#: How the model the map was computed from is identified, in the order
#: tried. Each entry says what the route rests on, because that decides
#: how much the comparison is worth. Printed in every record.
MAP_MODEL_ROUTES = (
    {"route": "supplied",
     "rests_on": "the caller's statement, which this function cannot check",
     "strength": "as good as the caller's knowledge"},
    {"route": "refine_record",
     "rests_on": "a refine_record.json beside the map whose `hklout` IS "
                 "this file and whose `xyzout` names the coordinates the "
                 "same run wrote",
     "strength": "a record of one run's two outputs. The strongest route "
                 "available, and the only one that is not an inference "
                 "from a filename"},
    {"route": "sibling_stem",
     "rests_on": "a coordinate file in the same directory with the same "
                 "stem as the map, e.g. refined.pdb beside refined.mtz",
     "strength": "AN INFERENCE FROM A FILENAME. Two files can share a "
                 "stem and come from different runs; a directory reused "
                 "between rounds is the ordinary way this goes wrong"},
)

#: Coordinate file extensions looked for by the `sibling_stem` route, in
#: preference order. Every candidate found is compared and reported, not
#: only the preferred one, so that a disagreement between two candidates
#: is visible.
SIBLING_SUFFIXES = (".mmcif", ".cif", ".pdb", ".ent")


# --------------------------------------------------------------- reading

def map_coefficient_pairs(mtz) -> dict:
    """The 2mFo-DFc and mFo-DFc label pairs present in an open MTZ.

    Labels are counted rather than collected into a set: a label occurring
    twice names two columns, and which one is read would decide every value
    sampled. That is reported here and refused by `Maps`.
    """
    counts: dict = {}
    for c in mtz.columns:
        counts[c.label] = counts.get(c.label, 0) + 1
    present = set(counts)
    best = [list(p) for p in BEST_LABEL_PAIRS if set(p) <= present]
    diff = [list(p) for p in DIFF_LABEL_PAIRS if set(p) <= present]
    ambiguous = sorted({lab for p in (best + diff) for lab in p
                        if counts.get(lab, 0) > 1})
    return {"best": best, "difference": diff, "ambiguous_labels": ambiguous,
            "all_labels": sorted(counts)}


def _heavy_atoms(path: str) -> tuple:
    """Heavy atoms of model 0, keyed by name, with the duplicates found.

    Hydrogens are excluded on both sides and their count is returned. A
    refinement run with `make hydrogen ALL hout NO` uses hydrogens and
    writes none, so an atom-for-atom comparison that included them would
    report every hydrogen as lost and obscure whatever else moved.

    A duplicate key is returned rather than overwritten. With two atoms
    on one key a dict holds one of them, and the comparison would answer
    about that atom alone, so the caller refuses to compare such a file.

    A blank alternate-conformation label is `'\\0'` in gemmi and is truthy,
    so it is normalised to the empty string explicitly; otherwise every
    atom would read as an alternate conformer.
    """
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    out: dict = {}
    duplicates: list = []
    n_h = 0
    n_models = len(st)
    for ch in st[0]:
        for res in ch:
            for at in res:
                if at.element == gemmi.Element("H"):
                    n_h += 1
                    continue
                alt = at.altloc if at.altloc not in ("", "\0") else ""
                k = (ch.name, res.seqid.num, (res.seqid.icode or "").strip(),
                     res.name, at.name, alt)
                if k in out:
                    duplicates.append(k)
                    continue
                out[k] = (at.pos.x, at.pos.y, at.pos.z)
    return out, duplicates, n_h, n_models


def _where(k) -> str:
    chain, num, icode, resname, atom, alt = k
    return (f"{chain}/{num}{icode}/{resname}/{atom}"
            + (f"/{alt}" if alt else ""))


# ------------------------------------------------------- the map's model

def _read_refine_record(map_path: pathlib.Path) -> dict:
    """The refinement record beside a map, with the keys it carries.

    The keys the file carries are returned and reported, with the two
    keys read (`hklout`, `xyzout`) named beside them, so that a record
    written under other key names is visible as such.
    """
    rec_path = map_path.parent / "refine_record.json"
    out = {"path": str(rec_path), "exists": rec_path.is_file(),
           "keys": [], "keys_read": ["hklout", "xyzout"],
           "hklout": None, "xyzout": None, "error": None}
    if not out["exists"]:
        return out
    try:
        data = json.loads(rec_path.read_text())
    except Exception as exc:                                  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    if not isinstance(data, dict):
        out["error"] = f"the record is a {type(data).__name__}, not an object"
        return out
    out["keys"] = sorted(data)
    out["hklout"] = data.get("hklout")
    out["xyzout"] = data.get("xyzout")
    return out


def _candidate_map_models(map_path: pathlib.Path, supplied) -> tuple:
    """Every coordinate file that might be the map's model, and its route.

    Returns (candidates, notes, refinement record). A candidate is a dict
    carrying the path, the route that found it, and what that route rests
    on. Candidates are not ranked here: the caller compares all of them
    and reports each.
    """
    candidates: list = []
    notes: list = []
    seen: set = set()
    routes_by_name = {r["route"]: r for r in MAP_MODEL_ROUTES}

    def add(path, route, rests_on, **extra):
        p = pathlib.Path(path).expanduser()
        try:
            p = p.resolve()
        except OSError:                                       # noqa: PERF203
            pass
        if not p.is_file():
            notes.append(f"{route}: {p} is named but is not a file")
            return
        if str(p) in seen:
            return
        seen.add(str(p))
        candidates.append({"path": str(p), "route": route,
                           "rests_on": rests_on,
                           "strength": routes_by_name[route]["strength"],
                           **extra})

    routes = {r["route"]: r for r in MAP_MODEL_ROUTES}
    if supplied:
        add(supplied, "supplied", routes["supplied"]["rests_on"])

    rec = _read_refine_record(map_path)
    notes.append(
        f"refine_record.json beside the map: "
        + ("absent" if not rec["exists"] else
           f"present, carrying {len(rec['keys'])} keys "
           f"{rec['keys']}, of which this function reads "
           f"{rec['keys_read']}"))
    if rec["error"]:
        notes.append(f"refine_record.json could not be read: {rec['error']}")
    if rec["exists"] and not rec["error"]:
        hk = rec["hklout"]
        same_file = False
        if hk:
            try:
                same_file = (pathlib.Path(hk).expanduser().resolve()
                             == map_path.resolve())
            except OSError:
                same_file = False
        if not hk:
            notes.append("the refinement record carries no `hklout`, so it "
                         "cannot be shown to describe THIS map")
        elif not same_file:
            notes.append(
                f"the refinement record's `hklout` is {hk}, which is not "
                f"the map supplied, so it describes a different run and "
                f"its `xyzout` was NOT used")
        elif not rec["xyzout"]:
            notes.append("the refinement record describes this map but "
                         "carries no `xyzout`")
        else:
            add(rec["xyzout"], "refine_record",
                routes["refine_record"]["rests_on"],
                refine_record=rec["path"])

    for suffix in SIBLING_SUFFIXES:
        add(map_path.with_suffix(suffix), "sibling_stem",
            routes["sibling_stem"]["rests_on"])
    return candidates, notes, rec


# ---------------------------------------------------------- the compare

def _compare_coordinates(model_atoms: dict, map_atoms: dict,
                         tolerance_A: float, st=None) -> dict:
    """Heavy-atom displacements between two coordinate sets, by name.

    With `st`, the model's structure, a displacement that only projects
    the atom onto the special position it sits near
    (`SPECIAL_POSITION_RULE`) is not counted as differing, and each such
    atom is listed in `on_special_positions`.
    """
    shared = sorted(set(model_atoms) & set(map_atoms))
    only_model = sorted(set(model_atoms) - set(map_atoms))
    only_map = sorted(set(map_atoms) - set(model_atoms))
    displacements = []
    for k in shared:
        a, b = model_atoms[k], map_atoms[k]
        d = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
             + (a[2] - b[2]) ** 2) ** 0.5
        displacements.append((d, k))
    displacements.sort(reverse=True)
    differing, on_special = [], []
    for d, k in displacements:
        if not d > tolerance_A:
            continue
        if st is not None:
            sp = projected_onto_a_special_position(st, model_atoms[k],
                                                   map_atoms[k])
            if sp["projected"]:
                on_special.append({"where": _where(k),
                                   "displacement_A": round(d, 4), **sp})
                continue
        differing.append((d, k))
    nonzero = [d for d, _ in displacements if d > 0.0]
    # The distribution is reported beside the summary. A maximum does not
    # describe the distribution it comes from, and the count at a single
    # threshold does not show whether the verdict sits near its bar.
    dist = {"n_shared": len(shared), "n_nonzero": len(nonzero),
            "min_nonzero_A": round(min(nonzero), 4) if nonzero else None,
            "median_nonzero_A": (round(statistics.median(nonzero), 4)
                                 if nonzero else None),
            "max_A": round(displacements[0][0], 4) if displacements else None,
            "count_above": {str(t): sum(1 for d, _ in displacements if d > t)
                            for t in REPORTED_THRESHOLDS_A}}
    residues = sorted({(k[0], k[1], k[2], k[3]) for _, k in differing})
    return {
        "shared": shared, "only_model": only_model, "only_map": only_map,
        "differing": differing, "distribution": dist,
        "on_special_positions": on_special,
        "residues_affected": [f"{c}/{n}{i}/{r}" for c, n, i, r in residues],
        "largest": [{"where": _where(k), "displacement_A": round(d, 4)}
                    for d, k in displacements[:10] if d > tolerance_A],
    }


# -------------------------------------------------------------- the call

def map_currency(model: str, maps: str, map_model: str | None = None,
                 tolerance_A: float = SAME_POSITION_A) -> dict:
    """Is the map at `maps` current for the model at `model`?

    `model`   the coordinates under assessment.
    `maps`    a map or reflection file. A file carrying no 2mFo-DFc
              coefficient pair is a reflection file, so there is no
              computed map whose currency could be in question, and that
              is reported NOT MEASURED with that reason rather than as a
              pass.
    `map_model`  the coordinates the map was computed from, when the
              caller knows them. Left out, the routes in
              `MAP_MODEL_ROUTES` are tried in order and every candidate
              found is compared and reported.
    `tolerance_A`  a displacement above which two atoms are not in the
              same place. Defaults to `SAME_POSITION_A`, and the record
              reports the count at `REPORTED_THRESHOLDS_A` as well.

    Reads only. Writes nothing.
    """
    guard = ReadOnlyGuard()
    model_p = guard.register(model)
    map_p = guard.register(maps)

    record: dict = {
        "what_this_is": "whether the map's coefficients were computed from "
                        "the coordinates under assessment",
        "what_is_compared": (
            "two sets of coordinates: the model under assessment, and a "
            "model identified as the one the map's Fc was computed from. "
            "Heavy atoms only, matched BY NAME (chain, sequence number, "
            "insertion code, residue name, atom name, altloc), never by "
            "position in the file"),
        "what_it_cannot_establish": (
            "that the identified model IS the map's model. A map file "
            "carries no coordinates, so the pairing is an inference from a "
            "refinement record or from a filename and is reported as such. "
            "B factors, occupancies and the solvent model are not compared, "
            "so two models differing only in those read as current. Nothing "
            "here samples the map: whether the coefficients are usable is "
            "depverdict.diagnose.density.Maps's question"),
        "thresholds": {
            "same_position_A": {
                "value": tolerance_A,
                "provenance": "a chosen value, not one derived from a "
                              "measurement. Both 0.001 and 0.0005 A are in "
                              "use for this comparison and neither has been "
                              "shown to change a verdict. Rather than take "
                              "one on trust, read distribution.count_above, "
                              "which reports the count at every threshold "
                              "in REPORTED_THRESHOLDS_A so the dependence "
                              "on this figure is visible"},
            "cell_tolerance_fraction": {
                "value": CELL_TOLERANCE_FRACTION,
                "provenance": "mirrored from "
                              "depverdict.diagnose.density.Maps"
                              ".assert_matches_model, default tol=0.02"},
            "cell_angle_tolerance_deg": {
                "value": CELL_ANGLE_TOLERANCE_DEG,
                "provenance": "mirrored from "
                              "depverdict.diagnose.density.Maps"
                              ".assert_matches_model"}},
        "map_model_routes": [dict(r) for r in MAP_MODEL_ROUTES],
        "model": str(model_p),
        "model_digest": guard.digest(model_p)[:12],
        "map": str(map_p),
        "map_digest": guard.digest(map_p)[:12],
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
    }

    # ---- the map file itself: cell, space group, coefficients, history
    try:
        mtz = gemmi.read_mtz_file(str(map_p))
    except Exception as exc:                                  # noqa: BLE001
        why = (f"the file at {map_p} could not be read as an MTZ: "
               f"{type(exc).__name__}: {exc}")
        for key in ("map_coefficients", "crystal_matches", "atoms_compared",
                    "atoms_differing", "max_displacement_A", "current"):
            record[key] = not_measured(
                why, "an MTZ carrying 2mFo-DFc coefficients for this crystal")
        record["map_model"] = not_measured(
            why, "a readable map file, then a model to compare against")
        record["verdict"] = f"NOT MEASURED: {why}"
        record["not_measured"] = not_measured_index(record)
        return record

    pairs = map_coefficient_pairs(mtz)
    has_map = bool(pairs["best"])
    record["map_coefficients"] = (
        measured(pairs["best"], "the MTZ column labels, read by gemmi",
                 difference_pairs=pairs["difference"],
                 ambiguous_labels=pairs["ambiguous_labels"],
                 note=("a label occurring twice names two columns and "
                       "depverdict.diagnose.density.Maps refuses such a file; "
                       "this function does not sample, so it reports it "
                       "rather than refusing")
                 if pairs["ambiguous_labels"] else None)
        if has_map else
        not_measured(
            f"the file carries no 2mFo-DFc coefficient pair "
            f"(looked for {['/'.join(p) for p in BEST_LABEL_PAIRS]}; found "
            f"{pairs['all_labels']}), so it is a reflection file and there "
            f"is no computed map whose currency could be in question. "
            f"Amplitudes carry no model",
            "a map file written by a refinement program, carrying FWT/PHWT "
            "or 2FOFCWT/PH2FOFCWT"))

    # What the map file says about itself. The title, the history records
    # and the per-column creation stamps name the program and the moment
    # the coefficients were written. None of them names a coordinate file,
    # so this corroborates a pairing and does not establish one. It is
    # reported because a creation stamp earlier than the model's own is
    # the cheapest hint that a map is a round behind.
    history = [h for h in (list(mtz.history) if mtz.history else []) if h]
    title = (mtz.title or "").strip()
    coeff_labels = {lab for p in pairs["best"] + pairs["difference"]
                    for lab in p}
    stamps = sorted({(c.source or "").strip() for c in mtz.columns
                     if c.label in coeff_labels and (c.source or "").strip()})
    prov = {"title": title or None, "history": history[:8],
            "n_history_records": len(history),
            "map_column_created": stamps}
    record["map_provenance"] = (
        measured(prov, "the MTZ title, history records and per-column "
                       "COLSRC stamps, read by gemmi",
                 note="names the program and the time the coefficients were "
                      "written. It does NOT name the coordinates they were "
                      "computed from, so it corroborates a pairing and "
                      "never establishes one")
        if (title or history or stamps) else
        not_measured("the MTZ carries no title, no history records and no "
                     "column creation stamps, so it says nothing about what "
                     "wrote it",
                     "a file written by a program that records its own "
                     "provenance, which REFMAC and most of CCP4 do"))

    # ---- the crystal. This is the one comparison that needs no model, and
    # a disagreement here refutes currency on its own.
    st = gemmi.read_structure(str(model_p))
    st.setup_entities()
    bad = []
    mc, cc = st.cell, mtz.cell
    for name, a, b in (("a", mc.a, cc.a), ("b", mc.b, cc.b),
                       ("c", mc.c, cc.c)):
        if max(a, b) > 0 and abs(a - b) / max(a, b) > CELL_TOLERANCE_FRACTION:
            bad.append(f"{name} {a:.2f} against {b:.2f}")
    for name, a, b in (("alpha", mc.alpha, cc.alpha),
                       ("beta", mc.beta, cc.beta),
                       ("gamma", mc.gamma, cc.gamma)):
        if abs(a - b) > CELL_ANGLE_TOLERANCE_DEG:
            bad.append(f"{name} {a:.1f} against {b:.1f}")
    sg_model = getattr(st.find_spacegroup(), "hm", None)
    sg_map = getattr(mtz.spacegroup, "hm", None)
    if sg_model and sg_map and sg_model != sg_map:
        bad.append(f"space group {sg_model} against {sg_map}")
    record["crystal_matches"] = measured(
        not bad,
        "the model cell and space group against the MTZ's, to "
        f"{CELL_TOLERANCE_FRACTION:.0%} on each edge and "
        f"{CELL_ANGLE_TOLERANCE_DEG:g} degree on each angle",
        model_cell=[round(v, 3) for v in (mc.a, mc.b, mc.c,
                                          mc.alpha, mc.beta, mc.gamma)],
        map_cell=[round(v, 3) for v in (cc.a, cc.b, cc.c,
                                        cc.alpha, cc.beta, cc.gamma)],
        model_spacegroup=sg_model, map_spacegroup=sg_map,
        disagreements=bad)

    def _no_comparison(why: str, supply: str, verdict: str,
                       current_node: dict | None = None) -> dict:
        for key in ("map_model", "atoms_compared", "atoms_only_in_model",
                    "atoms_only_in_map_model", "atoms_differing",
                    "max_displacement_A", "displacement_distribution",
                    "residues_affected"):
            record.setdefault(key, not_measured(why, supply))
        record["current"] = current_node or not_measured(why, supply)
        record["verdict"] = verdict
        record["not_measured"] = not_measured_index(record)
        return record

    if not has_map:
        why = ("the file carries no map coefficients, so there is no "
               "computed map whose currency could be in question")
        return _no_comparison(
            why,
            "a map file carrying FWT/PHWT or 2FOFCWT/PH2FOFCWT",
            "NOT MEASURED: the file supplied is a reflection file, not a "
            "map. Amplitudes carry no model, so nothing about currency "
            "was established either way")

    if bad:
        # A refutation, not a missing measurement: the map is of another
        # crystal, so it cannot be current for this model and no coordinate
        # comparison is meaningful. The atom-level nodes are NOT MEASURED
        # and say why; `current` is MEASURED False, because it was decided.
        why = ("the map is not of this crystal (" + "; ".join(bad)
               + "), so comparing coordinates against it would be "
                 "meaningless and was not done")
        return _no_comparison(
            why, "a map computed from this crystal's data",
            "NOT CURRENT: the map is not of this crystal. "
            + "; ".join(bad),
            measured(False, "the cell and space-group comparison, which "
                            "refutes currency without needing any "
                            "coordinates"))

    # ---- the model the map was computed from
    candidates, notes, rec = _candidate_map_models(map_p, map_model)
    record["map_model_search"] = notes
    record["refine_record"] = {k: v for k, v in rec.items()
                               if k != "keys_read"} | {
        "keys_this_function_reads": rec["keys_read"]}
    if not candidates:
        why = ("no model could be identified as the one the map's "
               "coefficients were computed from. " + " ".join(notes))
        return _no_comparison(
            why,
            "the coordinate file the refinement wrote beside these "
            "coefficients, passed as `map_model`; or a refine_record.json "
            "beside the map naming its own `hklout` and `xyzout`",
            "NOT MEASURED: no candidate for the map's model was found, so "
            "whether this map is current is UNKNOWN. It is not a pass")

    model_atoms, model_dups, model_h, model_models = _heavy_atoms(model_p)
    if model_dups:
        why = (f"the model carries {len(model_dups)} atom(s) on a key that "
               f"is already taken, e.g. {_where(model_dups[0])}, so a "
               f"name-keyed comparison would answer about whichever copy "
               f"was read last. Nothing was compared")
        return _no_comparison(
            why, "a model whose atoms are distinct in chain, residue, atom "
                 "name and altloc",
            f"NOT MEASURED: {why}")

    compared: list = []
    for cand in candidates:
        try:
            atoms, dups, n_h, n_models = _heavy_atoms(cand["path"])
        except Exception as exc:                              # noqa: BLE001
            compared.append({**cand, "error":
                             f"{type(exc).__name__}: {exc}", "current": None})
            continue
        if dups:
            compared.append({**cand, "error":
                             f"{len(dups)} duplicate atom key(s), e.g. "
                             f"{_where(dups[0])}", "current": None})
            continue
        cmp = _compare_coordinates(model_atoms, atoms, tolerance_A, st=st)
        is_current = (not cmp["only_model"] and not cmp["only_map"]
                      and not cmp["differing"])
        compared.append({**cand, "error": None,
                         "heavy_atoms": len(atoms),
                         "hydrogens_excluded": n_h,
                         "models_in_file": n_models,
                         "atoms_shared": len(cmp["shared"]),
                         "atoms_only_in_model": len(cmp["only_model"]),
                         "atoms_only_in_map_model": len(cmp["only_map"]),
                         "atoms_differing": len(cmp["differing"]),
                         "max_displacement_A": cmp["distribution"]["max_A"],
                         "current": is_current, "_cmp": cmp})

    usable = [c for c in compared if c["error"] is None]
    if not usable:
        why = ("every candidate for the map's model could be named but none "
               "could be read: "
               + "; ".join(f"{c['path']}: {c['error']}" for c in compared))
        record["map_model_candidates"] = [
            {k: v for k, v in c.items() if k != "_cmp"} for c in compared]
        return _no_comparison(
            why, "a readable coordinate file passed as `map_model`",
            f"NOT MEASURED: {why}")

    # The route order in MAP_MODEL_ROUTES decides which candidate the
    # verdict is taken from. Every other candidate is compared as well,
    # and a disagreement between candidates is reported in the verdict.
    order = {r["route"]: i for i, r in enumerate(MAP_MODEL_ROUTES)}
    usable.sort(key=lambda c: (order.get(c["route"], 99),
                               SIBLING_SUFFIXES.index(
                                   pathlib.Path(c["path"]).suffix)
                               if pathlib.Path(c["path"]).suffix
                               in SIBLING_SUFFIXES else 99))
    chosen = usable[0]
    others = usable[1:]
    disagreeing = [c for c in others if c["current"] != chosen["current"]]

    record["map_model_candidates"] = [
        {k: v for k, v in c.items() if k != "_cmp"} for c in compared]
    record["map_model"] = measured(
        chosen["path"],
        f"route `{chosen['route']}`: {chosen['rests_on']}",
        route=chosen["route"], rests_on=chosen["rests_on"],
        strength=chosen["strength"],
        other_candidates_compared=len(others),
        candidates_disagreeing=[c["path"] for c in disagreeing] or None)

    cmp = chosen["_cmp"]
    by = (f"heavy-atom coordinates of {model_p.name} against "
          f"{pathlib.Path(chosen['path']).name}, matched by name")
    # Only model 0 is read, on both sides, and the number of models in
    # each file is reported, so that a comparison of a multi-model file is
    # known to describe its first model alone.
    record["models_in_file"] = measured(
        {"model_under_assessment": model_models,
         "map_model": chosen["models_in_file"]},
        "gemmi's model count for each file",
        note=("only model 0 of each file was compared"
              + (". MORE THAN ONE MODEL IS PRESENT, so this comparison "
                 "describes the first of them and says nothing about the "
                 "others"
                 if max(model_models, chosen["models_in_file"]) > 1 else "")))
    record["atoms_compared"] = measured(len(cmp["shared"]), by)
    record["atoms_only_in_model"] = measured(
        len(cmp["only_model"]), by,
        examples=[_where(k) for k in cmp["only_model"][:5]] or None)
    record["atoms_only_in_map_model"] = measured(
        len(cmp["only_map"]), by,
        examples=[_where(k) for k in cmp["only_map"][:5]] or None)
    record["atoms_differing"] = measured(
        len(cmp["differing"]), f"{by}, above {tolerance_A} A",
        largest=cmp["largest"])
    record["atoms_projected_onto_special_positions"] = measured(
        cmp["on_special_positions"],
        f"{by}: displaced by more than {tolerance_A} A and not counted as "
        f"differing, because {SPECIAL_POSITION_RULE}")
    record["max_displacement_A"] = (
        measured(cmp["distribution"]["max_A"], by)
        if cmp["distribution"]["max_A"] is not None else
        not_measured("no atom is shared between the two models, so no "
                     "displacement is defined",
                     "two models of the same structure"))
    record["displacement_distribution"] = measured(
        cmp["distribution"], f"{by}; the counts at "
                             f"{list(REPORTED_THRESHOLDS_A)} A show whether "
                             f"the verdict sits near its threshold")
    record["residues_affected"] = measured(
        cmp["residues_affected"],
        f"{by}; every residue carrying an atom that differs")

    # ---- the verdict, derived from the comparison: the atom sets differ,
    # shared atoms are displaced, or neither.
    if cmp["only_model"] or cmp["only_map"]:
        record["current"] = measured(
            False, "the two models do not carry the same atoms")
        record["verdict"] = (
            f"NOT CURRENT: the atom sets differ. "
            f"{len(cmp['only_model'])} atom(s) are in the model and not in "
            f"the map's model, {len(cmp['only_map'])} the other way. A map "
            f"computed from a different composition cannot be sampled as "
            f"evidence about this one")
    elif cmp["differing"]:
        record["current"] = measured(
            False, "shared atoms are not in the same place")
        record["verdict"] = (
            f"NOT CURRENT: {len(cmp['differing'])} of "
            f"{len(cmp['shared'])} heavy atoms differ, the largest by "
            f"{cmp['distribution']['max_A']} A, across "
            f"{len(cmp['residues_affected'])} residue(s). The coefficients "
            f"were computed from a different conformation, so a density "
            f"value sampled from them is a value somewhere else")
    else:
        _sp = cmp["on_special_positions"]
        record["current"] = measured(
            True, f"every one of {len(cmp['shared'])} shared heavy atoms is "
                  f"within {tolerance_A} A"
                  + (f", or projected onto the special position it sits "
                     f"near ({len(_sp)} atom(s))" if _sp else ""))
        record["verdict"] = (
            f"CURRENT: all {len(cmp['shared'])} heavy atoms are in the same "
            f"place, so nothing distinguishes the model under assessment "
            f"from the model this map was computed from"
            + (f". {len(_sp)} atom(s) differ only by projection onto the "
               f"special position they sit near, which the refinement "
               f"program applies when it writes coordinates: "
               + ", ".join(x["where"] for x in _sp[:5]) if _sp else ""))
    record["verdict"] += (
        f". THE PAIRING rests on route `{chosen['route']}`: "
        f"{chosen['rests_on']}, which is {chosen['strength']}.")
    if disagreeing:
        record["verdict"] += (
            f" CANDIDATES DISAGREE: {len(disagreeing)} other candidate(s) "
            f"for the map's model give a different answer "
            f"({', '.join(c['path'] for c in disagreeing)}). The verdict "
            f"above is from the strongest route and the disagreement is "
            f"itself a finding")

    record["not_measured"] = not_measured_index(record)
    return record


# ------------------------------------------------------------------ main

def _main(argv) -> int:
    if len(argv) < 3:
        print(__doc__.strip().splitlines()[0])
        print("\nusage: python -m depverdict.diagnose.currency MODEL MAPS "
              "[MAP_MODEL]")
        return 2
    rec = map_currency(argv[1], argv[2],
                       argv[3] if len(argv) > 3 else None)
    print(json.dumps(rec, indent=2, default=str))
    print("\n" + rec["verdict"])
    cur = rec["current"]
    # The exit status lets a caller chain on the result: 0 current, 1 not
    # current, 3 NOT MEASURED, which is neither.
    if cur["status"] == NOT_MEASURED:
        return 3
    return 0 if cur["value"] else 1


if __name__ == "__main__":                                    # pragma: no cover
    import sys
    raise SystemExit(_main(sys.argv))
