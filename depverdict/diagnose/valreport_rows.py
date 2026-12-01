# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Per-residue rows from a validation report, with every attribute it carries.

`refine.waters.triage()` and the other per-residue consumers in this
package take a list of row dicts. This module produces that list from a
report file in one call, and `triage_waters` below drives the water triage
from a report path in one step.

`ValidationReport.residues()` remains the call for the fixed subset of
fields it names. This module returns the whole attribute set the report
declares, three ways:

    row["raw"]         the element's attributes verbatim, as strings
    row["attributes"]  the same names, typed where the value is numeric
    flat fields        `rsrz`, `ediam`, `owab`, ... the names consumers use

so nothing the report carries is dropped on the way in. A field with no
present consumer can still decide a later question: `NatomsEDS`, for
example, states that a water is one atom, the case in which the
precondition of a residue-level EDIAm bar does not hold.

Every record-level measurement is a node of the shape `orchestrate.state`
defines, never a bare value:

    {"status": "MEASURED",     "value": ..., "measured_by": ...}
    {"status": "NOT MEASURED", "value": None, "reason": ...,
     "what_would_supply_it": ...}

and the constructors are imported from that module rather than copied, so
one definition serves both. A file that does not parse, one that parses and
carries no `Entry`, and one that declares no residue at all are each NOT
MEASURED with the reason, never an empty row list: an empty list from a
reader is indistinguishable from a structure with nothing to report.

This module applies no threshold of its own. It parses, types and indexes.
The conventions it does apply are declared in `CONVENTIONS` and carried in
every record it returns: which residue names count as water, which model
of an ensemble the rows are taken from, and how a residue number is typed.
"""
from __future__ import annotations

import functools
import hashlib
import pathlib
import xml.etree.ElementTree as ET

from .valreport import ValidationReport

#: Attributes of a `ModelledSubgroup` this reader gives a flat, typed field
#: on the row, with the field name and how it is read. Every attribute
#: reaches the row whether or not it is named here: one not named here gets
#: a typed entry in `row["attributes"]` and its name is listed in
#: `row["unmapped"]`, so that a surplus field is visible.
#:
#: The names on the left are the report's. The names on the right are the
#: ones existing consumers already use, so a row from here can be passed to
#: `refine.waters.triage()` unchanged.
ATTRIBUTE_FIELDS = {
    # identity
    "chain": ("chain", "text"),
    "resnum": ("resnum", "int"),
    "resname": ("resname", "text"),
    "altcode": ("altcode", "stripped"),
    "icode": ("icode", "stripped"),
    "model": ("model", "int"),
    "ent": ("ent", "text"),
    "said": ("said", "text"),
    "seq": ("seq", "text"),
    # real-space fit, computed by the report's EDS step
    "rsrz": ("rsrz", "float"),
    "rscc": ("rscc", "float"),
    "rsr": ("rsr", "float"),
    "EDIAm": ("ediam", "float"),
    "OPIA": ("opia", "float"),
    "owab": ("owab", "float"),
    "avgoccu": ("avgoccu", "float"),
    # How many atoms the residue has, as the report counted them. This is
    # the field that distinguishes a one-atom water from a multi-atom
    # residue, which is the precondition every residue-level density bar
    # rests on.
    "NatomsEDS": ("natoms_eds", "int"),
    # geometry, computed by the report's MolProbity step
    "rama": ("rama", "text"),
    "rota": ("rota", "text"),
    "phi": ("phi", "float"),
    "psi": ("psi", "float"),
    "flippable-sidechain": ("flippable_sidechain", "text"),
    "num-H-reduce": ("num_h_reduce", "int"),
    # present on reports whose Mogul step ran; absent on one with no ligand
    "mogul_bonds_rmsz": ("bonds_rmsz", "float"),
    "mogul_angles_rmsz": ("angles_rmsz", "float"),
    # The per-ligand verdicts, named so that they arrive as typed flat
    # fields rather than only as strings under `unmapped`. A named field is
    # not necessarily present: `ligRSRZ` and the four attributes beside it
    # appear in 0 of 200 archive reports and 0 of 2 current OneDep
    # reports, over 1,354 non-standard residue instances in 177 entries,
    # and the PDF route carries no such column either. They are documented
    # in the 2016 help and in schema v6.06 and are not emitted by the
    # pipeline, so a consumer treats their absence as the ordinary case
    # and reports no per-ligand cause for it. The two booleans below are
    # emitted.
    "ligRSRZ": ("lig_rsrz", "float"),
    "ligRSRnumnbrs": ("lig_rsr_num_nbrs", "int"),
    "ligRSRnbrMean": ("lig_rsr_nbr_mean", "float"),
    "ligRSRnbrStdev": ("lig_rsr_nbr_stdev", "float"),
    "lig_rsrz_nbr_id": ("lig_rsrz_nbr_id", "text"),
    "ligand_density_outlier": ("ligand_density_outlier", "text"),
    "ligand_chirality_outlier": ("ligand_chirality_outlier", "text"),
    "ligand_geometry_outlier": ("ligand_geometry_outlier", "text"),
    "ligand_num_clashes": ("ligand_num_clashes", "int"),
}

#: The flat fields that do not come from a single attribute.
DERIVED_FIELDS = (
    "n_clashes", "worst_clash", "clash_ids", "clash_atoms", "clashes",
    "bond_outliers", "angle_outliers", "plane_outliers",
    "chirality_outliers",
    "n_bond_outliers", "n_angle_outliers", "n_plane_outliers",
    "n_chirality_outliers",
    "is_water", "key", "raw", "attributes", "unmapped", "absent",
    "row_source",
)

#: The conventions this reader applies, named here and carried in every
#: record so that a caller can see them without reading this file.
CONVENTIONS = {
    "water_names": {
        "value": "depverdict.refine.waters.WATER_NAMES",
        "why": ("the set is imported from the module that triages waters "
                "rather than restated here, so the two cannot disagree "
                "about what a water is"),
    },
    "model_selection": {
        "value": ("rows are returned for ONE model. The default is the "
                  "lowest-numbered model the report declares"),
        "why": ("a report on an ensemble carries every model and the "
                "coordinate side of every comparison in this package is "
                "the first model, so summing across models would double "
                "count. Same rule as "
                "depverdict.diagnose.run._subgroups_of_first_model"),
    },
    "resnum_type": {
        "value": "int, or None when the attribute will not parse as one",
        "why": ("ValidationReport.residues() returns it as a float, which "
                "is equal and hashes the same in Python. A row whose "
                "resnum does not parse is kept and listed in "
                "`malformed`, because dropping it loses a residue "
                "silently"),
    },
}


@functools.lru_cache(maxsize=1)
def _state():
    """`orchestrate.state`, imported on first use rather than at import.

    Deferred by design. `state` consumes this layer, so importing it at
    module scope would make an import of this module from `state` a cycle.
    The measurement shape has one definition, in that module, and it is
    not copied here.
    """
    from ..orchestrate import state as _st
    return _st


@functools.lru_cache(maxsize=1)
def _water_names() -> frozenset:
    from ..refine.waters import WATER_NAMES
    return frozenset(WATER_NAMES)


class _Unreadable(RuntimeError):
    """The report could not be read far enough to produce rows."""

    def __init__(self, reason: str, supply: str):
        super().__init__(reason)
        self.reason, self.supply = reason, supply


# --------------------------------------------------------------- typing

def _as_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _as_int(v):
    f = _as_float(v)
    if f is None or f != int(f):
        return None
    return int(f)


def _typed(name: str, value: str):
    """One attribute, typed by its declared kind or by trying a number.

    An attribute this reader does not name is still typed: a value that
    parses as a number comes back as one and anything else comes back as
    the string. A caller therefore never has to know which names are in
    `ATTRIBUTE_FIELDS` to get a usable value.
    """
    kind = ATTRIBUTE_FIELDS.get(name, (None, None))[1]
    if kind == "float":
        return _as_float(value)
    if kind == "int":
        return _as_int(value)
    if kind == "stripped":
        return (value or "").strip()
    if kind == "text":
        return value
    f = _as_float(value)
    return f if f is not None else value


def _digest(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while (b := fh.read(1 << 20)):
            h.update(b)
    return h.hexdigest()[:12]


# ------------------------------------------------------------ the source

def _source(report) -> dict:
    """What was read, as a fact about the file rather than about the data."""
    if isinstance(report, ValidationReport):
        p = pathlib.Path(report.path)
        fmt = "xml"
    else:
        p = pathlib.Path(str(report))
        fmt = "pdf" if p.suffix.lower() == ".pdf" else "xml"
    out = {"path": str(p), "format": fmt, "exists": p.is_file()}
    if out["exists"]:
        out["bytes"] = p.stat().st_size
        out["sha256_12"] = _digest(p)
    return out


def _open_xml(report) -> ValidationReport:
    if isinstance(report, ValidationReport):
        rep = report
    else:
        p = pathlib.Path(str(report))
        if not p.is_file():
            raise _Unreadable(
                f"no file at {p}, so no row was read. An absent report is "
                f"not a clean report",
                "the val-data XML from the wwPDB validation service or a "
                "OneDep session")
        try:
            rep = ValidationReport(str(p))
        except (ET.ParseError, OSError, ValueError, EOFError) as e:
            raise _Unreadable(
                f"{pathlib.Path(str(report)).name} did not parse as XML "
                f"({type(e).__name__}: {e}), so NO row was read. This is "
                f"not a report declaring no outlier",
                "a readable val-data XML. A validation report PDF is read "
                "by depverdict.diagnose.valreport_pdf instead")
    if not rep.entry:
        raise _Unreadable(
            "the file parsed but declares no `Entry` element, so it is "
            "not a wwPDB validation report and no row was read. An empty "
            "row list from it would read as a structure with nothing "
            "flagged",
            "the val-data XML the validation service produced, whose root "
            "carries one `Entry` element")
    return rep


# ----------------------------------------------------------- the programs

def _programs(root) -> list:
    """The report's own statement of what produced each of its attributes.

    The report carries its own provenance. Each `program` element names a
    step, its version and the attribute names that step is responsible for,
    so the version behind any value in the record is read from the file. In
    a series of reports compared over time, a change in the version of a
    step can move a number without the model changing.
    """
    out = []
    for p in root.iter("program"):
        a = p.attrib
        props = [x for x in (a.get("properties") or "").split(",") if x]
        out.append({"name": a.get("name", ""),
                    "version": a.get("version", ""),
                    "supplies": props})
    return out


def _attribute_provenance(programs: list) -> dict:
    """attribute name -> the program element that declares it."""
    out = {}
    for p in programs:
        for name in p["supplies"]:
            out.setdefault(name, {"program": p["name"],
                                  "version": p["version"]})
    return out


# --------------------------------------------------------------- the rows

#: The outlier child elements of a `ModelledSubgroup`, and the row key each
#: lands under. Chirality is among them: the report's own `chiral-outlier`
#: verdict is better evidence than a reconstruction, because it carries the
#: archive's WRONG HAND and PLANAR enumeration, covers polymer residues as
#: well as ligands, and sees across residue boundaries.
OUTLIER_TAGS = {"bond-outlier": "bond", "angle-outlier": "angle",
                "plane-outlier": "plane", "chiral-outlier": "chirality"}


def _child_outliers(el) -> dict:
    """Bond, angle, plane and chirality outliers declared under one residue."""
    out = {cls: [] for cls in OUTLIER_TAGS.values()}
    for child_tag, cls in OUTLIER_TAGS.items():
        for o in el.findall(child_tag):
            oa = o.attrib
            atoms = [oa[k] for k in ("atom0", "atom1", "atom2", "atom3")
                     if k in oa]
            row = {
                "atoms": atoms,
                "observed": _as_float(oa.get("obs")),
                "z": _as_float(oa.get("z")),
                "report_mean": _as_float(oa.get("mean")),
                "report_stdev": _as_float(oa.get("stdev")),
                # The link id, where the report names one. An angle
                # spanning the peptide bond is restrained by a link record
                # and not by either monomer, and the id says which.
                "link": oa.get("link"),
                "raw": dict(oa)}
            if cls == "chirality":
                # The archive's own enumeration, not a reconstruction of
                # it: `chiral-outlier/@problem` is "WRONG HAND" or
                # "PLANAR", and the two are different claims. The single
                # atom the element names is in `atom`, not in the
                # `atom0..atom3` set the geometry outliers use.
                row["problem"] = oa.get("problem")
                row["atom"] = oa.get("atom")
                if row["atom"] and not row["atoms"]:
                    row["atoms"] = [row["atom"]]
            out[cls].append(row)
    return out


def _row_from_element(el) -> dict:
    a = dict(el.attrib)
    row = {}
    for name, (field, _kind) in ATTRIBUTE_FIELDS.items():
        row[field] = _typed(name, a[name]) if name in a else None
    # `altcode` and `icode` are blank-padded in a report and a consumer
    # joins on the stripped form, so an absent one is "" and not None:
    # absent and blank are the same state for these two.
    for field in ("altcode", "icode"):
        if row[field] is None:
            row[field] = ""

    clashes = []
    for c in el.findall("clash"):
        ca = c.attrib
        clashes.append({"cid": ca.get("cid"), "atom": ca.get("atom", ""),
                        "dist": _as_float(ca.get("dist")),
                        "clashmag": _as_float(ca.get("clashmag")),
                        "raw": dict(ca)})
    row["clashes"] = clashes
    row["n_clashes"] = len(clashes)
    row["worst_clash"] = max((abs(c["clashmag"] or 0.0) for c in clashes),
                             default=0.0)
    row["clash_ids"] = [c["cid"] for c in clashes if c["cid"]]
    row["clash_atoms"] = [c["atom"] for c in clashes]

    geo = _child_outliers(el)
    for cls in OUTLIER_TAGS.values():
        row[f"{cls}_outliers"] = geo[cls]
        row[f"n_{cls}_outliers"] = len(geo[cls])

    row["is_water"] = (row["resname"] or "").strip().upper() in _water_names()
    row["key"] = [row["chain"], row["resnum"], row["icode"]]
    row["raw"] = a
    row["attributes"] = {k: _typed(k, v) for k, v in a.items()}
    row["unmapped"] = sorted(k for k in a if k not in ATTRIBUTE_FIELDS)
    row["absent"] = sorted(k for k in ATTRIBUTE_FIELDS if k not in a)
    row["row_source"] = {"kind": "xml ModelledSubgroup"}
    return row


# ------------------------------------------------------------- the PDF side

def _split_resnum(text: str) -> tuple:
    """`217[A]` -> (217, "", "A"); `52A` -> (52, "A", "").

    The PDF writes the insertion code and the alternate conformation
    indicator into the residue number column. A reader that takes the
    column as an integer loses both, and the insertion code is part of the
    residue's identity: two residues differing only by it share a chain and
    a number.
    """
    s = (text or "").strip()
    alt = ""
    if s.endswith("]") and "[" in s:
        s, alt = s[:s.index("[")], s[s.index("[") + 1:-1]
    icode = ""
    if s and s[-1].isalpha():
        s, icode = s[:-1], s[-1]
    return _as_int(s), icode, alt


def _blank_row(chain, resnum, icode, resname) -> dict:
    row = {field: None for field, _ in ATTRIBUTE_FIELDS.values()}
    row.update(chain=chain, resnum=resnum, icode=icode, altcode="",
               resname=resname)
    row.update(clashes=[], n_clashes=0, worst_clash=0.0, clash_ids=[],
               clash_atoms=[])
    for cls in OUTLIER_TAGS.values():
        row[f"{cls}_outliers"] = []
        row[f"n_{cls}_outliers"] = 0
    row["is_water"] = (resname or "").strip().upper() in _water_names()
    row["key"] = [chain, resnum, icode]
    row["raw"] = {}
    row["attributes"] = {}
    row["unmapped"] = []
    # Filled once the row is complete, by `_mark_absent`: at this point
    # every field is None and listing them all would say the chain and
    # the residue name are missing when the lists supply both.
    row["absent"] = []
    row["row_source"] = {"kind": "pdf outlier lists", "lists": []}
    return row


def _mark_absent(row: dict) -> dict:
    """Name the report attributes this row has no value for.

    Computed from the finished row rather than assumed, so a field a PDF
    list did supply is not reported missing and a field it did not is.
    """
    row["absent"] = sorted(
        name for name, (field, _k) in ATTRIBUTE_FIELDS.items()
        if row.get(field) is None)
    return row


#: What a PDF row cannot carry, whatever the report says, because the
#: document prints no per-residue density table. Named so that the gap is a
#: declared property of the PDF route rather than a row of None values.
PDF_ABSENT_FIELDS = ("rsrz", "rscc", "rsr", "ediam", "opia", "owab",
                     "avgoccu", "natoms_eds", "phi", "psi", "num_h_reduce",
                     "said", "ent", "seq", "model",
                     # The document's ligand table prints "Mol Type Chain
                     # Res Atoms RSCC RSR B-factors Q<0.9" and no local
                     # density Z, so the PDF route cannot carry these
                     # whatever the XML would have said.
                     "lig_rsrz", "lig_rsr_num_nbrs", "lig_rsr_nbr_mean",
                     "lig_rsr_nbr_stdev", "lig_rsrz_nbr_id",
                     "ligand_density_outlier", "ligand_chirality_outlier",
                     "ligand_geometry_outlier", "ligand_num_clashes")


def rows_from_pdf_outliers(found: dict) -> tuple:
    """Rows assembled from `valreport_pdf.outliers()`'s per-class lists.

    The rows are the outliers and not the model. A PDF prints the lists of
    residues the report flags; a residue the report found clean is in no
    list and therefore in no row. A count taken over these rows is a count
    over flagged residues, never over the structure.

    `rsrz` is the only density figure a PDF carries, and only for the
    residues on the RSRZ list. Every other density field is None on every
    row here and is listed in `absent`.
    """
    by_key: dict = {}

    def get(chain, resnum_text, resname, listname):
        num, icode, alt = _split_resnum(resnum_text)
        key = (str(chain), num, icode)
        row = by_key.get(key)
        if row is None:
            row = by_key[key] = _blank_row(str(chain), num, icode, resname)
        if alt and not row["altcode"]:
            row["altcode"] = alt
        if listname not in row["row_source"]["lists"]:
            row["row_source"]["lists"].append(listname)
        return row

    for r in found.get("ramachandran", []):
        get(r["chain"], r["resnum"], r["resname"], "ramachandran")["rama"] \
            = "OUTLIER"
    for r in found.get("rotamer", []):
        get(r["chain"], r["resnum"], r["resname"], "rotamer")["rota"] \
            = "OUTLIER"
    for r in found.get("rsrz", []):
        get(r["chain"], r["resnum"], r["resname"], "rsrz")["rsrz"] = \
            _as_float(r.get("rsrz"))
    for name, cls in (("bond", "bond"), ("angle", "angle"),
                      ("planarity", "plane")):
        for r in found.get(name, []):
            row = get(r["chain"], r["resnum"], r["resname"], name)
            row[f"{cls}_outliers"].append({
                "atoms": [a for a in str(r.get("atoms", "")).split("-")
                          if a] or ([r["group"]] if r.get("group") else []),
                "observed": _as_float(r.get("observed")),
                "z": _as_float(r.get("z")),
                # The PDF prints an ideal, not a mean and a sigma. The XML
                # carries both, so a disagreement with a restraint library
                # is measurable from the XML and only bounded from here.
                "report_ideal": _as_float(r.get("ideal")),
                "report_mean": None, "report_stdev": None,
                "raw": dict(r)})
            row[f"n_{cls}_outliers"] += 1
    for i, r in enumerate(found.get("clash", [])):
        cid = f"pdf-{i}"
        dist = _as_float(r.get("distance"))
        mag = _as_float(r.get("overlap"))
        for side in ("1", "2"):
            row = get(r[f"chain{side}"], r[f"resnum{side}"],
                      r[f"resname{side}"], "clash")
            row["clashes"].append({"cid": cid, "atom": r[f"atom{side}"],
                                   "dist": dist, "clashmag": mag,
                                   "raw": dict(r)})
            row["n_clashes"] += 1
            row["clash_ids"].append(cid)
            row["clash_atoms"].append(r[f"atom{side}"])
            row["worst_clash"] = max(row["worst_clash"], abs(mag or 0.0))

    out = sorted((_mark_absent(r) for r in by_key.values()),
                 key=lambda r: (r["chain"], r["resnum"] if
                                r["resnum"] is not None else -1,
                                r["icode"]))
    return out, sorted({n for r in out for n in r["row_source"]["lists"]})


def _models_present(elements) -> dict:
    counts = {}
    for el in elements:
        m = _as_int(el.attrib.get("model"))
        counts[m] = counts.get(m, 0) + 1
    return counts


# -------------------------------------------------------------- the record

def rows(report, *, model: int | None = None,
         allow_unreconciled: bool = False) -> dict:
    """Every per-residue row a validation report declares.

    `report` is a path to a val-data XML, or a `ValidationReport` already
    built from one. A path ending in `.pdf` is read through
    `valreport_pdf`: the PDF prints only the outlier lists, so the rows are
    then the residues those lists name and `completeness` is NOT MEASURED.

    `model` selects one model of an ensemble; the default is the
    lowest-numbered one the report declares. See `CONVENTIONS`.

    `allow_unreconciled` is for the PDF route alone and is passed to
    `valreport_pdf.outliers`. Off, a PDF whose lists do not match the
    counts the document states for them is refused whole. On, it is read
    and the classes that did not reconcile are named in the record as
    partial, so no coverage statement may be computed over them.

    Returns a record in which every measurement carries its status. A
    caller wanting the list alone takes `record["rows"]["value"]` after
    checking `record["rows"]["status"]`, and `record["not_measured"]`
    indexes what the record does not establish.
    """
    st = _state()
    rec = {
        "what_this_is": (
            "every per-residue row a wwPDB validation report declares, "
            "with every attribute the report carries on each. The rows "
            "are the input shape depverdict's per-residue consumers take, "
            "`refine.waters.triage` among them"),
        "source": _source(report),
        "conventions": CONVENTIONS,
    }
    src = rec["source"]
    if src["format"] == "pdf":
        return _pdf_record(rec, st, allow_unreconciled)

    try:
        rep = _open_xml(report)
    except _Unreadable as e:
        for k in ("rows", "entry", "chains", "programs", "coverage",
                  "completeness"):
            rec[k] = st.not_measured(e.reason, e.supply)
        rec["not_measured"] = st.not_measured_index(rec)
        return rec

    by = (f"depverdict.diagnose.valreport_rows on "
          f"{pathlib.Path(rep.path).name}")
    root = rep.root
    progs = _programs(root)
    rec["programs"] = st.measured(
        progs, by,
        note=("the report's own statement of which step produced which "
              "attribute, with that step's version"))
    prov = _attribute_provenance(progs)

    elements = list(root.findall(".//ModelledSubgroup"))
    if not elements:
        why = ("the report parsed and carries an Entry, and declares NO "
               "ModelledSubgroup element, so there is no residue to "
               "return. An empty row list is indistinguishable from a "
               "structure with nothing to report")
        supply = ("a val-data XML covering a model. A report truncated "
                  "before its residue block, or one for a deposition "
                  "whose coordinates were not read, looks like this")
        rec["rows"] = st.not_measured(why, supply)
        rec["coverage"] = st.not_measured(why, supply)
        rec["completeness"] = st.not_measured(why, supply)
    else:
        counts = _models_present(elements)
        chosen = model
        if chosen is None:
            numbered = sorted(k for k in counts if k is not None)
            chosen = numbered[0] if numbered else None
        keep = [el for el in elements
                if _as_int(el.attrib.get("model")) == chosen
                or (chosen is None and el.attrib.get("model") is None)]
        if not keep:
            why = (f"the report declares models "
                   f"{sorted(k for k in counts if k is not None)} and no "
                   f"residue carries model {chosen}, so the selection "
                   f"returned nothing. An empty list here would read as a "
                   f"model with no residues")
            rec["rows"] = st.not_measured(
                why, "a model number the report declares, or the default")
            rec["coverage"] = st.not_measured(why, None)
            rec["completeness"] = st.not_measured(why, None)
        else:
            built = [_row_from_element(el) for el in keep]
            malformed = [r["key"] for r in built if r["resnum"] is None]
            rec["rows"] = st.measured(
                built, by,
                n_rows=len(built),
                model=chosen,
                models_present={str(k): v for k, v in counts.items()},
                n_rows_other_models=len(elements) - len(keep),
                malformed_resnum=malformed,
                note=("one entry per ModelledSubgroup of the selected "
                      "model. `raw` is the element's attributes verbatim, "
                      "`attributes` the same names typed, and the flat "
                      "fields are the names depverdict's consumers use. A "
                      "flat field is None when the report does not carry "
                      "that attribute for that residue, which for `rsrz` "
                      "on a water is the normal case and is not a zero"))
            rec["coverage"] = st.measured(
                _coverage(built, prov), by,
                note=("per attribute, how many rows carry it. An "
                      "attribute carried by some rows and not others is "
                      "a property of the residue type, not a parse "
                      "failure: the report computes RSRZ for standard "
                      "amino acids and nucleotides only"))
            rec["completeness"] = st.measured(
                "every ModelledSubgroup of the selected model", by,
                n_rows=len(built), model=chosen,
                note=("the rows are every residue the report declares "
                      "for this model, flagged or not, so a count over "
                      "them is a count over the model"))

    rec["entry"] = st.measured(
        {k: _typed(k, v) for k, v in rep.entry.items()}, by,
        raw=dict(rep.entry),
        not_in_summary=sorted(set(rep.entry) - _SUMMARY_ATTRIBUTES),
        note=("every attribute of the report's Entry element, typed. "
              "`not_in_summary` names the ones "
              "ValidationReport.summary() does not carry, DCC_Rfree "
              "among them"))

    chains = [{**{k: _typed(k, v) for k, v in m.attrib.items()},
               "raw": dict(m.attrib)}
              for m in root.iter("ModelledEntityInstance")]
    if chains:
        rec["chains"] = st.measured(
            chains, by,
            note=("per-chain statistics and percentiles the report "
                  "declares"))
    else:
        rec["chains"] = st.not_measured(
            "the report declares no ModelledEntityInstance element, so "
            "there are no per-chain statistics to return",
            "a val-data XML from an X-ray deposition, which carries one "
            "per modelled chain")

    rec["attribute_provenance"] = prov
    rec["not_measured"] = st.not_measured_index(rec)
    return rec


def _pdf_record(rec: dict, st, allow_unreconciled: bool = False) -> dict:
    """The record for a validation report PDF.

    The PDF route exists because the PDF is the document a depositor
    reads and keeps. What a PDF does not carry at the level of the record
    (completeness, per-attribute coverage, the Entry attributes, per-chain
    statistics and the program versions) is returned as NOT MEASURED
    nodes, so that a consumer of the record cannot read past it. The
    fields absent from its rows are named in `PDF_ABSENT_FIELDS` and in
    the note on `rows`.
    """
    from . import valreport_pdf as _pdf
    name = pathlib.Path(rec["source"]["path"]).name
    by = f"depverdict.diagnose.valreport_pdf on {name}"
    no_density = (
        "a validation report PDF prints the outlier LISTS and no "
        "per-residue density table, so these fields have no value on any "
        "row here: " + ", ".join(PDF_ABSENT_FIELDS) + ". `rsrz` is "
        "carried only for the residues on the RSRZ outlier list")
    supply = ("the val-data XML from the same OneDep session, which "
              "carries every attribute as data")

    if not rec["source"]["exists"]:
        why = (f"no file at {rec['source']['path']}, so no row was read. "
               f"An absent report is not a clean report")
        for k in ("rows", "entry", "chains", "programs", "coverage",
                  "completeness"):
            rec[k] = st.not_measured(why, supply)
        rec["not_measured"] = st.not_measured_index(rec)
        return rec

    try:
        read = _pdf.outliers(rec["source"]["path"],
                             allow_unreconciled=allow_unreconciled)
    except _pdf.ReportUnreadable as e:
        why = (f"the PDF could not be read completely, so NO row was "
               f"returned. This is not a report declaring no outlier. "
               f"{e}")
        supply = (supply + ". To read this PDF anyway with the "
                  "unreconciled classes marked PARTIAL, pass "
                  "allow_unreconciled=True")
        for k in ("rows", "entry", "chains", "programs", "coverage",
                  "completeness"):
            rec[k] = st.not_measured(why, supply)
        rec["not_measured"] = st.not_measured_index(rec)
        return rec

    built, lists = rows_from_pdf_outliers(read["outliers"])
    rec["rows"] = st.measured(
        built, by, n_rows=len(built), lists_read=lists,
        accounting=read["accounting"],
        read_is_partial=read["read_is_partial"],
        unreconciled_classes=read["unreconciled_classes"],
        what_partial_means=read["what_partial_means"],
        note=("one row per residue the report's outlier lists NAME. A "
              "residue the report found clean appears in no list and so "
              "in no row here. " + no_density))
    rec["completeness"] = st.not_measured(
        ("whether these rows are every modelled residue. They are the "
         "flagged ones: the PDF prints lists, not a residue table, so a "
         "count over these rows is a count over flagged residues"),
        supply)
    rec["coverage"] = st.not_measured(
        ("per-attribute coverage. A PDF carries no attribute table to "
         "count over; what it carries is reported per class in "
         "`rows.accounting`, each class reconciled against the count the "
         "document itself declares"),
        supply)
    for k, what in (("entry", "the report's Entry attributes"),
                    ("chains", "per-chain statistics"),
                    ("programs", "the version of each validation step")):
        rec[k] = st.not_measured(
            f"{what} are not printed in a form this reader extracts from "
            f"a PDF", supply)
    rec["section_coverage"] = st.measured(
        {"n_declared_sections": read["n_declared_sections"],
         "n_sections_without_a_handler":
             read["n_sections_without_a_handler"],
         "flags_declared_in_sections_without_a_handler":
             read["flags_declared_in_sections_without_a_handler"]},
        by,
        note=("sections of the document this reader did not claim. Their "
              "declared counts are not part of any tally above"))
    rec["not_measured"] = st.not_measured_index(rec)
    return rec


#: The Entry attributes `ValidationReport.summary()` carries, named here so
#: `not_in_summary` is computed rather than asserted.
_SUMMARY_ATTRIBUTES = {
    "pdbid", "PDB-resolution", "PDB-Rwork", "PDB-Rfree", "clashscore",
    "percent-rama-outliers", "percent-rota-outliers",
    "percent-RSRZ-outliers",
}


def _coverage(built: list, prov: dict) -> dict:
    """Per attribute: how many rows carry it, and what produced it."""
    seen: dict = {}
    for r in built:
        for name in r["raw"]:
            seen.setdefault(name, 0)
            seen[name] += 1
    n = len(built)
    return {name: {"n_rows_with": c, "n_rows_without": n - c,
                   "flat_field": ATTRIBUTE_FIELDS.get(name, (None,))[0],
                   "produced_by": prov.get(name)}
            for name, c in sorted(seen.items())}


def headline(record: dict) -> list:
    """One line per record-level measurement, derived from the record.

    Walks the record rather than being written beside it, so the scannable
    form and the structured form cannot disagree.
    """
    return _state().headline(record)


def attribute_lines(record: dict) -> list:
    """One line per attribute the report carries, with its coverage.

    The whole attribute set is printed, not only the fields a caller
    named, so that a reader sees everything the report carries.
    """
    cov = record.get("coverage", {})
    if cov.get("status") != _state().MEASURED:
        return [f"attributes = NOT MEASURED   "
                f"[{cov.get('reason', 'no coverage node')}]"]
    out = []
    for name, c in cov["value"].items():
        p = c["produced_by"]
        who = f"{p['program']} {p['version']}" if p else "not declared"
        field = c["flat_field"] or "-"
        out.append(f"{name:22s} rows {c['n_rows_with']:5d} "
                   f"missing {c['n_rows_without']:5d}  "
                   f"field {field:18s} [{who}]")
    return out


# ------------------------------------------------------- the water adapter

def triage_waters(report, *, model_mean_b: float | None = None,
                  maps_lookup=None, model: int | None = None) -> dict:
    """`refine.waters.triage()` driven from a report path, in one step.

    `triage()` takes a row list. This builds one with `rows()` above and
    calls `triage()` with it.

    Returns the verdicts, the summary, the distribution the summary is
    computed over, and which of the criteria of `triage` could be applied.
    The distribution is returned beside the summary so that a summary
    statistic can be checked against it.
    """
    st = _state()
    rec = rows(report, model=model)
    out = {
        "what_this_is": (
            "depverdict.refine.waters.triage run on the rows of a "
            "validation report, with the evidence each verdict rests on "
            "and the distribution the criteria were computed over"),
        "source": rec["source"],
        "criteria": _criteria_nodes(None, None, st),
        # The report is not checked against a model on this route, and the
        # record states that as a NOT MEASURED node. The verdicts are keyed
        # by chain and residue number, so a report from a different model
        # would attach its density and its clash to whatever water carries
        # that number. This route takes no model and cannot test the
        # pairing; the coordinate route does.
        "report_matches_model": st.not_measured(
            "this route reads the report alone and no model was supplied, "
            "so whether the report describes the model you mean to act on "
            "was not tested. Verdicts are joined by chain and residue "
            "number and a report from another model would key onto it",
            "depverdict.refine.run.review_waters(model, "
            "validation_report=...), which binds the report to the model "
            "with depverdict.diagnose.run.bind_report_to_model and raises "
            "rather than reporting, because that path writes"),
    }
    if rec["source"]["format"] == "pdf":
        # Refused, although `rows` for a PDF is MEASURED. Every density
        # field is None on a PDF row, and `triage` reads None as "the
        # criterion does not fire", so every water would come back KEEP
        # from a run in which no density was consulted.
        why = ("a validation report PDF carries no per-residue density, "
               "so a water triage run on its rows would return KEEP for "
               "every water without having consulted any density at all")
        supply = ("the val-data XML from the same OneDep session, which "
                  "carries rscc, rsr, EDIAm and owab per residue")
        for k in ("n_waters", "verdicts", "summary", "distribution"):
            out[k] = st.not_measured(why, supply)
        out["not_measured"] = st.not_measured_index(out)
        return out

    if rec["rows"]["status"] != st.MEASURED:
        node = rec["rows"]
        for k in ("n_waters", "verdicts", "summary", "distribution"):
            out[k] = st.not_measured(node["reason"],
                                     node.get("what_would_supply_it"))
        out["not_measured"] = st.not_measured_index(out)
        return out

    from ..refine import waters as _waters
    all_rows = rec["rows"]["value"]
    water_rows = [r for r in all_rows if r["is_water"]]
    by = (f"depverdict.refine.waters.triage on "
          f"{pathlib.Path(rec['source']['path']).name}")

    floor = _waters._ediam_floor(all_rows)
    ceiling = _waters._b_ceiling(all_rows)
    out["criteria"] = _criteria_nodes(floor, ceiling, st)

    out["n_waters"] = st.measured(
        len(water_rows), by,
        note=("residues whose name is in "
              "depverdict.refine.waters.WATER_NAMES. Zero is a fact about "
              "the model and is not a verdict about its solvent"))

    if not water_rows:
        why = ("the report declares no water residue, so no verdict was "
               "produced. This is not a statement that the solvent is "
               "right: a model can carry no ordered water at a resolution "
               "where it should")
        supply = ("a report on a model that carries waters. "
                  "depverdict.refine.place_waters places them")
        for k in ("verdicts", "summary", "distribution"):
            out[k] = st.not_measured(why, supply)
        out["not_measured"] = st.not_measured_index(out)
        return out

    verdicts = _waters.triage(all_rows, model_mean_b=model_mean_b,
                              maps_lookup=maps_lookup)
    out["verdicts"] = st.measured(verdicts, by, n=len(verdicts))
    out["summary"] = st.measured(_waters.summarise(verdicts), by)
    out["distribution"] = st.measured(
        _distribution(water_rows, all_rows), by,
        note=("the distribution each criterion was computed over, beside "
              "the summary. `protein` is every non-water row, which is "
              "the comparison that decides whether a residue-level bar "
              "transfers to a single atom at all"))
    out["not_measured"] = st.not_measured_index(out)
    return out


def _criteria_nodes(floor, ceiling, st) -> dict:
    """Which of `triage`'s criteria could be applied, and the bar each used.

    A criterion that could not be applied is reported as NOT MEASURED.
    `_ediam_floor` and `_b_ceiling` return None below 20 waters, and the
    corresponding test in `triage` then does not fire. A verdict of KEEP
    from a run in which the density criterion did not run is a different
    verdict from one in which it did, and these nodes say which.
    """
    from ..refine import waters as _w
    fixed = {
        "clash_serious_overlap_A": (
            _w.CLASH_SERIOUS, "depverdict.refine.waters.CLASH_SERIOUS"),
        "clash_minor_overlap_A": (
            _w.CLASH_MINOR, "depverdict.refine.waters.CLASH_MINOR"),
        "rscc_poor": (_w.RSCC_POOR, "depverdict.refine.waters.RSCC_POOR"),
        "rsrz_poor": (_w.RSRZ_POOR, "depverdict.refine.waters.RSRZ_POOR"),
    }
    out = {k: st.measured(v, src,
                          note="this project's choice, not a standard")
           for k, (v, src) in fixed.items()}
    out["ediam_floor_this_entry"] = (
        st.measured(
            floor, "depverdict.refine.waters._ediam_floor",
            quantile=_w.EDIAM_RELATIVE_QUANTILE,
            note=("RELATIVE to this entry's own waters. A fixed bar "
                  "borrowed from residue-level practice does not "
                  "transfer: measured over 26 entries and 8,980 waters "
                  "it removes a median of 22 per cent, hardest where "
                  "the data is best"))
        if floor is not None else
        st.not_measured(
            f"fewer than 20 waters carry EDIAm, so "
            f"depverdict.refine.waters applies NO density criterion at "
            f"all. Every verdict below rests on the remaining evidence",
            "a model with at least 20 waters carrying EDIAm, which is "
            "the smallest set the bottom decile is taken over"))
    out["b_ceiling_this_entry"] = (
        st.measured(
            ceiling, "depverdict.refine.waters._b_ceiling",
            ratio=_w.B_RATIO_HIGH, min_waters=_w.B_MIN_WATERS,
            note=("B_RATIO_HIGH times the MEDIAN B of this entry's own "
                  "waters. Against the model mean B the same rule fires "
                  "hardest where the structure is best refined"))
        if ceiling is not None else
        st.not_measured(
            f"fewer than {_w.B_MIN_WATERS} waters carry a B factor, so "
            f"the B criterion was not applied",
            "a model with at least that many waters carrying owab"))
    return out


def _quantiles(values: list) -> dict:
    """The five-number summary, or an explicit statement of its absence.

    The result is never None and never an empty dict: a field that no
    row carries returns a NOT MEASURED node with the reason. `rsrz` on
    waters is the usual case, because the wwPDB computes it for standard
    amino acids and nucleotides only.
    """
    v = sorted(x for x in values if x is not None)
    if not v:
        return {"n": 0, "status": _state().NOT_MEASURED, "value": None,
                "reason": ("no row of this class carries this attribute, "
                           "so there is no distribution. This is not a "
                           "distribution of zeros")}
    n = len(v)

    def at(q):
        return v[min(n - 1, max(0, int(q * (n - 1))))]

    med = v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])
    return {"n": n, "min": v[0], "q1": at(0.25), "median": med,
            "q3": at(0.75), "max": v[-1]}


def _distribution(water_rows: list, all_rows: list) -> dict:
    protein = [r for r in all_rows if not r["is_water"]]
    fields = ("ediam", "rscc", "rsr", "rsrz", "owab", "opia", "natoms_eds")
    return {
        "waters": {f: _quantiles([r[f] for r in water_rows])
                   for f in fields},
        "protein": {f: _quantiles([r[f] for r in protein])
                    for f in fields},
        "note": ("`natoms_eds` is in here because it is the precondition "
                 "every residue-level density bar rests on. Where the "
                 "waters' distribution is a single atom and the "
                 "protein's is not, a bar calibrated on residues is "
                 "being applied to something it was not calibrated on, "
                 "whichever way the medians happen to run"),
    }
