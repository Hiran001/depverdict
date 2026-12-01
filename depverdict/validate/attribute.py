# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Which residues an outcome came from.

Two validation reports and the record of what an operation moved between
them are enough to say which residues a change came from, and
`attribute` is the one call that says it.

The record has two halves, and neither is an answer on its own.

  `sets`          what crossed a threshold. Every outlier the pair of
                  reports gained or lost, by class, each one marked
                  attributable or not to a residue the operation touched.
  `distribution`  what moved. The per-residue values themselves, before
                  and after, split by touched and untouched, as a
                  distribution rather than a count.

They answer different questions, and a count can report the opposite of
its own distribution. A threshold count over residues that all move
partway reports zero: on one measured pair of reports the real-space
outlier count rose while most of the residues the operation moved
improved, and none crossed below 2.0 because every one of them started
above it. So `attribute` computes
both, always returns both, and `require_both=True` raises rather than
return one.

A per-residue score is not a constant when the model changes anywhere.
On the same pair, most of the residues the operation never touched
changed their RSRZ on byte-identical coordinates, because moving a
few dozen atoms rebuilds Fc everywhere and every residue is rescored. So "this
residue was not touched" is not evidence that a change at it is not the
operation's doing, and the record carries each run's own number in
`distribution.<quantity>.untouched.values_changed`. `attributable:
false` is therefore not exculpation. What can exculpate is the symmetry
of the untouched distribution, improved and worsened in near balance on
that pair, which is in the record beside it.

Not established:

  * Causation. An entry in a residue the operation touched is consistent
    with the operation having caused it and is not proof: the whole map
    is rebuilt, so a touched residue's map-derived score moves for the
    same global reason an untouched one's does. The discrete geometric
    classes (clash, rotamer, bond, angle, plane) are local facts about
    named atoms and are the stronger evidence; the real-space classes
    are not.
  * That a flag is wrong. A validation flag can be correct, and an
    operation that drives a correct flag down is cosmetic. Nothing here
    distinguishes the two.
  * Anything about a class neither report assesses. Such a class is NOT
    MEASURED here, never zero.

Every measurement is a node of the shape
`{"status": "MEASURED", "value", "measured_by"}` or
`{"status": "NOT MEASURED", "value": None, "reason",
"what_would_supply_it"}`, taken from `depverdict.orchestrate.state` rather
than re-declared here so the two records scan identically. There is no
bare value anywhere and `record["not_measured"]` lists every absence by
path.

An import constraint on this package's `__init__`:
`depverdict.orchestrate.state` imports `depverdict.validate.molprobity`.
Nothing cycles as the package stands, and `tests/test_attribute.py`
imports the two in both orders. Adding `from . import attribute` to
`depverdict/validate/__init__.py` would cycle: state would be
half-initialised when attribute asked it for `measured`. The submodule
is therefore imported by name, as the test does, or lazily from inside
a function.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import pathlib
import statistics

import gemmi

from .. import symmetry as _symmetry
from ..diagnose import valreport as _valreport
from ..orchestrate.state import (MEASURED, NOT_MEASURED, measured,
                                 not_measured, not_measured_index, walk)

__all__ = [
    "attribute", "touched_residues", "parse_identifier", "parse_residue_id",
    "headline", "AttributionError", "AttributionInputError",
    "AttributionIncomplete", "BARS", "CLASSES", "OPERATION_KINDS",
    "QUANTITIES",
]


class AttributionError(Exception):
    """Base for every refusal this module makes."""


class AttributionInputError(AttributionError):
    """A declared input could not be used, so nothing was attributed.

    Raised rather than worked around. A residue identifier that cannot be
    parsed, an edit record without the field that names what moved, or an
    operation kind outside the declared vocabulary are each a silent drop
    if swallowed, and a silent drop makes an attribution look complete
    when it is not.
    """


class AttributionIncomplete(AttributionError):
    """`require_both=True` and one of the two halves was not measured."""


# ----------------------------------------------------------------- bars
# Every threshold this module applies is here, with its provenance. A
# threshold is a published standard only where its provenance says so.

#: The wwPDB validation report's own bar for a real-space outlier:
#: `percent-RSRZ-outliers` in the Entry element counts residues above it.
RSRZ_OUTLIER = 2.0

#: How close a polymer residue has to sit to an added residue before the
#: operation that added it counts as having touched the polymer residue.
#: Chosen in this package, a little beyond hydrogen-bonding range (3.2 A
#: in `place_waters`), so that a residue that neighbours a placed water
#: is included. It is a radius, not a bond: it says "near", and near is
#: all the attribution claims.
DEFAULT_CONTACT_RADIUS_A = 4.0

#: Lists in the record are capped at this many names so one call cannot
#: emit a megabyte. A capped list always carries its true count and a
#: `names_truncated` flag beside it, so that it is not read as a total.
NAME_CAP = 500

BARS = {
    "rsrz_outlier": {
        "value": RSRZ_OUTLIER,
        "provenance": ("the wwPDB validation report's own bar. Its "
                       "percent-RSRZ-outliers counts residues above it"),
    },
    "contact_radius_A": {
        "value": DEFAULT_CONTACT_RADIUS_A,
        "provenance": ("chosen in this package, a "
                       "little beyond the 3.2 A hydrogen-bond bar "
                       "depverdict.refine.place_waters applies, so a "
                       "neighbouring residue is included. Overridden per "
                       "call by operation['contact_radius_A']"),
    },
    "name_cap": {
        "value": NAME_CAP,
        "provenance": ("this module, to bound output size. Every capped "
                       "list states its true count and sets "
                       "names_truncated"),
    },
}

# ------------------------------------------------------------- vocabulary

#: The classes compared. Three are per-residue, three are geometry
#: outliers carrying their own atoms, and one is a contact between two
#: named atoms.
CLASSES = ("ramachandran", "rotamer", "rsrz_over_2",
           "bond", "angle", "plane", "clash_pair")

PER_RESIDUE_CLASSES = ("ramachandran", "rotamer", "rsrz_over_2")
GEOMETRY_CLASSES = ("bond", "angle", "plane")

#: How the touched set may be declared. A kind outside this list is
#: refused with the list, so a caller that guesses gets told what to say.
OPERATION_KINDS = ("residues", "edit_record", "added_residues")

#: The per-residue quantities a distribution can be taken over, and which
#: direction is worse. The direction decides which row survives when a
#: residue carries more than one alternate conformation, because the
#: report writes one row per conformer and the model holds them in one
#: residue.
QUANTITIES = {
    "rsrz": {"worse": "higher",
             "what": "real-space R z-score, wwPDB's own",
             "outlier_bar": RSRZ_OUTLIER},
    "rscc": {"worse": "lower",
             "what": "real-space correlation coefficient", "outlier_bar": None},
    "rsr": {"worse": "higher",
            "what": "real-space R", "outlier_bar": None},
    "ediam": {"worse": "lower",
              "what": ("EDIAm, a residue-level electron-density support "
                       "measure. ITS BARS DO NOT TRANSFER TO SINGLE "
                       "ATOMS: a residue-level EDIAm bar applied to the "
                       "placed waters of one structure called about a "
                       "third of them unsupported while their median was "
                       "HIGHER than the protein's in the same structure"),
              "outlier_bar": None},
    "owab": {"worse": "higher",
             "what": ("occupancy-weighted average B. A property of the "
                      "model, not a quality measure: a fall in it is not "
                      "an improvement"),
             "outlier_bar": None},
}


# ------------------------------------------------------------- utilities

def _digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while (b := fh.read(1 << 20)):
            h.update(b)
    return h.hexdigest()[:12]


def _names(items) -> dict:
    """A list of names with its true count, capped for size only."""
    items = list(items)
    return {"n": len(items), "names": items[:NAME_CAP],
            "names_truncated": len(items) > NAME_CAP}


def _key_str(key) -> str:
    chain, num, icode = key
    return f"{chain}/{num}{icode}"


def _dist(values, nd: int = 4) -> dict:
    """A distribution, never a lone summary.

    A summary statistic can report the opposite of its own distribution,
    so the mean and median are emitted with the quartiles and extremes.
    """
    v = sorted(float(x) for x in values)
    if not v:
        return {"n": 0}
    return {"n": len(v),
            "min": round(v[0], nd),
            "q1": round(v[len(v) // 4], nd),
            "median": round(statistics.median(v), nd),
            "q3": round(v[(3 * len(v)) // 4], nd),
            "max": round(v[-1], nd),
            "mean": round(statistics.fmean(v), nd)}


# --------------------------------------------------------- identifiers

def _strip_altloc(tail: str) -> tuple:
    """`217[A]` -> (`217`, `A`). The brackets are the report's spelling.

    The alternate location indicator is deliberately not in the key, the
    same choice `ValidationReport.key_of` makes: a report carries one row
    per conformer and a model holds them in one residue, so including it
    would fail to join rather than join wrongly. It is returned beside the
    key so a caller can see there was one.
    """
    if "[" in tail and tail.endswith("]"):
        head, _, alt = tail.partition("[")
        return head.strip(), alt[:-1].strip()
    return tail, ""


def parse_residue_id(text) -> dict:
    """One residue identifier, as a mapping or in either printed spelling.

    Two spellings are read:

        `A/41`, `A/52A`, `A/217[A]`      this package's comparison output
        `1:A:217[A]:ARG:HH11`            the wwPDB report's own rows

    The colon form is read as model:chain:number:resname:atom with five
    fields, model:chain:number:resname with four and chain:number:resname
    with three. It carries the component name, so a water or a ligand is
    identifiable from it; the slash form does not, and nothing in this
    module infers a component type from a slash identifier.

    Returns a verdict, never a bare key. `{"status": "PARSED", "key":
    (chain, resnum, icode), "altloc", "resname"}` or `{"status":
    "UNPARSED", "reason": ...}`. An identifier that cannot be read is
    reported as unparsed by every caller in this module and is never
    omitted, because an attribution computed over a subset of the
    entries reads exactly like one computed over all of them.
    """
    if isinstance(text, dict):
        try:
            chain = str(text["chain"])
            num = int(text["resnum"] if "resnum" in text else text["seqid"])
        except (KeyError, TypeError, ValueError):
            return {"status": "UNPARSED", "input": text,
                    "reason": ("a residue given as a mapping needs 'chain' "
                               "and 'resnum' (or 'seqid'); keys present: "
                               f"{sorted(text)}")}
        icode = str(text.get("icode") or "").strip()
        return {"status": "PARSED", "input": text, "key": (chain, num, icode),
                "altloc": str(text.get("altloc")
                              or text.get("altcode") or "").strip(),
                "resname": text.get("resname") or text.get("comp"),
                "atom_or_icode_field": text.get("atom")}

    raw = str(text).strip()
    if not raw:
        return {"status": "UNPARSED", "input": text,
                "reason": "empty identifier"}
    if ":" in raw and "/" not in raw:
        return _parse_colon_id(raw, text)
    bits = raw.split("/")
    if len(bits) < 2:
        return {"status": "UNPARSED", "input": text,
                "reason": ("no '/' separator, so the chain and the residue "
                           "number cannot be told apart")}
    chain = bits[0].strip()
    tail, altloc = _strip_altloc(bits[1].strip())
    if not chain:
        return {"status": "UNPARSED", "input": text,
                "reason": "the chain field is empty"}
    # `100A` is residue 100 with insertion code A. The digits lead; what
    # follows them is the insertion code. A number with nothing before the
    # code, or a code longer than one character, is not a residue id.
    digits = ""
    for ch in tail:
        if ch.isdigit() or (ch == "-" and not digits):
            digits += ch
        else:
            break
    icode_inline = tail[len(digits):].strip()
    if not digits or digits == "-":
        return {"status": "UNPARSED", "input": text,
                "reason": f"{tail!r} does not begin with a residue number"}
    if len(icode_inline) > 1 or (icode_inline and not icode_inline.isalpha()):
        return {"status": "UNPARSED", "input": text,
                "reason": (f"{icode_inline!r} follows the residue number and "
                           "is not a single-letter insertion code")}
    icode = icode_inline
    third = bits[2].strip() if len(bits) > 2 else ""
    if third and not icode and len(third) == 1 and third.isalpha():
        # Ambiguous by construction, and reported rather than guessed.
        # `A/100/A` is residue A/100 insertion code A under the
        # per-residue spelling and atom A of residue A/100 under the
        # contact spelling. The string does not carry which, so the
        # caller has to say; `parse_identifier` does, from the class.
        return {"status": "UNPARSED", "input": text,
                "reason": ("a one-letter third field is an insertion code "
                           "in the per-residue spelling and an atom name "
                           "in the contact spelling, and this identifier "
                           "does not say which. Pass the class to "
                           "parse_identifier, or give a mapping"),
                "ambiguous": True,
                "altloc": altloc, "resname": None,
                "key_if_icode": (chain, int(digits), third),
                "key_if_atom": (chain, int(digits), "")}
    return {"status": "PARSED", "input": text,
            "key": (chain, int(digits), icode),
            "altloc": altloc, "resname": None,
            "atom_or_icode_field": third or None}


def _parse_colon_id(raw: str, original) -> dict:
    """The wwPDB report's own spelling, `1:A:217[A]:ARG:HH11`."""
    bits = [b.strip() for b in raw.split(":")]
    if len(bits) >= 5:
        chain, numspec, resname, atom = bits[1], bits[2], bits[3], bits[4]
    elif len(bits) == 4:
        chain, numspec, resname, atom = bits[1], bits[2], bits[3], None
    elif len(bits) == 3:
        chain, numspec, resname, atom = bits[0], bits[1], bits[2], None
    else:
        return {"status": "UNPARSED", "input": original,
                "reason": (f"{len(bits)} colon-separated fields. This reader "
                           "knows model:chain:number:resname:atom (5), "
                           "model:chain:number:resname (4) and "
                           "chain:number:resname (3)")}
    numspec, altloc = _strip_altloc(numspec)
    digits = ""
    for ch in numspec:
        if ch.isdigit() or (ch == "-" and not digits):
            digits += ch
        else:
            break
    icode = numspec[len(digits):].strip()
    if not digits or digits == "-":
        return {"status": "UNPARSED", "input": original,
                "reason": f"{numspec!r} does not begin with a residue number"}
    if len(icode) > 1 or (icode and not icode.isalpha()):
        return {"status": "UNPARSED", "input": original,
                "reason": (f"{icode!r} follows the residue number and is not "
                           "a single-letter insertion code")}
    if not chain:
        return {"status": "UNPARSED", "input": original,
                "reason": "the chain field is empty"}
    return {"status": "PARSED", "input": original,
            "key": (chain, int(digits), icode),
            "altloc": altloc, "resname": resname or None,
            "atom_or_icode_field": atom}


def parse_identifier(text, *, cls: str | None = None) -> dict:
    """Every residue named in one comparison entry, with the class to
    disambiguate the third field.

    The spellings this reads, which are the ones this package's report
    comparison emits:

        `A/41/`                a per-residue entry, third field the icode
        `A/52/A`               the same, with insertion code A
        `A/41 C-N-CA`          a geometry outlier, residue then atoms
        `A/63/C <-> A/63/OD1`  a contact, third field an atom name

    The class is needed because the third field is an insertion code in
    the first spelling and an atom name in the last, and a single letter
    is a valid value of both. Without the class a one-letter third field
    is reported as ambiguous rather than guessed: a guess would attach
    one residue's evidence to another.

    A ligand or a water parses like any other residue. The string form
    carries no component name, so it cannot say whether `A/301` is a
    ligand, a water or an amino acid; `attribute` does not use the string
    form for that reason, and reads the structured rows instead.
    """
    out = {"entry": text, "class": cls, "residues": [], "sides": [],
           "unparsed": []}
    parts = list(str(text).split("<->"))
    for part in parts:
        part = part.strip()
        if not part:
            out["unparsed"].append({"input": part,
                                    "reason": "empty side of a contact"})
            continue
        # A geometry entry is `A/41 C-N-CA`: the atoms follow a space.
        head = part.split(" ")[0]
        res = parse_residue_id(head)
        if res["status"] != "PARSED":
            if res.get("ambiguous") and cls:
                key = (res["key_if_icode"]
                       if cls in PER_RESIDUE_CLASSES + GEOMETRY_CLASSES
                       else res["key_if_atom"])
                out["residues"].append(key)
                out["sides"].append({"key": key, "resname": None,
                                     "altloc": res.get("altloc", ""),
                                     "component": _component_kind(None),
                                     "disambiguated_by_class": cls})
                continue
            out["unparsed"].append(res)
            continue
        out["residues"].append(res["key"])
        out["sides"].append({"key": res["key"],
                             "resname": res.get("resname"),
                             "altloc": res.get("altloc", ""),
                             "component": _component_kind(res.get("resname"))})
    out["status"] = ("PARSED" if out["residues"] and not out["unparsed"]
                     else "PARTIAL" if out["residues"] else "UNPARSED")
    return out


def _component_kind(resname) -> str:
    """polymer, water, other, or unknown when the spelling omits the name.

    A slash identifier carries no component name, so `A/301` could be an
    amino acid, a ligand or a water and this returns "unknown from the
    identifier". That is the reason `attribute` reads the reports' rows
    rather than their printed identifiers.
    """
    if not resname:
        return "unknown from the identifier"
    info = gemmi.find_tabulated_residue(str(resname).strip().upper())
    if info is None:
        return "other (not in the tabulated components)"
    if info.is_water():
        return "water"
    if info.is_amino_acid() or info.is_nucleic_acid():
        return "polymer"
    return "other"


# ------------------------------------------------------------- reports

def _merged_rows(vr) -> dict:
    """Report rows keyed by residue identity, conformers merged.

    The report writes one row per conformer and the model holds one
    residue, so the rows are merged on `ValidationReport.key_of`, which
    deliberately excludes the alternate location indicator. The worse
    figure survives for each quantity, in the direction `QUANTITIES`
    declares, and `n_rows` records that there was more than one so a
    reader can see it.
    """
    out: dict = {}
    for r in vr.residues():
        if r.get("resnum") is None:
            continue
        key = vr.key_of(r)
        cur = out.get(key)
        if cur is None:
            out[key] = {**r, "n_rows": 1,
                        "altcodes": [r.get("altcode", "")],
                        "clash_ids": list(r.get("clash_ids") or [])}
            continue
        cur["n_rows"] += 1
        cur["altcodes"].append(r.get("altcode", ""))
        for q, spec in QUANTITIES.items():
            new, old = r.get(q), cur.get(q)
            if new is None:
                continue
            if old is None:
                cur[q] = new
            elif spec["worse"] == "higher":
                cur[q] = max(old, new)
            else:
                cur[q] = min(old, new)
        for flag in ("rama", "rota"):
            if r.get(flag) == "OUTLIER":
                cur[flag] = "OUTLIER"
        cur["n_clashes"] = max(cur.get("n_clashes", 0), r.get("n_clashes", 0))
        cur["clash_ids"] = sorted(set(cur["clash_ids"])
                                  | set(r.get("clash_ids") or []))
    return out


def _entries(vr, rows: dict) -> dict:
    """Every flagged entry in one report, by class, as structured items.

    Built from the report's own elements and not from a printed string,
    so nothing has to be re-parsed and nothing is capped on the way in.
    An item is `{"id", "residues", "detail"}` where `residues` is a list
    of residue keys: one for a per-residue or geometry class, two for a
    contact.
    """
    out = {cls: {} for cls in CLASSES}
    for key, r in rows.items():
        if r.get("rama") == "OUTLIER":
            out["ramachandran"][(key,)] = {
                "id": _key_str(key), "residues": [key],
                "detail": {"resname": r.get("resname")}}
        if r.get("rota") == "OUTLIER":
            out["rotamer"][(key,)] = {
                "id": _key_str(key), "residues": [key],
                "detail": {"resname": r.get("resname")}}
        if r.get("rsrz") is not None and r["rsrz"] > RSRZ_OUTLIER:
            out["rsrz_over_2"][(key,)] = {
                "id": _key_str(key), "residues": [key],
                "detail": {"resname": r.get("resname"), "rsrz": r["rsrz"]}}
    geo = vr.geometry_outliers()
    for cls in GEOMETRY_CLASSES:
        for o in geo[cls]:
            if o.get("resnum") is None:
                continue
            key = vr.key_of(o)
            atoms = tuple(o.get("atoms") or ())
            out[cls][(key, atoms)] = {
                "id": f"{_key_str(key)} {'-'.join(atoms)}",
                "residues": [key],
                "detail": {"resname": o.get("resname"), "atoms": list(atoms),
                           "observed": o.get("observed"), "z": o.get("z")}}
    cp = vr.clash_pairs()
    for p in cp["pairs"]:
        a, b = p["atom_1"], p["atom_2"]
        if a.get("resnum") is None or b.get("resnum") is None:
            continue
        ka, kb = vr.key_of(a), vr.key_of(b)
        side_a = (ka, a.get("atom", ""))
        side_b = (kb, b.get("atom", ""))
        ident = tuple(sorted((side_a, side_b), key=str))
        out["clash_pair"][ident] = {
            "id": (f"{_key_str(ident[0][0])}/{ident[0][1]} <-> "
                   f"{_key_str(ident[1][0])}/{ident[1][1]}"),
            "residues": [ka, kb],
            "detail": {"dist": p.get("dist"), "clashmag": p.get("clashmag")}}
    return out, cp


def _assessed(vr, rows: dict, cls: str, entries: dict) -> dict:
    """Whether a report assessed a class, which zero does not say.

    A class a report does not assess is not a class it found clean. For
    the three per-residue classes the report writes the attribute on
    every row it scored, so presence of the attribute settles it. For a
    geometry outlier and a contact only the outliers appear, so zero is
    ambiguous and the entry-level clashscore is consulted for contacts.
    """
    if cls == "rsrz_over_2":
        n = sum(1 for r in rows.values() if r.get("rsrz") is not None)
        return {"assessed": n > 0, "n_rows_carrying_the_measure": n,
                "how": "rows carrying an rsrz attribute"}
    if cls in ("ramachandran", "rotamer"):
        attr = "rama" if cls == "ramachandran" else "rota"
        n = sum(1 for r in rows.values() if (r.get(attr) or "").strip())
        return {"assessed": n > 0, "n_rows_carrying_the_measure": n,
                "how": f"rows carrying a {attr} attribute"}
    if cls == "clash_pair":
        cs = vr.summary().get("clashscore")
        return {"assessed": bool(entries) or cs is not None,
                "n_rows_carrying_the_measure": len(entries),
                "how": ("contacts declared, or an entry-level clashscore "
                        "which is written whether or not any contact was "
                        "found")}
    return {"assessed": bool(entries),
            "n_rows_carrying_the_measure": len(entries),
            "how": ("outliers declared. A report writes only the outliers "
                    "of this class, so NONE is indistinguishable from NOT "
                    "ASSESSED and this module reports it as not measured "
                    "rather than as clean")}


# ------------------------------------------------- the touched set

def _residues_from_list(items) -> tuple:
    keys, unparsed = [], []
    for it in items:
        res = parse_residue_id(it)
        if res["status"] == "PARSED":
            keys.append(res["key"])
        else:
            unparsed.append(res)
    return keys, unparsed


def _touched_from_edit_record(rec, source: str) -> dict:
    """The residues an edit record says were moved, and the accounting.

    Where the record carries `n_targets` and `operations_declined`, the
    accounting reports whether the targets close. A target appearing in
    neither the applied nor the declined list has no row, so the record
    establishes nothing about it. That count is reported as
    `n_unaccounted` (about a tenth of the targets in one measured
    record). Without those
    two fields the accounting is None.
    """
    if "operations_applied" not in rec:
        raise AttributionInputError(
            "this edit record carries no 'operations_applied', so it does "
            "not say what moved. Keys present: "
            f"{sorted(rec)}  (source: {source})")
    applied = rec["operations_applied"] or []
    keys, unparsed = [], []
    for op in applied:
        res = parse_residue_id(op if isinstance(op, dict) else str(op))
        if res["status"] == "PARSED":
            keys.append(res["key"])
        else:
            unparsed.append({**res, "input": op})
    if unparsed:
        raise AttributionInputError(
            f"{len(unparsed)} of {len(applied)} applied operations in "
            f"{source} do not name a residue this module can read. The "
            f"first is {unparsed[0]['input']!r}: {unparsed[0]['reason']}")
    declined = rec.get("operations_declined")
    n_targets = rec.get("n_targets")
    account = None
    if n_targets is not None and declined is not None:
        n_un = int(n_targets) - len(applied) - len(declined)
        account = {
            "n_targets": int(n_targets), "n_applied": len(applied),
            "n_declined": len(declined), "n_unaccounted": n_un,
            "unaccounted_means": (
                "targets in neither the applied nor the declined list. The "
                "record carries no row for them, so whether they were "
                "examined is not established by it"),
            "closes": n_un == 0}
    return {"keys": keys, "accounting": account,
            "atoms_moved": rec.get("atoms_moved")}


def _touched_from_added(added_keys, model_after: str,
                        radius: float) -> dict:
    """Polymer residues within `radius` of an added residue's atoms.

    An operation that adds atoms moves nothing, so there is no moved set
    and attribution has to be by proximity instead. The distance is
    symmetry aware through `depverdict.symmetry.neighbor_search` and
    `find_nearest_pbc_image`: a raw distance to a symmetry neighbour is
    the distance to a different place, and in one measurement it missed
    4 of 4 symmetry-mediated water contacts.

    Proximity is not causation, and this is the weakest of the three
    derivations. It says a residue is near something new, which is a
    reason to look, not evidence that the new thing changed it.
    """
    st = gemmi.read_structure(str(model_after))
    st.setup_entities()
    st.remove_hydrogens()
    model = st[0]
    wanted = set(added_keys)
    found, atoms = set(), []
    for ch in model:
        for res in ch:
            key = (ch.name, res.seqid.num, (res.seqid.icode or "").strip())
            if key in wanted:
                found.add(key)
                atoms += [(key, a) for a in res]
    not_found = sorted(wanted - found)
    if not found:
        raise AttributionInputError(
            f"none of the {len(wanted)} added residue(s) is in "
            f"{model_after}. Nothing could be measured from, so nothing "
            f"was attributed. First missing: {not_found[:3]}")
    ns = _symmetry.neighbor_search(st, radius)
    touched: dict = {}
    for key, atom in atoms:
        for mark in ns.find_atoms(atom.pos, "\0", radius=radius):
            cra = mark.to_cra(model)
            info = gemmi.find_tabulated_residue(cra.residue.name)
            if not (info and (info.is_amino_acid() or info.is_nucleic_acid())):
                continue
            other = (cra.chain.name, cra.residue.seqid.num,
                     (cra.residue.seqid.icode or "").strip())
            if other in wanted:
                continue
            d = st.cell.find_nearest_pbc_image(
                atom.pos, cra.atom.pos, mark.image_idx).dist()
            if d > radius:
                continue
            prev = touched.get(other)
            via_sym = mark.image_idx != 0
            if prev is None or d < prev["distance_A"]:
                touched[other] = {"distance_A": round(d, 3),
                                  "nearest_added": _key_str(key),
                                  "via_symmetry_image": via_sym}
            elif not via_sym:
                prev["via_symmetry_image"] = False
    return {"keys": sorted(touched),
            "contacts": {_key_str(k): v for k, v in sorted(touched.items())},
            "added_found": sorted(found), "added_not_found": not_found,
            "n_via_symmetry_only": sum(1 for v in touched.values()
                                       if v["via_symmetry_image"]),
            "radius_A": radius}


def touched_residues(operation: dict, *, before_keys=None,
                     after_keys=None) -> dict:
    """The residues an operation touched, as a MEASURED node.

    `operation` is one mapping with a `kind` from `OPERATION_KINDS`:

      {"kind": "residues", "residues": ["A/41", "B/17", ...]}
          what the operation moved, declared outright. An empty list is
          accepted and is a declaration that the operation moved nothing;
          it is recorded as `declared_empty` so a reader can tell it from
          a set that was not supplied.

      {"kind": "edit_record", "path": "...real_space_edits.json"}
          or {"kind": "edit_record", "record": {...}}. The residues under
          `operations_applied`, plus the target accounting.

      {"kind": "added_residues", "model_after": "...cif",
       "residues": ["A/290", ...] or omitted,
       "contact_radius_A": 4.0}
          an operation that added residues rather than moving any. The
          touched set is the polymer residues within the radius. With
          `residues` omitted it is derived from the two reports as the
          residues scored in the second and not the first, and that
          derivation is recorded.

    Raises `AttributionInputError` rather than returning an empty set,
    for an unknown kind, an unreadable residue identifier or an edit
    record that does not say what moved. An empty set returned for a bad
    input would read exactly like an operation that moved nothing.
    """
    if not isinstance(operation, dict):
        raise AttributionInputError(
            f"`operation` must be a mapping with a 'kind' from "
            f"{list(OPERATION_KINDS)}, not {type(operation).__name__}")
    kind = operation.get("kind")
    if kind not in OPERATION_KINDS:
        raise AttributionInputError(
            f"operation kind {kind!r} is not one of {list(OPERATION_KINDS)}")

    if kind == "residues":
        if "residues" not in operation:
            raise AttributionInputError(
                "kind 'residues' needs a 'residues' list. Pass [] to "
                "declare that the operation moved nothing")
        keys, unparsed = _residues_from_list(operation["residues"] or [])
        if unparsed:
            raise AttributionInputError(
                f"{len(unparsed)} declared residue identifier(s) could not "
                f"be read, the first {unparsed[0]['input']!r}: "
                f"{unparsed[0]['reason']}")
        node = measured(
            sorted({_key_str(k) for k in keys}),
            "the caller's declared list of moved residues",
            keys=[list(k) for k in sorted(set(keys))],
            derivation="declared outright by the caller",
            declared_empty=not keys, source="declared",
            means_moved=True)
        if not keys:
            node["declared_empty_means"] = (
                "the caller states this operation moved no residue. "
                "Nothing can be attributable to it, and that is a fact "
                "about the operation, NOT a finding that the changes "
                "between the two reports came from elsewhere")
        return node

    if kind == "edit_record":
        if "record" in operation:
            rec, source = operation["record"], "the record passed inline"
        elif operation.get("path"):
            p = pathlib.Path(operation["path"]).expanduser()
            if not p.exists():
                raise AttributionInputError(
                    f"edit record {p} is not on this machine, so what the "
                    f"operation moved is unknown and nothing was attributed")
            rec, source = json.loads(p.read_text()), str(p)
        else:
            raise AttributionInputError(
                "kind 'edit_record' needs 'path' or 'record'")
        got = _touched_from_edit_record(rec, source)
        keys = got["keys"]
        node = measured(
            sorted({_key_str(k) for k in keys}),
            f"operations_applied in {source}",
            keys=[list(k) for k in sorted(set(keys))],
            derivation=("the residues the edit record says were moved, "
                        "from its operations_applied list"),
            declared_empty=not keys, source="declared",
            means_moved=True,
            atoms_moved=got["atoms_moved"],
            target_accounting=got["accounting"])
        if got["accounting"] and not got["accounting"]["closes"]:
            node["target_accounting_warning"] = (
                f"{got['accounting']['n_unaccounted']} of "
                f"{got['accounting']['n_targets']} targets appear in "
                f"neither the applied nor the declined list, so this "
                f"record accounts for "
                f"{got['accounting']['n_applied'] + got['accounting']['n_declined']}"
                f" of them")
        return node

    # kind == "added_residues"
    model_after = operation.get("model_after")
    if not model_after:
        return not_measured(
            "kind 'added_residues' needs 'model_after': the touched set is "
            "a distance and there is nothing to measure a distance in",
            "the path of the coordinate file the second report describes")
    if not pathlib.Path(str(model_after)).expanduser().exists():
        return not_measured(
            f"the model {model_after} is not on this machine, so no "
            f"distance could be measured and nothing was attributed",
            "the coordinate file the second report describes")
    radius = float(operation.get("contact_radius_A")
                   or DEFAULT_CONTACT_RADIUS_A)
    if "residues" in operation and operation["residues"] is not None:
        added, unparsed = _residues_from_list(operation["residues"])
        how = "the caller's declared list of added residues"
        if unparsed:
            raise AttributionInputError(
                f"{len(unparsed)} added residue identifier(s) could not be "
                f"read, the first {unparsed[0]['input']!r}: "
                f"{unparsed[0]['reason']}")
    else:
        if before_keys is None or after_keys is None:
            raise AttributionInputError(
                "kind 'added_residues' with no 'residues' derives them from "
                "the two reports, and no report keys were supplied")
        added = sorted(set(after_keys) - set(before_keys))
        how = ("derived from the pair of reports: residues the second "
               "scores and the first does not")
    if not added:
        return measured(
            [], f"{how}; it is empty",
            keys=[], derivation=how, declared_empty=True,
            source="declared", means_moved=False,
            declared_empty_means=(
                "no residue was added between the two reports, so there is "
                "no proximity set. This is a fact about the operation, not "
                "a finding about the changes"))
    got = _touched_from_added([tuple(k) for k in added],
                              str(pathlib.Path(str(model_after)).expanduser()),
                              radius)
    node = measured(
        [_key_str(k) for k in got["keys"]],
        (f"polymer residues within {radius} A of an added residue in "
         f"{pathlib.Path(str(model_after)).name}, symmetry aware"),
        keys=[list(k) for k in got["keys"]],
        derivation=(f"{how}; touched = polymer residues within "
                    f"{radius} A of any atom of one of them"),
        declared_empty=not got["keys"], source="measured",
        means_moved=False,
        proximity_not_causation=(
            "an added residue moves nothing. A residue in this set is NEAR "
            "something new, which is a reason to look and is not evidence "
            "that the new thing changed it"),
        added_residues=_names([_key_str(k) for k in added]),
        added_not_found_in_model=_names(
            [_key_str(k) for k in got["added_not_found"]]),
        contacts=got["contacts"],
        n_touched_via_symmetry_image_only=got["n_via_symmetry_only"],
        radius_A=radius,
        radius_provenance=BARS["contact_radius_A"]["provenance"])
    return node


# ------------------------------------------------------- the two halves

def _sets_half(before_vr, after_vr, before_rows, after_rows,
               touched: set | None) -> dict:
    """What crossed a threshold, by class, each entry attributed.

    Half an answer. It cannot say whether the values moved, and an
    operation that moves every member of a set partway across a line
    reports zero here. It is never returned without `_distribution_half`
    beside it.
    """
    b_entries, b_cp = _entries(before_vr, before_rows)
    a_entries, a_cp = _entries(after_vr, after_rows)
    out = {
        "what_this_answers": "what crossed a threshold between the reports",
        "not_sufficient_alone": (
            "a count over a threshold cannot say whether the values moved. "
            "On one measured pair it read none cleared while most of the "
            "residues the operation moved improved. Read "
            "it beside `distribution`"),
        "classes": {}, "totals": {},
        "unpaired_contacts": {
            "before": b_cp["n_unpaired"], "after": a_cp["n_unpaired"],
            "means": ("a contact whose id appears once in the XML has a "
                      "partner outside the modelled subgroups, most often a "
                      "symmetry mate. It is not in the pair comparison")},
    }
    tot = {"n_new": 0, "n_cleared": 0, "n_new_attributable": 0,
           "n_cleared_attributable": 0, "n_classes_measured": 0,
           "n_classes_not_measured": 0}
    for cls in CLASSES:
        b_ass = _assessed(before_vr, before_rows, cls, b_entries[cls])
        a_ass = _assessed(after_vr, after_rows, cls, a_entries[cls])
        if not (b_ass["assessed"] and a_ass["assessed"]):
            out["classes"][cls] = not_measured(
                ("this class is not assessed by "
                 f"{'both reports' if not (b_ass['assessed'] or a_ass['assessed']) else 'one of the two reports'}"
                 f": {b_ass['how']}. A class a report does not assess is "
                 f"not a class it found clean"),
                ("a validation report that declares this class, or an "
                 "element of it in one of these two"),
                assessed={"before": b_ass, "after": a_ass})
            tot["n_classes_not_measured"] += 1
            continue
        tot["n_classes_measured"] += 1
        bk, ak = set(b_entries[cls]), set(a_entries[cls])
        rows = {}
        for kind, ident_set, src in (("new", ak - bk, a_entries[cls]),
                                     ("cleared", bk - ak, b_entries[cls])):
            items = []
            for ident in sorted(ident_set, key=str):
                item = src[ident]
                res = [tuple(r) for r in item["residues"]]
                hit = ([_key_str(r) for r in res if r in touched]
                       if touched is not None else [])
                items.append({
                    "id": item["id"],
                    "residues": [_key_str(r) for r in res],
                    "touched_residues": hit,
                    "attributable": bool(hit),
                    "detail": item["detail"]})
            rows[kind] = items
        n_new_att = sum(1 for i in rows["new"] if i["attributable"])
        n_cl_att = sum(1 for i in rows["cleared"] if i["attributable"])
        out["classes"][cls] = measured(
            {"before": len(bk), "after": len(ak),
             "n_cleared": len(bk - ak), "n_survived": len(bk & ak),
             "n_new": len(ak - bk),
             "n_new_attributable": n_new_att,
             "n_cleared_attributable": n_cl_att},
            "the two reports' own elements, matched on identity",
            new=rows["new"][:NAME_CAP], cleared=rows["cleared"][:NAME_CAP],
            lists_truncated=(len(rows["new"]) > NAME_CAP
                             or len(rows["cleared"]) > NAME_CAP),
            assessed={"before": b_ass, "after": a_ass})
        tot["n_new"] += len(ak - bk)
        tot["n_cleared"] += len(bk - ak)
        tot["n_new_attributable"] += n_new_att
        tot["n_cleared_attributable"] += n_cl_att
    tot["n_changed_entries"] = tot["n_new"] + tot["n_cleared"]
    out["totals"] = tot
    return out


def _distribution_half(before_rows, after_rows, touched: set | None,
                       quantities) -> dict:
    """What moved: the per-residue values, split by touched and untouched.

    Half an answer. It cannot say what crossed a line, and a set of
    residues can improve on every member while the outlier count rises.
    It is never returned without `_sets_half` beside it.
    """
    out = {
        "what_this_answers": ("how the per-residue values themselves moved, "
                              "as a distribution rather than a count"),
        "not_sufficient_alone": (
            "a distribution cannot say what crossed a threshold, and a "
            "deposition is judged on the counts. Read it beside `sets`"),
        "quantities": {},
    }
    b_keys, a_keys = set(before_rows), set(after_rows)
    shared = b_keys & a_keys
    out["residues"] = {
        "in_both": len(shared),
        "only_before": _names(sorted(_key_str(k) for k in b_keys - a_keys)),
        "only_after": _names(sorted(_key_str(k) for k in a_keys - b_keys)),
        "means": ("a residue scored by only one report is NOT COMPARED. It "
                  "is named rather than dropped, because dropping it "
                  "shrinks the denominator silently")}
    for q in quantities:
        if q not in QUANTITIES:
            out["quantities"][q] = not_measured(
                f"{q!r} is not a per-residue quantity this reader knows. "
                f"Known: {sorted(QUANTITIES)}",
                "one of the known quantity names")
            continue
        spec = QUANTITIES[q]
        pairs, absent = [], []
        for k in sorted(shared):
            b, a = before_rows[k].get(q), after_rows[k].get(q)
            if b is None or a is None:
                absent.append(_key_str(k))
                continue
            pairs.append((k, float(b), float(a)))
        if not pairs:
            out["quantities"][q] = not_measured(
                (f"no residue carries {q} in both reports. "
                 f"{len(absent)} of {len(shared)} shared residues lack it "
                 f"in one or both"),
                f"two reports that both score {q}",
                n_absent=len(absent),
                absent=_names(absent))
            continue
        groups = {"touched": [], "untouched": []}
        for k, b, a in pairs:
            where = ("untouched" if touched is None or k not in touched
                     else "touched")
            groups[where].append((k, b, a))
        block = {}
        for name, g in groups.items():
            if not g:
                block[name] = {"n": 0,
                               "note": ("this group is empty, so nothing "
                                        "was measured in it")}
                continue
            deltas = [a - b for _, b, a in g]
            bar = spec["outlier_bar"]
            entry = {
                "n": len(g),
                "delta": _dist(deltas),
                "before": _dist([b for _, b, _ in g]),
                "after": _dist([a for _, _, a in g]),
                "improved": sum(1 for d in deltas
                                if (d < 0) == (spec["worse"] == "higher")
                                and d != 0),
                "worsened": sum(1 for d in deltas
                                if (d > 0) == (spec["worse"] == "higher")
                                and d != 0),
                "unchanged": sum(1 for d in deltas if d == 0),
                "values_changed": sum(1 for d in deltas if d != 0),
            }
            if bar is not None:
                over_b = sum(1 for _, b, _ in g if b > bar)
                over_a = sum(1 for _, _, a in g if a > bar)
                entry["over_bar"] = {"bar": bar, "before": over_b,
                                     "after": over_a,
                                     "provenance":
                                     BARS["rsrz_outlier"]["provenance"]}
            block[name] = entry
        if touched is None:
            block["untouched"]["note"] = (
                "no touched set was supplied, so every residue is in this "
                "group and the split was not made")
        out["quantities"][q] = measured(
            block,
            "the two reports' own per-residue values, joined on residue "
            "identity with conformers merged",
            worse_direction=spec["worse"], what=spec["what"],
            n_absent_in_one_report=len(absent),
            absent_in_one_report=_names(absent),
            detail_touched=[{"residue": _key_str(k), "before": b, "after": a,
                             "delta": round(a - b, 4)}
                            for k, b, a in groups["touched"]][:NAME_CAP])
    return out


# ---------------------------------------------------------- the reading

def _reading(sets: dict, dist: dict, touched_node: dict,
             quantities) -> dict:
    """Sentences derived from the numbers this run produced.

    Every branch here is reachable and every one is decided by a quantity
    computed above. No sentence is fixed in advance.
    """
    tot = sets["totals"]
    n_changed = tot["n_changed_entries"]
    touched_known = touched_node["status"] == MEASURED
    n_touched = len(touched_node["value"] or []) if touched_known else None
    n_att = tot["n_new_attributable"] + tot["n_cleared_attributable"]

    if not touched_known:
        state = "TOUCHED SET NOT MEASURED"
        why = (f"what the operation touched was not established, so no "
               f"entry can be attributed either way. {n_changed} entries "
               f"changed and the attribution of every one of them is "
               f"unknown, NOT zero")
    elif n_touched == 0 and n_changed == 0:
        state = "NOTHING MOVED AND NOTHING CHANGED"
        why = ("the operation declares no touched residue and no entry "
               "crossed a threshold in either direction. Two separate "
               "facts that happen to coincide")
    elif n_touched == 0 and touched_node.get("source") == "measured":
        state = "TOUCHED SET MEASURED EMPTY"
        why = (f"the touched set was measured and came back empty, so none "
               f"of the {n_changed} changed entries can be attributed. "
               f"Derivation: {touched_node.get('derivation')}. This is a "
               f"statement about the measurement, NOT a finding that the "
               f"changes came from elsewhere")
    elif n_touched == 0:
        state = "NOTHING DECLARED MOVED"
        why = (f"the operation declares no touched residue, so none of the "
               f"{n_changed} changed entries can be attributed to it. This "
               f"is a statement about the record of what moved, NOT a "
               f"finding that the changes came from elsewhere")
    elif n_changed == 0:
        state = "NO CHANGE TO ATTRIBUTE"
        why = (f"{n_touched} residue(s) were touched and no entry crossed a "
               f"threshold in either direction. The distribution is where "
               f"any effect of this operation will be, if there is one")
    elif n_att == 0:
        state = "NONE ATTRIBUTABLE"
        why = (f"{n_touched} residue(s) were touched and none of the "
               f"{n_changed} changed entries sits in one of them")
    else:
        state = "ATTRIBUTED"
        why = (f"{n_att} of {n_changed} changed entries sit in one of the "
               f"{n_touched} residue(s) the operation touched")

    out = {"attribution_state": measured(
        state, "derived from the counts in `sets` and `touched`",
        why=why,
        states=("TOUCHED SET NOT MEASURED", "NOTHING MOVED AND NOTHING "
                "CHANGED", "NOTHING DECLARED MOVED",
                "TOUCHED SET MEASURED EMPTY", "NO CHANGE TO ATTRIBUTE",
                "NONE ATTRIBUTABLE", "ATTRIBUTED"),
        states_mean=(
            "an empty touched set has two causes and they are different "
            "facts: the operation declared it moved nothing, or a "
            "measurement of what it touched came back empty. Neither is a "
            "finding that the changes came from somewhere else"))}

    # The non-constancy statement, computed from this run's own untouched
    # group rather than asserted. Both branches are reachable: a pair of
    # reports over an unchanged model gives the second.
    lines = []
    for q in quantities:
        node = dist["quantities"].get(q)
        if not node or node["status"] != MEASURED:
            continue
        ut = node["value"].get("untouched") or {}
        n = ut.get("n") or 0
        if not n:
            continue
        changed = ut.get("values_changed", 0)
        if changed:
            lines.append(
                f"{changed} of {n} residues the operation did not touch "
                f"changed their {q}. A per-residue score is not a constant "
                f"when the model changes anywhere, so `attributable: "
                f"false` is NOT evidence that a change is not this "
                f"operation's doing. What can exculpate is the SHAPE of "
                f"this group: {ut.get('improved')} improved against "
                f"{ut.get('worsened')} worsened, median delta "
                f"{ut['delta'].get('median')}")
        else:
            lines.append(
                f"0 of {n} untouched residues changed their {q} at all. On "
                f"this pair the score behaved as a constant away from the "
                f"operation, which is a property of this pair and not a "
                f"general one")
    out["untouched_is_not_exculpation"] = (
        measured(lines, "derived from the untouched group of each quantity")
        if lines else
        not_measured(
            "no quantity had a non-empty untouched group, so nothing could "
            "be said about whether an untouched score is constant",
            "two reports sharing residues outside the touched set"))

    if touched_known and not touched_node.get("means_moved", True):
        out["touched_means_near_not_moved"] = measured(
            True, "the touched set's own derivation",
            note=touched_node.get("proximity_not_causation"))
    return out


# ------------------------------------------------------------- the call

def attribute(before_report: str, after_report: str, operation: dict, *,
              quantities=("rsrz",), require_both: bool = False) -> dict:
    """Attribute every outlier a pair of reports gained or lost.

    Parameters
      before_report   path to the wwPDB val-data XML describing the model
                      before the operation. `.xml` or `.xml.gz`.
      after_report    the same, after.
      operation       one mapping declaring what the operation touched.
                      See `touched_residues` for the three kinds.
      quantities      which per-residue quantities to take a distribution
                      over. Default `("rsrz",)`. Known names are in
                      `QUANTITIES`; an unknown one is reported NOT
                      MEASURED rather than ignored.
      require_both    raise `AttributionIncomplete` if either half could
                      not be measured, instead of returning a record that
                      carries one.

    Returns one record. Every measurement in it is
    `{"status": "MEASURED", "value", "measured_by"}` or
    `{"status": "NOT MEASURED", "value": None, "reason",
    "what_would_supply_it"}`, and `record["not_measured"]` lists every
    absence by path, so a caller that reads only that list still knows
    what the record does not establish.

    Raises `AttributionInputError` when an input cannot be used at all,
    and `AttributionIncomplete` only when `require_both` is set. A report
    that is not on this machine raises: a missing input is not a result.
    """
    for label, p in (("before_report", before_report),
                     ("after_report", after_report)):
        if not pathlib.Path(str(p)).expanduser().exists():
            raise AttributionInputError(
                f"{label} {p} is not on this machine. Nothing was compared "
                f"and nothing was attributed")
    bpath = str(pathlib.Path(str(before_report)).expanduser())
    apath = str(pathlib.Path(str(after_report)).expanduser())
    before_vr = _valreport.ValidationReport(bpath)
    after_vr = _valreport.ValidationReport(apath)
    before_rows = _merged_rows(before_vr)
    after_rows = _merged_rows(after_vr)

    touched_node = touched_residues(operation,
                                    before_keys=set(before_rows),
                                    after_keys=set(after_rows))
    touched = (None if touched_node["status"] != MEASURED
               else {tuple(k) for k in touched_node.get("keys", [])})

    sets = _sets_half(before_vr, after_vr, before_rows, after_rows, touched)
    dist = _distribution_half(before_rows, after_rows, touched, quantities)

    set_ok = any(n["status"] == MEASURED for n in sets["classes"].values())
    dist_ok = any(n["status"] == MEASURED
                  for n in dist["quantities"].values())
    completeness = ("BOTH" if set_ok and dist_ok else
                    "SET ONLY" if set_ok else
                    "DISTRIBUTION ONLY" if dist_ok else "NEITHER")
    missing = [h for h, ok in (("sets", set_ok), ("distribution", dist_ok))
               if not ok]

    record = {
        "what_this_is": (
            "which residues the changes between two validation reports "
            "came from, as a threshold comparison and a distribution. "
            "Both halves are always present; neither is an answer alone"),
        "generated": datetime.datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "inputs": {
            "before_report": {"path": bpath, "sha256_12": _digest(bpath),
                              "pdb_id": before_vr.summary().get("pdb_id"),
                              "rows": len(before_vr.residues()),
                              "residues_after_merge": len(before_rows)},
            "after_report": {"path": apath, "sha256_12": _digest(apath),
                             "pdb_id": after_vr.summary().get("pdb_id"),
                             "rows": len(after_vr.residues()),
                             "residues_after_merge": len(after_rows)},
            "operation": {k: v for k, v in operation.items()
                          if k != "record"},
        },
        "bars": BARS,
        "touched": touched_node,
        "sets": sets,
        "distribution": dist,
        "completeness": measured(
            completeness, "derived from which halves were measured",
            halves_not_measured=missing,
            means=("BOTH is the only value from which an operation can be "
                   "judged. A count and a distribution answer different "
                   "questions and this module refuses to present one as "
                   "the answer")),
        "entry_summaries": {
            "before": before_vr.summary(), "after": after_vr.summary(),
            "note": ("the reports' own entry-level figures, for identity "
                     "and for nothing else. A percentage here need not "
                     "reconcile with the row counts above: in one "
                     "measured report the published "
                     "percent-RSRZ-outliers implied one outlier more than "
                     "the XML's elements gave")},
        "what_this_does_not_establish": [
            "causation. An entry in a touched residue is consistent with "
            "the operation having caused it, not proof",
            "that a flag is wrong. A validation flag can be correct, and "
            "an operation that drives a correct flag down is cosmetic",
            "anything about a class neither report assesses, which is NOT "
            "MEASURED here and never zero",
            "that an untouched residue was unaffected. Moving any atom "
            "rebuilds Fc everywhere and every residue is rescored",
        ],
        "reading": _reading(sets, dist, touched_node, quantities),
    }
    record["not_measured"] = not_measured_index(record)
    if require_both and completeness != "BOTH":
        raise AttributionIncomplete(
            f"completeness is {completeness}: {', '.join(missing)} could "
            f"not be measured. A count and a distribution answer different "
            f"questions and one of them is not the answer. Reasons: "
            f"{[r['reason'] for r in record['not_measured']][:3]}")
    return record


def headline(record: dict) -> list:
    """One scannable line per measurement, derived from the record.

    Generated by walking the record rather than written beside it, so the
    scannable form and the structured form cannot disagree.
    """
    def show(v):
        """A dict of plain numbers prints as numbers, because a line
        reading `(7 entries)` would hide the counts it stands for."""
        if isinstance(v, dict):
            flat = {k: x for k, x in v.items()
                    if isinstance(x, (int, float, str, bool)) or x is None}
            if flat and len(flat) == len(v):
                return ", ".join(f"{k}={x}" for k, x in flat.items())
            inner = {k: show(x) for k, x in v.items() if isinstance(x, dict)}
            if inner:
                return "; ".join(f"{k}: {t}" for k, t in inner.items())
            return f"({len(v)} entries)"
        if isinstance(v, list):
            if v and all(isinstance(x, str) for x in v):
                head = ", ".join(v[:6])
                return (f"[{len(v)}] {head}"
                        + (", ..." if len(v) > 6 else ""))
            return f"({len(v)} entries)"
        return str(v)

    lines = []
    for path, node in walk(record):
        if node["status"] == MEASURED:
            lines.append(f"{path} = {show(node['value'])}   "
                         f"[{node['measured_by']}]")
        else:
            lines.append(f"{path} = {NOT_MEASURED}   [{node['reason']}]")
    return lines


def _main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        description=("Attribute the outliers two validation reports differ "
                     "by to the residues an operation touched."))
    ap.add_argument("before_report")
    ap.add_argument("after_report")
    ap.add_argument("--edit-record", help="a JSON record with "
                    "operations_applied naming what moved")
    ap.add_argument("--moved", nargs="*", help="residues moved, as A/41")
    ap.add_argument("--added-model", help="the model the second report "
                    "describes, for an operation that ADDED residues")
    ap.add_argument("--added", nargs="*", help="residues added; omitted "
                    "means derive them from the two reports")
    ap.add_argument("--radius", type=float,
                    default=DEFAULT_CONTACT_RADIUS_A)
    ap.add_argument("--quantity", action="append", default=None)
    ap.add_argument("--out", help="write the record here as JSON")
    a = ap.parse_args(argv)
    if a.edit_record:
        op = {"kind": "edit_record", "path": a.edit_record}
    elif a.added_model:
        op = {"kind": "added_residues", "model_after": a.added_model,
              "contact_radius_A": a.radius}
        if a.added is not None:
            op["residues"] = a.added
    elif a.moved is not None:
        op = {"kind": "residues", "residues": a.moved}
    else:
        ap.error("one of --edit-record, --added-model or --moved is needed: "
                 "without it nothing says what the operation touched")
    rec = attribute(a.before_report, a.after_report, op,
                    quantities=tuple(a.quantity or ("rsrz",)))
    for line in headline(rec):
        print(line)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rec, indent=2) + "\n")
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
