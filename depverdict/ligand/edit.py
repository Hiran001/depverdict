# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Ligand edits, applied exactly as requested.

This is the only module in the ligand layer that writes a coordinate file, and
its rules follow from that.

**The caller chooses the operations.** This module applies the operations it
is given. The checks report what is wrong, the density reports the evidence,
and a person decides. No operation is chosen by iterating until a metric
improves, because removing atoms and lowering occupancy both improve fit
statistics whether or not the change is correct.

**Nothing is written in place.** Output goes to a directory the caller names,
`safety.assert_outside_inputs` refuses a directory inside an input tree, and
the inputs are re-digested afterwards and reported.

**Every run leaves a record.** `ligand_edits.json` holds the operations
requested, the operations applied, the ligand inventory before and after, the
inventory diff, and the sha256 of input and output, so that an edit can be
reconstructed from its record. The diff's losses and renamings are reconciled
with the operations: `losses_were_requested` and `renames_were_requested` say
whether each one was asked for, and `unexpected_losses`,
`unexpected_atom_losses` and `unexpected_renames` list the ones that were not.
Other categories of the diff are recorded and not reconciled.

**Placing is not fitting.** `add_instance` puts a conformer where it is told:
coordinates from a file the caller supplies, the CCD's own conformer, or one
generated from a SMILES. There is no rotation search, no torsion fitting and
no optimisation against a map. The output is a starting model for refinement,
and the record says so on every run.

**The coordinates are edited as `_atom_site` rows in the original document.**
Writing the structure out through gemmi's model regenerates the file from what
gemmi's Structure holds, which is less than a deposition-ready mmCIF carries.
Measured on this package's own fixture, a one-atom ligand edit written that way
deletes eight categories, among them `_entity_src_gen`, `_exptl_crystal_grow`,
every `_diffrn` category and `_refine`, and rewrites `_entity` and
`_entity_poly` from gemmi's per-chain entity model, which removes the SEQRES.
The result carries two new BLOCKER and three new REQUIRED findings. The edits
are therefore applied to the coordinate rows of the document as read. Outside
`_atom_site`, only the rows that name an edited component or atom are changed
(`_chem_comp`, `_pdbx_entity_nonpoly` and `_struct_conn`), every other category
keeps the values it was read with, and an edit that would drop a category is
refused before anything is written.

**`remove_atoms` changes what the remaining atoms claim.** A truncated side
chain leaves a protein residue that SEQRES still describes. A ligand has no
SEQRES, so its component code is the only statement in the file about what the
compound is, and what is left after a removal is either a partially modelled
instance of that component or a different component with its own code.
`remove_atoms` therefore returns a note with every removal that states both
readings and the archive's rule for a partially observed ligand, including
when the atoms removed were ones the density did not support.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib

import math
import gemmi

from . import ccd as ccdmod
from . import graph as gr
from . import inventory as inv
from ..safety import (ReadOnlyGuard, UnsafeDestination,
                      safe_destination)
from ..wording import PARTIAL_LIGAND_IDENTITY

OPERATIONS = ("set_code", "rename_atoms", "set_occupancy", "set_b_iso",
              "set_altloc", "remove_atoms", "remove_instance", "add_instance")


class EditError(ValueError):
    """A requested operation cannot be applied as written."""


def _sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while (b := fh.read(1 << 20)):
            h.update(b)
    return h.hexdigest()


def _code_of(key: str) -> str:
    """'L/ATP1' -> 'ATP'. The inventory key is chain/CODE+seqid."""
    tail = key.split("/", 1)[-1]
    return "".join(c for c in tail if not c.isdigit()).strip().upper()


def _components_in_coordinates(block) -> set:
    """The component codes the _atom_site rows now carry."""
    import gemmi as _g
    out = set()
    for tag in ("_atom_site.label_comp_id", "_atom_site.auth_comp_id"):
        try:
            vals = block.find_values(tag)
        except Exception:                                      # noqa: BLE001
            continue
        if vals is None:
            continue
        for v in vals:
            t = _g.cif.as_string(v).strip().upper()
            if t and t not in (".", "?"):
                out.add(t)
    return out


def _declared_components(block) -> set:
    """The component codes _chem_comp declares."""
    import gemmi as _g
    out = set()
    try:
        vals = block.find_values("_chem_comp.id")
    except Exception:                                          # noqa: BLE001
        return out
    if vals is None:
        return out
    for v in vals:
        t = _g.cif.as_string(v).strip().upper()
        if t and t not in (".", "?"):
            out.add(t)
    return out


def _atom_keys_and_occupancy(ed) -> tuple[dict, dict]:
    """Per-atom identity counts and per-position summed occupancy.

    Two postconditions are measured here. Both are properties of the file
    rather than of any one operation, so neither can be checked inside a
    handler:

    * an atom is identified within a residue by its name and its alternative
      conformation, so a repeated (name, altloc) means two rows claim to be
      the same atom;
    * the alternative conformations of one atom are fractions of one atom, so
      their occupancies sum to at most one.

    Returned as counts rather than verdicts, because the verdict is a
    comparison against the state before the edit: a file that arrives with a
    repeated atom or an occupancy sum above one has a defect the edit did not
    introduce, and that defect is not a reason to refuse the edit.
    """
    keys: dict = {}
    occ: dict = {}
    for r in range(ed.n_rows()):
        model = ed.value(r, "pdbx_PDB_model_num") or "1"
        chain = (ed.value(r, "auth_asym_id")
                 or ed.value(r, "label_asym_id") or "")
        seqid = (ed.value(r, "auth_seq_id")
                 or ed.value(r, "label_seq_id") or "")
        icode = ed.value(r, "pdbx_PDB_ins_code") or ""
        comp = (ed.value(r, "label_comp_id")
                or ed.value(r, "auth_comp_id") or "")
        name = (ed.value(r, "label_atom_id")
                or ed.value(r, "auth_atom_id") or "")
        altloc = ed.value(r, "label_alt_id") or ""
        pos = (model, chain, seqid, icode, comp, name)
        keys[pos + (altloc,)] = keys.get(pos + (altloc,), 0) + 1
        try:
            v = float(ed.value(r, "occupancy"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            occ[pos] = occ.get(pos, 0.0) + v
    return keys, occ


def _coordinate_defects(ed, tol: float = 0.011) -> tuple[set, dict]:
    """(repeated atom identities, positions whose occupancy sums above one).

    `tol` admits the rounding of occupancies written to two decimal places,
    where three conformers at 0.34 sum to 1.02 and are correct.
    """
    keys, occ = _atom_keys_and_occupancy(ed)
    repeated = {k for k, v in keys.items() if v > 1}
    over = {k: v for k, v in occ.items() if v > 1.0 + tol}
    return repeated, over



def _cif_text(value) -> str:
    """A CIF value as text: quotes removed by the CIF rules, nothing else.

    A name such as `C1'` is written quoted, and removing quote characters
    from both ends of the token removes the prime with them.
    """
    import gemmi
    if value is None:
        return ""
    return gemmi.cif.as_string(str(value)).strip()

def _sync_struct_conn(block, code_changes: dict) -> list:
    """Keep `_struct_conn` consistent with a changed component code.

    A covalent link names its partner's component. If the code changes
    in the coordinates and `_struct_conn` keeps the old one, the file
    declares a link to a component no longer present under that name,
    in the table a validation service reads to decide whether the link
    was declared.

    Rows are reconciled against the coordinates, not against the
    request, as in `_sync_chem_comp`: `code_changes` is keyed on the old
    code alone, so it cannot distinguish two instances of one component.
    A row is rewritten only where the coordinates at its own asym and
    sequence number now hold a different code, which is exact per
    instance.

    Both partners are checked, because a ligand can sit on either side
    of a link.
    """
    notes: list = []
    if not code_changes:
        return notes
    if not len(block.find("_struct_conn.", ["id"])):
        return notes

    # The component code the coordinates now hold, per (asym, seq).
    now: dict = {}
    at = block.find("_atom_site.", ["label_asym_id", "label_seq_id",
                                    "label_comp_id"])
    for r in at:
        try:
            now[(_cif_text((r[0] or "")),
                 _cif_text((r[1] or "")))] = _cif_text((r[2] or ""))
        except (IndexError, TypeError):
            continue
    if not now:
        return notes

    for side in ("ptnr1", "ptnr2"):
        rows = block.find("_struct_conn.",
                          [f"{side}_label_asym_id",
                           f"{side}_label_seq_id",
                           f"{side}_label_comp_id"])
        if not len(rows):
            continue
        for r in rows:
            try:
                asym = _cif_text((r[0] or ""))
                seq = _cif_text((r[1] or ""))
                code = _cif_text((r[2] or ""))
            except (IndexError, TypeError):
                continue
            have = now.get((asym, seq))
            if not have or have == code or have in (".", "?"):
                continue
            if code not in code_changes:
                # The coordinates disagree with this row for a reason
                # this edit did not cause, so the row is left as it is
                # and the disagreement is reported.
                notes.append(
                    f"_struct_conn {side} at {asym}/{seq} names {code} "
                    f"and the coordinates hold {have}, which this edit "
                    f"did not cause: left as it is and reported")
                continue
            r[2] = have
            notes.append(
                f"_struct_conn {side} at {asym}/{seq} recoded {code} to "
                f"{have}, so the declared covalent link names the "
                f"component the coordinates now hold")
    return notes


def _clean_cif(v) -> str:
    return _cif_text((v or "")).strip()


def _unset(v: str) -> bool:
    return v in ("", ".", "?")


def _link_geometry(block) -> dict:
    """`{link id: {...}}` for every `_struct_conn` row, from the coordinates.

    For each row: the two atoms it names, whether each exists in
    `_atom_site`, and the distance between them where both do. This is
    what a link record asserts, measured, and it is computed before an
    edit and again after it.

    A partner is matched on the author identifiers where the row
    states them and on the label identifiers otherwise, with the atom
    name and, where the row states one, the alternate location. A
    symmetry operator on either partner is recorded and the distance
    left unmeasured, because the named atoms are then not the pair in
    the asymmetric unit.
    """
    out: dict = {}
    rows = block.find("_struct_conn.", [
        "id", "conn_type_id",
        "?ptnr1_auth_asym_id", "?ptnr1_auth_seq_id",
        "?ptnr1_label_asym_id", "?ptnr1_label_seq_id",
        "ptnr1_label_atom_id", "?pdbx_ptnr1_label_alt_id",
        "?ptnr2_auth_asym_id", "?ptnr2_auth_seq_id",
        "?ptnr2_label_asym_id", "?ptnr2_label_seq_id",
        "ptnr2_label_atom_id", "?pdbx_ptnr2_label_alt_id",
        "?ptnr1_symmetry", "?ptnr2_symmetry",
        "?pdbx_ptnr1_PDB_ins_code", "?pdbx_ptnr2_PDB_ins_code"])
    if not len(rows):
        return out
    # The required tags lead: the reader takes no optional tag first.
    site = block.find("_atom_site.", [
        "label_atom_id", "Cartn_x", "Cartn_y", "Cartn_z",
        "?auth_asym_id", "?auth_seq_id", "?label_asym_id", "?label_seq_id",
        "?label_alt_id", "?pdbx_PDB_ins_code", "?pdbx_PDB_model_num"])
    by_auth: dict = {}
    by_label: dict = {}
    for r in site:
        if r.has(10) and _clean_cif(r[10]) not in ("", "1", ".", "?"):
            continue
        try:
            xyz = (float(r[1]), float(r[2]), float(r[3]))
        except (TypeError, ValueError):
            continue
        name = _clean_cif(r[0])
        alt = _clean_cif(r[8]) if r.has(8) else ""
        alt = "" if _unset(alt) else alt
        ic = _clean_cif(r[9]) if r.has(9) else ""
        ic = "" if _unset(ic) else ic
        if r.has(4) and r.has(5):
            by_auth.setdefault((_clean_cif(r[4]), _clean_cif(r[5]), ic,
                                name), []).append((alt, xyz))
        if r.has(6) and r.has(7):
            by_label.setdefault((_clean_cif(r[6]), _clean_cif(r[7]),
                                 name), []).append((alt, xyz))

    def find(r, a_asym, a_seq, l_asym, l_seq, atom, alt_i, ic_i):
        name = _clean_cif(r[atom])
        alt = _clean_cif(r[alt_i]) if r.has(alt_i) else ""
        alt = "" if _unset(alt) else alt
        ic = _clean_cif(r[ic_i]) if r.has(ic_i) else ""
        ic = "" if _unset(ic) else ic
        cands = []
        if r.has(a_asym) and r.has(a_seq) and not _unset(_clean_cif(r[a_seq])):
            cands = by_auth.get((_clean_cif(r[a_asym]), _clean_cif(r[a_seq]),
                                 ic, name), [])
        elif r.has(l_asym) and r.has(l_seq):
            cands = by_label.get((_clean_cif(r[l_asym]),
                                  _clean_cif(r[l_seq]), name), [])
        if alt:
            cands = [c for c in cands if c[0] in (alt, "")]
        return (name, cands[0][1] if cands else None)

    for r in rows:
        n1, p1 = find(r, 2, 3, 4, 5, 6, 7, 16)
        n2, p2 = find(r, 8, 9, 10, 11, 12, 13, 17)
        sym = [(_clean_cif(r[i]) if r.has(i) else "") for i in (14, 15)]
        by_symmetry = any(x not in ("", ".", "?", "1_555") for x in sym)
        dist = None
        if p1 and p2 and not by_symmetry:
            dist = sum((a - b) ** 2 for a, b in zip(p1, p2)) ** 0.5
        out[_clean_cif(r[0])] = {
            "type": _clean_cif(r[1]), "atoms": (n1, n2),
            "resolved": (p1 is not None, p2 is not None),
            "by_symmetry": by_symmetry, "distance": dist}
    return out


def _sync_struct_conn_atoms(block, renames: list) -> list:
    """Make `_struct_conn` name the atoms a rename gave new names to.

    A link record names an atom. If the atom is renamed in the
    coordinates and the record keeps the old name, the record names
    whichever atom now carries that name, or none. A refinement program
    then restrains the wrong pair of atoms to a bond length and leaves
    the real bond unrestrained.

    Each row is looked up once through the mapping. A mapping is often a
    permutation, in which one atom takes a name another gives up, and
    replacing names one after another would send both to the same name.

    Only rows at the renamed residue are changed, matched on the author
    identifiers where the row states them and on the label identifiers
    otherwise.
    """
    notes: list = []
    if not renames:
        return notes
    for side in ("ptnr1", "ptnr2"):
        rows = block.find("_struct_conn.", [
            f"{side}_label_atom_id",
            f"?{side}_auth_asym_id", f"?{side}_auth_seq_id",
            f"?{side}_label_asym_id", f"?{side}_label_seq_id",
            f"?pdbx_{side}_PDB_ins_code", f"?{side}_auth_atom_id", "id"])
        for r in rows:
            name = _clean_cif(r[0])
            ic = _clean_cif(r[5]) if r.has(5) else ""
            ic = "" if _unset(ic) else ic
            for ren in renames:
                if name not in ren["mapping"]:
                    continue
                if r.has(1) and r.has(2) and not _unset(_clean_cif(r[2])):
                    here = (_clean_cif(r[1]) == ren["auth_asym"]
                            and _clean_cif(r[2]) == ren["auth_seq"]
                            and ic == (ren.get("icode") or ""))
                elif r.has(3) and r.has(4):
                    here = (_clean_cif(r[3]) == ren["label_asym"]
                            and _clean_cif(r[4]) == ren["label_seq"])
                else:
                    here = False
                if not here:
                    continue
                new = ren["mapping"][name]
                r[0] = new
                if r.has(6) and not _unset(_clean_cif(r[6])):
                    r[6] = new
                notes.append(
                    f"_struct_conn {_clean_cif(r[7])} {side}: {name} -> "
                    f"{new}, so the declared link names the atom the "
                    f"rename gave that name to")
                break
    return notes


#: How far the distance between a link's two named atoms may differ
#: across an edit that moves no atom, in Angstrom. The coordinates are
#: untouched, so the only source of difference is that the record now
#: names other atoms; this is the precision the file prints to.
LINK_DISTANCE_TOLERANCE = 0.002


def _assert_links_name_the_same_atoms(before: dict, after: dict,
                                      residues_reshaped: bool) -> list:
    """An edit that moves no atom leaves every link's geometry as it was.

    A link record asserts a bond between two named atoms. A rename or a
    recode changes names and moves nothing, so the distance between the
    two atoms a link names is the same before and after, and both atoms
    still exist. Where the distance differs, the record has come to name
    a different atom.

    Applies to edits that neither remove nor add atoms. A link to an
    atom that was removed on request is outside this check.
    """
    if residues_reshaped:
        return []
    wrong = []
    for lid, b in before.items():
        a = after.get(lid)
        if a is None:
            wrong.append(f"link {lid} is no longer in the file")
            continue
        if b["distance"] is None:
            continue
        if not all(a["resolved"]):
            missing = [n for n, ok in zip(a["atoms"], a["resolved"]) if not ok]
            wrong.append(
                f"link {lid} ({a['type']}) names "
                f"{', '.join(missing)}, which is no longer an atom of the "
                f"residue it names")
            continue
        if a["distance"] is None or abs(a["distance"] - b["distance"]) \
                > LINK_DISTANCE_TOLERANCE:
            wrong.append(
                f"link {lid} ({a['type']}) named two atoms "
                f"{b['distance']:.3f} A apart before the edit and names "
                f"two atoms "
                + ("that cannot be measured" if a["distance"] is None
                   else f"{a['distance']:.3f} A apart")
                + " after it, although no atom moved")
    return wrong


def _sync_chem_comp(block, code_changes: dict, undeclared_before: set) -> list:
    """Keep _chem_comp and _pdbx_entity_nonpoly consistent with the edit.

    A code changed in the coordinates and unchanged in _chem_comp is a defect
    this package reports: the coordinates and the declarations then disagree,
    and the coordinates are what reaches the archive. The declarations are
    therefore updated with the edit.

    A declaration stands for every instance of a component, and an operation
    names one. The declarations are reconciled against the coordinates after
    the edit rather than against the request: a declaration is renamed only
    when no instance of the old code remains, so recoding one of two sulfates
    to PO4 keeps the SO4 declaration for the other. A component the edit
    leaves in the coordinates with no declaration is named in the notes.
    """
    import gemmi as _g
    notes = []
    in_coords = _components_in_coordinates(block)
    for cat, item in (("_chem_comp.", "id"),
                      ("_pdbx_entity_nonpoly.", "comp_id")):
        tab = block.find(cat, [item])
        if not tab:
            continue
        for row in tab:
            cur = _g.cif.as_string(row[0]).strip().upper()
            if cur not in code_changes:
                continue
            if cur in in_coords:
                notes.append(
                    f"{cat}{item}: {cur} KEPT, because the coordinates still "
                    f"contain {cur} on an instance this edit did not touch. "
                    f"A declaration stands for every instance of a component, "
                    f"so renaming it here would leave that instance declared "
                    f"nowhere.")
                continue
            row[0] = code_changes[cur]
            notes.append(f"{cat}{item}: {cur} -> {code_changes[cur]}")

    # Derived from the coordinates, not from the request: a code can become
    # undeclared either by being added or by surviving a rename of its
    # declaration, and both end in the same state.
    undeclared = sorted(in_coords - _declared_components(block)
                        - set(undeclared_before))
    if undeclared:
        notes.append(
            "NOTE: " + ", ".join(undeclared) + " now appear in the "
            "coordinates and are declared in no _chem_comp row. Add a "
            "_chem_comp row and a _pdbx_entity_nonpoly row for each, and "
            "state in the deposition remarks where the compound came from in "
            "the experiment. depverdict does not invent those rows, because the "
            "description and the provenance are yours to write.")
    still = sorted(set(undeclared_before) & in_coords)
    if still:
        notes.append(
            "NOTE: " + ", ".join(still) + " were already in the coordinates "
            "and declared in no _chem_comp row before this edit. That is not "
            "something the edit introduced and it is not something the edit "
            "fixed.")
    return notes


# Columns edited, by operation. Every one of them is inside _atom_site.
_ATOM_SITE = "_atom_site."


class AtomSiteEditor:
    """Row-level edits to the _atom_site loop of an mmCIF document.

    Selection is by auth_asym_id, auth_seq_id and the component id, which are
    the identifiers gemmi reports as chain, seqid and residue name, so a key
    printed by `ligand_inventory` selects the rows a user expects.

    Both the label_ and auth_ spellings of a changed item are written when the
    file has both, so that label_comp_id and auth_comp_id cannot come to say
    two different things about the same atom.
    """

    def __init__(self, block):
        self.block = block
        probe = block.find(_ATOM_SITE, ["id"])
        if not probe or probe.loop is None:
            raise EditError(
                "this mmCIF has no _atom_site loop to edit. A file with a "
                "single atom written in the inline form is not supported; "
                "convert it with `gemmi convert` first.")
        self.tags = [t.split(".", 1)[1] for t in probe.loop.tags]
        self.index = {t: i for i, t in enumerate(self.tags)}
        self.anisotrop_rows_removed = 0
        self._refresh()

    def _refresh(self) -> None:
        """Re-acquire the table and loop.

        Both are views over the block, and removing a row invalidates a held
        reference without raising. They are re-acquired after every
        structural change.
        """
        self.table = self.block.find(_ATOM_SITE, self.tags)
        self.loop = self.table.loop

    # ---- primitives --------------------------------------------------
    def col(self, tag: str) -> int | None:
        return self.index.get(tag)

    def value(self, row: int, tag: str) -> str:
        i = self.col(tag)
        if i is None:
            return ""
        return gemmi.cif.as_string(self.table[row][i]).strip()

    def set_value(self, row: int, tag: str, value: str) -> bool:
        i = self.col(tag)
        if i is None:
            return False
        self.table[row][i] = _as_cif(value)
        return True

    def set_pair(self, row: int, label_tag: str, auth_tag: str,
                 value: str) -> int:
        n = 0
        for tag in (label_tag, auth_tag):
            if self.set_value(row, tag, value):
                n += 1
        return n

    def n_rows(self) -> int:
        return len(self.table)

    @staticmethod
    def _clean(v: str) -> str:
        return (v or "").strip(" .?")

    def altlocs_of(self, rows: list) -> list:
        return sorted({self._clean(self.value(r, "label_alt_id"))
                       for r in rows} - {""})

    def select(self, chain: str, seqid, code: str = "", icode=None,
               altloc=None, model: str = "1") -> list:
        """Row indices for one residue, optionally one conformer.

        The insertion code and the model number are part of the key. Two
        residues differing only by insertion code share a (chain, seqid, comp)
        triple, so both items are compared and the ambiguity guard below
        refuses a selection that matches more than one residue.
        `inventory.Instance.key` carries the insertion code as well, so the
        two layers agree about what identifies a residue.

        Alternative conformations are addressable. Writing one occupancy
        across both conformers of a two-altloc ligand gives a per-atom total
        above unity, which is unphysical, which OneDep rejects, and which the
        postcondition in `apply` refuses.
        """
        want_code = (code or "").strip().upper()
        want_ic = None if icode is None else self._clean(str(icode))
        want_alt = None if altloc is None else self._clean(str(altloc))
        rows, keys = [], set()
        for r in range(self.n_rows()):
            ch = self.value(r, "auth_asym_id") or self.value(r, "label_asym_id")
            sq = self.value(r, "auth_seq_id") or self.value(r, "label_seq_id")
            ic = self._clean(self.value(r, "pdbx_PDB_ins_code"))
            mn = (self.value(r, "pdbx_PDB_model_num") or "1").strip() or "1"
            al = self._clean(self.value(r, "label_alt_id"))
            cd = (self.value(r, "label_comp_id")
                  or self.value(r, "auth_comp_id")).upper()
            if chain and ch != chain:
                continue
            if seqid is not None and sq != str(seqid):
                continue
            if want_code and cd != want_code:
                continue
            if want_ic is not None and ic != want_ic:
                continue
            if want_alt is not None and al != want_alt:
                continue
            if model and mn != str(model):
                continue
            rows.append(r)
            keys.add((ch, sq, ic, mn, cd))
        if not rows:
            raise EditError(
                f"no atoms match chain={chain!r} seqid={seqid!r} "
                f"code={code!r} icode={icode!r} altloc={altloc!r} "
                f"model={model!r}. The file was not changed. Run "
                f"ligand_inventory to see the keys that exist.")
        if len(keys) > 1:
            raise EditError(
                f"{len(keys)} residues match chain={chain!r} seqid={seqid!r} "
                f"code={code!r}: "
                + ", ".join(f"{c}/{d}{q}"
                            + (f" (insertion code {i})" if i else "")
                            + (f" (model {m})" if m != "1" else "")
                            for c, q, i, m, d in sorted(keys))
                + ". Name one of them with 'icode' or 'model'; an edit applied "
                  "to the wrong copy is worse than an edit refused.")
        return rows

    def atom_names(self, rows: list) -> list:
        return [self.value(r, "label_atom_id") or self.value(r, "auth_atom_id")
                for r in rows]

    def delete(self, rows: list) -> int:
        """Remove `rows` from `_atom_site`, and with them every
        `_atom_site_anisotrop` row naming a removed atom's id.

        An anisotropic row is keyed by `_atom_site.id`, so one left behind
        names no atom, and the next atom given that id would be read with
        the removed atom's tensor. The anisotropic rows removed are
        counted in `anisotrop_rows_removed`. Returns the number of
        `_atom_site` rows removed.
        """
        before = self.n_rows()
        gone = {self.value(r, "id") for r in rows} - {""}
        for r in sorted(rows, reverse=True):
            self.table.remove_row(r)
            self._refresh()
        after = self.n_rows()
        if after != before - len(rows):
            raise EditError(
                f"asked to remove {len(rows)} atom rows and the loop went from "
                f"{before} to {after}. Nothing about this edit can be trusted. "
                f"This is a bug in depverdict.")
        # An id still carried by a remaining row keeps its record: ids are
        # unique in a valid file, and where they are not, a record cannot
        # be attributed to the removed atom rather than the kept one.
        kept = {self.value(r, "id") for r in range(self.n_rows())}
        self.anisotrop_rows_removed += self._delete_anisotrop(gone - kept)
        return len(rows)

    def anisotrop_ids(self) -> list:
        """The ids `_atom_site_anisotrop` names, in row order."""
        return [gemmi.cif.as_string(x).strip() for x in
                self.block.find_values("_atom_site_anisotrop.id")]

    def anisotrop_orphans(self) -> list:
        """Anisotropic ids that name no `_atom_site` row."""
        ids = {self.value(r, "id") for r in range(self.n_rows())}
        return sorted(x for x in set(self.anisotrop_ids()) if x not in ids)

    def _delete_anisotrop(self, ids: set) -> int:
        tag = "_atom_site_anisotrop."
        t = self.block.find_mmcif_category(tag)
        if not ids or not len(t):
            return 0
        tags = [x.split(".", 1)[1] for x in t.tags]
        if "id" not in tags:
            raise EditError(
                "the _atom_site_anisotrop records carry no id, so the records "
                "of the removed atoms cannot be found. The edit is refused "
                "rather than leaving records that may name removed atoms.")
        k = tags.index("id")
        if t.loop is None:
            # One record, written as key-value pairs.
            if gemmi.cif.as_string(t[0][k]).strip() in ids:
                t.erase()
                return 1
            return 0
        doomed = [i for i in range(len(t))
                  if gemmi.cif.as_string(t[i][k]).strip() in ids]
        for i in reversed(doomed):
            # The table is a view, and a removed row invalidates it, so
            # it is re-acquired for every removal.
            self.block.find_mmcif_category(tag).remove_row(i)
        left = set(self.anisotrop_ids())
        if left & ids:
            raise EditError(
                f"{len(left & ids)} anisotropic record(s) of removed atoms "
                f"survived the edit. Nothing about this edit can be trusted. "
                f"This is a bug in depverdict.")
        return len(doomed)

    def append(self, values: dict) -> None:
        row = [_as_cif(values.get(tag, "?")) for tag in self.tags]
        self.loop.add_row(row)
        self._refresh()

    def next_atom_id(self) -> int:
        """One more than the largest integer id any `_atom_site` or
        `_atom_site_anisotrop` row carries, so an appended atom never takes
        an id an anisotropic record still names."""
        best = 0
        for r in range(self.n_rows()):
            try:
                best = max(best, int(self.value(r, "id")))
            except ValueError:
                pass
        for x in self.anisotrop_ids():
            try:
                best = max(best, int(x))
            except ValueError:
                pass
        return best + 1


def _as_cif(value: str) -> str:
    """A Python string as a CIF value, with the empty case handled.

    An empty value is written as the CIF null `.`, not as a quoted empty
    string. `gemmi.cif.as_string` maps both `.` and `?` to "", so a value read
    out and written back unchanged would otherwise become `''` in the file,
    and a numeric column holding `''` raises "not an integer" when it is read
    back.
    """
    v = "" if value is None else str(value)
    if v == "":
        return "."
    return gemmi.cif.quote(v) if _needs_quote(v) else v


def _needs_quote(v: str) -> bool:
    return (v == "" or any(c in v for c in " \t'\"") or v.startswith("_"))


# ---------------------------------------------------------------------------
# the operations, as row edits
# ---------------------------------------------------------------------------

def op_set_code(ed: AtomSiteEditor, op: dict, notes: list) -> int:
    rows = ed.select(op.get("chain", ""), op.get("seqid"), op.get("code", ""),
                      icode=op.get("icode"), altloc=op.get("altloc"),
                      model=op.get("model", "1"))
    new = (op.get("to") or "").strip().upper()
    if not new:
        raise EditError("set_code needs 'to'")
    old = (ed.value(rows[0], "label_comp_id")
           or ed.value(rows[0], "auth_comp_id"))
    for r in rows:
        ed.set_pair(r, "label_comp_id", "auth_comp_id", new)
    changed = [ed.value(r, "label_comp_id") for r in rows]
    if any(c != new for c in changed):
        raise EditError(
            "the component id was not written to every row; nothing can be "
            "trusted about this edit. This is a bug in depverdict.")
    notes.append(f"{op.get('chain')}/{old}{op.get('seqid')}: code "
                 f"{old} -> {new} on {len(rows)} atom row(s)")
    try:
        if ccdmod.shared().get(new) is None:
            notes.append(
                f"WARNING: {new} is not in the CCD. A component the archive "
                f"does not define needs a new-component request through "
                f"OneDep, with the chemical definition and the atom names "
                f"used here.")
    except ccdmod.CCDNotFound:
        pass
    return len(rows)


def op_rename_atoms(ed: AtomSiteEditor, op: dict, notes: list) -> int:
    rows = ed.select(op.get("chain", ""), op.get("seqid"), op.get("code", ""),
                      icode=op.get("icode"), altloc=op.get("altloc"),
                      model=op.get("model", "1"))
    code = (ed.value(rows[0], "label_comp_id")
            or ed.value(rows[0], "auth_comp_id")).upper()
    mapping = dict(op.get("mapping") or {})
    present = ed.atom_names(rows)
    if not mapping:
        target = (op.get("to_code") or code).strip().upper()
        comp = ccdmod.shared().get(target)
        if comp is None:
            raise EditError(
                f"cannot derive a renaming: {target} is not in the CCD")
        names, els, coords = [], [], []
        for r in rows:
            el = ed.value(r, "type_symbol").upper()
            if el in ("H", "D"):
                continue
            names.append(ed.value(r, "label_atom_id")
                         or ed.value(r, "auth_atom_id"))
            els.append(el)
            coords.append((float(ed.value(r, "Cartn_x")),
                           float(ed.value(r, "Cartn_y")),
                           float(ed.value(r, "Cartn_z"))))
        g = gr.graph_from_positions(names, els, coords)
        cmp_ = gr.compare_by_graph(g, gr.graph_from_component(comp))
        if not cmp_["skeleton_matches"]:
            raise EditError(
                f"the heavy-atom skeleton of this ligand does not occur in "
                f"{target}, so there is no renaming to apply. The compound and "
                f"the code disagree about more than names.")
        if not cmp_["ambiguity_is_symmetry_only"]:
            raise EditError(
                f"{cmp_['n_mappings']} mappings onto {target} fit equally well "
                f"and they differ in ways molecular symmetry does not explain, "
                f"so the atom correspondence is undetermined. Supply an "
                f"explicit 'mapping'.")
        mapping = dict(cmp_.get("renaming") or {})
        if cmp_["atoms_assigned_arbitrarily"]:
            notes.append(
                "NOTE: " + ", ".join(cmp_["atoms_assigned_arbitrarily"])
                + f" are topologically indistinguishable in {target}, so their "
                  "assignment is a naming convention and not a measurement.")
        if cmp_.get("mappings_truncated") or cmp_.get("ambiguity_note", "") \
                .endswith("provisional."):
            # The rename is refused when the mapping search was truncated.
            # The symmetry conclusion is what licenses permuting atom names,
            # and with a truncated solution set that conclusion rests on an
            # incomplete automorphism set.
            raise EditError(
                f"the mapping search hit its limit on this molecule, so "
                f"whether the remaining ambiguity is only molecular symmetry "
                f"could not be established. Renaming on that basis could "
                f"permute atom names in a way nobody could audit later, so it "
                f"is refused. Supply an explicit 'mapping' for the atoms you "
                f"want renamed. Nothing was written.")
        if not mapping:
            notes.append(f"atom names already match {target}; nothing renamed")
            return 0
    missing = [k for k in mapping if k not in present]
    if missing:
        raise EditError(
            f"these atoms are not in the selected residue: "
            f"{', '.join(missing)}. Nothing was renamed.")
    final = [mapping.get(n, n) for n in present]
    if len(set(final)) != len(final):
        dup = sorted({n for n in final if final.count(n) > 1})
        raise EditError(
            f"renaming would create duplicate atom names ({', '.join(dup)}). "
            f"Nothing was renamed.")
    n = 0
    for r in rows:
        nm = ed.value(r, "label_atom_id") or ed.value(r, "auth_atom_id")
        if nm in mapping:
            ed.set_pair(r, "label_atom_id", "auth_atom_id", mapping[nm])
            notes.append(f"  {nm} -> {mapping[nm]}")
            n += 1
    after = ed.atom_names(rows)
    if sorted(after) != sorted(final):
        raise EditError(
            "the renaming did not take effect on every row; nothing about "
            "this edit can be trusted. This is a bug in depverdict.")
    # What was renamed, and where, for the records outside `_atom_site`
    # that name these atoms. The mapping is the one applied, which is
    # the derived one where the request gave none, and the residue is
    # identified by the identifiers its own rows carry, in both
    # numbering schemes, because a link record may use either. `altloc`
    # is the conformer the operation selected, None where it selected
    # every conformer, so the renaming can be reconciled per conformer.
    ed.__dict__.setdefault("renames_applied", []).append({
        "auth_asym": ed.value(rows[0], "auth_asym_id"),
        "auth_seq": ed.value(rows[0], "auth_seq_id"),
        "label_asym": ed.value(rows[0], "label_asym_id"),
        "label_seq": ed.value(rows[0], "label_seq_id"),
        "icode": ed._clean(ed.value(rows[0], "pdbx_PDB_ins_code")),
        "altloc": (None if op.get("altloc") is None
                   else ed._clean(str(op.get("altloc")))),
        "mapping": dict(mapping)})
    notes.append(f"{op.get('chain')}/{code}{op.get('seqid')}: renamed "
                 f"{n} atom(s) to {code} nomenclature")
    return n


def _op_numeric(ed, op, notes, tag, label, lo=None, hi=None, fmt="%.2f"):
    rows = ed.select(op.get("chain", ""), op.get("seqid"), op.get("code", ""),
                      icode=op.get("icode"), altloc=op.get("altloc"),
                      model=op.get("model", "1"))
    try:
        val = float(op["to"])
    except (KeyError, TypeError, ValueError):
        raise EditError(f"{label} needs a numeric 'to'")
    # Not-a-number and infinity are floats and both survive float(), so a
    # non-finite value is refused here by name. The range comparison below
    # would also reject nan, because every comparison with it is false, but
    # with a message about a range.
    if not math.isfinite(val):
        raise EditError(
            f"{label} 'to' is {op['to']!r}, which is not a finite number. "
            f"Nothing was written. A non-finite value is accepted by every "
            f"text format and carries no meaning in any of them.")
    if lo is not None and not (lo <= val <= hi):
        raise EditError(
            f"{label} {val} is outside the physically meaningful range "
            f"[{lo}, {hi}], so nothing was written.")
    spanned = ed.altlocs_of(rows)
    if (tag == "occupancy" and len(spanned) > 1
            and op.get("altloc") is None):
        raise EditError(
            f"this residue has alternative conformations {spanned} and no "
            f"'altloc' was given. Writing {val} to every conformer makes the "
            f"per-atom total {val * len(spanned):.2f}, which is unphysical and "
            f"which OneDep rejects. Name the conformer, or set an occupancy "
            f"per conformer so that they sum to at most 1. Nothing was "
            f"written.")
    only = set(op.get("atoms") or [])
    n = 0
    for r in rows:
        nm = ed.value(r, "label_atom_id") or ed.value(r, "auth_atom_id")
        if only and nm not in only:
            continue
        if not ed.set_value(r, tag, fmt % val):
            raise EditError(f"this file has no _atom_site.{tag} column")
        n += 1
    if only:
        # Rows are compared with rows, not with names. One atom name spans
        # one row per alternative conformation, so a row count and a name
        # count differ on a complete edit.
        expected = sum(1 for r in rows
                       if (ed.value(r, "label_atom_id")
                           or ed.value(r, "auth_atom_id")) in only)
        if n != expected:
            raise EditError(
                f"asked for {len(only)} named atom(s) spanning {expected} "
                f"row(s) and wrote {n}. Nothing should be concluded from a "
                f"partial edit; the file was written only if this check "
                f"passed.")
    notes.append(f"{op.get('chain')}/{op.get('code')}{op.get('seqid')}: "
                 f"{label} -> {val} on {n} atom row(s)")
    return n


def op_set_occupancy(ed, op, notes):
    n = _op_numeric(ed, op, notes, "occupancy", "occupancy", 0.0, 1.0)
    notes.append(
        "NOTE: occupancy and B factor are correlated. Setting occupancy by "
        "hand and then refining B will move the fit whatever the truth of the "
        "occupancy, so the improvement is not evidence that the value is "
        "right.")
    return n


def op_set_b_iso(ed, op, notes):
    # The B factor is bounded to [0, 999.99]. `_op_numeric` checks bounds
    # only when they are given, so they are given here. A negative
    # mean-square displacement has no physical reading, and the upper bound
    # is where the PDB format's own %6.2f field stops: a larger value cannot
    # be written back out as PDB.
    #
    # Zero is admitted. It is physically degenerate but it occurs in
    # deposited files, and refusing it would reject valid input.
    return _op_numeric(ed, op, notes, "B_iso_or_equiv", "B factor",
                       0.0, 999.99)


def op_set_altloc(ed, op, notes):
    rows = ed.select(op.get("chain", ""), op.get("seqid"), op.get("code", ""),
                      icode=op.get("icode"), altloc=op.get("altloc"),
                      model=op.get("model", "1"))
    spanned = ed.altlocs_of(rows)
    if len(spanned) > 1 and op.get("altloc") is None:
        raise EditError(
            f"this residue has alternative conformations {spanned} and no "
            f"'altloc' was given to say which one to relabel. Writing one "
            f"label to all of them collapses two conformers into one, leaving "
            f"two sets of coordinates for the same atoms under the same label. "
            f"Nothing was written.")
    val = (op.get("to") or ".").strip() or "."
    only = set(op.get("atoms") or [])
    n = 0
    for r in rows:
        nm = ed.value(r, "label_atom_id") or ed.value(r, "auth_atom_id")
        if only and nm not in only:
            continue
        ed.set_value(r, "label_alt_id", val)
        ed.set_value(r, "auth_alt_id", val)
        n += 1
    notes.append(f"altloc -> {val} on {n} atom row(s)")
    return n


def op_remove_atoms(ed, op, notes):
    rows = ed.select(op.get("chain", ""), op.get("seqid"), op.get("code", ""),
                      icode=op.get("icode"), altloc=op.get("altloc"),
                      model=op.get("model", "1"))
    names = set(op.get("atoms") or [])
    if not names:
        raise EditError("remove_atoms needs 'atoms'")
    present = set(ed.atom_names(rows))
    missing = sorted(names - present)
    if missing:
        raise EditError(
            f"these atoms are not in the selected residue: "
            f"{', '.join(missing)}. Nothing was removed.")
    code = (ed.value(rows[0], "label_comp_id")
            or ed.value(rows[0], "auth_comp_id")).upper()
    doomed = [r for r in rows
              if (ed.value(r, "label_atom_id")
                  or ed.value(r, "auth_atom_id")) in names]
    n = ed.delete(doomed)
    notes.append(f"removed {n} atom(s) from {op.get('chain')}/{code}"
                 f"{op.get('seqid')}: {', '.join(sorted(names))}")
    notes.append(
        f"WHAT THE REMAINING ATOMS NOW CLAIM, for {code}. A ligand has no "
        f"SEQRES, so the component code is the only statement in the file "
        f"about what the compound is, and what is left here is either a "
        f"partially modelled instance of {code} or a different component "
        f"with its own code. {PARTIAL_LIGAND_IDENTITY} Where the atoms were "
        f"removed because the density did not support them, a partially "
        f"modelled {code}, a lower occupancy and a smaller component that "
        f"is what was actually in the drop are all live possibilities, and "
        f"the map alone does not choose between them.")
    return n


def op_remove_instance(ed, op, notes):
    rows = ed.select(op.get("chain", ""), op.get("seqid"), op.get("code", ""),
                      icode=op.get("icode"), altloc=op.get("altloc"),
                      model=op.get("model", "1"))
    code = (ed.value(rows[0], "label_comp_id")
            or ed.value(rows[0], "auth_comp_id")).upper()
    n = ed.delete(rows)
    notes.append(f"removed ligand {op.get('chain')}/{code}{op.get('seqid')} "
                 f"({n} atom rows)")
    notes.append(
        "NOTE: the component's _chem_comp and _pdbx_entity_nonpoly rows are "
        "left in place. If this was the last copy of that component, remove "
        "them too, and check the deposition remarks do not still describe it.")
    return n


def _site_report(ed, atoms, tx, ty, tz, chain_name, seqid) -> str:
    """What the placed conformer landed on, and whether it is in the cell.

    Reported, not refused: the caller asked for that position. A conformer
    placed inside the protein, or at coordinates far outside the cell, is
    almost always a mistyped centre, and this report is where the caller
    learns of it.

    Distances are to the asymmetric unit as this document holds it. Symmetry
    contacts are not checked here. The deposition checks cover them once the
    file exists.
    """
    st = getattr(ed, "structure", None)
    if st is None:
        return ""
    import math
    placed = [(a[2] + tx, a[3] + ty, a[4] + tz) for a in atoms]
    best, who = None, ""
    for ch in st[0]:
        for res in ch:
            if ch.name == chain_name and res.seqid.num == seqid:
                continue
            for at in res:
                if at.element.name == "H":
                    continue
                for (x, y, z) in placed:
                    d = math.dist((x, y, z), (at.pos.x, at.pos.y, at.pos.z))
                    if best is None or d < best:
                        best = d
                        who = (f"{ch.name}/{res.name}{res.seqid.num}/"
                               f"{at.name}")
    bits = []
    if best is not None:
        bits.append(f"nearest modelled atom in the asymmetric unit is {who} "
                    f"at {best:.2f} A"
                    + (" -- THAT IS A CLASH, so this position is inside "
                       "something already modelled"
                       if best < 2.0 else "")
                    + ". Symmetry contacts are not checked here; the "
                      "deposition checks cover those once the file exists")
    try:
        cell = st.cell
        frac = [cell.fractionalize(gemmi.Position(x, y, z)) for x, y, z in placed]
        out_of_cell = sum(1 for f in frac
                          if not (-1.0 <= f.x <= 2.0 and -1.0 <= f.y <= 2.0
                                  and -1.0 <= f.z <= 2.0))
        if out_of_cell:
            bits.append(f"{out_of_cell} of {len(placed)} atoms sit more than a "
                        f"full cell outside the unit cell, which is almost "
                        f"always a mistyped centre")
    except Exception:
        pass
    return ("SITE: " + "; ".join(bits)) if bits else ""


def _place_atoms(ed, atoms: list, code: str, chain_name: str, centre,
                 op: dict, notes: list, provenance: str) -> int:
    """Append a rigid conformer as _atom_site rows, translated to `centre`.

    One implementation, used by every source of a conformer: coordinates from
    a file, the CCD's own, and one generated from a SMILES. They differ only in
    where the atoms came from, which is why `provenance` is a parameter and is
    recorded in the edit log.
    """
    if centre:
        cx = sum(a[2] for a in atoms) / len(atoms)
        cy = sum(a[3] for a in atoms) / len(atoms)
        cz = sum(a[4] for a in atoms) / len(atoms)
        tx, ty, tz = (float(centre[0]) - cx, float(centre[1]) - cy,
                      float(centre[2]) - cz)
        shift = (tx * tx + ty * ty + tz * tz) ** 0.5
        if shift > 0.01 and "from_file" in (op or {}):
            # A pose read from a file is the one source with a relationship to
            # the density, and `centre` translates it away from that pose.
            # When both are given, the provenance note states the translation.
            provenance += (f", THEN TRANSLATED {shift:.2f} A to the centre you "
                           f"gave. If that file already held a fitted pose, "
                           f"this has discarded it: drop 'centre' to keep the "
                           f"coordinates as they are")
    else:
        tx = ty = tz = 0.0
        shift = 0.0

    # A free residue number in the chosen chain.
    #
    # label_asym_id and label_entity_id are not copied from a neighbouring
    # residue. Copying them would give, for example, a new ethylene glycol the
    # label_entity_id of the PG4 beside it, which declares the new component
    # an instance of a different compound's entity. A non-polymer component
    # is its own entity. The entity is marked unset and a note says so,
    # because the entity numbering is the annotator's, and an inherited
    # entity id is a wrong statement rather than a missing one.
    used = set()
    label_asym, entity_id = chain_name, "?"
    for r in range(ed.n_rows()):
        ch = ed.value(r, "auth_asym_id") or ed.value(r, "label_asym_id")
        if ch != chain_name:
            continue
        try:
            used.add(int(ed.value(r, "auth_seq_id")))
        except ValueError:
            pass
    seqid = int(op.get("seqid") or (max(used) + 1 if used else 1))
    if seqid in used:
        raise EditError(
            f"chain {chain_name} already has residue {seqid}; give a free "
            f"'seqid' or let depverdict choose one")

    next_id = ed.next_atom_id()
    before = ed.n_rows()
    for k, (nm, el, x, y, z, b, occ) in enumerate(atoms):
        ed.append({
            "group_PDB": "HETATM", "id": str(next_id + k),
            "type_symbol": el.upper(), "label_atom_id": nm,
            "label_alt_id": ".", "label_comp_id": code,
            "label_asym_id": label_asym, "label_entity_id": entity_id,
            "label_seq_id": ".", "pdbx_PDB_ins_code": "?",
            "Cartn_x": "%.3f" % (x + tx), "Cartn_y": "%.3f" % (y + ty),
            "Cartn_z": "%.3f" % (z + tz),
            "occupancy": "%.2f" % occ, "B_iso_or_equiv": "%.2f" % b,
            "pdbx_formal_charge": "?", "auth_seq_id": str(seqid),
            "auth_comp_id": code, "auth_asym_id": chain_name,
            "auth_atom_id": nm, "pdbx_PDB_model_num": "1",
        })
    if ed.n_rows() != before + len(atoms):
        raise EditError(
            f"appended {len(atoms)} atoms and the loop grew by "
            f"{ed.n_rows() - before}. Nothing about this edit can be trusted.")
    notes.append(f"added {chain_name}/{code}{seqid} with {len(atoms)} atom "
                 f"rows ({provenance})")

    # What is already at that position. The conformer is placed where the
    # caller asked and the placement is not refused. The site report tells a
    # caller who gave a centre by hand, or took one from a blob centroid, what
    # the conformer landed on.
    env = _site_report(ed, atoms, tx, ty, tz, chain_name, seqid)
    if env:
        notes.append(env)
    notes.append(
        "NOTE: this conformer was PLACED, not fitted. No orientation was "
        "searched, no torsion was adjusted and no map was consulted. It is a "
        "starting model: refine it, then check it against the density "
        "(ligand_density) before it means anything.")
    notes.append(
        f"NOTE: label_asym_id was set to {label_asym!r} (the auth chain) and "
        f"label_entity_id to '?', which means UNSET. They are deliberately not "
        f"copied from a neighbouring residue: a non-polymer component is its "
        f"own entity, and inheriting another compound's entity id would be a "
        f"wrong statement rather than a missing one. Add a _chem_comp row and a "
        f"_pdbx_entity_nonpoly row for {code}, record in the remarks where the "
        f"compound came from in the experiment, and let the annotator assign "
        f"the final entity. depverdict does not invent those rows: the chemical "
        f"description and the provenance are yours to write.")
    return len(atoms)


def op_add_instance(ed, op, notes):
    """Place a conformer as new _atom_site rows. Nothing is fitted.

    Three sources for the conformer, in order of preference:

      `from_file`  coordinates the caller already has, the only source with
                   any relationship to the bound conformation.
      `code`       the CCD's own conformer for a known component, with the
                   CCD atom names that deposition validates.
      `smiles`     a conformer generated from the chemistry by AceDRG, for a
                   compound with no CCD entry. The restraint dictionary comes
                   out of the same run and is returned, because refinement
                   needs it.

    `from_file` is used when it is given, then `smiles` when it is given, and
    otherwise the CCD conformer for `code`.

    Scope of the SMILES route, stated in the record on every run: a conformer
    generated from a SMILES is one of many the molecule can adopt and bears no
    relationship to the one it adopts in the site. For anything with a
    rotatable bond it is a connectivity-correct starting object, not a pose.
    It has to be fitted to the density and refined, and this package does not
    fit.
    """
    code = (op.get("code") or "").strip().upper()
    chain_name = (op.get("chain") or "L").strip()
    centre = op.get("centre")
    from_file = op.get("from_file")
    smiles = (op.get("smiles") or "").strip()
    if not code:
        raise EditError(
            "add_instance needs 'code', the component id to model it under. "
            "With 'smiles' for a compound that has no CCD entry, choose one "
            "and file a new-component request through OneDep before "
            "depositing; depverdict will not invent it, because a code is an "
            "identifier the archive owns.")
    # A component id is one to five alphanumeric characters. The rule is
    # enforced here, where every source of a conformer passes through. AceDRG
    # truncates the name it is given to five characters, so a longer code
    # would leave the model naming one component and the dictionary defining
    # another, and REFMAC stops on an unknown monomer when it is given that
    # dictionary. Such a file passes mmCIF schema validation, so no later
    # check reports it.
    import re as _re
    if not _re.fullmatch(r"[A-Z0-9]{1,5}", code):
        raise EditError(
            f"{code!r} is not a usable component id. It must be one to five "
            f"alphanumeric characters: the archive's codes are three "
            f"characters historically and five for recent ones, and anything "
            f"longer is silently truncated by the restraint generator, which "
            f"would leave the model and its dictionary naming different "
            f"components. Nothing was written.")
    if "smiles" in op and not (op.get("smiles") or "").strip():
        raise EditError(
            "'smiles' was given but is empty. Remove the key to place the "
            "CCD conformer for this code, or give a SMILES.")
    if not centre and not from_file:
        raise EditError(
            "add_instance needs 'centre' [x, y, z] or 'from_file'. There is no "
            "search for a site: this places a conformer, it does not fit one. "
            "Use ligand_blobs to find unmodelled density, and Coot or "
            "phenix.ligandfit to fit into it.")
    atoms = []
    if smiles and not from_file:
        return _add_from_smiles(ed, op, notes, code, chain_name, centre, smiles)
    if from_file:
        atoms, provenance = _donor_atoms(from_file, code, op)
    else:
        comp = ccdmod.shared().get(code)
        if comp is None:
            raise EditError(
                f"{code} is not in the CCD, so there is no conformer to place. "
                f"Supply 'from_file' with coordinates you already have.")
        ideal = comp.ideal_coords()
        if not ideal:
            raise EditError(f"the CCD entry for {code} carries no conformer")
        b = float(op.get("b_iso", 40.0))
        occ = float(op.get("occupancy", 1.0))
        for nm, (x, y, z) in ideal.items():
            atoms.append((nm, comp.element_of(nm) or "C", x, y, z, b, occ))
        provenance = (f"CCD {comp.coord_source() or 'reference'} conformer "
                      f"for {code}")

    return _place_atoms(ed, atoms, code, chain_name, centre, op,
                        notes, provenance)


def _donor_atoms(from_file, code: str, op: dict) -> tuple[list, str]:
    """The atoms of one residue named `code` in `from_file`, or a refusal.

    A donor file may hold the component more than once: two copies in the
    asymmetric unit, or the same compound at two sites. Merging every matching
    residue into one would repeat each atom name (two sulfates would become a
    ten-atom residue carrying S, O1, O2, O3, O4 twice), which is not a
    chemical object. One instance is therefore selected, and an ambiguous
    selection is refused rather than merged.

    Selectors are named `from_*` because `chain` and `seqid` on the operation
    are the destination. Any subset may be given, provided exactly one
    instance matches.
    """
    src = gemmi.read_structure(str(from_file))
    want_model = op.get("from_model")
    want_chain = op.get("from_chain")
    want_seqid = op.get("from_seqid")
    want_icode = op.get("from_icode")

    found = []
    for mi, model in enumerate(src):
        # gemmi names the model `num` (an int) from 0.7 and `name` (a string)
        # before it. Both are read, so either library version is supported.
        mname = str(getattr(model, "num", None)
                    or getattr(model, "name", None) or (mi + 1))
        for ch in model:
            for res in ch:
                if res.name.strip().upper() != code:
                    continue
                icode = (res.seqid.icode or "").strip()
                if want_model is not None and str(want_model) != str(mname):
                    continue
                if want_chain is not None and str(want_chain) != ch.name:
                    continue
                if (want_seqid is not None
                        and str(want_seqid) != str(res.seqid.num)):
                    continue
                if (want_icode is not None
                        and (want_icode or "").strip() != icode):
                    continue
                found.append((mname, ch.name, res.seqid.num, icode, res))

    if not found:
        shown = sorted({r.name.strip().upper()
                        for m in src for c in m for r in c})
        selectors = {k: op[k] for k in
                     ("from_model", "from_chain", "from_seqid", "from_icode")
                     if k in op}
        raise EditError(
            f"{from_file} contains no residue named {code}"
            + (f" matching {selectors}" if selectors else "")
            + f". Component codes present: {', '.join(shown) or 'none'}.")

    if len(found) > 1:
        listed = "; ".join(
            f"model {m} chain {c} residue {n}{i}" for m, c, n, i, _ in found)
        raise EditError(
            f"{from_file} holds {len(found)} residues named {code} ({listed}) "
            f"and the one to copy is therefore ambiguous. Nothing was "
            f"written. Name the instance with 'from_chain' and 'from_seqid' "
            f"(and 'from_model' or 'from_icode' if those also differ). "
            f"Taking every match and appending them as one residue would "
            f"produce a residue with each atom name repeated, which is not a "
            f"chemical object and which no downstream check could interpret.")

    mname, cname, num, icode, res = found[0]

    # The donor is an input that nothing has checked. A repeated atom name
    # within one residue, or a non-finite coordinate, is refused here rather
    # than copied into the model.
    seen = {}
    for a in res:
        key = (a.name, a.altloc or "")
        seen[key] = seen.get(key, 0) + 1
    repeated = sorted(k for k, v in seen.items() if v > 1)
    if repeated:
        raise EditError(
            f"residue {code} at model {mname} chain {cname} {num}{icode} in "
            f"{from_file} repeats "
            + ", ".join(f"{n!r}" + (f" altloc {al!r}" if al else "")
                        for n, al in repeated)
            + ". An atom name identifies an atom within a residue, so a "
              "repeated one cannot be copied into a new residue. Nothing was "
              "written.")
    for a in res:
        for what, v in (("x", a.pos.x), ("y", a.pos.y), ("z", a.pos.z),
                        ("B factor", a.b_iso), ("occupancy", a.occ)):
            if not math.isfinite(float(v)):
                raise EditError(
                    f"atom {a.name} of {code} in {from_file} has a "
                    f"non-finite {what} ({v!r}). Nothing was written.")

    atoms = [(a.name, a.element.name, a.pos.x, a.pos.y, a.pos.z,
              a.b_iso, a.occ) for a in res]
    where = f"model {mname} chain {cname} residue {num}{icode}"
    return atoms, f"coordinates from {from_file} ({where})"


def _add_from_smiles(ed, op, notes, code, chain_name, centre, smiles):
    """Generate a conformer from a SMILES with AceDRG, then place it.

    AceDRG is driven through `depverdict.ligand.restraints` and produces the
    restraint dictionary and a 3D conformer in one run. Refinement needs the
    dictionary, and for a compound with no CCD entry, the usual case in
    inhibitor work, AceDRG is the only source of a conformer.
    """
    from . import restraints as _restr
    out_dir = getattr(ed, "out_dir", None)
    if out_dir is None:
        raise EditError(
            "add_instance from a SMILES needs an output directory, which "
            "edit.apply supplies. This is a bug in depverdict.")
    work = pathlib.Path(out_dir) / f"restraints_{code}"

    # If the SMILES resolves to the requested code in the CCD, the CCD's
    # conformer is used: its atom names are the ones deposition validates
    # against, and AceDRG's are its own. A note states which source was used
    # in either case.
    #
    # `lib` is bound before the try, so a raise from `shared()` leaves it
    # None rather than unbound. The collision guard below then refuses when
    # the dictionary could not be loaded, instead of passing without having
    # run.
    lib = None
    hit: dict = {}
    try:
        lib = ccdmod.shared()
        hit = lib.codes_for_smiles(smiles)
    except ccdmod.CCDNotFound as e:
        hit = {"error": f"{type(e).__name__}: {e}"}
    except ImportError as e:
        hit = {"error": f"RDKit is needed to resolve a SMILES to a CCD code: "
                        f"{e}"}
    except ValueError as e:
        # A SMILES that RDKit cannot parse is refused here, before AceDRG
        # is run on it.
        raise EditError(
            f"that SMILES could not be parsed: {e}. Nothing was written.")

    if lib is None and code not in ccdmod.DEPOSITABLE_UNKNOWN:
        raise EditError(
            f"the Chemical Component Dictionary could not be loaded "
            f"({hit.get('error', 'unknown reason')}), so depverdict cannot check "
            f"whether {code} already belongs to a different component. It will "
            f"not write a file that might claim to contain a compound it does "
            f"not contain. Either install the dictionary (CCP4 ships it, or "
            f"run {ccdmod.fetch_command()}), or model it as UNL, which asserts "
            f"nothing about identity and needs no dictionary to be safe.")

    exact = list(hit.get("exact_matches") or [])
    skeleton = list(hit.get("skeleton_matches") or [])
    # A skeleton match counts as "this is that component". It is the same
    # heavy-atom connectivity differing only in a stereo, isotope or
    # protonation layer, none of which an ordinary X-ray experiment observes,
    # and it is the granularity used throughout this package.
    #
    # Measured by querying each of a sample of CCD components with its own
    # deposited SMILES, 7 to 8 percent are absent from exact_matches because
    # RDKit's InChIKey differs from the deposited one in a layer below the
    # skeleton. Both lists are therefore read, so that a component's own
    # SMILES given with its own code is accepted.
    if code in exact or code in skeleton:
        # The note names the method that matched. A formula match is
        # reported as one: a shared heavy-atom formula is not shared
        # connectivity, and HEM resolves by formula because InChI cannot
        # key an iron porphyrin.
        method = hit.get("method", "")
        if code in exact:
            how = "an exact InChIKey match"
        elif method == "formula":
            how = ("a FORMULA match only, which is weak: InChI could not key "
                   "this compound, so what agrees is the heavy-atom formula "
                   "and not the connectivity")
        else:
            how = ("a connectivity match: the InChIKey skeletons agree and "
                   "the stereo or protonation layer differs, which this "
                   "experiment does not observe anyway")
        notes.append(
            f"{smiles} is CCD component {code} ({how}), so the CCD's own "
            f"conformer is used rather than a generated one: its atom names "
            f"are the ones deposition validates against.")
        # Ambiguity is reported on both branches. A SMILES matching
        # several components does not establish which one this is, and
        # the caller's own code being among the matches is not evidence
        # that it is the right one.
        siblings = [c for c in exact + skeleton if c != code]
        if siblings:
            notes.append(
                f"NOTE: that SMILES matches {len(siblings) + 1} CCD "
                f"components, not one: {', '.join(sorted(set([code] + siblings))[:8])}"
                f"{' and more' if len(siblings) > 7 else ''}. You asked for "
                f"{code} and {code}'s own conformer was used, but the SMILES "
                f"alone does not establish which of them this is. Confirm it "
                f"against what was actually in the drop before depositing.")
        op = dict(op)
        op.pop("smiles", None)
        return op_add_instance(ed, op, notes)
    others = [c for c in exact + skeleton if c != code]
    if others:
        notes.append(
            f"NOTE: this SMILES is already in the CCD as "
            f"{', '.join(others[:6])}"
            f"{' and %d more' % (len(others) - 6) if len(others) > 6 else ''}, "
            f"and you asked for it as {code}. Depositing a known component "
            f"under a new code will be queried. Use code={others[0]} unless "
            f"you have a reason not to.")

    # The code must not already belong to a different compound.
    #
    # A placeholder code chosen for a novel compound is very likely to
    # belong to a released component already: of the eighteen obvious
    # ones, NV1-NV9 and XX1-XX9, every one is taken. Writing the model
    # under such a code states that it contains a compound it does not,
    # so the collision is refused here rather than left to a later check.
    taken = None
    if code not in ccdmod.DEPOSITABLE_UNKNOWN and lib is not None:
        taken = lib.get(code)
    if code in ccdmod.DEPOSITABLE_UNKNOWN:
        notes.append(
            f"Modelled as {code}, which asserts nothing about the compound's "
            f"identity. That is the right choice while the code is undecided: "
            f"{code} is depositable provided the remarks say why the compound "
            f"is unassigned, and OneDep assigns the real code from the "
            f"chemical definition. The restraint dictionary below is built "
            f"from the SMILES you gave, so the CHEMISTRY is yours even though "
            f"the code says unknown.")
    if taken is not None:
        raise EditError(
            f"{code} is already a CCD component: {taken.name[:70]} "
            f"({taken.formula}). Modelling your compound under it would put a "
            f"claim in the file that the file does not support, and the "
            f"archive validates atom names against that entry. Nothing was "
            f"written.\n"
            f"Pick a code that is NOT in the dictionary, or model it as UNL "
            f"while you work: UNL is a released component for unidentified "
            f"density, it IS depositable with a remark saying why, and OneDep "
            f"assigns the real code from the chemical definition at "
            f"deposition. Codes belong to the archive, so depverdict will not "
            f"choose one for you."
            + (f"\nIf you meant the known compound, use code={exact[0]}."
               if exact else ""))

    try:
        made = _restr.generate(str(work), smiles=smiles, name=code,
                               guard=getattr(ed, "guard", None))
    except EditError:
        raise
    except Exception as e:
        raise EditError(
            f"could not build a conformer from that SMILES: "
            f"{type(e).__name__}: {e}. AceDRG ships with CCP4; "
            f"depverdict.ligand.restraints.available() reports whether this "
            f"machine has it. Without it, generate the conformer yourself and "
            f"pass it as 'from_file'.")

    # The dictionary must define the component the model will name. AceDRG
    # truncates a long name, which the code validation in `op_add_instance`
    # makes unreachable. The condition is asserted here as well, because the
    # consequence would be a refinement that stops on an unknown monomer.
    if (made.get("component") or "").upper() != code:
        raise EditError(
            f"the restraint generator produced a dictionary for "
            f"{made.get('component')!r} while the model would name {code!r}. "
            f"Refinement would stop on an unknown monomer. No model was "
            f"written. This is a bug in depverdict.")

    # Read the conformer AceDRG wrote. Its dictionary carries x, y, z in
    # _chem_comp_atom; the .pdb beside it is the same coordinates.
    doc = gemmi.cif.read(made["dictionary"])
    atoms = []
    n_rows_seen, n_unparsed = 0, 0
    for blk in doc:
        tab = blk.find("_chem_comp_atom.",
                       ["atom_id", "type_symbol", "?x", "?y", "?z"])
        for row in tab:
            def cell(i):
                try:
                    return gemmi.cif.as_string(row[i]) if row.has(i) else ""
                except Exception:
                    return ""
            el = cell(1).strip().upper()
            if el in ("H", "D"):
                continue
            try:
                x, y, z = float(cell(2)), float(cell(3)), float(cell(4))
            except ValueError:
                # A heavy atom the dictionary defines and does not place.
                # It is counted, and a conformer with any such atom is
                # refused below: a conformer missing atoms is a different
                # molecule from the one requested.
                n_unparsed += 1
                continue
            atoms.append((cell(0).strip(), el, x, y, z,
                          float(op.get("b_iso", 40.0)),
                          float(op.get("occupancy", 1.0))))
            n_rows_seen += 1
        if atoms:
            break
    if not atoms:
        raise EditError(
            f"AceDRG produced {made['dictionary']} but it carries no 3D "
            f"coordinates, so there is no conformer to place. The dictionary "
            f"itself is still usable for refinement.")
    if n_unparsed:
        raise EditError(
            f"{n_unparsed} of {n_unparsed + len(atoms)} heavy atoms in "
            f"{made['dictionary']} have no usable coordinates, so the "
            f"conformer is incomplete. A partial conformer is a different "
            f"molecule from the one you asked for and placing it would put a "
            f"claim in the file that the chemistry does not support. Nothing "
            f"was written to the model; the dictionary is still at that path.")

    # Cross-check the conformer against the SMILES it came from, through a
    # different program. The dictionary and the model would otherwise agree
    # with each other and with nothing else.
    expected = None
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            expected = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
    except ImportError:
        expected = None
    if expected is not None and expected != len(atoms):
        raise EditError(
            f"the SMILES has {expected} heavy atoms and the generated "
            f"conformer has {len(atoms)}. They describe different molecules, "
            f"so nothing was written. The dictionary is at "
            f"{made['dictionary']} if you want to look at it.")
    if expected is None:
        notes.append(
            "NOTE: RDKit is not installed, so the generated conformer's atom "
            "count was NOT cross-checked against the SMILES. That check is "
            "the only thing standing between a truncated conformer and the "
            "model; install it with pip install rdkit.")

    n = _place_atoms(ed, atoms, code, chain_name, centre, op, notes,
                     provenance=f"conformer GENERATED from the SMILES by "
                                f"AceDRG ({made['acedrg']})")
    notes.append(f"restraint dictionary written to {made['dictionary']}; "
                 f"pass it to refinement as LIBIN, or REFMAC will stop on an "
                 f"unknown monomer")
    # The path is also recorded as data, so that a caller that needs it does
    # not parse a note for it: a second note also contains the words
    # "restraint dictionary".
    getattr(ed, "generated", []).append(
        {"component": code, "dictionary": made["dictionary"],
         "log": made.get("log"), "generator": made.get("acedrg"),
         "source": "smiles", "smiles": smiles})
    notes.append(
        "WARNING, and this is the important one: a conformer generated from a "
        "SMILES is ONE of the conformations the molecule can adopt and has no "
        "relationship to the one it adopts in this site. For anything with a "
        "rotatable bond it is a connectivity-correct starting object and not a "
        "pose. Fit it to the density (Coot, or phenix.ligandfit) and refine it "
        "with the dictionary above, then check it with ligand_density. Until "
        "then it is a hypothesis you have written into a coordinate file.")
    notes.append(
        f"The atom names are AceDRG's, not CCD names, because {code} has no "
        f"CCD entry. Before deposition, file a new-component request through "
        f"OneDep with the chemical definition and these names.")
    return n


_ROW_DISPATCH = {
    "set_code": op_set_code,
    "rename_atoms": op_rename_atoms,
    "set_occupancy": op_set_occupancy,
    "set_b_iso": op_set_b_iso,
    "set_altloc": op_set_altloc,
    "remove_atoms": op_remove_atoms,
    "remove_instance": op_remove_instance,
    "add_instance": op_add_instance,
}


def _rename_was_requested(renaming: dict, applied: list) -> bool:
    """Whether a renaming `inventory.diff` found is one the applied
    `rename_atoms` operations produce.

    `renaming` is one entry of `atoms_renamed`, and `applied` the editor's
    `renames_applied`. Only operations at the renaming's residue, matched
    on chain, sequence number and insertion code as `AtomSiteEditor.select`
    reads them (the author identifier, and the label identifier where the
    file carries no author one), and at its conformer, or at every
    conformer, count. They are composed in the order they ran, so C1
    renamed C2 and then C2 renamed C3 requests C1 to C3, which is the
    renaming the diff finds.
    """
    where = (str(renaming.get("chain", "")), str(renaming.get("seqid", "")),
             str(renaming.get("icode") or ""))
    alt = str(renaming.get("altloc") or "")
    held: dict = {}                        # name before the edit -> now
    for ren in applied:
        if (str(ren.get("auth_asym") or ren.get("label_asym") or ""),
                str(ren.get("auth_seq") or ren.get("label_seq") or ""),
                str(ren.get("icode") or "")) != where:
            continue
        if ren.get("altloc") is not None and ren["altloc"] != alt:
            continue
        now = {cur: orig for orig, cur in held.items()}
        held.update({now.get(src, src): dst
                     for src, dst in (ren.get("mapping") or {}).items()})
    return held.get(renaming.get("from")) == renaming.get("to")


def apply(model: str, operations: list, out_dir: str,
          out_name: str = "", guard: ReadOnlyGuard | None = None) -> dict:
    """Apply `operations` to a copy of `model`, written into `out_dir`.

    Operations run in the order given and the model is all-or-nothing: the
    first one that cannot be applied raises and no model and no edit record
    are written. A half-applied list would leave a file matching neither the
    input nor the request.

    A file that an operation generates before a later one fails is kept. A
    conformer from a SMILES means AceDRG has already run and left a restraint
    dictionary in `out_dir`. The dictionary remains valid, since it does not
    depend on the edit succeeding, and
    `out_dir/GENERATED_BUT_NOT_APPLIED.json` records what it was for.

    After the model and the record are written the inputs are digested again,
    and the call raises if any of them changed.
    """
    guard = guard or ReadOnlyGuard()
    mp = guard.register(model)
    # Every file an operation names is an input, and it is registered
    # before any output path is approved. A donor read through `from_file`
    # is then protected from being overwritten by the output and is covered
    # by the integrity record.
    for _op in operations or []:
        for _key in ("from_file",):
            _src = (_op or {}).get(_key)
            if _src:
                guard.register(_src)
    out = guard.assert_outside_inputs(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not str(mp).lower().endswith((".cif", ".mmcif")):
        raise EditError(
            f"{mp} is not mmCIF. Ligand edits are applied to mmCIF only, "
            f"because they are applied as row edits to _atom_site so that "
            f"nothing else in the file can change. Writing a PDB back out "
            f"through a parser loses the header, which for a deposition is the "
            f"part that matters. Convert first: gemmi convert in.pdb out.cif, "
            f"check the result, then edit that. A deposition is mmCIF anyway.")

    st_before = gemmi.read_structure(str(mp))
    st_before.setup_entities()
    before = inv.inventory(st_before)

    doc = gemmi.cif.read(str(mp))
    block = doc.sole_block()
    cats_before = set(block.get_mmcif_category_names())
    # What every link record asserts, measured before anything changes.
    links_before = _link_geometry(block)
    ed = AtomSiteEditor(block)
    # The output directory, for an operation that has to generate something
    # before it can place it (a conformer from a SMILES). It is the directory
    # the caller named and that `assert_outside_inputs` already vetted, so
    # nothing new about where writes may land is being decided here.
    ed.out_dir = out
    ed.guard = guard
    # The structure as it stands, so an operation can report what it is about
    # to land on. Read-only: nothing writes through this.
    ed.structure = st_before
    # Anything an operation had to generate before it could place it, as data.
    ed.generated = []

    # Measured before any operation runs, so that a component declared
    # nowhere can be attributed: one this edit left undeclared is a
    # consequence of the edit, and one that arrived that way is not.
    undeclared_before = (_components_in_coordinates(block)
                         - _declared_components(block))
    repeated_before, overfull_before = _coordinate_defects(ed)

    notes: list = []
    applied: list = []
    try:
        for i, op in enumerate(operations):
            kind = (op.get("op") or "").strip()
            fn = _ROW_DISPATCH.get(kind)
            if fn is None:
                raise EditError(
                    f"operation {i} is {kind!r}, which is not one of: "
                    + ", ".join(OPERATIONS))
            n = fn(ed, op, notes)
            applied.append({"op": kind, "request": op,
                            "atom_rows_affected": n})
    except Exception:
        # The model is all-or-nothing. An operation may already have
        # generated something before a later one failed: a conformer from a
        # SMILES means AceDRG has run and left a restraint dictionary in
        # `out_dir`. The dictionary is kept, because it is still usable and
        # takes about a minute to compute. `ligand_edits.json` is not written
        # on this path, so a note beside the dictionary records what it was
        # for.
        gen = list(getattr(ed, "generated", []))
        if gen:
            _note = safe_destination(out, "GENERATED_BUT_NOT_APPLIED.json",
                                     guard)
            _note.write_text(json.dumps({
                "what_this_is": (
                    "An operation generated these BEFORE a later operation "
                    "failed, so the edit was refused and no model was "
                    "written. These files are still valid and still usable: "
                    "a restraint dictionary does not depend on the edit "
                    "succeeding. Re-running the corrected operation list will "
                    "regenerate and overwrite them."),
                "generated": gen,
                "operations_requested": operations,
                "operations_applied_before_the_failure": applied,
                "notes_so_far": notes,
            }, indent=2))
        raise

    code_changes = {}
    for a in applied:
        if a["op"] == "set_code":
            code_changes[(a["request"].get("code") or "").strip().upper()] = \
                (a["request"].get("to") or "").strip().upper()
    notes += _sync_chem_comp(block, code_changes, undeclared_before)
    notes += _sync_struct_conn(block, code_changes)
    notes += _sync_struct_conn_atoms(
        block, ed.__dict__.get("renames_applied") or [])
    # The check that the link records followed the edit, measured from the
    # document as it now stands against what it asserted before the edit.
    _reshaped = any(a["op"] in ("remove_atoms", "remove_instance",
                                "add_instance")
                    for a in applied)
    _wrong = _assert_links_name_the_same_atoms(
        links_before, _link_geometry(block), _reshaped)
    if _wrong:
        raise EditError(
            "the edit would leave a link record naming a different atom "
            "from the one it named before: " + "; ".join(_wrong)
            + ". Nothing was written. This is a bug in depverdict, not in "
              "your file.")

    cats_after = set(block.get_mmcif_category_names())
    lost = sorted(cats_before - cats_after)
    if lost:
        raise EditError(
            f"the edit would have dropped these mmCIF categories: "
            f"{', '.join(lost)}. Nothing was written. This is a bug in "
            f"depverdict, not in your file.")

    # Postconditions on the edited coordinates, compared against the state
    # before the edit so that only what this edit caused is refused. An
    # operation knows what it changed and not what the file now says, and
    # these two properties are statements about the file.
    repeated_after, overfull_after = _coordinate_defects(ed)
    new_repeats = sorted(repeated_after - repeated_before)
    if new_repeats:
        raise EditError(
            "the edit would leave these atoms claimed by more than one row: "
            + "; ".join(f"model {m} {c}/{cm}{sq}{ic} atom {nm}"
                        + (f" altloc {al}" if al else "")
                        for m, c, sq, ic, cm, nm, al in new_repeats[:8])
            + (f" (and {len(new_repeats) - 8} more)"
               if len(new_repeats) > 8 else "")
            + ". An atom name identifies an atom within a residue, so this "
              "file would not describe a chemical object. Nothing was "
              "written.")
    new_overfull = sorted(k for k in overfull_after
                          if overfull_before.get(k, 0.0) < overfull_after[k]
                          - 1e-9)
    if new_overfull:
        raise EditError(
            "the edit would leave these atoms with a total occupancy above "
            "1: "
            + "; ".join(f"model {m} {c}/{cm}{sq}{ic} atom {nm} "
                        f"= {overfull_after[(m, c, sq, ic, cm, nm)]:.2f}"
                        for m, c, sq, ic, cm, nm in new_overfull[:8])
            + (f" (and {len(new_overfull) - 8} more)"
               if len(new_overfull) > 8 else "")
            + ". The alternative conformations of one atom are fractions of "
              "one atom, so a total above 1 is unphysical and OneDep rejects "
              "it. Nothing was written. An operation list is applied as one "
              "transaction, so give every conformer its occupancy in the "
              "same list: naming one conformer alone leaves the others as "
              "they were.")
    pre_existing = sorted(set(repeated_before)) , sorted(set(overfull_before))
    if pre_existing[0] or pre_existing[1]:
        notes.append(
            f"NOTE: this file already carried "
            f"{len(pre_existing[0])} repeated atom identit(ies) and "
            f"{len(pre_existing[1])} position(s) whose alternative "
            f"conformations sum to more than one occupancy. The edit neither "
            f"introduced nor corrected them, and they will be reported "
            f"against the deposition.")

    name = out_name or (mp.stem + "_ligands_fixed.cif")
    # The destination is validated in one place, for every writer in this
    # package. An approved `out` says nothing about `out / name`.
    try:
        dest = safe_destination(out, name, guard)
    except UnsafeDestination as exc:
        raise EditError(str(exc)) from exc
    dest.write_text(doc.as_string())

    st_after = gemmi.read_structure(str(dest))
    st_after.setup_entities()
    after = inv.inventory(st_after)
    d = inv.diff(before, after)
    # `preserved` means "nothing was lost", which reads as a failure when the
    # caller asked for a removal. The losses are reconciled with the request,
    # so the record says whether each one was requested.
    requested_removals = set()
    for entry in applied:
        if entry["op"] in ("remove_instance", "remove_atoms"):
            req = entry["request"]
            requested_removals.add((str(req.get("chain", "")),
                                    str(req.get("seqid", ""))))
    unexpected = [i for i in d["instances_lost"]
                  if (i["chain"], str(i["seqid"])) not in requested_removals]
    # The atom check uses the same key as the instance check, (chain, seqid).
    # Ligands routinely share a chain, so a chain-only match would count a
    # loss in a different ligand of that chain as requested. `inv.diff`
    # carries the structured key, so no display string is parsed.
    unexpected_atoms = [
        x for x in d["atoms_lost"]
        if (str(x.get("chain", "")), str(x.get("seqid", "")))
        not in requested_removals]
    d["losses_were_requested"] = not unexpected and not unexpected_atoms
    d["unexpected_losses"] = unexpected
    d["unexpected_atom_losses"] = unexpected_atoms
    # A renaming is reconciled with the request as a loss is. An atom a
    # renaming accounts for is in neither `atoms_lost` nor `atoms_gained`,
    # so a renaming no `rename_atoms` operation asked for is found here or
    # nowhere.
    unexpected_renames = [
        r for r in d["atoms_renamed"]
        if not _rename_was_requested(
            r, ed.__dict__.get("renames_applied") or [])]
    d["renames_were_requested"] = not unexpected_renames
    d["unexpected_renames"] = unexpected_renames

    record = {
        "input": str(mp),
        "input_sha256": _sha256(mp),
        "output": str(dest),
        "output_sha256": _sha256(dest),
        "operations_requested": operations,
        "operations_applied": applied,
        "notes": notes,
        "mmcif_categories_before": sorted(cats_before),
        "mmcif_categories_after": sorted(cats_after),
        "mmcif_categories_lost": lost,
        "inventory_before": [i.summary() for i in before],
        "inventory_after": [i.summary() for i in after],
        "ligand_diff": d,
        "generated": list(getattr(ed, "generated", [])),
        "inputs_unchanged": guard.verify_unchanged(),
        "what_this_is_not": (
            "The output has not been refined. Coordinate rows were relabelled, "
            "altered or removed exactly as requested and nothing was fitted to "
            "any map. Re-refine, then re-run the checks and the density "
            "assessment on the result."),
    }
    # The edit record is an output like any other, so its destination is
    # resolved through `safe_destination`. A path that aliases a registered
    # input, for example through a hard link, is refused rather than
    # written through.
    try:
        _rec_path = safe_destination(out, "ligand_edits.json", guard)
    except UnsafeDestination as exc:
        raise EditError(str(exc)) from exc
    _rec_path.write_text(json.dumps(record, indent=2))
    # The integrity verdict is taken after the last write, so that the
    # record's own write is inside the window the verdict covers. The inputs
    # are checked again here and the record is rewritten with the answer, to
    # a destination already shown not to alias an input.
    record["inputs_unchanged"] = guard.verify_unchanged()
    _rec_path.write_text(json.dumps(record, indent=2))
    record["record"] = str(_rec_path)
    # An edit does not succeed when an input changed. The record is written
    # first so the outputs can be found and the discrepancy inspected, and
    # then the call raises: returning normally would let a caller treat a
    # run that altered an input as a clean one.
    unchanged = record["inputs_unchanged"]
    if isinstance(unchanged, dict):
        ok = unchanged.get("intact", unchanged.get("unchanged", True))
        detail = unchanged
    else:
        ok = bool(unchanged)
        detail = unchanged
    if not ok:
        raise EditError(
            f"an input changed during this edit, so the run is not clean "
            f"and its output is not trustworthy. The outputs and the "
            f"record were written and are at {out} for inspection. "
            f"Integrity: {detail}")
    return record
