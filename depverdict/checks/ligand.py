# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Ligand checks against the wwPDB Chemical Component Dictionary.

Everything in this file is a comparison against the wwPDB Chemical Component
Dictionary (CCD), read from a local copy. The CCD is the standard the archive
applies: an atom name absent from the CCD entry for its component is rejected
whatever the refinement program accepted.

Not covered here: whether a ligand is supported by the density, which needs
the maps and is assessed in `depverdict.ligand.density`. Nothing in this file
changes a file. A missing atom is not an error on its own: an unmodelled
disordered tail is ordinary, and it is reported for a human to confirm. The
BLOCKER in that comparison is an atom name or an element the CCD entry does
not have.

With no local CCD, each chemistry check reports in a finding that it did not
run, because an empty result reads the same as a pass.
"""
from __future__ import annotations

import pathlib

from .registry import (check, Finding, Context, BLOCKER, REQUIRED, WARNING,
                       INFO, UNCHECKED)
from .. import symmetry
from ..ligand import ccd as ccdmod
from ..wording import PARTIAL_LIGAND_IDENTITY
from ..ligand import inventory as inv
from ..ligand import graph as gr
from ..geometry.measure import normalise_altloc as _norm_altloc

# Codes handled elsewhere or needing no CCD comparison.
SKIP = {"HOH", "DOD", "WAT"}


def _ccd_date(ccd) -> str:
    """How current this dictionary copy is, from its content where possible.

    The date goes into the evidence of every finding that depends on the
    dictionary, because "not in the CCD" is only as current as the file
    consulted, and that currency is the difference between a typo and a
    newly released component.

    The date is the one `--doctor` reports, through the same function:
    `ccd.build_date()` reads the newest component revision in the file.
    The filesystem modification time is a labelled fallback only. Copying,
    unpacking or installing resets it to a date later than the content,
    which makes an old copy look current: on a CCP4-9 installation the two
    differ by 36 days in that direction.
    """
    try:
        bd = ccd.build_date()
        if bd.get("date"):
            return (bd["date"] if not bd.get("is_fallback")
                    else f"{bd['date']} (filesystem time, not content)")
    except Exception:                                       # noqa: BLE001
        pass
    try:
        import datetime
        return datetime.date.fromtimestamp(
            ccd.path.stat().st_mtime).isoformat() + " (filesystem time)"
    except Exception:
        return "date unknown"


def _ccd_or_note(ctx: Context, check_name: str):
    """The CCD, or (None, an UNCHECKED finding attributed to this check).

    The absence is reported at UNCHECKED and under the calling check's own
    name. The dictionary is an input, so its absence means the check did
    not run, and the verdict is decided after coverage: any UNCHECKED
    finding makes a run read INCOMPLETE, which a WARNING does not. The
    calling check's registered name is used so that the coverage line
    counts every check that did not run.
    """
    try:
        return ccdmod.shared(), None
    except ccdmod.CCDNotFound as e:
        return None, Finding(
            check_name, UNCHECKED,
            "did not run: no local Chemical Component Dictionary, so this "
            "aspect of the ligands was not checked",
            evidence=f"{e} No conclusion about the ligands should be drawn "
                     f"from the absence of a finding here.",
            fix="CCP4 ships the CCD as $CCP4/share/libcifpp/components.cif. "
                "Source CCP4, set $DEPVERDICT_CCD to a components.cif, or run "
                f"{ccdmod.fetch_command()}. Until then, atom names, elements, "
                "formal charges and obsolete codes are unverified.")


def _instances(ctx: Context) -> list:
    if ctx.st is None:
        return []
    return [i for i in inv.inventory(ctx.st) if i.code.strip().upper() not in SKIP]


@check("ligand.inventory")
def ligand_inventory(ctx: Context) -> list[Finding]:
    """State what is modelled. Every ligand report starts from this."""
    if ctx.st is None:
        return []
    insts = _instances(ctx)
    if not insts:
        return [Finding("ligand.inventory", INFO,
                        "no non-water ligands modelled", where=ctx.model_path)]
    codes: dict = {}
    for i in insts:
        codes[i.code] = codes.get(i.code, 0) + 1
    return [Finding(
        "ligand.inventory", INFO,
        f"{len(insts)} ligand instance(s), "
        f"{sum(i.n_heavy for i in insts)} heavy atoms: "
        + ", ".join(f"{n}x {c}" for c, n in sorted(codes.items(), key=lambda kv: -kv[1])),
        evidence="; ".join(f"{i.key} ({i.n_heavy} atoms, occ "
                           f"{'/'.join(f'{o:g}' for o in i.occupancies)}, "
                           f"B {i.mean_b})" for i in insts[:12]),
        where=ctx.model_path)]


# UNL, UNK and UNX are released components whose purpose is to model
# unidentified density. OneDep accepts them and depositing one is a legitimate
# deliberate choice; what is mandatory is the remark that says so. They are
# therefore reported at REQUIRED and not at BLOCKER, which the registry
# defines as "OneDep will reject the file, or the deposition is scientifically
# wrong".
#
# The set lives in depverdict.ligand.ccd, which the edit layer also imports, so
# the check and the edit cannot disagree about which codes mean "unassigned".
DEPOSITABLE_UNKNOWN = ccdmod.DEPOSITABLE_UNKNOWN


@check("ligand.placeholder_code")
def placeholder_code(ctx: Context) -> list[Finding]:
    """A component code that says the compound was not identified.

    Three situations. A depositable unknown (UNL, UNK, UNX) is REQUIRED
    rather than BLOCKER, because the file is valid and what is missing is the
    annotation. Any other placeholder code is a BLOCKER, because the archive
    does not accept it as an identifier. A code that is not in the CCD at all
    is left to `ligand.component_known`, which owns that question.
    """
    out = []
    for i in _instances(ctx):
        code = i.code.strip().upper()
        if code not in ccdmod.PLACEHOLDER_CODES:
            continue
        ev = (f"{i.n_heavy} heavy atoms, mean B {i.mean_b}, "
              f"occupancy {'/'.join(f'{o:g}' for o in i.occupancies)}")
        if code in DEPOSITABLE_UNKNOWN:
            out.append(Finding(
                "ligand.placeholder_code", REQUIRED,
                f"{i.key} is modelled as {code}, an unidentified component",
                evidence=ev,
                fix="This IS depositable: UNL, UNK and UNX are released CCD "
                    "components for exactly this, and OneDep accepts them. It "
                    "is depositable only as a deliberate statement, so the "
                    "remarks must say why the compound is unassigned. If you "
                    "do know the compound, give depverdict its SMILES: "
                    "ligand_identity resolves a SMILES to a CCD code and will "
                    "propose the atom renaming to CCD nomenclature.",
                where=ctx.model_path))
        else:
            out.append(Finding(
                "ligand.placeholder_code", BLOCKER,
                f"{i.key} is modelled as {code}, which is not a component the "
                f"archive will accept as an identifier",
                evidence=ev,
                fix="LIG, DRG, INH, MOL and SUB are not usable component "
                    "codes. Identify the compound, or model it as UNL and say "
                    "in the remarks why it is unassigned. If the compound is "
                    "genuinely new, OneDep takes a new-component request with "
                    "the chemical definition and the atom names you used.",
                where=ctx.model_path))
    return out


@check("ligand.component_known")
def component_known(ctx: Context) -> list[Finding]:
    """Every modelled component must exist in the CCD, or be requested."""
    insts = _instances(ctx)
    if not insts:
        return []
    ccd, note = _ccd_or_note(ctx, "ligand.component_known")
    if ccd is None:
        return [note]
    out, seen = [], set()
    for i in insts:
        code = i.code.strip().upper()
        if code in seen or code in ccdmod.PLACEHOLDER_CODES:
            continue
        seen.add(code)
        comp = ccd.get(code)
        if comp is None:
            # The age of the copy decides the severity, because an absence
            # here is evidence about this file before it is evidence about
            # the archive. The archive releases weekly, so a copy older than
            # `STALE_AFTER_DAYS` cannot distinguish a new component from a
            # non-existent one, and a BLOCKER drives NOT READY. The fix text
            # states the same limit; the severity carries it as well,
            # because a caveat beside a verdict does not restrain the
            # verdict.
            #
            # An unmeasurable age counts as not fresh. `ccd.age_days`
            # returns None when the only date available is the filesystem
            # time, which overstates currency.
            age, why = ccdmod.age_days(ccd.path)
            fresh = age is not None and age <= ccdmod.STALE_AFTER_DAYS
            aged = (f"{age} days old" if age is not None
                    else "of unestablished age")
            out.append(Finding(
                "ligand.component_known",
                BLOCKER if fresh else WARNING,
                (f"{code} is not in the Chemical Component Dictionary"
                 if fresh else
                 f"{code} is not in this copy of the Chemical Component "
                 f"Dictionary, which is {aged}, so whether the code exists "
                 f"cannot be decided here"),
                evidence=f"searched {len(ccd)} components in {ccd.path}, "
                         f"built {_ccd_date(ccd)}, {aged} ({why}). The "
                         f"archive adds components weekly, so a code newer "
                         f"than this copy is indistinguishable here from a "
                         f"code that does not exist."
                         if not fresh else
                         f"searched {len(ccd)} components in {ccd.path}, "
                         f"built {_ccd_date(ccd)}, {aged} ({why})",
                fix=f"A component the archive does not define cannot be "
                    f"deposited under that code. Either it is a typo for an "
                    f"existing code, or it is genuinely new and needs a "
                    f"new-component request through OneDep with the chemical "
                    f"definition (a SMILES or an MDL file plus the atom names "
                    f"you used).\n"
                    f"BEFORE acting on this: the dictionary above is a LOCAL "
                    f"COPY built {_ccd_date(ccd)}, and a component released "
                    f"since then looks exactly like a code that does not "
                    f"exist. depverdict has no way to tell those apart offline. "
                    f"Refresh it with {ccdmod.fetch_command(refresh=True)} "
                    f"and re-run before "
                    f"treating this as a blocker.",
                where=ctx.model_path))
            continue
        if comp.release_status.upper() in ("OBS", "WDRN"):
            repl = (f" It is replaced by {comp.replaced_by}."
                    if comp.replaced_by else
                    " The CCD records no replacement, so the chemistry has to "
                    "be re-described.")
            out.append(Finding(
                "ligand.component_known", WARNING,
                f"{code} is {comp.release_status} (obsolete) in the CCD",
                evidence=f"{comp.name[:80]}; formula {comp.formula}",
                fix=f"Remodel it as the current component.{repl}",
                where=ctx.model_path))
    return out


def covalent_partners(st, instances) -> dict:
    """(chain, seqid) -> {atom name: [partner descriptions]} for covalent contacts.

    Computed once per run by `ligand.atom_names`, which uses it to tell an
    atom absent because of a covalent linkage from an unmodelled one.
    """
    import gemmi
    if st is None or not instances:
        return {}
    ns = symmetry.neighbor_search(st, 4.0)
    keys = {(i.chain, i.seqid) for i in instances}
    out: dict = {}
    for i in instances:
        for a in i.heavy:
            p = gemmi.Position(a.x, a.y, a.z)
            for mark in ns.find_atoms(p, "\0", radius=2.4):
                cra = mark.to_cra(st[0])
                same = (cra.chain.name == i.chain
                        and cra.residue.seqid.num == i.seqid)
                if same or cra.atom.element.name == "H":
                    continue
                limit = gr.bonding_distance_max(a.element,
                                                cra.atom.element.name)
                if limit is None:
                    continue
                img = st.cell.find_nearest_pbc_image(p, cra.atom.pos,
                                                     mark.image_idx)
                d = img.dist()
                if d <= 0.0 or d > limit:
                    continue
                rec = out.setdefault((i.chain, i.seqid), {}).setdefault(a.name, [])
                rec.append({
                    "partner": f"{cra.chain.name}/{cra.residue.name}"
                               f"{cra.residue.seqid.num}/{cra.atom.name}",
                    "partner_comp": cra.residue.name.upper(),
                    "partner_atom": cra.atom.name.upper(),
                    "partner_is_ligand": (cra.chain.name,
                                          cra.residue.seqid.num) in keys,
                    "distance_A": round(d, 2),
                    "same_asu": img.same_asu(),
                    "symmetry": "" if img.same_asu()
                                else img.symmetry_code(True),
                })
    return out


def explained_by_linkage(comp, missing: list, linked_atoms) -> list:
    """Of `missing`, the atoms whose absence the covalent linkage explains.

    A sugar in a glycan has no O1: the glycosidic bond replaces it. A linked
    amino acid has no OXT. Reported as unmodelled atoms, these would fire on
    every sugar of every glycan, so they are separated from the atoms that
    are absent for another reason.

    The test is local and definitional rather than a list of special cases: an
    absent atom is explained when the CCD says it is bonded to an atom that is
    itself covalently bonded, in these coordinates, to a different residue. The
    position the missing atom would occupy is taken by the linkage.
    """
    if not missing or not linked_atoms:
        return []
    neighbours: dict = {}
    for b in comp.bonds:
        neighbours.setdefault(b.a, set()).add(b.b)
        neighbours.setdefault(b.b, set()).add(b.a)
    out = []
    for m in missing:
        if any(partner in linked_atoms for partner in neighbours.get(m, ())):
            out.append(m)
    return out


@check("ligand.atom_names")
def atom_names(ctx: Context) -> list[Finding]:
    """Atom names and elements against the CCD definition.

    Three different findings come out of one comparison, and they are kept
    apart because they mean different things:

      a name the CCD does not have     BLOCKER. The archive validates names.
      a wrong element on a right name  BLOCKER. It is a different compound.
      a CCD atom not modelled          INFO, or WARNING where a third or more
                                       of the heavy atoms are absent. Disorder
                                       is ordinary and is reported so that it
                                       is confirmed. An atom replaced by a
                                       covalent linkage is listed separately,
                                       at INFO.
    """
    insts = _instances(ctx)
    if not insts:
        return []
    ccd, note = _ccd_or_note(ctx, "ligand.atom_names")
    if ccd is None:
        # Each check reports its own coverage, so this one appears in the
        # report and in the count of checks that did not run.
        return [note]
    links = covalent_partners(ctx.st, insts)
    out = []
    for i in insts:
        code = i.code.strip().upper()
        if code in ccdmod.PLACEHOLDER_CODES:
            continue
        comp = ccd.get(code)
        if comp is None:
            continue        # component_known reported it
        g = gr.graph_from_residue_like(i)
        cmp_ = gr.compare_by_name(g, comp)
        if cmp_["unknown_atom_names"]:
            out.append(Finding(
                "ligand.atom_names", BLOCKER,
                f"{i.key}: {len(cmp_['unknown_atom_names'])} atom name(s) are "
                f"not in the CCD entry for {code}",
                evidence=f"not in {code}: "
                         f"{', '.join(cmp_['unknown_atom_names'][:10])}"
                         f"{'...' if len(cmp_['unknown_atom_names']) > 10 else ''}",
                fix="Rename them to CCD nomenclature. depverdict can derive the "
                    "mapping from the connectivity (ligand_identity) and apply "
                    "it to a copy of the file (fix_ligands with rename_atoms). "
                    "If the atoms are genuinely not part of this component, the "
                    "component is wrong, not the names.",
                where=ctx.model_path))
        if cmp_["wrong_element"]:
            ev = "; ".join(f"{w['atom']} modelled as {w['model']}, "
                           f"CCD says {w['ccd']}" for w in cmp_["wrong_element"][:6])
            out.append(Finding(
                "ligand.atom_names", BLOCKER,
                f"{i.key}: {len(cmp_['wrong_element'])} atom(s) have an element "
                f"the CCD does not give them",
                evidence=ev,
                fix="An element is not a label: it sets the scattering, so the "
                    "refinement has been fitting the wrong number of electrons. "
                    "Decide which is right, the element or the component code, "
                    "and correct that one. Species a few electrons apart cannot "
                    "be told apart by density; the chemistry of the experiment "
                    "decides.",
                where=ctx.model_path))
        miss = cmp_["missing_atoms"]
        linked_atoms = set(links.get((i.chain, i.seqid), {}))
        linked_away = explained_by_linkage(comp, miss, linked_atoms)
        if linked_away:
            miss = [m for m in miss if m not in linked_away]
            out.append(Finding(
                "ligand.atom_names", INFO,
                f"{i.key}: {len(linked_away)} atom(s) absent because the "
                f"component is covalently linked",
                evidence=f"{', '.join(linked_away)}; bonded in the CCD to "
                         f"{', '.join(sorted(linked_atoms))}, which is "
                         f"covalently bonded here to "
                         + "; ".join(
                             sorted({pp['partner']
                                     for a in linked_atoms
                                     for pp in links[(i.chain, i.seqid)][a]})),
                fix="Expected, and no action: a glycosidic bond replaces a "
                    "sugar's O1 and a peptide bond replaces OXT. Reported so "
                    "that the atom count still reconciles, and so a link that "
                    "is NOT declared in _struct_conn is visible as a separate "
                    "finding.",
                where=ctx.model_path))
        if miss:
            frac = len(miss) / max(comp.n_heavy, 1)
            sev = WARNING if frac >= 0.34 else INFO
            out.append(Finding(
                "ligand.atom_names", sev,
                f"{i.key}: {len(miss)} of {comp.n_heavy} CCD heavy atoms are "
                f"not modelled ({100 * frac:.0f}%)",
                evidence=f"absent: {', '.join(miss[:12])}"
                         f"{'...' if len(miss) > 12 else ''}",
                fix=("Confirm this is disorder and not the wrong compound. An "
                     "unmodelled tail is ordinary and needs no action. But a "
                     "third or more of a ligand missing usually means one of: "
                     "the compound is a fragment or a degradation product, the "
                     "density was over-interpreted, or the occupancy is low "
                     "enough that the ligand should be questioned. Check it "
                     "against the density (ligand_density) before deciding. "
                     + PARTIAL_LIGAND_IDENTITY
                     if sev == WARNING else
                     "No action if this is disorder, which is the usual case. "
                     "Recorded so it is a decision rather than an oversight."),
                where=ctx.model_path))
    return out


def _polymeric_by_entity(ctx: Context) -> set:
    """Components the file assigns to a polymer or branched entity.

    Joined through `_atom_site.label_entity_id` to `_entity.type`, so
    the answer is the deposition's own, not a guess from the name or
    from `het_flag`. A modified amino acid and a glycan residue are
    both written as HETATM and both belong to a polymer or branched
    entity, which is why `het_flag` cannot separate them from a ligand.

    Returns an empty set where the categories are absent, so nothing is
    excluded on a file that declares no entities.
    """
    if ctx.cif is None:
        return set()
    etype = {}
    ids = list(ctx.cif.column("_entity", "id") or [])
    types = list(ctx.cif.column("_entity", "type") or [])
    for i, t in zip(ids, types):
        etype[str(i).strip()] = str(t).strip().lower()
    if not etype:
        return set()
    comps = list(ctx.cif.column("_atom_site", "label_comp_id") or [])
    ents = list(ctx.cif.column("_atom_site", "label_entity_id") or [])
    out = set()
    for c, e in zip(comps, ents):
        t = etype.get(str(e).strip(), "")
        if t in ("polymer", "branched"):
            out.add(str(c).strip().upper())
    return out


@check("ligand.declared_as_entity", requires=("cif",))
def declared_as_entity(ctx: Context) -> list[Finding]:
    """_chem_comp and the non-polymer entity rows OneDep requires.

    These are generated by some programs and not others, so they are routinely
    absent from a file that refines perfectly well. They are also not optional.
    """
    insts = _instances(ctx)
    if not insts or ctx.cif is None:
        return []
    # A converted model cannot answer this question. `_chem_comp` restates
    # which component codes appear in the coordinates, so a converter
    # writes it from the residue names, and a comparison would check the
    # model against itself. Whether the depositor declared the components
    # cannot be read from a file this package generated, so the check
    # reports UNCHECKED and asks for the declaration, as
    # `entity.seqres_present` does for the sequence.
    if getattr(ctx, "model_was_converted", False):
        return [Finding(
            "ligand.declared_as_entity", UNCHECKED,
            "the supplied model is PDB format, which carries no "
            "`_chem_comp`, and the mmCIF read here was converted by this "
            "package, which writes that category from the residue names. "
            "Comparing the model against it would compare the model "
            "against itself, so NOTHING WAS CHECKED. PLEASE SUPPLY the "
            "declaration, or an mmCIF from the refinement program.",
            evidence=(f"{len(insts)} modelled component instance(s); the "
                      f"category present here is machine-written and is "
                      f"not the depositor's declaration"),
            fix="Supply an mmCIF written by the refinement or deposition "
                "program, which declares `_chem_comp` and "
                "`_pdbx_entity_nonpoly` as the depositor states them. "
                "OneDep builds the chemical description from those rows.",
            where=ctx.model_path)]
    declared = {c.strip().upper() for c in ctx.cif.column("_chem_comp", "id")}
    nonpoly = {c.strip().upper()
               for c in ctx.cif.column("_pdbx_entity_nonpoly", "comp_id")}
    modelled = {i.code.strip().upper() for i in insts}
    out = []
    missing = sorted(modelled - declared)
    if missing:
        out.append(Finding(
            "ligand.declared_as_entity", REQUIRED,
            f"{len(missing)} modelled component(s) have no _chem_comp row: "
            + ", ".join(missing),
            evidence=f"_chem_comp declares {len(declared)} component(s)"
                     + (f": {', '.join(sorted(declared)[:12])}" if declared
                        else " (category absent)"),
            fix="Add a _chem_comp row per component. OneDep builds the chemical "
                "description from this category, and a component present in the "
                "coordinates and absent here is a file the annotator has to "
                "query.",
            where=ctx.model_path))
    if declared:
        # A component the file itself assigns to a polymer or branched
        # entity is not a non-polymer entity. `_pdbx_entity_nonpoly` has
        # one row per non-polymer entity, so demanding a row for a
        # modified amino acid or a glycan residue would ask the depositor
        # to contradict their own `label_entity_id`.
        #
        # Measured over 200 released entries, the rule without this
        # exclusion warns on 34: 28 naming only polymer components, 6
        # polymer or branched, and none naming a non-polymer entity. The
        # components are `MSE` (14), `BMA`, `MAN`, `DPR`, `ACE`, `PCA`:
        # selenomethionine, glycans and modified termini, all written as
        # HETATM and all part of a declared polymer or branched entity.
        #
        # The exclusion is read from the file's own categories rather
        # than from a list of names, so every component is handled by
        # what the deposition says about it.
        _poly_comps = _polymeric_by_entity(ctx)
        missing_np = sorted(modelled - nonpoly - _poly_comps)
        if missing_np:
            out.append(Finding(
                "ligand.declared_as_entity", WARNING,
                f"{len(missing_np)} component(s) have no _pdbx_entity_nonpoly "
                f"row: " + ", ".join(missing_np),
                evidence=f"_pdbx_entity_nonpoly covers "
                         f"{', '.join(sorted(nonpoly)) or 'nothing'}",
                fix="Each non-polymer component is its own entity. Without the "
                    "row the component has no entity, and the deposition cannot "
                    "declare how many copies of it there are.",
                where=ctx.model_path))
    return out


#: The nucleophile atoms each warhead's target names, by residue and atom.
WARHEAD_NUCLEOPHILES = {
    "serine": {("SER", "OG")}, "cysteine": {("CYS", "SG")},
    "lysine": {("LYS", "NZ")}, "threonine": {("THR", "OG1")},
    "tyrosine": {("TYR", "OH")},
    "histidine": {("HIS", "NE2"), ("HIS", "ND1")},
    "aspartate": {("ASP", "OD1"), ("ASP", "OD2")}}

#: How close a warhead atom must sit to its nucleophile to be reported.
#: This package's bar, not a published one: beyond bonding distance (a
#: contact within it is the first part of the check) and close enough
#: for the group to be in contact with the nucleophile.
WARHEAD_ATTACK_DISTANCE_A = 3.5


#: The symmetry relation a link record or a contact carries when no
#: operator is stated: the two atoms in one asymmetric unit, in different
#: ones, or unspecified.
SAME_ASU, OTHER_ASU, ANY_ASU = "same asymmetric unit", \
    "another asymmetric unit", "unspecified"

#: The operator that maps a position onto itself.
IDENTITY_OPERATOR = "1_555"


def _address(chain, seqid, icode, comp, atom) -> tuple:
    """One atom's address in the author numbering the coordinates use:
    chain, residue number, insertion code, component, atom name.

    The alternate location is not part of it: a link record that names no
    conformer, or one conformer, declares the bond for the atom, and
    `ligand.declared_link` measures it over every conformer the same way.
    """
    return (str(chain or ""), seqid, str(icode or "").strip(),
            str(comp or "").upper(), str(atom or "").upper())


def _symmetry_code(value: str) -> str:
    """A `_struct_conn.ptnr*_symmetry` value, or '' where none is stated."""
    v = str(value or "").strip()
    return "" if v in ("", "?", ".") else v


def _inverse_translation(code: str) -> str:
    """The inverse of a pure lattice translation `1_abc`, or ''.

    Only the identity operator with a lattice translation is inverted
    here. Any other operator returns '', and the relation is then read as
    another asymmetric unit without naming the operator.
    """
    parts = code.split("_")
    if (len(parts) != 2 or parts[0] != "1" or len(parts[1]) != 3
            or not parts[1].isdigit()):
        return ""
    return "1_" + "".join(str(10 - int(c)) for c in parts[1])


def _relation(from_code: str, to_code: str, asu) -> str:
    """How the second partner of a link sits relative to the first.

    Where the record states operators and the first partner is at the
    identity, the relation is the second partner's operator, which is
    the symmetry code a contact measured from the first atom carries.
    Where the second partner is at the identity and the first is a pure
    lattice translation, the relation is that translation's inverse.
    Otherwise it is read from gemmi's own reading of the record: one
    asymmetric unit, another, or unspecified.
    """
    import gemmi
    a, b = _symmetry_code(from_code), _symmetry_code(to_code)
    if a in ("", IDENTITY_OPERATOR) and b:
        return b
    if b in ("", IDENTITY_OPERATOR) and a:
        inv_code = _inverse_translation(a)
        if inv_code:
            return inv_code
    if a and b and a == b:
        return IDENTITY_OPERATOR
    if asu == gemmi.Asu.Same:
        return SAME_ASU
    if asu == gemmi.Asu.Different:
        return OTHER_ASU
    return ANY_ASU


def _relation_matches(relations, code: str, same_asu: bool) -> bool:
    """Whether a contact whose partner image carries symmetry `code` is
    one of the declared `relations`."""
    for r in relations:
        if r == ANY_ASU or r == code:
            return True
        if r == SAME_ASU and same_asu:
            return True
        if r == OTHER_ASU and not same_asu:
            return True
    return False


def _declared_links(ctx) -> dict:
    """Every link the model declares, keyed on both partners' addresses.

    Read from gemmi's `Structure.connections`, which carries LINK records
    of a PDB-format model and `_struct_conn` rows of an mmCIF in one
    numbering scheme: the author chain and residue number the coordinates
    themselves use. So a link declared for one copy of a ligand declares
    nothing for another copy, and a contact is compared with the record
    on the chain, residue number, insertion code, component and atom of
    BOTH partners, and on the symmetry relation the record states.

    `by_address` maps (first address, second address) to the set of
    symmetry relations declared between them, in both orientations. The
    operators are read from `_struct_conn.ptnr1_symmetry` and
    `ptnr2_symmetry` by the row id; a model with no such category, as a
    PDB-format model, is read through gemmi's own same-or-other
    asymmetric unit reading of the record.

    `by_name` holds the links whose partners carry no author chain or
    residue number, which is how gemmi returns a `_struct_conn` row that
    states only label columns. Those are matched by component and atom
    name alone, the one comparison such a row supports, so for such a
    file a link declared for one copy still stands for every copy.
    """
    ops = {}
    if ctx.cif is not None:
        for r in ctx.cif.table("_struct_conn",
                               ["id", "ptnr1_symmetry", "ptnr2_symmetry"]):
            ops[r.get("id", "")] = (r.get("ptnr1_symmetry", ""),
                                    r.get("ptnr2_symmetry", ""))
    by_address: dict = {}
    by_name: set = set()
    for c in getattr(ctx.st, "connections", ()) or ():
        try:
            p1, p2 = c.partner1, c.partner2
            ends = []
            for p in (p1, p2):
                seq = p.res_id.seqid.num
                ends.append(None if (not p.chain_name or seq is None) else
                            _address(p.chain_name, int(seq),
                                     p.res_id.seqid.icode,
                                     p.res_id.name, p.atom_name))
            names = ((p1.res_id.name.upper(), p1.atom_name.upper()),
                     (p2.res_id.name.upper(), p2.atom_name.upper()))
        except Exception:                                     # noqa: BLE001
            continue
        if ends[0] is None or ends[1] is None:
            by_name.add(names[0] + names[1])
            by_name.add(names[1] + names[0])
            continue
        s1, s2 = ops.get(c.name, ("", ""))
        by_address.setdefault((ends[0], ends[1]), set()).add(
            _relation(s1, s2, c.asu))
        by_address.setdefault((ends[1], ends[0]), set()).add(
            _relation(s2, s1, c.asu))
    return {"by_address": by_address, "by_name": by_name}


def _is_declared(declared: dict, first: tuple, second: tuple, code: str,
                 same_asu: bool) -> bool:
    """Whether a contact from `first` to the image `code` of `second` is
    declared by a link record."""
    rel = declared["by_address"].get((first, second))
    if rel and _relation_matches(rel, code, same_asu):
        return True
    return (first[3], first[4], second[3], second[4]) in declared["by_name"]


def _warheads_beside_nucleophiles(ctx, insts, declared, ns) -> list:
    """INFO findings for a warhead whose atoms sit beside its nucleophile
    with no link declared between the two.

    The group is found from the component's CCD connectivity
    (`ligand.warhead.scan`), never from the density, so the answer does
    not depend on the contact it explains. A link declared from any atom
    of THIS copy of the component to THIS nucleophile atom, at the
    symmetry relation of the contact, accounts for the site; a link
    declared for another copy does not.

    ON NOTHING: a component the CCD here does not hold, or one the scan
    cannot read, is not scanned. Those are counted by reason and named in
    one INFO finding with `measured=False`, because a component the
    instrument could not read is a fact about the instrument and not an
    absence of a warhead. The pattern set is finite, so no finding is not
    evidence that a ligand is non-covalent.
    """
    import tempfile
    import gemmi
    from ..ligand import warhead as _wh
    st = ctx.st
    out, seen = [], set()
    sites: dict = {}
    for (first, second), rel in declared["by_address"].items():
        sites.setdefault((first[:4], second), set()).update(rel)
    names_only = {(d[0], d[2], d[3]) for d in declared["by_name"]}
    candidates = [i for i in insts if len(i.heavy) >= 4]
    not_scanned: dict = {}
    try:
        _c = ccdmod.shared()
    except Exception as exc:                                  # noqa: BLE001
        _c = None
        if candidates:
            not_scanned[f"no local Chemical Component Dictionary "
                         f"({type(exc).__name__})"] = sorted(
                {i.code for i in candidates})
    scans: dict = {}
    for i in (candidates if _c is not None else []):
        if i.code not in scans:
            txt = _c.block_text(i.code) if i.code in _c else None
            if not txt:
                scans[i.code] = None
                not_scanned.setdefault("not in the CCD here", []).append(
                    i.code)
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    dpath = pathlib.Path(tmp) / f"{i.code}.cif"
                    dpath.write_text(txt)
                    try:
                        scans[i.code] = _wh.scan(str(dpath), i.code)
                    except Exception as exc:                  # noqa: BLE001
                        scans[i.code] = None
                        not_scanned.setdefault(
                            f"the scan could not read it "
                            f"({type(exc).__name__}: {str(exc)[:120]})",
                            []).append(i.code)
        scan = scans[i.code]
        if scan is None:
            continue
        inst = _address(i.chain, int(i.seqid), i.icode, i.code, "")[:4]
        by_name = {a.name.upper(): a for a in i.heavy}
        for hit in scan.get("warheads") or []:
            targets = set()
            for k, atoms in WARHEAD_NUCLEOPHILES.items():
                if k in hit["reacts_with"]:
                    targets |= atoms
            for an in hit["atoms"]:
                a = by_name.get(str(an).upper())
                if a is None:
                    continue
                p0 = gemmi.Position(a.x, a.y, a.z)
                for mark in ns.find_atoms(p0, "\0",
                                          radius=WARHEAD_ATTACK_DISTANCE_A):
                    cra = mark.to_cra(st[0])
                    pair = (cra.residue.name.upper(), cra.atom.name.upper())
                    if pair not in targets:
                        continue
                    img = st.cell.find_nearest_pbc_image(p0, cra.atom.pos,
                                                         mark.image_idx)
                    # A link declared from any atom of this copy of the
                    # component to this nucleophile atom, at this
                    # symmetry relation, accounts for the site.
                    nuc = _address(cra.chain.name, cra.residue.seqid.num,
                                   cra.residue.seqid.icode,
                                   cra.residue.name, cra.atom.name)
                    rel = sites.get((inst, nuc))
                    if rel and _relation_matches(
                            rel, img.symmetry_code(True), img.same_asu()):
                        continue
                    if (i.code.upper(),) + pair in names_only:
                        continue
                    d = img.dist()
                    limit = gr.bonding_distance_max(a.element,
                                                    cra.atom.element.name)
                    if d <= 0.0 or d > WARHEAD_ATTACK_DISTANCE_A or (
                            limit is not None and d <= limit):
                        continue
                    site = (i.key, cra.chain.name, cra.residue.seqid.num)
                    if site in seen:
                        continue
                    seen.add(site)
                    out.append(Finding(
                        "ligand.undeclared_link", INFO,
                        f"{i.key}: its {hit['warhead'].replace('_', ' ')} "
                        f"atom {a.name} sits {d:.2f} A from "
                        f"{cra.chain.name}/{cra.residue.name}"
                        f"{cra.residue.seqid.num}/{cra.atom.name}, a "
                        f"nucleophile that group reacts with, and no link "
                        f"is declared between them",
                        evidence=(f"{hit['chemistry']}. The group was found "
                                  f"from the component's connectivity; "
                                  f"{WARHEAD_ATTACK_DISTANCE_A} A is this "
                                  f"package's bar"),
                        fix=("Decide whether the complex is covalent. If it "
                             "is, model the bond and declare it in "
                             "_struct_conn; if it is not, nothing is owed "
                             "and this note can be ignored."),
                        where=ctx.model_path))
    if not_scanned:
        n_codes = len({c for v in not_scanned.values() for c in v})
        n_inst = sum(1 for i in candidates
                     if any(i.code in v for v in not_scanned.values()))
        copies = "copy" if n_inst == 1 else "copies"
        out.append(Finding(
            "ligand.undeclared_link", INFO,
            f"{n_codes} component(s), in {n_inst} modelled {copies}, were "
            f"not scanned for a group that reacts with a nucleophile",
            measured=False,
            evidence=("; ".join(
                f"{why}: {', '.join(sorted(set(codes)))}"
                for why, codes in sorted(not_scanned.items()))
                + f". {len(candidates)} modelled component "
                  f"{'copy' if len(candidates) == 1 else 'copies'} of four "
                  f"or more heavy atoms were candidates. No conclusion about "
                  f"whether these components carry a reactive group "
                  f"follows from the absence of a finding here."),
            fix=("Where a covalent complex is possible for one of these "
                 "components, read its chemistry and the contacts at the "
                 "site directly."),
            where=ctx.model_path))
    return out


@check("ligand.undeclared_link")
def undeclared_link(ctx: Context) -> list[Finding]:
    """A covalent contact in the coordinates with nothing in _struct_conn.

    This is how a covalent inhibitor reaches an annotator as an unexplained
    1.8 Angstrom contact. It is also how a glycan arrives: NAG at bonding
    distance from an asparagine ND2 and no LINK anywhere in the file.

    Distances are symmetry aware. A contact to a neighbouring molecule is
    reported with its symmetry code, because a covalent bond across a crystal
    contact is a different claim from one within the molecule and is usually a
    modelling error.

    A contact counts as declared only when a link record names both of its
    atoms by chain, residue number, insertion code, component and atom, at
    the symmetry relation of the contact. A structure with two copies of a
    covalent inhibitor and a link declared for one of them is reported for
    the other, which is the ordinary way a missing link reaches an
    annotator.
    """
    import gemmi
    insts = _instances(ctx)
    if not insts or ctx.st is None:
        return []
    # A PDB-format model declares a covalent link with a LINK record and
    # carries no `_struct_conn` category, and `pdb_extract` drops the LINK
    # records when it converts. gemmi parses LINK records and
    # `_struct_conn` into the same `Structure.connections`, so reading
    # that covers both formats and is what the depositor wrote. Each link
    # is keyed on the full address of both partners and the symmetry
    # relation the record states (`_declared_links`), so the declaration
    # for one copy of a ligand does not stand for another copy.
    declared = _declared_links(ctx)
    st = ctx.st
    ns = symmetry.neighbor_search(st, 4.0)
    ligand_keys = {(i.chain, i.seqid) for i in insts}
    out = []
    for i in insts:
        for a in i.heavy:
            p = gemmi.Position(a.x, a.y, a.z)
            for mark in ns.find_atoms(p, "\0", radius=2.4):
                cra = mark.to_cra(st[0])
                if (cra.chain.name, cra.residue.seqid.num) in ligand_keys:
                    continue    # ligand-to-ligand, or itself
                if cra.atom.element.name == "H":
                    continue
                # A covalent bond, not a close contact: inside the covalent
                # radii sum, with a tolerance tighter than the one used for
                # perceiving a ligand's own connectivity. The same function
                # decides this for the test fixture that plants one.
                limit = gr.bonding_distance_max(a.element,
                                                cra.atom.element.name)
                if limit is None:
                    continue    # a metal: coordination, not a covalent bond
                img = st.cell.find_nearest_pbc_image(p, cra.atom.pos,
                                                     mark.image_idx)
                d = img.dist()
                if d <= 0.0 or d > limit:
                    continue
                ra = gr.COVALENT_RADII[a.element.upper()]
                rb = gr.COVALENT_RADII[cra.atom.element.name.upper()]
                if _is_declared(
                        declared,
                        _address(i.chain, int(i.seqid), i.icode, i.code,
                                 a.name),
                        _address(cra.chain.name, cra.residue.seqid.num,
                                 cra.residue.seqid.icode, cra.residue.name,
                                 cra.atom.name),
                        img.symmetry_code(True), img.same_asu()):
                    continue
                sym = "" if img.same_asu() else f" (symmetry {img.symmetry_code(True)})"
                # A water is not a partner the archive accepts in a `covale`
                # link. HOH, DOD and WAT are excluded from `_instances` by
                # SKIP, so a water is never in `ligand_keys` and a short
                # ligand-to-water contact reaches this finding. The contact
                # is reported, with advice that does not offer a
                # _struct_conn row. Over the 200 entries of
                # bench/cohort.json the check fires twice and one of the two
                # is of this kind: `5PSK B/EDO203/O2` against `B/HOH317/O`
                # at 1.31 A.
                to_solvent = cra.residue.name.upper() in SKIP
                how_to_fix = (
                    "A water is not a covalent partner the archive will "
                    "accept, so there is nothing to declare: at this "
                    "separation the contact is too short and the model "
                    "needs attention. Re-examine the site, and if the "
                    "water is a mismodelled atom of the component or an "
                    "ion, correct it there."
                    if to_solvent else
                    "If it is covalent, declare it: a _struct_conn row with "
                    "conn_type_id 'covale', both partners and the distance, "
                    "and the linked component needs link restraints in "
                    "refinement or the geometry will fight the bond. If it "
                    "is not covalent, the contact is too short and the "
                    "model needs attention.")
                out.append(Finding(
                    "ligand.undeclared_link", WARNING,
                    f"{i.key}/{a.name} is at bonding distance from "
                    f"{cra.chain.name}/{cra.residue.name}"
                    f"{cra.residue.seqid.num}/{cra.atom.name} "
                    f"({d:.2f} A) with no _struct_conn entry{sym}",
                    evidence=f"covalent radii sum {ra + rb:.2f} A; "
                             f"observed {d:.2f} A"
                             + ("; this contact is to a symmetry copy, so a "
                                "covalent bond here would be a bond between "
                                "crystal neighbours" if sym else ""),
                    fix=how_to_fix,
                    where=ctx.model_path))
    # A WARHEAD BESIDE ITS NUCLEOPHILE, with no link declared: the
    # covalent complex modelled as non-covalent. Reported at INFO. The
    # statement of which components were not scanned is coverage, and is
    # kept outside the cap below.
    notes = _warheads_beside_nucleophiles(ctx, insts, declared, ns)
    out.extend(f for f in notes if f.measured is not False)
    coverage = [f for f in notes if f.measured is False]
    # The cap is announced in a closing finding. A glycoprotein legitimately
    # has many links and this check must not bury the rest of a report, and
    # an unannounced truncation would make the count a lower bound that
    # reads as a total.
    LIMIT = 20
    if len(out) <= LIMIT:
        return out + coverage
    kept, n_total = out[:LIMIT], len(out)
    kept.append(Finding(
        "ligand.undeclared_link", WARNING,
        f"{n_total} undeclared covalent contacts were found; the {LIMIT} "
        f"listed above are the ones reported and {n_total - LIMIT} are not "
        f"shown",
        evidence=f"capped at {LIMIT} findings so one check cannot bury the "
                 f"rest of the report. The listed contacts are therefore a "
                 f"LOWER BOUND, not a total.",
        fix="A glycan or a polysaccharide has many links and every one needs a "
            "_struct_conn row. Generate them programmatically rather than one "
            "at a time, then re-run this check and expect it to report none.",
        where=ctx.model_path))
    return kept + coverage


#: How a declared link the coordinates contradict is reported, by the
#: kind of link. Covalent and disulfide links follow
#: `entity.chain_connectivity`, the other check of a declared bond
#: against the coordinates: there the file contradicts itself, which is
#: a BLOCKER. A metal-coordination link is reported at WARNING, because
#: coordination distances depend on the element and the bar it is
#: judged against is this package's own.
DECLARED_LINK_SEVERITY = {"covalent": BLOCKER, "disulfide": BLOCKER,
                          "metal coordination": WARNING}

#: The longest declared disulfide in the 200-entry released cohort, in
#: Angstrom: 2I04 `disulf2`. Two of the 299 declared disulfides measured
#: there lie past the bonding bar (2I04 at 2.880 A, 6H0M at 2.795 A) and
#: none past 2.880 A. `bench/measure_declared_link_cohort.py` writes the
#: measurement to `bench/declared_link_cohort.json`, and
#: `tests/test_declared_link_stretched.py` compares this figure with it.
DISULFIDE_COHORT_LONGEST_A = 2.880

#: This package's margin past the longest released disulfide, in
#: Angstrom. The cohort supports a stretched disulfide up to 2.880 A and
#: is silent beyond it; the margin allows for the coordinate error of a
#: sulfur at that distance and is a choice, not a measurement.
DISULFIDE_STRETCH_MARGIN_A = 0.1

#: A declared disulfide whose sulfurs are apart by less than their radii
#: sum plus this is read as a stretched disulfide and reported at WARNING,
#: not as a record naming the wrong atom. Derived from the cohort: the
#: longest released disulfide less the sulfur radii sum (2 x 1.05 A), plus
#: `DISULFIDE_STRETCH_MARGIN_A`, which puts the bar at 2.98 A. A declared
#: pair further apart, as a record naming the wrong cysteine leaves, is a
#: BLOCKER. A covalent link keeps the strict bar, because a rename that
#: leaves its record naming a neighbouring atom can sit as close as
#: 2.5 A.
DISULFIDE_STRETCH_A = round(DISULFIDE_COHORT_LONGEST_A
                            - 2 * gr.COVALENT_RADII["S"]
                            + DISULFIDE_STRETCH_MARGIN_A, 3)

#: `_struct_conn.conn_type_id` values the PDBx dictionary defines as
#: covalent links and the coordinate reader returns with no type. They
#: are measured as covalent, so a link to a modified nucleotide is
#: judged like any other covalent link.
COVALENT_CONN_TYPES_READ_AS_UNKNOWN = frozenset(
    {"covale_base", "covale_phosphate", "covale_sugar"})

#: How many links one finding names. The count in its summary is always
#: the total.
DECLARED_LINK_LISTED = 12


def _declared_link_rows(ctx: Context) -> tuple:
    """The file's own `_struct_conn` rows, as `(id, conn_type_id)`.

    Empty for a PDB-format model, which declares its links in LINK and
    SSBOND records and carries no such category.
    """
    if ctx.cif is None:
        return ()
    return tuple((r.get("id", ""), r.get("conn_type_id", "").lower())
                 for r in ctx.cif.table("_struct_conn",
                                        ["id", "conn_type_id"]))


def _kinds_phrase(rows: list) -> str:
    kinds = sorted({r.get("type", "") for r in rows})
    return " or ".join(k.replace("metal coordination",
                                 "metal-coordination") for k in kinds)


@check("ligand.declared_link")
def declared_link(ctx: Context) -> list[Finding]:
    """A link the file declares between atoms its coordinates do not bond.

    The converse of `ligand.undeclared_link`. A `_struct_conn` row, or a
    LINK or SSBOND record in a PDB-format model, names two atoms by
    chain, residue, component and atom name, and a refinement program
    restrains that pair to a bond length. A record that names the wrong
    atom, which is what an atom rename that does not reach the record
    leaves behind, still parses and still names a real component. It
    declares a bond the coordinates do not carry: the program pulls the
    named atom toward its partner and leaves the real bond unrestrained.

    Every declared covalent, disulfide and metal-coordination link is
    read, whichever residues it joins. The measurement is the one the
    orchestration state records, `depverdict.orchestrate.state.
    declared_links`, so the deposition report and the loop read a link
    the same way. One difference is deliberate: this check passes the
    ids of the file's `covale_base`, `covale_phosphate` and
    `covale_sugar` rows, which the state's own call does not, so those
    links are judged here and are not counted there. Two readings are
    reported:

      not bonded    the two named atoms sit further apart than the sum
                    of their covalent radii plus `DECLARED_LINK_SLACK_A`,
                    taking the closest pair over every modelled
                    conformer and the nearest symmetry image the record
                    allows. For metal coordination the bar is
                    `DECLARED_METAL_LINK_MAX_A`.
      atom absent   no conformer of the residue the record names, under
                    the component the record names, holds an atom of
                    that name.
      stretched     a disulfide not bonded whose sulfurs are within
                    `DISULFIDE_STRETCH_A` of their radii sum: a long or
                    partly broken disulfide rather than a record naming
                    the wrong atom.

    Severity follows `entity.chain_connectivity`, which reports a pair
    the declared sequence calls bonded and the coordinates do not at
    BLOCKER. A covalent or disulfide link either reading applies to is
    therefore a BLOCKER, except that a stretched disulfide is a WARNING:
    the archive releases disulfides declared beyond bonding distance, and
    a BLOCKER there would be raised against accepted work. There, an
    absent link atom is left unjudged,
    because the atom is implied by the polymer type and its absence is
    an ordinary truncated residue. Here the record names the atom
    itself, so its absence is a measured contradiction and is reported
    at the same severity. A metal-coordination link is reported at
    WARNING, per `DECLARED_LINK_SEVERITY`.

    `covale_base`, `covale_phosphate` and `covale_sugar` rows are
    measured as covalent. Not judged: a hydrogen bond, a salt bridge, a
    mismatched base pair, a modified-residue row, or any other row that
    is not a bond a refinement restrains to a length; those are counted
    in the evidence. A metal contact between
    `DECLARED_METAL_LINK_NORMAL_A` and `DECLARED_METAL_LINK_MAX_A` reads
    as long, is named in the evidence, and is not judged. Whether a link
    that IS at bonding distance joins the right atoms chemically is not
    examined.

    ON NOTHING: SILENT where the model could not be read, which
    `format.parses` reports, and where the model declares no link of a
    kind restrained to a length, so there is nothing to compare. NOT A
    PASS where `_struct_conn` rows exist that the coordinate reader did
    not return as links, or where the measurement raised: both are
    reported at UNCHECKED with what was not measured.
    """
    if ctx.st is None:
        return []
    import gemmi
    from ..orchestrate import state as _state
    name = "ligand.declared_link"
    conns = list(getattr(ctx.st, "connections", ()) or ())
    rows = _declared_link_rows(ctx)
    out: list[Finding] = []
    # A row the reader did not return as a link was compared with
    # nothing, so it is counted rather than passed.
    unread = len(rows) - len(conns)
    if unread > 0:
        out.append(Finding(
            name, UNCHECKED,
            f"{unread} of {len(rows)} `_struct_conn` row(s) were not "
            f"read as links, so they were not compared with the "
            f"coordinates",
            measured=False,
            evidence=(f"the coordinate reader returned {len(conns)} "
                      f"link(s) from {len(rows)} row(s). No conclusion "
                      f"about the rows not read follows from the absence "
                      f"of a finding here."),
            fix=("Check that every `_struct_conn` row names both "
                 "partners by chain, residue number, component and atom "
                 "name."),
            where=ctx.model_path))
    if not conns:
        return out
    raw = dict(rows)
    covalent_ids = frozenset(i for i, t in rows
                             if t in COVALENT_CONN_TYPES_READ_AS_UNKNOWN)
    try:
        node = _state.declared_links(ctx.st, ctx.model_path,
                                     covalent_ids=covalent_ids)
    except Exception as exc:                                  # noqa: BLE001
        return out + [Finding(
            name, UNCHECKED,
            f"did not run: the {len(conns)} declared link(s) could not "
            f"be measured",
            measured=False,
            evidence=(f"{type(exc).__name__}: {exc}. No conclusion about "
                      f"the declared links follows from the absence of a "
                      f"finding here."),
            fix="See the format checks for whether the model parsed.",
            where=ctx.model_path)]

    measured_rows = list(node.get("rows") or [])
    n_read = int(node.get("n_links_read") or 0)
    judged_types = (gemmi.ConnectionType.Covale,
                    gemmi.ConnectionType.Disulf,
                    gemmi.ConnectionType.MetalC)
    skipped: dict = {}
    for c in conns:
        if c.type in judged_types or c.name in covalent_ids:
            continue
        kind = raw.get(c.name) or str(c.type).rsplit(".", 1)[-1].lower()
        skipped[kind] = skipped.get(kind, 0) + 1
    coverage = (f"{len(conns)} declared link(s), {n_read} of them "
                f"covalent, disulfide or metal coordination and measured"
                + (f"; not a bond restrained to a length and not judged: "
                   + ", ".join(f"{n} {k}" for k, n in sorted(skipped.items()))
                   if skipped else ""))
    long_metal = [r for r in measured_rows if r.get("reading") == "long"]
    long_note = ("; read as long and not judged: " + "; ".join(
        f"{r.get('id') or '?'} {r['link']} at {r['distance_A']} A"
        for r in long_metal[:DECLARED_LINK_LISTED]) if long_metal else "")

    groups: dict = {}
    for r in measured_rows:
        if r.get("bonded") is not False:
            continue
        sev = DECLARED_LINK_SEVERITY.get(r.get("type"), WARNING)
        reading = ("atom absent" if r.get("reading") == "atom absent"
                   else "not bonded")
        try:
            _d, _b = float(r.get("distance_A")), float(r.get("bar_A"))
        except (TypeError, ValueError):
            _d = _b = None
        if (reading == "not bonded" and r.get("type") == "disulfide"
                and _d is not None and _b is not None
                and _d <= _b - _state.DECLARED_LINK_SLACK_A
                + DISULFIDE_STRETCH_A):
            sev, reading = WARNING, "stretched"
        groups.setdefault((sev, reading), []).append(r)

    bar = (f"covalent radii sum plus {_state.DECLARED_LINK_SLACK_A} A; "
           f"{_state.DECLARED_METAL_LINK_MAX_A} A for metal coordination")
    for sev in (BLOCKER, WARNING):
        for reading in ("not bonded", "atom absent", "stretched"):
            got = groups.get((sev, reading))
            if not got:
                continue
            if reading == "stretched":
                listed = "; ".join(
                    f"{r.get('id') or '?'} {r['link']} at "
                    f"{r['distance_A']} A" for r in got[:DECLARED_LINK_LISTED])
                out.append(Finding(
                    name, sev,
                    f"{len(got)} declared disulfide link(s) are stretched "
                    f"past bonding distance",
                    measured=True,
                    basis=(f"separation of the two sulfurs against their "
                           f"radii sum, within {DISULFIDE_STRETCH_A} A of "
                           f"it"),
                    evidence=f"{listed}. {coverage}{long_note}.",
                    fix=("A disulfide this long may be partly broken. Check "
                         "the density at both sulfurs: keep the link and "
                         "say so in the remarks, or model the reduced "
                         "state and remove the record."),
                    where=ctx.model_path))
                continue
            shown = got[:DECLARED_LINK_LISTED]
            more = (f"; and {len(got) - len(shown)} more"
                    if len(got) > len(shown) else "")
            if reading == "not bonded":
                listed = "; ".join(
                    f"{r.get('id') or '?'} {r['link']} ({r['type']}) at "
                    f"{r['distance_A']} A against a bar of "
                    f"{r.get('bar_A')} A" for r in shown)
                out.append(Finding(
                    name, sev,
                    f"{len(got)} declared {_kinds_phrase(got)} link(s) "
                    f"join atoms that are not bonded in the coordinates",
                    measured=True,
                    basis=(f"separation of the two named atoms, closest "
                           f"conformer pair and nearest symmetry image "
                           f"the record allows, against the {bar}"),
                    evidence=f"{listed}{more}. {coverage}{long_note}.",
                    fix=("The file contradicts itself: the record says "
                         "these atoms are bonded and the coordinates say "
                         "they are not. A record that names the wrong "
                         "atom, as a rename that did not reach "
                         "`_struct_conn` leaves behind, makes a "
                         "refinement restrain that pair to a bond length "
                         "while the real bond goes unrestrained. Correct "
                         "the row to name the two bonded atoms, or delete "
                         "it if no bond is intended, before the next "
                         "refinement."),
                    where=ctx.model_path))
            else:
                listed = "; ".join(
                    f"{r.get('id') or '?'} {r['link']} ({r['type']}): "
                    f"{', '.join(r.get('absent') or ['a partner'])} not "
                    f"modelled" for r in shown)
                out.append(Finding(
                    name, sev,
                    f"{len(got)} declared {_kinds_phrase(got)} link(s) "
                    f"name an atom the model does not contain",
                    measured=True,
                    basis=("lookup of each named atom in the residue and "
                           "component the record names, over every "
                           "conformer"),
                    evidence=f"{listed}{more}. {coverage}{long_note}.",
                    fix=("The record declares a bond to an atom that is "
                         "not modelled, so it restrains nothing and states "
                         "a bond the coordinates do not carry. A rename or "
                         "a component recode that did not reach "
                         "`_struct_conn` leaves this behind, and so does a "
                         "residue truncated after the link was written. "
                         "Correct the row to name the modelled atom, or "
                         "delete it."),
                    where=ctx.model_path))
    if not groups and n_read:
        out.append(Finding(
            name, INFO,
            f"{n_read} declared link(s) measured, and each joins atoms "
            f"the coordinates place at bonding distance",
            measured=True,
            basis=(f"separation of the two named atoms against the "
                   f"{bar}"),
            evidence=f"{coverage}{long_note}.",
            where=ctx.model_path))
    return out


@check("ligand.occupancy")
def occupancy(ctx: Context) -> list[Finding]:
    """Differing occupancies within one ligand that has no alternative
    conformation.

    Reported at INFO. Per-atom occupancy refinement of a single conformer is
    legitimate for a partially disordered ligand and is worth stating in the
    remarks. Zero occupancy and occupancy above one are reported by
    `format.occupancy`, which reads every atom of the model.
    """
    out = []
    for i in _instances(ctx):
        occs = i.occupancies
        # Zero occupancy and occupancy above one are reported by
        # `format.occupancy`, which reads every atom rather than a
        # ligand's heavy ones. Neither is repeated here: a second finding
        # about one fault reads as disagreement between two checks.
        #
        # A real alternative conformation is a label other than gemmi's
        # null character. gemmi reports the absence of an alternative as
        # the null character, so an instance with none carries `['\x00']`,
        # a truthy one-element list, and `not i.altlocs` is never true.
        _real_alts = {a for a in (i.altlocs or ())
                      if a not in ("\x00", "", " ")}
        if len(occs) > 1 and not _real_alts:
            out.append(Finding(
                "ligand.occupancy", INFO,
                f"{i.key}: atoms have different occupancies "
                f"({', '.join(f'{o:g}' for o in occs)}) with no alternative "
                f"conformation",
                evidence="per-atom occupancy refinement on a single conformer",
                fix="Legitimate for a partially disordered ligand, and worth "
                    "stating in the remarks. Check it was intended: a ligand "
                    "refined atom-by-atom in occupancy is easy to produce by "
                    "accident and hard to justify at moderate resolution.",
                where=ctx.model_path))
    return out


@check("ligand.restraint_coverage")
def restraint_coverage(ctx: Context) -> list[Finding]:
    """Will the refinement program know this ligand.

    A different question from whether the CCD knows it, and the one that decides
    whether the ligand survives the next refinement: a component with no
    restraint dictionary is refined unrestrained or dropped.
    """
    insts = _instances(ctx)
    if not insts:
        return []
    ccd, note = _ccd_or_note(ctx, "ligand.restraint_coverage")
    if ccd is None:
        return [note]
    if ccd.monomer_library is None:
        return [Finding(
            "ligand.restraint_coverage", INFO,
            "no CCP4 monomer library found: restraint coverage not checked",
            evidence="looked for $CLIBD_MON and $CCP4/lib/data/monomers",
            fix="Source CCP4 if you intend to refine with REFMAC. Without the "
                "library, whether your ligands have restraints is unknown, "
                "which is not the same as them having none.",
            where=ctx.model_path)]
    missing = sorted({i.code.strip().upper() for i in insts
                      if ccd.in_monomer_library(i.code) is False})
    if not missing:
        return [Finding("ligand.restraint_coverage", INFO,
                        f"all {len({i.code for i in insts})} component(s) have "
                        f"restraints in the monomer library",
                        where=ctx.model_path)]
    return [Finding(
        "ligand.restraint_coverage", WARNING,
        f"{len(missing)} component(s) have no restraint dictionary: "
        + ", ".join(missing),
        evidence=f"not found under {ccd.monomer_library}",
        fix="Generate restraints before refining, or the component will be "
            "refined unrestrained or dropped. AceDRG makes a dictionary from "
            "the CCD entry: depverdict.ligand.restraints.generate() drives it "
            "into a directory you name. Then compare the ligand inventory "
            "before and after refinement, which depverdict.refine.refmac "
            "does automatically.",
        where=ctx.model_path)]


#: Hydrogen count is what a bond-order error moves, and it is the only
#: part of a formula that a wrong order changes: a double bond written
#: as single leaves two valences free and the formula gains two
#: hydrogens. The heavy-atom composition is untouched, which is why
#: every heavy-atom check passes.
BOND_ORDER_H_PER_BOND = 2


#: The valence each element satisfies when it is not hypervalent. A
#: wrong bond order shows up as a wrong count of the hydrogens these
#: imply, which is the only trace it leaves.
_VALENCE = {"C": 4, "N": 3, "O": 2, "S": 2, "SE": 2,
            "F": 1, "CL": 1, "BR": 1, "I": 1, "H": 1,
            "P": 3, "B": 3}

#: Elements that legitimately exceed their usual valence, where the
#: excess is real bonding and not a missing hydrogen. A sulfonyl sulfur
#: carries six.
_HYPERVALENT = {"S", "SE", "P", "N"}

#: How a formal charge moves an element's valence depends on whether the
#: element has a lone pair to donate or an empty orbital to accept.
#:
#: A lone-pair element gains a bond when positive and loses one when
#: negative: ammonium N(+1) takes four bonds, a carboxylate O(-1) takes
#: one, an oxocarbenium O(+1) takes three.
#:
#: An electron-deficient element does the reverse: borohydride B(-1)
#: takes four bonds, not two.
#:
#: Measured uncapped over all 35,642 monomer-library dictionaries
#: against each file's own declared hydrogen count, of which 35,487
#: carry a formal charge somewhere:
#:
#:   rule                              agree  disagree  decline
#:   v+q for N,P,S; v-|q| otherwise    34574         7      944
#:   by element type                   34680         4      841
#:
#: The rule by element type, which `_charged_valence` implements, has
#: more agreements, fewer disagreements and fewer components it cannot
#: decide.
_LONE_PAIR = {"N", "O", "P", "S", "SE", "F", "CL", "BR", "I"}
_ELECTRON_DEFICIENT = {"B", "AL"}


def _charged_valence(v: int, sym: str, q: int) -> int:
    """An element's valence under a formal charge."""
    u = sym.upper()
    if u in _LONE_PAIR:
        return v + q
    if u in _ELECTRON_DEFICIENT:
        return v - q
    return v - abs(q)

#: The valence states an element may take, for the elements that have
#: more than one. Phosphorus is trivalent in a phosphine and pentavalent
#: in a phosphate, and every nucleotide in the archive carries the
#: second. Sulfur is 2, 4 or 6.
#:
#: The rule is the smallest state at or above the orders the dictionary
#: declares, and the remainder is hydrogen. A phosphate P uses 5 of 5
#: and implies none; a phosphonate P uses 4 of 5 and implies the one it
#: carries.
#:
#: Measured uncapped over all 35,642 CCP4 monomer-library dictionaries
#: against each file's own declared hydrogen count, which is a
#: description independent of the orders this reads:
#:
#:   rule                    agree  disagree  decline   rate
#:   exempt over-valence     34484        93      948   0.269 %
#:   declare undecidable     26678         2     8845   0.007 %
#:   these states            34574         7      944   0.020 %
#:
#: These states agree with more dictionaries than exempting over-valence
#: and disagree with a thirteenth as many. They decline on 944 rather
#: than the 8845 of declaring every over-valent atom undecidable, a rule
#: that leaves ATP and every nucleotide phosphate unchecked.
_VALENCE_STATES = {
    "P": (3, 5),
    "S": (2, 4, 6),
    "SE": (2, 4, 6),
    "CL": (1, 3, 5, 7),
    "BR": (1, 3, 5, 7),
    "I": (1, 3, 5, 7),
}


def _implied_hydrogens(atoms: list, bonds: list,
                       charges: dict | None = None) -> tuple:
    """Hydrogens the declared bond orders imply, and what could not be
    decided.

    This is the quantity the archive compares, and it is the only trace
    a wrong bond order leaves. A heavy-atom-only dictionary declares no
    hydrogens at all, so counting declared ones catches nothing; the
    orders themselves still imply a count, because an atom's valence
    minus the orders around it is what a hydrogen fills.

    Worked example: a ring carbon bonded to one nitrogen and one carbon
    implies two hydrogens when both bonds are single and one when the
    carbon bond is double. Two such carbons give the two-hydrogen
    difference between C16 H15 and C16 H13.

    Returns `(count, undecidable)` where `undecidable` names atoms whose
    element is not in the valence table or which exceed their valence
    without being an element that may. A non-empty `undecidable` makes
    the count a lower bound, which the caller must not compare.
    """
    order_of = {"SINGLE": 1, "SING": 1, "DOUBLE": 2, "DOUB": 2,
                "TRIPLE": 3, "TRIP": 3, "AROMATIC": 1.5, "AROM": 1.5}
    el = {name: sym.upper() for name, sym in atoms}
    total = {name: 0.0 for name, _ in atoms}
    for a1, a2, order in bonds:
        o = order_of.get(order.strip().upper())
        if o is None:
            return None, [f"bond {a1}-{a2} order {order!r}"]
        if a1 in total:
            total[a1] += o
        if a2 in total:
            total[a2] += o

    n, undecidable = 0, []
    for name, sym in atoms:
        if sym.upper() == "H":
            continue
        v = _VALENCE.get(sym.upper())
        if v is None:
            undecidable.append(f"{name} ({sym})")
            continue
        used = total.get(name, 0.0)
        # Aromatic orders sum to a half-integer around a ring atom, and
        # the convention rounds the ring's own contribution up. The sum
        # is rounded here rather than carried as a fraction into the
        # valence arithmetic, which would imply a half hydrogen.
        used = round(used + 1e-9)
        # Formal charge changes the valence: an ammonium nitrogen
        # carries four bonds and not three, a carboxylate oxygen one
        # and not two. Over a 1500-file sample of the monomer library,
        # ignoring charge puts the implied count at odds with each
        # file's own formula on 34.1 per cent of comparable files,
        # almost all by one or two hydrogens.
        q = (charges or {}).get(name, 0)
        if q:
            v = _charged_valence(v, sym, q)
            if v < 0:
                undecidable.append(f"{name} ({sym}) charge {q:+d} gives "
                                   f"a negative valence")
                continue
        if used > v:
            # An atom over its valence is undecidable rather than
            # hydrogen-free. Contributing zero implied hydrogens would
            # assert that the atom carries none, and an atom over its
            # single-valence entry routinely carries one: a phosphonate
            # or H-phosphonate P, a sulfinic or S-oxy S. The implied
            # count would then be low by those hydrogens, and the
            # comparison would return a BLOCKER against correct
            # chemistry.
            #
            # Such an atom is resolved against the allowed states for
            # its element, with the same formal charge applied, and is
            # undecidable only if it fits none.
            alt = _VALENCE_STATES.get(u if (u := sym.upper()) else "")
            if alt:
                cand = ([_charged_valence(x, sym, q) for x in alt]
                        if q else list(alt))
                fits = [x for x in cand if x >= used]
                if fits:
                    n += min(fits) - used
                    continue
            undecidable.append(
                f"{name} ({sym}) has {used} bond order(s) over valence "
                f"{v}, so whether it also carries a hydrogen is not "
                f"decidable from the declared orders")
            continue
        n += v - used
    return n, undecidable


def _dictionary_formula(path: str) -> tuple:
    """Formula and bond rows of a restraint file.

    Returns `(heavy, n_hydrogen, n_bonds, why, atoms, bonds, charges,
    per_component)`. The first seven describe the block with the most
    heavy atoms. Where the file cannot be used the first three are None
    and `why` says so. `per_component` maps the component id each block
    declares to `(heavy, n_hydrogen, n_bonds, atoms, bonds, charges)` for
    that block.

    Everything is read from the declared rows and never perceived from
    coordinates. The comparison exists to catch a dictionary whose
    declared orders are wrong, so perceiving them back from the same file
    would be circular.
    """
    import collections

    import gemmi as _g
    try:
        doc = _g.cif.read(path)
    except Exception as exc:                                  # noqa: BLE001
        return (None, None, None, f"could not be read: {exc}",
                [], [], {}, {})
    heavy, nh, nbond = collections.Counter(), 0, 0
    kept_atoms, kept_bonds, kept_charges = [], [], {}
    per_component = {}
    found = False
    for blk in doc:
        atoms = [(r[0].strip(), r[1].strip()) for r in
                 blk.find("_chem_comp_atom.", ["atom_id", "type_symbol"])]
        charges = {}
        for _r in blk.find("_chem_comp_atom.", ["atom_id", "?charge"]):
            if not _r.has(1):
                continue
            _v = _r[1].strip()
            if _v in ("", ".", "?"):
                continue
            try:
                charges[_r[0].strip()] = int(round(float(_v)))
            except ValueError:
                continue
        # Two spellings of one quantity. The PDBx/mmCIF component
        # dictionary writes `value_order`; the CCP4 monomer library,
        # which is the format AceDRG emits and this package hands to
        # REFMAC, writes `type`. Both are read, so that a monomer-library
        # file yields its bond rows.
        bonds = [r for r in blk.find("_chem_comp_bond.",
                                     ["atom_id_1", "atom_id_2",
                                      "value_order"])]
        if not bonds:
            bonds = [r for r in blk.find("_chem_comp_bond.",
                                         ["atom_id_1", "atom_id_2",
                                          "type"])]
        if not atoms:
            continue
        found = True
        h = sum(1 for _n, e in atoms if e.upper() == "H")
        hv = collections.Counter(e.capitalize() for _n, e in atoms
                                 if e.upper() != "H")
        rows = [(r[0].strip(), r[1].strip(), r[2].strip()) for r in bonds]

        # Keyed by the component the block declares, because one file
        # routinely describes several. A merged LIBIN is the ordinary
        # REFMAC input for a structure with two ligands, and each
        # modelled code is judged against its own block.
        #
        # The id is read from the block's own `_chem_comp.id`, and from
        # the `data_comp_XXX` block name where that row is absent, which
        # is how AceDRG writes a single-component file.
        cid = ""
        for _r in blk.find("_chem_comp.", ["id"]):
            cid = (_r[0] or "").strip().strip("'\"").upper()
            if cid:
                break
        if not cid and blk.name.lower().startswith("comp_"):
            cid = blk.name[5:].strip().upper()
        if cid and cid not in ("LIST", "."):
            per_component[cid] = (hv, h, len(rows), atoms, rows, charges)

        if sum(hv.values()) >= sum(heavy.values()):
            heavy, nh, nbond = hv, h, len(bonds)
            kept_atoms = atoms
            kept_charges = charges
            kept_bonds = rows
    if not found:
        return (None, None, None,
                "declares no _chem_comp_atom rows", [], [], {}, {})
    if not kept_bonds:
        # No bond rows under either spelling is reported as a dictionary
        # that could not be parsed. A real component has bonds, and an
        # implied-hydrogen count over an unbonded atom list would be the
        # whole valence of every atom.
        return (None, None, None,
                "declares atoms but no bond rows this reader could "
                "parse, under either `value_order` or `type`", [],
                [], {}, {})
    return (heavy, nh, nbond, None, kept_atoms, kept_bonds,
            kept_charges, per_component)


def _formula_counts(formula: str) -> dict | None:
    """Element counts of a formula string.

    `C16 H13 N3 O` reads as `{"C": 16, "H": 13, "N": 3, "O": 1}`. Returns
    None for an empty string, a placeholder, or a string carrying any
    token that is not an element symbol with an optional count, so that
    a formula this cannot read is not compared with a token dropped.
    """
    import re as _re
    s = (formula or "").strip().strip("'\"")
    if not s or s in ("?", "."):
        return None
    out: dict = {}
    for tok in s.split():
        m = _re.fullmatch(r"([A-Za-z]{1,2})(\d*)", tok)
        if not m:
            return None
        el = m.group(1).upper()
        out[el] = out.get(el, 0) + int(m.group(2) or 1)
    return out


def _stated_charge(ctx: Context, code: str, formula: str,
                   declared) -> tuple:
    """The net formal charge of the species a stated formula describes.

    Returns `(charge, where it was read)`, or `(None, why it is not
    known)`. Read in this order:

    1. the file's own `_chem_comp.pdbx_formal_charge` for the component;
    2. the CCD entry for the code, only where that entry's formula is the
       one the file states, element for element and hydrogen included.
       A deposited `_chem_comp.formula` is ordinarily the CCD's, and the
       CCD states the charge of the species its formula describes. A
       formula that differs from the CCD's describes another species,
       and the CCD's charge is not attached to it.

    The CCD is consulted only where the run located one (`ctx.ccd`), so
    a context built without a dictionary copy never reads one.
    """
    if declared is not None:
        return declared, "the file's own _chem_comp.pdbx_formal_charge"
    if not getattr(ctx, "ccd", None):
        return None, ("the file states no _chem_comp.pdbx_formal_charge "
                      "for it and no Chemical Component Dictionary was "
                      "located to supply one")
    try:
        comp = ccdmod.shared().get(code)
    except Exception as exc:                                  # noqa: BLE001
        return None, (f"the file states no formal charge for it and the "
                      f"Chemical Component Dictionary could not be read "
                      f"({type(exc).__name__})")
    if comp is None:
        return None, (f"the file states no formal charge for it and the "
                      f"Chemical Component Dictionary copy in use has no "
                      f"entry for {code}")
    want, have = _formula_counts(formula), _formula_counts(comp.formula)
    if want is None or have is None or want != have:
        return None, (f"the file states no formal charge for it, and the "
                      f"CCD entry for {code} states the formula "
                      f"{comp.formula!r} rather than {formula!r}, so its "
                      f"charge describes a different species")
    try:
        q = int(round(float(comp.formal_charge or 0)))
    except (TypeError, ValueError):
        return None, (f"the file states no formal charge for it and the "
                      f"CCD entry for {code} states one this could not "
                      f"read ({comp.formal_charge!r})")
    return q, (f"the CCD entry for {code}, whose formula is the one "
               f"stated")


@check("ligand.bond_order_consistency")
def bond_order_consistency(ctx: Context) -> list[Finding]:
    """Does the restraint dictionary describe the same molecule the
    deposition declares?

    Standard geometry is validated against the restraint dictionary. A
    dictionary with a wrong bond order supplies a wrong target, the model
    is pulled onto it, and every geometry verdict downstream agrees with
    the wrong standard. In one observed case, a five-membered ring
    declared saturated where the compound is unsaturated produced zero
    bond-length and zero bond-angle outlier rows in the archive's own
    report, with the modelled bond at 1.518 A against a 1.515 A target,
    1.40 sigma, the largest deviation anywhere in the ligand.

    The hydrogen count detects it. A wrong bond order does not change
    the heavy-atom composition, which is why the atom-name, inventory
    and restraint-coverage checks all pass. It changes the hydrogens: a
    double bond written as single frees two valences, so the formula
    gains two hydrogens per wrong bond. The archive's own comparison is
    of this kind, C16 H13 against C16 H15.

    The comparison needs a second description, because a dictionary
    cannot be checked against itself. The hydrogens the dictionary's bond
    orders imply are compared with the formula the deposition states in
    `_chem_comp.formula`. Where there is only one description, the check
    reports at UNCHECKED that the comparison could not be made, naming
    the component and the reason, so that its absence from the findings
    is not read as a pass.

    The comparison is made at equal formal charge. A dictionary and a
    formula can describe one molecule in two protonation states: the
    CCP4 monomer library commonly writes a carboxylate at -1 where the
    CCD formula is the neutral acid, and the counts then differ by one
    hydrogen with every bond order right. Each side is reduced to its
    neutral equivalent, hydrogens minus net formal charge, and the
    reduced counts are compared. A bond-order error survives the
    reduction, because it moves hydrogens and not charge. The
    formula's charge is read from the file's own
    `_chem_comp.pdbx_formal_charge`, and otherwise from the CCD entry
    for the code where that entry states the same formula. Where
    neither supplies one, the counts are compared as given and the
    finding says so. A formula with no hydrogen token states zero
    hydrogens and is compared like any other.

    Severity: a difference is a WARNING, never a BLOCKER. A difference
    that survives equal formal charge is what a wrong bond order
    produces, and also what a tautomer, a valence state outside the
    table here, or a dictionary written for a different species
    produces, and the hydrogen count cannot tell them apart. Measured
    uncapped over the 35,639 files of the CCP4 9 monomer library, each
    against its code's CCD formula with no charge stated in the file,
    57 of 34,680 comparisons differ at equal formal charge.
    Compared as given, 10,500 of 34,636 differ.
    Those residuals have not been read one by one, so a difference is
    reported for a person to read before anything is changed.
    """
    insts = _instances(ctx)
    if not insts:
        return []

    dict_paths = list(getattr(ctx, "restraint_dictionaries", None) or [])
    one = getattr(ctx, "restraint_dictionary", None)
    if one:
        dict_paths.append(one)
    dict_paths = [p for p in dict_paths if p]

    codes = sorted({i.code.strip().upper() for i in insts})

    # The second description: the formula in the model's own component
    # rows, where the deposition states one.
    stated, declared_q = {}, {}
    if ctx.cif is not None:
        try:
            for r in ctx.cif.table("_chem_comp",
                                   ["id", "?formula",
                                    "?pdbx_formal_charge"]):
                cid = (r.get("id") or "").strip().upper()
                f = (r.get("?formula") or "").strip()
                if cid and f and f not in ("?", "."):
                    stated[cid] = f
                # The charge of the species the formula describes,
                # where the file states it. Read beside the formula
                # because the comparison is made at equal formal
                # charge.
                q = (r.get("?pdbx_formal_charge") or "").strip()
                if cid and q and q not in ("?", "."):
                    try:
                        declared_q[cid] = int(round(float(q)))
                    except ValueError:
                        pass
        except Exception:                                     # noqa: BLE001
            stated, declared_q = {}, {}

    if not dict_paths and not stated:
        return [Finding(
            "ligand.bond_order_consistency", UNCHECKED,
            f"did not run: no restraint dictionary was supplied and the "
            f"file states no component formula, so there is nothing to "
            f"compare the modelled component(s) against",
            evidence=f"modelled: {', '.join(codes)}",
            fix="Supply the restraint dictionary the refinement used: "
                "--libin on the command line, `restraint_dictionary` "
                "on the server. "
                "A bond order can only be checked against a second "
                "description of the same molecule, and one description "
                "agrees with itself whatever it says.",
            where=ctx.model_path)]

    # A stated formula with no dictionary is reported at UNCHECKED with
    # the components named. The branch above covers only the case where
    # both descriptions are absent. With a formula stated and no
    # dictionary the loop below has nothing to iterate, and an empty
    # result would be indistinguishable from a check that ran and found
    # nothing. This is the state of every one of the 59 archive entries
    # in the corpus, 53 of which carry a modelled ligand.
    if not dict_paths:
        return [Finding(
            "ligand.bond_order_consistency", UNCHECKED,
            f"did not run: {len(codes)} modelled component(s) state a "
            f"formula, but no restraint dictionary was supplied, so "
            f"there is no second description to compare it against",
            evidence=f"modelled: {', '.join(codes)}. "
                     f"{len([c for c in codes if c in stated])} of them "
                     f"state a formula. A formula alone cannot be "
                     f"checked: the comparison needs the bond orders a "
                     f"dictionary declares.",
            fix="Supply the restraint dictionary the refinement used: "
                "--libin on the command line, `restraint_dictionary` "
                "on the server. "
                "Without it a wrong bond order is invisible to every "
                "check here, because it changes the hydrogen count and "
                "not the heavy atoms, and standard geometry is "
                "validated against the dictionary itself.",
            where=ctx.model_path)]

    out, unverifiable = [], []
    # Codes a supplied dictionary answered for. A code with a stated
    # formula that no dictionary declares is reported after the loop
    # rather than skipped.
    covered = set()
    for path in dict_paths:
        (heavy, nh, nbond, why, atoms, bonds,
         charges, per_comp) = _dictionary_formula(path)
        if heavy is None:
            out.append(Finding(
                "ligand.bond_order_consistency", WARNING,
                f"a restraint dictionary {why}",
                evidence=str(path),
                fix="Check the file is the dictionary the refinement "
                    "used and that it parses.",
                where=ctx.model_path))
            continue
        import re as _re
        for code in codes:
            f = stated.get(code)
            if not f:
                unverifiable.append(code)
                continue

            # Each code is matched to the block that declares it. One
            # file routinely describes several components: a merged
            # LIBIN is the ordinary REFMAC input for a structure with
            # two ligands.
            #
            # A dictionary that declares components, none of them this
            # one, says nothing about it and produces no finding here.
            # Another dictionary in the list may carry it, and the
            # arm after the loop reports anything no dictionary covered.
            if per_comp:
                if code not in per_comp:
                    continue
                (heavy, nh, nbond, atoms, bonds,
                 charges) = per_comp[code]
            covered.add(code)
            # A formula with no hydrogen token states zero hydrogens,
            # as a sulfate, a phosphate trianion or a metal cluster
            # does. It is a stated count and is compared. Only a
            # formula this cannot read is left unverified.
            want_h = None
            m = _re.search(r"\bH(\d*)\b", f.upper())
            if m:
                want_h = int(m.group(1) or 1)
            elif _formula_counts(f) is not None:
                want_h = 0
            if want_h is None:
                unverifiable.append(code)
                continue
            # The hydrogens the bond orders imply are compared, not the
            # ones the file declares. A heavy-atom-only dictionary
            # declares none, which is common and legitimate, and the
            # orders still imply a count: an atom's valence minus the
            # orders around it is what a hydrogen fills. For example, a
            # dictionary declaring zero hydrogens can imply 15 where the
            # deposition states 13, the archive's own C16 H15 against
            # C16 H13.
            #
            # Hydrogens are excluded by element on both sides, from the
            # atoms and from the bonds. gemmi returns the raw CIF value,
            # so a primed atom name arrives quoted as "HN'" and a test
            # on the name prefix would leave its bond in the heavy set,
            # where it consumes the valence a hydrogen fills.
            h_names = {n for n, e in atoms if e.upper() == "H"}
            heavy_atoms = [(n, e) for n, e in atoms if e.upper() != "H"]
            heavy_bonds = [(a, b, o) for a, b, o in bonds
                           if a not in h_names and b not in h_names]
            implied, undecidable = _implied_hydrogens(
                heavy_atoms, heavy_bonds, charges)
            if implied is None or undecidable:
                out.append(Finding(
                    "ligand.bond_order_consistency", UNCHECKED,
                    f"{code}: the hydrogen count its bond orders imply "
                    f"could not be determined, so they were not checked",
                    evidence=f"stated {f}; "
                             + ("; ".join(undecidable[:4])
                                if undecidable else str(implied))
                             + ". The count would be a lower bound, and "
                               "a bound cannot be compared against an "
                               "exact figure.",
                    fix="An element outside the valence table, or an "
                        "atom over its valence that is not one which "
                        "may exceed it, stops this. Check the component "
                        "by hand against the definition submitted with "
                        "the deposition.",
                    where=ctx.model_path))
                continue
            # The comparison is made at EQUAL FORMAL CHARGE. A dictionary
            # and a formula can describe one molecule in two protonation
            # states: the CCP4 monomer library commonly writes a
            # carboxylate at -1 where the CCD formula is the neutral
            # acid, and the two counts then differ by one hydrogen with
            # every bond order right. Each side is reduced to its
            # neutral equivalent, hydrogens minus net formal charge,
            # before the comparison. A bond-order error survives the
            # reduction, because it moves hydrogens and not charge.
            #
            # The dictionary's charge is the sum over its heavy atoms,
            # the same atoms whose valence `_implied_hydrogens` adjusts.
            # The formula's charge comes from `_stated_charge`, which
            # never attaches a charge to a formula it was not stated
            # for. Where no charge is known for the formula the counts
            # are compared as given and the finding says so.
            q_dict = sum(int(charges.get(n, 0) or 0)
                         for n, _e in heavy_atoms)
            q_stated, q_from = _stated_charge(ctx, code, f,
                                              declared_q.get(code))
            if q_stated is not None:
                lhs, rhs = implied - q_dict, want_h - q_stated
                basis = (f"compared at equal formal charge: the "
                         f"dictionary's orders imply {implied} "
                         f"hydrogen(s) at net charge {q_dict:+d}, the "
                         f"formula states {want_h} at {q_stated:+d} "
                         f"({q_from}), and these reduce to {lhs} and "
                         f"{rhs} at charge 0")
            else:
                lhs, rhs = implied, want_h
                basis = (f"compared as given, NOT at equal formal "
                         f"charge, because {q_from}: the dictionary's "
                         f"orders imply {implied} hydrogen(s) at net "
                         f"charge {q_dict:+d} and the formula states "
                         f"{want_h}")
            if lhs == rhs:
                out.append(Finding(
                    "ligand.bond_order_consistency", INFO,
                    f"{code}: the hydrogen count its bond orders imply "
                    f"matches the stated formula"
                    + (f" at equal formal charge ({lhs} at charge 0)"
                       if q_stated is not None else
                       f" as given ({implied})"),
                    evidence=f"stated {f}; {basis}. The dictionary "
                             f"declares {nbond} bond order(s) and {nh} "
                             f"hydrogen(s).",
                    where=ctx.model_path))
                continue
            diff = lhs - rhs
            # Not named `bonds`: that name holds this dictionary's bond
            # list and is read again for every component in `codes`.
            n_orders = abs(diff) / BOND_ORDER_H_PER_BOND
            hint = (f" That is {n_orders:.0f} bond order(s) if the "
                    f"difference is unsaturation: a double bond written "
                    f"as single frees two valences."
                    if abs(diff) % BOND_ORDER_H_PER_BOND == 0 else
                    f" An odd difference is not a whole bond order, so "
                    f"check the protonation state and any leaving group "
                    f"as well.")
            if q_stated is None and q_dict and implied - q_dict == want_h:
                hint += (f" The difference equals the dictionary's net "
                         f"formal charge, {q_dict:+d}, which is what a "
                         f"neutral formula against a charged dictionary "
                         f"gives. State `_chem_comp.pdbx_formal_charge` "
                         f"to have the two compared at equal charge.")
            out.append(Finding(
                "ligand.bond_order_consistency", WARNING,
                f"{code}: the dictionary's bond orders imply {lhs} "
                f"hydrogen(s) where the stated formula gives {rhs}, "
                + ("at equal formal charge"
                   if q_stated is not None else
                   "compared as given because the formula's charge is "
                   "not known"),
                evidence=f"stated formula {f}; {basis}; difference "
                         f"{diff:+d}, from the {nbond} bond order(s) "
                         f"declared at {path}.{hint} The heavy-atom "
                         f"composition is unaffected by a bond order, "
                         f"which is why every other ligand check "
                         f"passes.",
                fix="Read the component before changing anything. A "
                    "difference that survives equal formal charge is "
                    "what a wrong bond order gives, and also what a "
                    "tautomer, a valence state outside the table this "
                    "check uses, or a dictionary written for a "
                    "different species gives; the hydrogen count does "
                    "not tell them apart, which is why this is a "
                    "warning. If a bond order is wrong, the restraint "
                    "target is wrong and every geometry verdict "
                    "computed against this dictionary agrees with it: "
                    "settle the chemistry from the compound's own "
                    "record, rebuild the dictionary and refine again, "
                    "editing the component in place rather than "
                    "regenerating it from a SMILES so that the atom "
                    "names the coordinates carry are kept.",
                where=ctx.model_path))
    # A component no supplied dictionary declares. It has a formula, so
    # it is not in `unverifiable`, and no block matched it, so no
    # verdict was reached. It is reported at UNCHECKED so that its
    # absence is not read as a pass.
    no_dict = sorted(c for c in codes if c in stated and c not in covered)
    if no_dict:
        out.append(Finding(
            "ligand.bond_order_consistency", UNCHECKED,
            f"{len(no_dict)} modelled component(s) state a formula that "
            f"no supplied dictionary declares, so they were not checked",
            evidence=f"{', '.join(no_dict)}. "
                     f"{len(dict_paths)} dictionary file(s) were read and "
                     f"none carries a block for these codes.",
            fix="Supply the restraint dictionary for each modelled "
                "component. A file describing a different component "
                "cannot verify this one.",
            where=ctx.model_path))

    if unverifiable:
        names = sorted(set(unverifiable))
        out.append(Finding(
            "ligand.bond_order_consistency", UNCHECKED,
            f"{len(names)} component(s) could not be compared: no "
            f"formula is stated for them",
            evidence=f"{', '.join(names)}. A dictionary cannot be "
                     f"checked against itself, so a component with one "
                     f"description is reported as unverified rather "
                     f"than as consistent.",
            fix="State the formula in `_chem_comp.formula`, or supply "
                "the chemical definition submitted with the deposition. "
                "Where the archive holds no definition for a component, "
                "as it does not for a newly assigned code, this "
                "comparison is unavailable and the chemistry rests on "
                "whatever produced the dictionary.",
            where=ctx.model_path))
    return out


def _conformer_labels(inst) -> list:
    """The alternative conformations of one ligand instance to compare.

    Conformers are compared one at a time, never as a union.
    `inventory.inventory` makes one instance per residue and appends every
    atom whatever its altloc, while the chirality comparison keys positions
    by atom name, so two altlocs of one ligand would collide and mix two
    conformers into one volume. In the 59-entry corpus, 0 of 6,986
    instances carry a duplicated heavy-atom name across altlocs.
    """
    # `inventory.Atom.altloc` is built with `(a.altloc or "").strip()`,
    # and `str.strip()` does not remove gemmi's NUL, so every atom of a
    # structure with no alternative conformations carries NUL here and is
    # truthy. Normalised through the one definition in `geometry.measure`
    # rather than tested for truth.
    alt = sorted({a for a in (_norm_altloc(x.altloc) for x in inst.heavy)
                  if a})
    return alt or [""]


def _graph_for_conformer(inst, altloc: str):
    """Heavy-atom graph of one conformer: no altloc belongs to all of them."""
    heavy = [a for a in inst.heavy
             if not _norm_altloc(a.altloc)
             or _norm_altloc(a.altloc) == altloc]
    return gr.graph_from_positions([a.name for a in heavy],
                                   [a.element for a in heavy],
                                   [(a.x, a.y, a.z) for a in heavy],
                                   source="model")


@check("ligand.chirality")
def chirality(ctx: Context) -> list[Finding]:
    """Stereocentres this model disagrees with the dictionary about.

    The comparison is the signed chiral volume over three named
    neighbours, computed identically in the model and in the dictionary's
    own conformer. It is not a CIP assignment: getting R and S right needs
    the full ranking rules, and an incomplete implementation of those is
    wrong on the substituted centres that matter most.

    There are two arms and they are different claims. A centre inside the
    wwPDB's own 0.7 cubic Angstrom planarity bar in the model is a
    statement about this model's geometry alone and holds whatever the
    state of the dictionary. A sign disagreement is a statement about this
    model against the dictionary and inherits every defect the dictionary
    has.

    Neither is a BLOCKER. Over 200 real archive validation reports, 12
    entries carry a chirality outlier and were released with it, 9 of them
    planar and 6 wrong-handed, spanning 1.15 to 3.20 Angstrom resolution.
    The archive computes both classes, prints both, and releases.

    ON NOTHING, three different states and three different answers. No
    ligand instance: SILENT, because a structure with no ligand has
    nothing to compare. No local dictionary: UNCHECKED, from
    `_ccd_or_note`. Ligands present and every declared centre
    unmeasurable: UNCHECKED, because silence there is indistinguishable
    from agreement.
    """
    insts = _instances(ctx)
    if not insts:
        return []
    ccd, note = _ccd_or_note(ctx, "ligand.chirality")
    if ccd is None:
        return [note]
    out = []
    total = {"defined": 0, "observed": 0, "analysed": 0, "outliers": 0}
    unmeasured: dict = {}
    codes_without_entry: dict = {}
    codes_without_conformer: dict = {}

    def count_unmeasured(reason, n=1):
        unmeasured[reason] = unmeasured.get(reason, 0) + n

    for i in insts:
        comp = ccd.get(i.code)
        if comp is None:
            # A code absent from the dictionary copy is counted and
            # reported. It may be newer than this copy, in which case
            # nothing about its stereochemistry was checked.
            codes_without_entry[i.code] = \
                codes_without_entry.get(i.code, 0) + 1
            continue
        ideal = comp.ideal_coords()
        if not ideal:
            codes_without_conformer[i.code] = \
                codes_without_conformer.get(i.code, 0) + 1
            continue
        for altloc in _conformer_labels(i):
            g = _graph_for_conformer(i, altloc)
            rows, cov = gr.chirality_rows(g, comp, ideal)
            for k in total:
                total[k] += cov[k]
            for reason, n in cov["unmeasured"].items():
                count_unmeasured(f"{i.code} {reason}", n)
            where = f"{i.key}{(':' + altloc) if altloc else ''}"
            bad = [r for r in rows if r["verdict"] == gr.INVERTED]
            flat = [r for r in rows if r["verdict"] == gr.PLANAR_IN_MODEL]
            if bad:
                out.append(Finding(
                    "ligand.chirality", WARNING,
                    f"{where}: {len(bad)} stereocentre(s) carry the "
                    f"opposite hand to the dictionary definition of "
                    f"{i.code}",
                    measured=True,
                    basis="signed chiral volume over three named "
                          "neighbours, model against the dictionary's own "
                          "conformer",
                    evidence="; ".join(
                        f"{r['atom']} (dictionary {r['ccd_stereo']}): "
                        f"{r['chiral_volume_model_A3']} A^3 against "
                        f"{r['chiral_volume_ccd_A3']} A^3 in the "
                        f"reference" for r in bad[:5])
                    + f". Substituents that the component's own "
                      f"connectivity makes interchangeable are excluded "
                      f"from this arm, so the sign reported here does not "
                      f"depend on which of two equivalent names was "
                      f"written first.",
                    fix="Either the ligand is the other enantiomer or "
                        "diastereomer, in which case the component code "
                        "is wrong, or the model is. Density rarely "
                        "decides this below about 1.2 A, so the answer "
                        "usually comes from what was in the tube. Check "
                        "the compound's provenance before changing "
                        "coordinates.",
                    where=ctx.model_path))
            if flat:
                out.append(Finding(
                    "ligand.chirality", WARNING,
                    f"{where}: {len(flat)} stereocentre(s) are modelled "
                    f"as planar, inside the wwPDB's own "
                    f"{gr.PLANAR_BAR_A3} A^3 bar",
                    measured=True,
                    basis=f"absolute chiral volume against the wwPDB's "
                          f"{gr.PLANAR_BAR_A3} A^3 planarity bar",
                    evidence="; ".join(
                        f"{r['atom']} volume "
                        f"{r['chiral_volume_model_A3']} A^3"
                        for r in flat[:5])
                    + ". The validation report help states that a centre "
                      "inside this bar \"has been modelled as a planar "
                      "moiety which is very likely to be erroneous\". "
                      "The bar is the archive's and not this package's.",
                    fix="Usually a geometry refined without chirality "
                        "restraints. Refine with the component's "
                        "restraint dictionary so the centre is defined. "
                        "At low resolution the data may not determine it, "
                        "which is worth saying in the remarks rather than "
                        "forcing.",
                    where=ctx.model_path))

    # Coverage, in the four numbers the archive's own report prints per
    # chain: outliers, analysed, observed in coordinates, and defined in
    # the chemical component dictionary.
    if codes_without_entry:
        n = sum(codes_without_entry.values())
        out.append(Finding(
            "ligand.chirality", UNCHECKED,
            f"{n} ligand instance(s) were not compared: "
            f"{len(codes_without_entry)} component code(s) are not in the "
            f"dictionary copy in use",
            measured=False,
            evidence=", ".join(f"{k} x{v}" for k, v in
                               sorted(codes_without_entry.items()))
            + f". The copy consulted was built {_ccd_date(ccd)}, and a "
              f"component released after that is indistinguishable here "
              f"from one that was never defined.",
            fix=(f"Update the dictionary copy "
                 f"({ccdmod.fetch_command(refresh=True)}) and run again."),
            where=ctx.model_path))
    if codes_without_conformer:
        n = sum(codes_without_conformer.values())
        out.append(Finding(
            "ligand.chirality", UNCHECKED,
            f"{n} ligand instance(s) were not compared: "
            f"{len(codes_without_conformer)} component(s) carry no "
            f"reference conformer in the dictionary",
            measured=False,
            evidence=", ".join(f"{k} x{v}" for k, v in
                               sorted(codes_without_conformer.items()))
            + ". With no conformer there is no sign to compare against, "
              "so nothing was established about these ligands' "
              "stereochemistry.",
            fix="A component with no ideal or representative coordinates "
                "in the dictionary cannot be compared this way. Check the "
                "hand against the chemistry that was synthesised.",
            where=ctx.model_path))
    if total["defined"]:
        severity = INFO if total["analysed"] else UNCHECKED
        out.append(Finding(
            "ligand.chirality", severity,
            f"chirality coverage: {total['outliers']} outlier(s) of "
            f"{total['analysed']} analysed, {total['observed']} observed "
            f"in the coordinates, {total['defined']} defined in the "
            f"chemical component dictionary",
            measured=bool(total["analysed"]),
            basis="the four figures the wwPDB report's own Chirals column "
                  "prints per chain",
            evidence=(f"{sum(unmeasured.values())} declared centre(s) "
                      f"carry no verdict: "
                      + "; ".join(f"{k} x{v}" for k, v in
                                  sorted(unmeasured.items())[:8])
                      + (f"; and {len(unmeasured) - 8} more reason(s)"
                         if len(unmeasured) > 8 else "")
                      if unmeasured else
                      "every declared centre was compared.")
            + (" NOTHING was analysed, so no conclusion about this "
               "model's stereochemistry follows from the absence of a "
               "finding here." if not total["analysed"] else ""),
            fix=("An anomeric carbon takes its third substituent from the "
                 "next residue, so a per-residue graph reads it as "
                 "two-coordinate and it carries no verdict here. It is "
                 "also the centre the archive flags most often, so the "
                 "report it returns is the place to check it."
                 if unmeasured else ""),
            where=ctx.model_path))
    return out
