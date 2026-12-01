# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Restraints that span two residues, which no per-monomer set defines.

A bond angle is three atoms. Where all three belong to one residue, the
component's own `_chem_comp_angle` rows give the ideal value and the
standard deviation, and `fix.op_angle` reads them. The angles across a
peptide bond do not: `CA-C-N` and `C-N-CA` each take atoms from two
residues, so no per-monomer restraint set defines them and a lookup in one
returns nothing. That absence is a property of the table consulted and not
of the model.

The CCP4 monomer library defines them, in `list/mon_lib_list.cif`, under
`_chem_link_angle` rows keyed by a LINK id. This module reads those rows,
decides which link id governs a given pair of residues, and resolves an
angle's three atoms to the two residues they belong to.

The library's rows are quoted here because they are the specification.

    data_link_list
    _chem_link.id  .comp_id_1 .mod_id_1 .group_comp_1
                   .comp_id_2 .mod_id_2 .group_comp_2  .name
    TRANS   . DEL-OXT  peptide  . DEL-HN1  peptide    TRANS
    CIS     . DEL-OXT  peptide  . DEL-HN1  peptide    CIS
    PTRANS  . DEL-OXT  peptide  . DEL-HNP  P-peptide  PTRANS
    PCIS    . DEL-OXT  peptide  . DEL-HNP  P-peptide  PCIS
    NMTRANS . DEL-OXT1 peptide  . DEL-NMH  M-peptide  NMTRANS
    NMCIS   . DEL-OXT1 peptide  . DEL-NMH  M-peptide  NMCIS
    gap     . .        .        . .        .          gap-link

    data_link_TRANS                      data_link_PTRANS
    TRANS 1 CA 1 C  2 N  115.917 1.50    PTRANS 1 CA 1 C  2 N  118.415 1.50
    TRANS 1 O  1 C  2 N  123.469 1.50    PTRANS 1 O  1 C  2 N  121.016 1.53
    TRANS 1 C  2 N  2 CA 122.095 1.76    PTRANS 2 CA 2 N  1 C  120.469 1.50
    TRANS 1 C  2 N  2 H  119.176 1.83    PTRANS 2 CD 2 N  1 C  124.005 1.50

Which link applies is stated by the library and is not inferred from a
link's name. `comp_id_1` and `comp_id_2` are `.` for all six
peptide links: no link names a residue. The selection is on
`group_comp_1` / `group_comp_2`, matched against each component's own
`_chem_comp.group`. PRO's group is `P-peptide`; ALA's, ASN's, ILE's and
GLY's are `peptide`. So the proline variant is selected by the group of the
residue that donates N, and the identity of the residue that donates C has
nothing to do with it.

Two consequences follow.

* The atom order is reversed between the two families. TRANS writes
  `1 C 2 N 2 CA`; PTRANS writes the same angle as `2 CA 2 N 1 C`. An angle
  is unchanged by reversing its two arms, so the lookup normalises; a lookup
  keyed on the ordered triple finds TRANS and misses PTRANS.
* CIS and TRANS carry identical angle values and standard deviations, and so
  do PCIS and PTRANS. They differ only in the omega torsion, 180 against 0.
  So for an angle the cis/trans determination changes nothing. The selection
  still runs and records omega, and `cis_trans_changes_the_target` states
  for each lookup whether the alternative would have differed.

Three independent methods bear on a link id before it is used, because a
link id is a label produced by a method and no single heuristic is relied
on. A link is kept where group matching accepts it and neither of the other
two refuses it, and a method that cannot answer is recorded as such.

1. **Group matching**, above: the link's declared groups against each
   component's `_chem_comp.group`.
2. **The library reader's own matcher**, `gemmi.MonLib.test_link`, which
   encodes CCP4's own compatibility relation. It accepts a `peptide` side
   against a `P-peptide` residue, since a proline is a peptide residue, so
   it returns both TRANS and PTRANS for a residue pair ending in proline.
   Specificity breaks that tie and is counted rather than assumed.
3. **A definitional check on the nitrogen**, which the other two cannot fail
   by luck. `DEL-HN1`, the modification TRANS applies to residue 2, sets
   N's energy type to `NH1`; `DEL-HNP`, PTRANS's, sets it to `NH0`. So the
   link states how many hydrogens residue 2's nitrogen carries. The
   component's own `_chem_comp_bond` rows state how many heavy atoms that
   nitrogen is bonded to: PRO's N takes CA and CD, ASN's takes CA alone, and
   the link bond adds the preceding C. Three heavy neighbours admits no
   hydrogen and two admits one. A link whose declared `NHn` disagrees with
   the component's own bonding is refused whatever the group said.

This module does not move an atom. An inter-residue angle cannot be
corrected by the rotation `fix.op_angle` performs, because that walks one
component's bond graph to find the fragment beyond the far arm and the
fragment here lies in the other residue. Proposing the move is a separate
operation with its own acceptance conditions. This module reports the
target, the standard deviation, the measured value and the deviation that
such an operation needs.
"""
from __future__ import annotations

import math

import gemmi

from . import library, measure

# ------------------------------------------------------------- the thresholds

#: The widest C(i)...N(i+1) separation this module will accept as a peptide
#: bond, in Angstroms.
#:
#: Measured rather than chosen. Over 132,710 consecutive polymer-residue
#: pairs in the 200 deposited structures of `bench/cohort_files`, the C-N
#: separation of every pair whose sequence numbers are consecutive lies
#: between 1.0414 and 1.6252 A. Pooling both numbering classes, only 24 of
#: the 132,710 fall anywhere in 1.5 to 3.5 A, and the whole cohort holds no
#: observation at all between 1.6252 and 1.8006, nor between 1.8006 and
#: 2.3429.
#:
#: A bar at 1.8 would sit 0.0006 A from the single observation at 1.8006 A,
#: `4LK2` A THR271 to LYS273 with a residue missing between them, which is
#: a chain break. 1.71 is the midpoint of the empty band below that
#: observation, 0.085 A clear of the widest bonded pair and 0.091 A clear
#: of the narrowest observation above.
#:
#: `the_cohort_evidence()` returns these figures. Where the cohort files
#: are present, `tests/test_link_angles.py` measures the cohort again and
#: requires that every consecutively numbered pair lies below this constant
#: and that no observation falls within 0.05 A of it.
C_N_BONDED_MAX = 1.71

#: How close to `C_N_BONDED_MAX` a measurement may come before the verdict
#: says so. A decision taken within this of the boundary is flagged in its
#: own record.
C_N_BOUNDARY_MARGIN = 0.1

#: Below this, two atoms are closer than any covalent C-N and the model is
#: reporting something other than a peptide bond, so the pair is declined
#: with that reason. The cohort's narrowest is 1.0414 A.
C_N_BONDED_MIN = 0.9

#: How close a candidate's measured angle must come to a value quoted from a
#: validation report for the candidate to be the angle that report flagged.
#: The reports print three decimals, and the competing candidates at the
#: three sites examined differ by 4.5 to 9.1 degrees, so this is more than
#: two orders of magnitude tighter than the separation it has to make.
OBSERVED_MATCH_DEG = 0.01

#: Groups the peptide link table distinguishes are not listed here: they
#: are read from the table by `peptide_groups()`, so a library that adds one
#: is covered without this file changing.


class LinkLookupError(RuntimeError):
    """A link lookup produced nothing, which is an error and not a skip.

    Raised rather than returned so that no caller can fall through to "the
    library defines no angle". Every instance names the residue pair, the
    link ids consulted and why each was refused.
    """


# ----------------------------------------------------- reading the table

def _is_peptide_group(g) -> bool:
    G = gemmi.ChemComp.Group
    return g in (G.Peptide, G.PPeptide, G.MPeptide)


_PEPTIDE_LINK_CACHE: dict = {}
_CANDIDATE_CACHE: dict = {}


def peptide_links() -> dict:
    """Every link in the chosen library that joins two peptide-group sides.

    Selected by the groups the link itself declares, so a library that adds
    a seventh peptide link is covered without this file changing. A link
    that declares peptide sides and carries no angle row is included and
    marked `defines_no_angle` rather than dropped. The library's `gap` link
    declares no group on either side and is not returned.
    """
    # Cached per library, because this is read once per residue pair and a
    # structure has one pair per residue. Keyed on the chosen library's
    # path, so a run that switches library rebuilds rather than answering
    # from the previous one.
    key = library.chosen()["path"]
    if key in _PEPTIDE_LINK_CACHE:
        return _PEPTIDE_LINK_CACHE[key]
    out = {}
    for lid, L in library.links().items():
        g1, g2 = L.side1.group, L.side2.group
        if not (_is_peptide_group(g1) and _is_peptide_group(g2)):
            continue
        rows = list(L.rt.angles)
        bonds = [(int(b.id1.comp), str(b.id1.atom),
                  int(b.id2.comp), str(b.id2.atom)) for b in L.rt.bonds]
        out[lid] = {
            "id": lid,
            "name": L.name,
            "group_1": str(g1), "group_2": str(g2),
            "mod_1": L.side1.mod, "mod_2": L.side2.mod,
            "comp_1": L.side1.comp or None, "comp_2": L.side2.comp or None,
            "n_angle_rows": len(rows),
            "n_bond_rows": len(bonds),
            "bonds": bonds,
            # The backbone test reads the link's own bond row rather than
            # its name. Sixteen links in this library join two
            # peptide-group sides and six of them join the backbone:
            # `disulf` bonds SG to SG, `LYS-ASN` bonds NZ to CG, `pept-LYS`
            # bonds C to NZ. A link governing res1-C to res2-N is one that
            # says so, by carrying `1 C 2 N` in `_chem_link_bond`.
            "bonds_C_to_N": (1, "C", 2, "N") in bonds,
            "defines_no_angle": not rows,
            "_link": L,
        }
    if not out:
        raise LinkLookupError(
            f"the library at {library.chosen()['path']} defines no link "
            f"joining two peptide groups. Consulted {len(library.links())} "
            f"link ids. Without one, no angle spanning a peptide bond has "
            f"an ideal value here, which is a fact about this library and "
            f"not a finding that such angles are unrestrained.")
    _PEPTIDE_LINK_CACHE[key] = out
    return out


def prepare(st) -> dict:
    """Load every component a model names, in one read of the library.

    A whole-structure pass calls this first. `monomer_lib` re-reads the
    library whenever a code it has not seen is asked for, and the library's
    link table is a 4 MB file. Asking one residue pair at a time therefore
    re-parses that file once per residue type, which on a 269-residue chain
    is twenty re-reads and most of two minutes. Asking for all of them once
    costs one read.

    Returns what was asked for and what the library defines, so a code it
    does not define is visible here rather than surfacing later as a lookup
    error in the middle of a sweep.
    """
    codes = sorted({r.name.strip().upper() for ch in st[0] for r in ch
                    if r.name.strip()})
    ml = library.monomer_lib(codes)
    have = library.loaded_components(ml)
    return {
        "codes_in_the_model": codes,
        "defined_by_the_library": sorted(c for c in codes if c in have),
        "not_defined_by_the_library": sorted(c for c in codes
                                             if c not in have),
    }


def peptide_groups() -> list:
    """Which `_chem_comp.group` values the peptide link table distinguishes.

    Read from the table rather than listed in this file, so a library that
    adds a group is covered. The six backbone links divide residue 2 into
    `peptide`, `P-peptide` and `M-peptide`, and the angle targets depend on
    no other distinction.
    """
    gs = set()
    for info in peptide_links().values():
        gs.update({info["group_1"], info["group_2"]})
    return sorted(gs)


def the_cohort_evidence() -> dict:
    """What `C_N_BONDED_MAX` rests on, stated so the constant is checkable.

    Returns the claim, not the measurement: the measurement is in
    `tests/test_link_angles.py`, which recomputes it from the cohort files
    when they are on disk and reports NOT RUN when they are not.
    """
    return {
        "threshold_A": C_N_BONDED_MAX,
        "cohort": "bench/cohort_files, 200 deposited structures",
        "pairs_measured": 132710,
        "widest_with_consecutive_numbering_A": 1.6252,
        "narrowest_measured_A": 1.0414,
        "in_1.5_to_3.5_A": 24,
        "of_those_at_or_below_1.8006_A": 15,
        "of_those_at_or_above_2.3429_A": 9,
        "empty_band_the_threshold_sits_in_A": [1.6252, 1.8006],
        "the_next_empty_band_A": [1.8006, 2.3429],
        "why_the_threshold_is_not_1.8": (
            "one observation, 4LK2 A THR271 to LYS273 with a residue "
            "missing between them, measures 1.8006 A, so a threshold of "
            "1.8 would classify it on a margin of 0.0006 A."),
        "and_numbering_is_not_the_test": (
            "219 of the 522 pairs whose sequence numbers are NOT "
            "consecutive sit at or below 1.8 A, so they are bonded and the "
            "numbering merely skips. Requiring consecutive sequence numbers "
            "would refuse 219 real peptide bonds in this cohort alone, "
            "which is why the numbering delta is RECORDED and not gated on."),
    }


# --------------------------------------------------- the component's own facts

def component(code: str):
    """The library's ChemComp for `code`, or an error naming what was asked.

    A component the library does not define is an error here and not an
    absence, because every caller below is about to decide something from
    its group or its bonds.
    """
    code = str(code).strip().upper()
    got = library.restraints([code])
    if code not in got:
        raise LinkLookupError(
            f"the restraint library at {library.chosen()['path']} defines no "
            f"component {code!r}, so its group is unknown and no link can be "
            f"selected for a pair containing it. This is not a finding that "
            f"{code!r} forms no peptide bond.")
    return got[code]


def group_of(code: str):
    """`_chem_comp.group` as the component's own definition states it."""
    return component(code).group


def nitrogen_substitution(code: str) -> dict:
    """How many heavy atoms the component's N carries, from its bond rows.

    The definitional check. A peptide link adds one bond to this nitrogen,
    from the preceding residue's C. So the hydrogens the nitrogen can carry
    in a polymer is 3 minus (heavy neighbours already in the component)
    minus 1 for the link, for a nitrogen of the usual valence. PRO's N is
    bonded to CA and CD, so a proline amide nitrogen carries none; ASN's is
    bonded to CA alone, so it carries one. That is the same statement the
    link's own modification makes as an energy type, `NH0` against `NH1`,
    and the two are compared.
    """
    cc = component(code)
    elems = {}
    for a in cc.atoms:
        try:
            elems[str(a.id)] = str(a.el.name)
        except AttributeError:                               # pragma: no cover
            elems[str(a.id)] = ""
    heavy, hydro = [], []
    for b in cc.rt.bonds:
        pair = (str(b.id1.atom), str(b.id2.atom))
        if "N" not in pair:
            continue
        other = pair[1] if pair[0] == "N" else pair[0]
        if other == "N":
            continue
        (hydro if elems.get(other) == "H" else heavy).append(other)
    if "N" not in elems:
        raise LinkLookupError(
            f"component {code!r} has no atom named N in the restraint "
            f"library, so it cannot be the second residue of a peptide "
            f"link. Atoms defined: {sorted(elems)[:12]}")
    return {
        "code": str(code).strip().upper(),
        "heavy_neighbours_of_N": sorted(heavy),
        "hydrogens_on_N_in_the_free_component": sorted(hydro),
        # One bond of the three is spent on the preceding residue's C.
        "hydrogens_on_N_once_linked": max(0, 3 - len(heavy) - 1),
    }


_MOD_NH = {}


def _declared_nh(mod_id: str):
    """`NHn` for the nitrogen, as the link's own modification declares it.

    Read from `_chem_mod_atom`: the row whose `atom_id` is N carries a
    `new_type_energy` of NH0, NH1 or NH2. Returns None where the
    modification says nothing about N, which is a fact about the
    modification and leaves method 3 with nothing to check rather than
    inventing an answer.
    """
    if mod_id in _MOD_NH:
        return _MOD_NH[mod_id]
    ml = library.monomer_lib()
    out = None
    try:
        mod = ml.modifications[mod_id]
    except (KeyError, RuntimeError, TypeError):
        _MOD_NH[mod_id] = None
        return None
    rows, raw = 0, []
    for a in getattr(mod, "atom_mods", []):
        if str(getattr(a, "old_id", "") or "") != "N":
            continue
        rows += 1
        # `chem_type` is the energy type the modification assigns, which is
        # where the library states NH0 against NH1. An attribute read wrong
        # returns the empty string on every row, which is a lookup
        # returning nothing and is raised; a non-empty value that is not of
        # the NHn form is the library declining to state a count, which is
        # a fact about the modification and is reported as such.
        energy = str(getattr(a, "chem_type", "") or "")
        raw.append(energy)
        if energy.upper().startswith("NH") and energy[2:].isdigit():
            out = int(energy[2:])
    if rows and not any(raw):
        raise LinkLookupError(
            f"modification {mod_id!r} carries {rows} row(s) for the nitrogen "
            f"and every one reads as an empty energy type, so this code is "
            f"not reading the field the library writes it in. The nitrogen "
            f"check cannot run, and a selection resting on two methods "
            f"instead of three must say so rather than report the third as "
            f"silent.")
    _MOD_NH[mod_id] = out
    _MOD_NH[(mod_id, "raw")] = raw
    return out


# ---------------------------------------------------- choosing the link

def candidate_links(code1: str, code2: str) -> dict:
    """Which link ids govern `code1`-C to `code2`-N, and by what agreement.

    Returns every peptide link considered, each with the verdict of all
    three methods and the reason it was kept or refused. A link refused by
    one method and accepted by another is reported with both verdicts,
    because a disagreement between the methods is what a single heuristic
    would hide.
    """
    code1, code2 = str(code1).strip().upper(), str(code2).strip().upper()
    ckey = (library.chosen()["path"], code1, code2)
    if ckey in _CANDIDATE_CACHE:
        return _CANDIDATE_CACHE[ckey]
    g1, g2 = group_of(code1), group_of(code2)
    nsub = nitrogen_substitution(code2)
    ml = library.monomer_lib([code1, code2])
    have = library.loaded_components(ml)
    # `test_link` answers False for a component this MonLib never loaded, so
    # its answer is only usable once both are present. Where they are not,
    # the reason is recorded and the selection is reported as resting on
    # two methods. `group_of` reads a separate cache from the MonLib, so the
    # two can disagree about what is loaded.
    missing_from_matcher = sorted({code1, code2} - have)
    matcher_usable = not missing_from_matcher
    matcher_unusable_because = None if matcher_usable else (
        f"gemmi's MonLib does not hold {', '.join(missing_from_matcher)}, "
        f"and `test_link` answers False for a component it never loaded, "
        f"which is indistinguishable from a genuine mismatch. Method 2 is "
        f"not consulted for this pair and the selection rests on the other "
        f"two.")
    table = peptide_links()

    rows = []
    for lid, info in sorted(table.items()):
        exact_1 = (info["_link"].side1.group == g1)
        exact_2 = (info["_link"].side2.group == g2)
        compatible_by_group = _is_peptide_group(g1) and (
            exact_2 or (info["_link"].side2.group
                        == gemmi.ChemComp.Group.Peptide
                        and _is_peptide_group(g2)))
        if info["defines_no_angle"] or not info["bonds_C_to_N"]:
            compatible_by_group = False
        gemmi_says = None
        if matcher_usable:
            try:
                gemmi_says = bool(
                    ml.test_link(info["_link"], code1, "C", code2, "N")[0])
            except (RuntimeError, TypeError):                # pragma: no cover
                gemmi_says = None
        declared = _declared_nh(info["mod_2"])
        nitrogen_agrees = (None if declared is None
                           else declared == nsub["hydrogens_on_N_once_linked"])
        rows.append({
            "link_id": lid,
            "declares_group_1": info["group_1"],
            "declares_group_2": info["group_2"],
            "defines_no_angle": info["defines_no_angle"],
            "bonds_C_to_N": info["bonds_C_to_N"],
            "method_1_group_compatible": compatible_by_group,
            "method_1_exact_on_side_2": exact_2,
            "method_1_exact_sides": int(exact_1) + int(exact_2),
            "method_2_gemmi_test_link": gemmi_says,
            "method_2_usable": matcher_usable,
            "method_3_mod_declares_N_as": (
                None if declared is None else f"NH{declared}"),
            "method_3_mod_energy_types_on_N": _MOD_NH.get(
                (info["mod_2"], "raw"), []),
            "method_3_silent_because": (
                None if declared is not None else
                f"modification {info['mod_2']!r} states the nitrogen's "
                f"energy type as "
                f"{_MOD_NH.get((info['mod_2'], 'raw')) or 'nothing'}, which "
                f"carries no hydrogen count, so this check has nothing to "
                f"compare and the selection here rests on the other two"),
            "method_3_component_puts_on_N": nsub["hydrogens_on_N_once_linked"],
            "method_3_agrees": nitrogen_agrees,
        })

    kept = [r for r in rows
            if r["method_1_group_compatible"]
            and r["method_3_agrees"] is not False
            and r["method_2_gemmi_test_link"] is not False]
    # Specificity is counted. gemmi accepts a `peptide` side against a
    # `P-peptide` residue, so TRANS and PTRANS both pass group matching
    # and the matcher for a pair ending in proline. Among the links kept,
    # the library's more specific declaration is taken, where "more
    # specific" is the number of sides declaring the residue's own group
    # exactly, which is a property of the rows.
    best = max((r["method_1_exact_sides"] for r in kept), default=None)
    selected = [r for r in kept if r["method_1_exact_sides"] == best]
    out = {
        "comp_1": code1, "comp_2": code2,
        "group_1": str(g1), "group_2": str(g2),
        "nitrogen": nsub,
        "matcher_usable": matcher_usable,
        "matcher_unusable_because": matcher_unusable_because,
        "consulted": [r["link_id"] for r in rows],
        "rows": rows,
        "kept": [r["link_id"] for r in kept],
        "selected": [r["link_id"] for r in selected],
        "specificity_exact_sides": best,
        "how_the_library_says_so": (
            "no peptide link names a component: `_chem_link.comp_id_1` and "
            "`comp_id_2` are `.` for all of them. The selection is on "
            "`group_comp_1` and `group_comp_2` against each component's own "
            "`_chem_comp.group`, here "
            f"{g1} and {g2}, and where more than one link is compatible the "
            "one declaring the residue's own group exactly is taken."),
    }
    _CANDIDATE_CACHE[ckey] = out
    return out


def omega_deg(res1, res2):
    """The omega torsion CA(1)-C(1)-N(2)-CA(2), or None if an atom is absent.

    Reported for every selection. It decides cis against trans, and in this
    library that decision does not change any angle target; whether that
    holds is answered per lookup by `cis_trans_changes_the_target` rather
    than asserted here.
    """
    a = res1.find_atom("CA", "*")
    b = res1.find_atom("C", "*")
    c = res2.find_atom("N", "*")
    d = res2.find_atom("CA", "*")
    if None in (a, b, c, d):
        return None
    return math.degrees(
        gemmi.calculate_dihedral(a.pos, b.pos, c.pos, d.pos))


def select_link(res1, res2) -> dict:
    """The one link id governing res1-C to res2-N, with everything consulted.

    Raises LinkLookupError naming the pair and every link id consulted where
    nothing applies. A caller never receives an empty answer it could
    mistake for "there is no such restraint".
    """
    cands = candidate_links(res1.name, res2.name)
    chosen_ids = list(cands["selected"])
    if not chosen_ids:
        rows = "; ".join(
            f"{r['link_id']} (group {r['declares_group_1']}/"
            f"{r['declares_group_2']}, gemmi "
            f"{r['method_2_gemmi_test_link']}, nitrogen "
            f"{r['method_3_agrees']})" for r in cands["rows"])
        raise LinkLookupError(
            f"no link in the restraint library covers "
            f"{res1.name}{res1.seqid.num}-C to {res2.name}{res2.seqid.num}-N. "
            f"Groups are {cands['group_1']} and {cands['group_2']}. "
            f"Consulted {len(cands['consulted'])} peptide link ids: {rows}. "
            f"This is a statement about the link table, not a finding that "
            f"the two residues are unrestrained.")

    om = omega_deg(res1, res2)
    cis_ids = [i for i in chosen_ids if "CIS" in i.upper()]
    trans_ids = [i for i in chosen_ids if i not in cis_ids]
    if om is None:
        pick = (trans_ids or chosen_ids)[0]
        basis = ("omega could not be measured, so the trans form is taken. "
                 "In this library that does not change any angle target, "
                 "which `cis_trans_changes_the_target` states per lookup.")
    elif abs(om) < 90.0 and cis_ids:
        pick, basis = cis_ids[0], f"omega {om:.1f} deg, so cis"
    else:
        pick = (trans_ids or chosen_ids)[0]
        basis = f"omega {om:.1f} deg, so trans"

    alt = next((i for i in chosen_ids if i != pick), None)
    differs = None
    if alt is not None:
        differs = _angle_rows(pick) != _angle_rows(alt)
    return {
        **cands,
        "link_id": pick,
        "cis_trans_alternative": alt,
        "cis_trans_basis": basis,
        "omega_deg": None if om is None else round(om, 2),
        "cis_trans_changes_the_target": differs,
    }


def _angle_rows(link_id: str) -> list:
    L = peptide_links()[link_id]["_link"]
    return [(int(a.id1.comp), str(a.id1.atom),
             int(a.id2.comp), str(a.id2.atom),
             int(a.id3.comp), str(a.id3.atom),
             float(a.value), float(a.esd)) for a in L.rt.angles]


def angle_rows(link_id: str) -> list:
    """`_chem_link_angle` for one link, as dicts, comp ids kept as 1 and 2."""
    return [{"comp_1": c1, "atom_1": a1, "comp_2": c2, "atom_2": a2,
             "comp_3": c3, "atom_3": a3, "value_angle": v,
             "value_angle_esd": e}
            for c1, a1, c2, a2, c3, a3, v, e in _angle_rows(link_id)]


# ------------------------------------------------------- the precondition

def bond_evidence(chain, i1: int, i2: int) -> dict:
    """Are these two residues joined by a peptide bond?

    This is the precondition for a link restraint, and it is measured
    rather than assumed from the numbering. Two residues numbered
    consecutively across a chain break are not linked, and restraining them
    would assert a bond the model does not have. Equally, two residues
    whose numbers skip are frequently bonded: 219 of the 522 such pairs in
    the 200-structure cohort sit at a peptide-bond distance, so numbering
    is recorded and the distance decides.

    Returns a verdict with every quantity it rests on. `linked` is False
    with a reason rather than raising, because "these two are not bonded"
    is a legitimate answer for the caller to report.
    """
    n = len(chain)
    out = {"chain": chain.name, "index_1": i1, "index_2": i2,
           "linked": False, "why": None,
           "threshold_A": C_N_BONDED_MAX,
           "evidence_for_the_threshold": the_cohort_evidence()}
    if not (0 <= i1 < n and 0 <= i2 < n):
        out["why"] = (f"index {i1} or {i2} is outside chain {chain.name}, "
                      f"which holds {n} residues")
        return out
    r1, r2 = chain[i1], chain[i2]
    out.update({
        "residue_1": f"{r1.name}{r1.seqid.num}"
                     f"{(r1.seqid.icode or '').strip()}",
        "residue_2": f"{r2.name}{r2.seqid.num}"
                     f"{(r2.seqid.icode or '').strip()}",
        "adjacent_in_the_chain": (i2 == i1 + 1),
        "seqid_delta": r2.seqid.num - r1.seqid.num,
    })
    if i2 != i1 + 1:
        out["why"] = (
            f"{out['residue_1']} and {out['residue_2']} are not adjacent in "
            f"chain {chain.name}: they sit at positions {i1} and {i2} with "
            f"{abs(i2 - i1) - 1} residue(s) between them, so whatever joins "
            f"them is not one peptide bond")
        return out

    c, nn = r1.find_atom("C", "*"), r2.find_atom("N", "*")
    out["C_of_residue_1_present"] = c is not None
    out["N_of_residue_2_present"] = nn is not None
    if c is None or nn is None:
        absent = ("C of " + out["residue_1"]) if c is None else ""
        absent = (absent + (" and " if absent else "")
                  + ("N of " + out["residue_2"] if nn is None else ""))
        out["why"] = (
            f"{absent} is not modelled, so the peptide bond between "
            f"{out['residue_1']} and {out['residue_2']} cannot be measured. "
            f"An unmeasurable bond is not an absent one, and no link "
            f"restraint is applied on an unmeasured precondition")
        return out
    d = c.pos.dist(nn.pos)
    out["C_N_distance_A"] = round(d, 4)
    out["margin_to_threshold_A"] = round(C_N_BONDED_MAX - d, 4)
    if d > C_N_BONDED_MAX:
        out["why"] = (
            f"the C of {out['residue_1']} and the N of {out['residue_2']} "
            f"are {d:.3f} A apart, past the {C_N_BONDED_MAX} A at which this "
            f"package will call two residues bonded. They are adjacent in "
            f"the chain and they are not linked, which is a chain break. No "
            f"link angle restraint applies across it, and the library says "
            f"the same thing: its `gap` link defines no bond and no angle")
        return out
    if d < C_N_BONDED_MIN:
        out["why"] = (
            f"the C of {out['residue_1']} and the N of {out['residue_2']} "
            f"are {d:.3f} A apart, under the {C_N_BONDED_MIN} A any covalent "
            f"C-N occupies. Something other than a peptide bond is being "
            f"measured and the model needs looking at before a restraint is "
            f"applied")
        return out
    # Alternate conformations are recorded and not resolved. `find_atom`
    # with a wildcard altloc returns the first matching atom whatever its
    # conformer, so a residue modelled in two is measured in one of them
    # and the lookup does not identify which. Which conformer of residue 1
    # pairs with which of residue 2 across a peptide bond is a modelling
    # question this lookup does not answer, so the fact is reported and
    # the caller decides. `fix.targets_from_report` skips such residues.
    alts = sorted({al for r in (r1, r2) for a in r
                   if (al := measure.altloc_of(a))})
    out["alternate_conformations"] = alts
    if alts:
        out["alternate_conformations_warning"] = (
            f"{out['residue_1']} or {out['residue_2']} is modelled in "
            f"conformer(s) {alts}. The angle below is measured on whichever "
            f"atom the library name matches first and nothing here says "
            f"which conformer that is. Pairing conformers across a peptide "
            f"bond is a modelling decision this lookup does not make.")
    out["linked"] = True
    out["near_the_boundary"] = bool(
        C_N_BONDED_MAX - d < C_N_BOUNDARY_MARGIN)
    out["why"] = (
        f"adjacent in chain {chain.name} with C-N {d:.3f} A, inside "
        f"[{C_N_BONDED_MIN}, {C_N_BONDED_MAX}]"
        + (f". WITHIN {C_N_BOUNDARY_MARGIN} A OF THE THRESHOLD, so this "
           f"call is close: the cohort holds no observation between 1.6252 "
           f"and 1.8006 A, and a bond measured here is unlike any in it"
           if out["near_the_boundary"] else ""))
    return out


# ------------------------------------------------------ the angle lookup

def _resolve_row(row, r1, r2) -> dict:
    """One `_chem_link_angle` row against two concrete residues.

    Matched by atom name inside the residue the row's comp id names. An
    atom the row names and the residue does not carry is reported as
    absent with both named: a lookup returning nothing is an error for the
    caller to handle, never a silently skipped row.
    """
    pick = {1: r1, 2: r2}
    atoms, missing = [], []
    for comp, name in ((row["comp_1"], row["atom_1"]),
                       (row["comp_2"], row["atom_2"]),
                       (row["comp_3"], row["atom_3"])):
        res = pick[comp]
        a = res.find_atom(name, "*")
        if a is None:
            missing.append(f"{name} of {res.name}{res.seqid.num} "
                           f"(side {comp} of the link)")
            atoms.append(None)
        else:
            atoms.append((res, a))
    measured = None
    if not missing:
        measured = math.degrees(gemmi.calculate_angle(
            atoms[0][1].pos, atoms[1][1].pos, atoms[2][1].pos))
    return {
        "row": row,
        "atom_names": [row["atom_1"], row["atom_2"], row["atom_3"]],
        "atoms": [None if x is None
                  else f"{x[0].name}{x[0].seqid.num}.{x[1].name}"
                  for x in atoms],
        "missing_atoms": missing,
        "measured_deg": None if measured is None else round(measured, 4),
        "target_deg": row["value_angle"],
        "esd_deg": row["value_angle_esd"],
        "deviation_deg": (None if measured is None
                          else round(measured - row["value_angle"], 4)),
        "z_against_the_library": (
            None if measured is None or not row["value_angle_esd"]
            else round((measured - row["value_angle"])
                       / row["value_angle_esd"], 2)),
    }


def link_angles(chain, i1: int, i2: int) -> dict:
    """Every angle the governing link defines across one peptide bond.

    The precondition is checked first, and a pair that is not bonded gets
    no targets, with the reason, so that a chain break does not acquire a
    restraint.
    """
    ev = bond_evidence(chain, i1, i2)
    if not ev["linked"]:
        return {"bond_evidence": ev, "link": None, "angles": [],
                "declined": ev["why"]}
    r1, r2 = chain[i1], chain[i2]
    sel = select_link(r1, r2)
    rows = angle_rows(sel["link_id"])
    resolved = [_resolve_row(r, r1, r2) for r in rows]
    return {
        "bond_evidence": ev,
        "link": {k: v for k, v in sel.items() if k != "rows"},
        "link_rows_consulted": sel["rows"],
        "angles": resolved,
        "declined": None,
        "n_rows": len(rows),
        "n_resolved": sum(1 for a in resolved if not a["missing_atoms"]),
        "n_unresolvable": sum(1 for a in resolved if a["missing_atoms"]),
    }


def resolve_flagged_angle(chain, index: int, atom_names,
                          observed=None) -> dict:
    """The link angle a validation report flagged at one residue.

    The atom names alone do not identify the angle. A report row names
    three atoms and one residue, and the three atoms belong to two
    residues. `CA-C-N` resolves to this residue's CA and C with the next
    residue's N, and equally to the previous residue's CA and C with this
    residue's N. The report states the value it measured, and that does
    identify the angle: at the three sites examined the competing
    candidates differ by 4.5 to 9.1 degrees against a match window of 0.01.

    Every framing is enumerated and returned with its measured value, and
    `observed` selects among them. Exactly one candidate must match. A
    count of zero or of more than one is reported as such and nothing is
    selected, because picking one would be choosing the answer. With no
    `observed`, a single framing is selected, and where more than one
    satisfies the names none is. Where no framing defines the angle, a
    `LinkLookupError` names both framings and why each was set aside.
    """
    want = [str(a).strip() for a in atom_names]
    if len(want) != 3:
        raise LinkLookupError(
            f"a link angle is three atom names; got {want!r}")
    n = len(chain)
    if not (0 <= index < n):
        raise LinkLookupError(
            f"residue index {index} is outside chain {chain.name}, which "
            f"holds {n} residues")
    this = chain[index]

    framings, notes = [], []
    for i1, i2, label in ((index - 1, index, "the flagged residue supplies N"),
                          (index, index + 1,
                           "the flagged residue supplies C")):
        if i1 < 0 or i2 >= n:
            notes.append(
                f"framing where {label}: there is no residue at index "
                f"{i1 if i1 < 0 else i2} in chain {chain.name}, so this "
                f"framing does not exist")
            continue
        try:
            got = link_angles(chain, i1, i2)
        except LinkLookupError as exc:
            notes.append(f"framing where {label}: {exc}")
            continue
        if got["declined"]:
            notes.append(f"framing where {label}: {got['declined']}")
            continue
        defines_here = []
        for a in got["angles"]:
            defines_here.append("-".join(a["atom_names"]))
            if a["missing_atoms"]:
                got_names = a["atom_names"]
                if got_names == want or got_names[::-1] == want:
                    notes.append(
                        f"framing where {label}: link "
                        f"{got['link']['link_id']} DOES define "
                        f"{'-'.join(want)} across "
                        f"{got['bond_evidence']['residue_1']}-"
                        f"{got['bond_evidence']['residue_2']}, target "
                        f"{a['target_deg']} deg sigma {a['esd_deg']} deg, "
                        f"and it cannot be measured in this model: "
                        f"{'; '.join(a['missing_atoms'])}")
                continue
            # An angle is unchanged by reversing its arms, so the library's
            # own row order is normalised away. PTRANS writes C-N-CA as
            # CA-N-C and a lookup on the ordered triple would miss it.
            got_names = a["atom_names"]
            if not (got_names == want or got_names[::-1] == want):
                continue
            framings.append({
                "framing": label,
                "residue_1": got["bond_evidence"]["residue_1"],
                "residue_2": got["bond_evidence"]["residue_2"],
                "link_id": got["link"]["link_id"],
                "link_selected_how": got["link"]["how_the_library_says_so"],
                "cis_trans_basis": got["link"]["cis_trans_basis"],
                "cis_trans_changes_the_target":
                    got["link"]["cis_trans_changes_the_target"],
                "omega_deg": got["link"]["omega_deg"],
                "C_N_distance_A": got["bond_evidence"]["C_N_distance_A"],
                **{k: a[k] for k in (
                    "atom_names", "atoms", "measured_deg", "target_deg",
                    "esd_deg", "deviation_deg", "z_against_the_library")},
            })
        if not any("-".join(want) == d or "-".join(want[::-1]) == d
                   for d in defines_here):
            notes.append(
                f"framing where {label}: the governing link "
                f"{got['link']['link_id']} across "
                f"{got['bond_evidence']['residue_1']}-"
                f"{got['bond_evidence']['residue_2']} defines "
                f"{len(defines_here)} angle(s), "
                f"{', '.join(defines_here)}, and none of them is "
                f"{'-'.join(want)}")

    out = {
        "chain": chain.name,
        "flagged_residue": f"{this.name}{this.seqid.num}"
                           f"{(this.seqid.icode or '').strip()}",
        "atom_names": want,
        "observed_deg": observed,
        "candidates": framings,
        "notes": notes,
        "selected": None,
        "why_not_selected": None,
    }
    if not framings:
        raise LinkLookupError(
            f"no link in the restraint library defines the angle "
            f"{'-'.join(want)} spanning a peptide bond at "
            f"{chain.name}/{out['flagged_residue']}. Both framings were "
            f"tried and each is accounted for: " + " | ".join(notes))
    if observed is None:
        out["why_not_selected"] = (
            f"{len(framings)} framing(s) satisfy the atom names and no "
            f"observed value was supplied to tell them apart. The names "
            f"alone do not identify the angle; each candidate carries its "
            f"own measured value.")
        if len(framings) == 1:
            out["selected"] = framings[0]
            out["why_not_selected"] = None
        return out

    obs = float(observed)
    hits = [f for f in framings
            if f["measured_deg"] is not None
            and abs(f["measured_deg"] - obs) <= OBSERVED_MATCH_DEG]
    if len(hits) == 1:
        out["selected"] = hits[0]
    else:
        out["why_not_selected"] = (
            f"{len(hits)} of {len(framings)} candidate(s) measure within "
            f"{OBSERVED_MATCH_DEG} deg of the reported {obs}. Exactly one is "
            f"required. Candidates measure: "
            + "; ".join(f"{f['measured_deg']} ({'-'.join(f['atoms'])})"
                        for f in framings))
    return out


# ------------------------------------------ what the angle route reports

def explain_for_the_angle_route(st, chain, index: int, atom_names,
                                observed=None) -> tuple:
    """`(message, spans_a_peptide_bond)` for `fix.op_angle`.

    The second element is what the caller records. It is not "did this
    function produce a message": an angle the link table does not define
    produces a message too, explaining which link was consulted and what it
    defines instead, and that angle does not span a peptide bond.
    """
    try:
        got = resolve_flagged_angle(chain, index, atom_names,
                                    observed=observed)
    except LinkLookupError as exc:
        return str(exc), False
    sel = got["selected"]
    if sel is None:
        return (f"{'-'.join(got['atom_names'])} spans a peptide bond and the "
                f"restraint library defines it, but the row could not be "
                f"resolved to one pair of residues: "
                f"{got['why_not_selected']}"), True
    return (
        f"{'-'.join(sel['atom_names'])} spans the peptide bond "
        f"{sel['residue_1']}-{sel['residue_2']}, so no per-monomer restraint "
        f"set defines it. The library's link {sel['link_id']} does: ideal "
        f"{sel['target_deg']} deg, sigma {sel['esd_deg']} deg, this model "
        f"{sel['measured_deg']} deg, Z {sel['z_against_the_library']}. "
        f"No operation here moves an inter-residue angle: the rotation this "
        f"route performs walks one component's bond graph and the fragment "
        f"to move lies in the other residue. The target is reported so that "
        f"such an operation can be designed against it."), True
