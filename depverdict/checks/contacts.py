# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Atoms too close to each other, measured against the archive's own trigger.

The check has two arms. The first runs `molprobity.clashscore`, which
ships with CCP4, is the program the archive's own validation pipeline
runs, and has no part in selecting any coordinate operation this package
performs. The second is a local reproduction of one line of the archive's
annotation, for use where CCP4 is absent. It does not substitute for the
first.

The first arm is opt in because of its cost: it runs an external program
per model. When it is off, the local arm's own finding says so and names
the flag that runs it. See `RUN_CLASHSCORE` for why that is not an
UNCHECKED finding of its own.

The local arm uses no bar of this package's. Section 5.2 of the wwPDB
X-ray validation report help states the magnitude of a symmetry clash as
"2.2 A (or 1.6 A if either atom is a hydrogen) minus the interatomic
distance", and across 200 released entries both annotation categories,
`_pdbx_validate_close_contact` and `_pdbx_validate_symm_contact`, carry a
maximum distance of 2.19 A. So `d < 2.2 A` is the archive's own annotation
trigger. It is a distance, which needs no van der Waals radii, no
hydrogens and no element table, so it does not depend on the currency of
a dictionary or a monomer library.

Every finding here is INFO, and the reason is a measurement. At the
archive's own 2.2 A trigger, a large minority of the released entries in
`bench/cohort.json` carry an annotated heavy-atom contact, and no bar
between 2.2 and 0.5 A has a false-positive rate of zero over them. The
narrowest tested, 0.5 A, still names 1LDP, whose two peptides modelled
into one site at full occupancy with blank altlocs are the entry's
published result. The archive annotates contacts down to 0.12 A and
releases the entry. A bar with a non-zero false-positive rate cannot carry
a severity that says something is likely wrong. The per-entry figures are
in `bench/criteria_checks_cohort.json`, beside the archive's own
annotation for each entry, the standard they are measured against. The
control in `tests/test_close_contacts.py` asserts that nothing above INFO
is built, so a change that raises the severity fails it.

The local arm is a lower bound, measured in
`bench/criteria_checks_cohort.json` against the archive's own annotation
for the same entries. Of the 684 pairs those lists name it recovers 629.
Of the 55 it misses, 48 name a hydrogen this package does not place, five
are an atom against its own symmetry image and two are intra-residue,
which are the categories excluded below. It also reports 89 pairs the
archive's lists do not name, so the comparison is bounded in both
directions. Intra-residue pairs are excluded wholesale, so an
intra-residue collision is not reported whatever its distance.

The two arms are not interchangeable. `geometry.fix` decides whether to
apply a geometry operation using the same `CLASH_FLOOR` and the same
radius table as `refine.contacts`, so a model this package has edited
satisfies the local arm by construction. A clean local arm is a
consistency statement about this package's own criteria, and only the
clashscore is independent of them.
"""
from __future__ import annotations

import time

import gemmi

from .registry import check, Context, Finding, INFO, UNCHECKED
from .. import symmetry
from ..refine.contacts import CLASH_FLOOR, VDW
from ..geometry import measure as _measure

#: The archive's own annotation trigger for a too-close contact between
#: two heavy atoms, in Angstrom. Not a bar of this package's: see the
#: module docstring for the source and the measurement.
BAR_A = 2.2

#: The pairs a polymer link explains, as (atom of the earlier residue,
#: atom of the later one). These are the 1-2 and 1-3 pairs: the bond
#: itself, and the pairs whose separation the geometry of that bond fixes.
#: Nothing wider is excluded, because `O(i)` to `O(i+1)` between two
#: linked residues is a 1-4 pair that the archive does annotate: it names
#: `1W60` B/230 O to B/231 O at 1.68 Angstrom.
#:
#: The nucleic acid link is listed beside the peptide link. A scan given
#: the peptide link alone reports 4,158 pairs against the archive's 684
#: over 200 entries, 3,555 of them extra and 2,876 from one ribosomal
#: entry's phosphodiester bonds.
LINK_EXPLAINED_PAIRS = {
    # The peptide bond C(i)-N(i+1), and the three 1-3 pairs across it.
    ("C", "N"): {("C", "N"), ("O", "N"), ("CA", "N"), ("C", "CA"),
                 ("C", "CD")},
    # The phosphodiester bond O3'(i)-P(i+1), and the 1-3 pairs across it.
    ("O3'", "P"): {("O3'", "P"), ("C3'", "P"), ("O3'", "OP1"),
                   ("O3'", "OP2"), ("O3'", "O1P"), ("O3'", "O2P"),
                   ("O3'", "O5'")},
}

#: The two polymer links, as (atom of one residue, atom of the next, the
#: window a bond of that kind occupies). A link is established from
#: geometry and not from a residue-number difference over backbone names.
#: A number difference would exclude a genuine water-to-water contact,
#: because two adjacent waters are both named `O`, and would miss a
#: peptide bond across an insertion code, whose number difference is zero.
#: A phosphodiester bond is longer than a peptide bond, so the two windows
#: differ.
LINK_GEOMETRY = ((("C",), ("N",), (1.1, 1.6)),
                 (("O3'",), ("P",), (1.1, 1.8)))

#: An atom whose own symmetry image lies within this of itself is on or
#: near a special position, and so is its residue. The exclusion of such
#: residues is an INFERENCE about the residual extras and has not been
#: measured against the cohort. The count it removes is printed with every
#: result.
SPECIAL_POSITION_A = BAR_A

#: The caller's standards key that turns the independent arm on. It is off
#: by default because of its measured cost: `molprobity.clashscore` shells
#: out to `reduce` for every model. On one 1,058 heavy-atom entry the arm
#: takes 1.8 s, and the cost is per model and scales with it. With the arm
#: on, `bench/recount_cohort_rates.py`, which calls the whole battery once
#: per model, does not finish within ten minutes.
#:
#: When the arm is off, the local arm's own finding states that
#: MolProbity's clashscore was not measured and names the flag that
#: measures it.
#:
#: Being off is not an UNCHECKED finding of its own, because of how the
#: report is built. `report.verdict` collects the name of every check that
#: emitted any UNCHECKED finding and prints it under
#: THESE CHECKS DID NOT RUN, at check granularity rather than per arm. An
#: arm-level UNCHECKED would therefore make this check read as not having
#: run, and the run as INCOMPLETE, whenever the arm was not asked for.
#: UNCHECKED is kept for the arm that was asked for and could not run.
RUN_CLASHSCORE = "close_contacts.run_clashscore"

#: The names of the buckets every candidate pair lands in, exactly one
#: each. A pair in two buckets or in none is a defect, and the identity
#: below is what catches it.
BUCKETS = ("reported", "hydrogen", "self_atom", "intra_residue",
           "polymer_link", "different_altloc", "declared_in_struct_conn",
           "own_symmetry_image", "special_position", "at_or_above_bar")


class SubsetConstraintBroken(ValueError):
    """The distance form is not a subset of the overlap form."""


def assert_distance_form_is_a_subset() -> dict:
    """At the bar, the closest pair of atoms must still be a clash.

    The two arms report one quantity only if a pair at the distance bar
    also exceeds MolProbity's overlap floor for every element pair this
    package knows a radius for:

        2 * min(radius) - BAR_A >= CLASH_FLOOR

    Measured over `refine.contacts.VDW`, 18 elements and a 1.70 default:
    the smallest radius is ZN at 1.39, giving 0.58 A of overlap at the bar
    against a floor of 0.40, so the constraint holds with 0.18 A to
    spare. A radius below 1.30 fails it, and `SubsetConstraintBroken` is
    raised so that the subset claim is restated.
    """
    el, rmin = min(VDW.items(), key=lambda kv: kv[1])
    overlap = 2 * rmin - BAR_A
    if overlap < CLASH_FLOOR:
        raise SubsetConstraintBroken(
            f"the smallest radius in refine.contacts.VDW is {el} at "
            f"{rmin} A, so two such atoms at the {BAR_A} A bar overlap by "
            f"{overlap:.2f} A, which is under the {CLASH_FLOOR} A clash "
            f"floor. The distance form is then no longer a subset of the "
            f"overlap form and the two arms report different things.")
    return {"smallest_radius_element": el, "smallest_radius_A": rmin,
            "overlap_at_the_bar_A": round(overlap, 3),
            "clash_floor_A": CLASH_FLOOR,
            "margin_A": round(overlap - CLASH_FLOOR, 3)}


#: One definition, imported rather than copied. See `geometry.measure`.
_altloc = _measure.altloc_of


def assert_buckets_account_for_every_candidate(counts: dict,
                                               n_examined: int) -> None:
    """Every candidate pair lands in exactly one bucket, or nothing is said.

    A pair in two buckets or in none is a defect in the scan rather than a
    property of the model. The identity is separate from the scan so that
    a control can drive it with a doctored count and require it to raise.
    """
    total = sum(counts.get(k, 0) for k in BUCKETS)
    unknown = sorted(set(counts) - set(BUCKETS))
    if unknown:
        raise ValueError(
            f"the scan counted candidates under {unknown}, which is not "
            f"one of the declared buckets, so the identity cannot close "
            f"and nothing is reported from it.")
    if total != n_examined:
        raise ValueError(
            f"the exclusion buckets do not account for every candidate: "
            f"{n_examined} examined against {total} bucketed ({counts}). "
            f"A pair in two buckets or in none is a defect in this scan, "
            f"so nothing is reported from it.")


def _rkey(chain_name: str, res) -> tuple:
    """A residue's identity, insertion code included.

    Without the insertion code, residue 100 and residue 100A share a key
    and a pair between them reads as an atom against itself.
    """
    return (chain_name, res.seqid.num, (res.seqid.icode or "").strip())


def polymer_links(model) -> dict:
    """Residue pairs joined by a polymer bond, with the link that joins them.

    Keyed in both orders. The value is the pair of link-atom names in the
    order the bond runs, with a flag for that order, so the caller can
    tell which of the two residues is the earlier one and therefore which
    1-3 pairs the bond explains.
    """
    out: dict = {}
    for chain in model:
        rs = list(chain)
        for i in range(len(rs) - 1):
            r1, r2 = rs[i], rs[i + 1]
            for names1, names2, (lo, hi) in LINK_GEOMETRY:
                a = next((x for x in r1 if x.name.strip() in names1), None)
                b = next((y for y in r2 if y.name.strip() in names2), None)
                if a is None or b is None:
                    continue
                if lo <= a.pos.dist(b.pos) <= hi:
                    k1, k2 = _rkey(chain.name, r1), _rkey(chain.name, r2)
                    link = (names1[0], names2[0])
                    out[(k1, k2)] = (link, True)
                    out[(k2, k1)] = (link, False)
    return out


def link_explains(linked: dict, k1: tuple, k2: tuple,
                  name1: str, name2: str) -> bool:
    """Is this atom pair the polymer bond itself or a 1-3 pair across it."""
    got = linked.get((k1, k2))
    if got is None:
        return False
    link, forward = got
    pairs = LINK_EXPLAINED_PAIRS.get(link, set())
    first, second = (name1, name2) if forward else (name2, name1)
    return (first, second) in pairs


def declared_links(ctx: Context) -> tuple:
    """Atom pairs the depositor declares as bonded, and where they came from.

    `_struct_conn` on an mmCIF input, and gemmi's parsed LINK and SSBOND
    records on a PDB one. A deposition that omits a disulfide or a metal
    coordination has its own bond reported as a contact, so the count of
    pairs an undeclared link would have excluded is reported separately and
    the result is bounded both ways.
    """
    out, source = set(), "none"
    if ctx.cif is not None:
        # The first tag of a gemmi `find` cannot be optional, and
        # `_struct_conn.id` is mandatory in the dictionary, so it anchors
        # the table and everything after it is optional.
        cols = ["id", "?conn_type_id",
                "?ptnr1_auth_asym_id", "?ptnr1_auth_seq_id",
                "?ptnr1_label_asym_id", "?ptnr1_label_seq_id",
                "?ptnr1_label_atom_id",
                "?ptnr2_auth_asym_id", "?ptnr2_auth_seq_id",
                "?ptnr2_label_asym_id", "?ptnr2_label_seq_id",
                "?ptnr2_label_atom_id"]
        rows = ctx.cif.table("_struct_conn", cols)
        for r in rows:
            # Auth identifiers first, because a gemmi chain is named by
            # its auth asym id and a residue by its auth seq id, so those
            # are what the scan's own keys carry. The label columns are
            # the fallback for a file that declares the link only in
            # label space.
            a = (r["?ptnr1_auth_asym_id"] or r["?ptnr1_label_asym_id"],
                 r["?ptnr1_auth_seq_id"] or r["?ptnr1_label_seq_id"],
                 (r["?ptnr1_label_atom_id"] or "").strip())
            b = (r["?ptnr2_auth_asym_id"] or r["?ptnr2_label_asym_id"],
                 r["?ptnr2_auth_seq_id"] or r["?ptnr2_label_seq_id"],
                 (r["?ptnr2_label_atom_id"] or "").strip())
            if not (a[0] and a[1] and a[2] and b[0] and b[1] and b[2]):
                continue
            out.add((a, b))
            out.add((b, a))
        # A lookup that returns nothing is an error, not a skip. gemmi's
        # `find` returns an empty table when a required column is absent,
        # and a row lacking an identifier is passed over above. A file
        # that names `_struct_conn` and yields no usable row therefore
        # means the exclusion was not applied, and an unapplied exclusion
        # reports a declared bond as a contact.
        named = "_struct_conn." in (ctx.raw_model or "")
        if named and not out:
            raise ValueError(
                "this model names `_struct_conn` and no row of it could "
                "be read, so the declared disulfides, metal coordination "
                "and covalent links were NOT excluded from the contact "
                "scan and every one of them would be reported as a "
                "contact. Nothing is reported from this scan.")
        if out:
            return out, "_struct_conn"
    conns = list(getattr(ctx.st, "connections", []) or [])
    if conns:
        source = "LINK and SSBOND records"
        for c in conns:
            for p, q in ((c.partner1, c.partner2), (c.partner2, c.partner1)):
                out.add(((p.chain_name, str(p.res_id.seqid.num),
                          p.atom_name.strip()),
                         (q.chain_name, str(q.res_id.seqid.num),
                          q.atom_name.strip())))
    return out, source


def _conn_key(chain_name: str, res, atom) -> tuple:
    return (chain_name, str(res.seqid.num), atom.name.strip())


def scan_close_contacts(ctx: Context) -> dict:
    """Pairs of non-bonded heavy atoms under the archive's own 2.2 A trigger.

    Raises `symmetry.SymmetryNotSetUp` rather than scanning without
    symmetry: a scan that cannot see the symmetry copies misses every pair
    across a crystal contact and returns zero, an empty answer that cannot
    be told from a clean one.
    """
    st = ctx.st
    model = st[0]
    constraint = assert_distance_form_is_a_subset()
    ns = symmetry.neighbor_search(st, BAR_A + 0.5)
    linked = polymer_links(model)
    declared, declared_source = declared_links(ctx)

    counts = {k: 0 for k in BUCKETS}
    n_examined = 0
    n_heavy = 0
    candidates = []            # (bucket-deciding data) for a second pass
    on_special = set()         # residues with an atom on its own image

    for chain in model:
        for res in chain:
            for atom in res:
                if atom.element.name.upper() in ("H", "D"):
                    continue
                n_heavy += 1
                for mark in ns.find_atoms(atom.pos, "\0", radius=BAR_A):
                    n_examined += 1
                    cra = mark.to_cra(model)
                    other = cra.atom
                    if other.element.name.upper() in ("H", "D"):
                        counts["hydrogen"] += 1
                        continue
                    same_chain = cra.chain.name == chain.name
                    k1 = _rkey(chain.name, res)
                    k2 = _rkey(cra.chain.name, cra.residue)
                    same_res = same_chain and k1 == k2 and mark.image_idx == 0
                    if same_res:
                        if other.name == atom.name \
                                and _altloc(other) == _altloc(atom):
                            counts["self_atom"] += 1
                        else:
                            counts["intra_residue"] += 1
                        continue
                    nm1 = atom.name.strip()
                    nm2 = other.name.strip()
                    if (same_chain and mark.image_idx == 0
                            and link_explains(linked, k1, k2, nm1, nm2)):
                        counts["polymer_link"] += 1
                        continue
                    a1, a2 = _altloc(atom), _altloc(other)
                    if a1 and a2 and a1 != a2:
                        counts["different_altloc"] += 1
                        continue
                    if (_conn_key(chain.name, res, atom),
                            _conn_key(cra.chain.name, cra.residue, other)) \
                            in declared:
                        counts["declared_in_struct_conn"] += 1
                        continue
                    d = st.cell.find_nearest_pbc_image(
                        atom.pos, other.pos, mark.image_idx).dist()
                    # Zero separation is the severest contact, not the
                    # absence of one, so only `d >= BAR_A` is excluded
                    # here. Two distinct atoms at identical coordinates,
                    # a duplicated atom, are reported as a pair, and an
                    # atom against its own symmetry image reaches the
                    # `end1 == end2` test below. The self-pair proper is
                    # taken by the `same_res` identity above.
                    if d >= BAR_A:
                        counts["at_or_above_bar"] += 1
                        continue
                    end1 = (chain.name, res.seqid.num,
                            (res.seqid.icode or "").strip(), nm1, a1)
                    end2 = (cra.chain.name, cra.residue.seqid.num,
                            (cra.residue.seqid.icode or "").strip(), nm2, a2)
                    if end1 == end2:
                        # An atom against its own symmetry image is not a
                        # pair of atoms. It is what an atom on or near a
                        # special position necessarily does.
                        counts["own_symmetry_image"] += 1
                        on_special.add(k1)
                        continue
                    candidates.append((end1, end2, round(d, 3),
                                       int(mark.image_idx) != 0, k1, k2))

    # A second pass, because a residue is known to sit on a special
    # position only once its own image has been seen. A group on a special
    # position overlaps its own image by construction, and every atom of
    # the group with it.
    pairs: dict = {}
    for end1, end2, d, is_sym, k1, k2 in candidates:
        if k1 in on_special or k2 in on_special:
            counts["special_position"] += 1
            continue
        counts["reported"] += 1
        key = (tuple(sorted([end1, end2])), is_sym)
        if key not in pairs or d < pairs[key]:
            pairs[key] = d

    assert_buckets_account_for_every_candidate(counts, n_examined)
    return {"bar_A": BAR_A, "pairs": pairs, "n_pairs": len(pairs),
            "counts": counts, "n_examined": n_examined,
            "heavy_atoms_examined": n_heavy,
            "worst_A": min(pairs.values()) if pairs else None,
            "n_symmetry_pairs": sum(1 for (_k, s) in pairs if s),
            "declared_link_source": declared_source,
            "declared_link_rows": len(declared) // 2,
            "subset_constraint": constraint}


def _clashscore(ctx: Context, timeout: int) -> dict:
    """MolProbity's clashscore on this model, or why nothing was measured."""
    from ..validate import molprobity as mp
    t0 = time.time()
    try:
        got = mp.clashscore(ctx.model_path, timeout=timeout)
    except mp.MolprobityUnavailable as e:
        return {"state": "UNAVAILABLE", "why": str(e)}
    except mp.MolprobityFailed as e:
        # An unparseable result is an error and not an empty result.
        # Without the CCP4 environment `molprobity.clashscore`, which
        # shells out to `reduce`, raises KeyError 'CCP4' after printing
        # its banner, so output with no number in it is returned as
        # FAILED and is not read as a clean model.
        return {"state": "FAILED", "why": str(e)}
    except Exception as e:                                   # noqa: BLE001
        return {"state": "FAILED", "why": f"{type(e).__name__}: {e}"}
    return {"state": "MEASURED", "clashscore": got["clashscore"],
            "contact_lines_printed": got["contact_lines_printed"],
            "entered": got["entered"], "seconds": round(time.time() - t0, 1)}


@check("geometry.close_contacts")
def close_contacts(ctx: Context) -> list[Finding]:
    """How many pairs of atoms sit closer than the archive's own trigger.

    A finding says: this model contains N pairs of non-bonded heavy atoms
    closer than 2.2 Angstrom, the distance at which the wwPDB validation
    report records a too-close contact, so the archive's curation will
    list them. Not assessed: acceptability, whether the clashscore is too
    high, and depositability.

    Findings are INFO or UNCHECKED only, at any bar. The module docstring
    gives the measurement behind that.

    ON NOTHING, the answer depends on which input is empty.

    SILENT does not apply to the local arm. A scan that ran and found no
    pair reports that it found none, with the heavy-atom count it
    examined, because the count distinguishes a scan that found nothing
    from one that did not run. Most released entries carry no annotated
    contact, so this is the common case.

    NOT A PASS, as UNCHECKED, when the model could not be read, when it
    declares no unit cell or no space group, or when its cell cannot
    produce the symmetry images of its space group. A scan without
    symmetry misses every crystal-contact pair and returns zero, an empty
    answer that cannot be told from a clean one.

    NOT A PASS, as UNCHECKED, when no heavy atom was examined, and
    separately for the independent arm when it was asked for and CCP4 is
    unreachable. The local arm's lower bound does not become a verdict
    when that arm does not run. Both states are reported side by side
    with their own counts.
    """
    if ctx.st is None:
        return [Finding(
            "geometry.close_contacts", UNCHECKED,
            "did not run: the coordinate model could not be read",
            measured=False,
            evidence="No conclusion about contacts follows from the "
                     "absence of a finding here.",
            fix="See the format checks for why the model did not parse.",
            where=ctx.model_path)]

    out: list[Finding] = []

    # ---- Arm 1, the instrument the archive itself runs ------------------
    # Opt in, because of its cost. See RUN_CLASHSCORE.
    run_arm1 = bool(ctx.standards.get(RUN_CLASHSCORE, False))
    timeout = int(ctx.standards.get("close_contacts.clashscore_timeout",
                                    900))
    arm1_note = ""
    if not run_arm1:
        # Not a finding of its own: `report.verdict` names a check as not
        # having run when any of its findings is UNCHECKED, so an
        # arm-level UNCHECKED here would make this check read "did not
        # run", and the run INCOMPLETE, whenever the arm was not asked
        # for. The local arm's finding carries the statement instead, so
        # that the local result is not read as independent confirmation.
        arm1_note = (
            " MolProbity's clashscore was NOT measured: this run did not "
            "ask for it, and nothing here is a verdict from the "
            "instrument the archive's own validation pipeline uses. Run "
            "`depverdict ... --clashscore` for that; it needs CCP4 and adds "
            "seconds to minutes per model. The criteria below are ones "
            "this package also uses to decide its own coordinate "
            "operations, so a clean result from them is a consistency "
            "statement about those criteria rather than independent "
            "confirmation.")
    else:
        cs = _clashscore(ctx, timeout)
        if cs["state"] == "MEASURED":
            out.append(Finding(
                "geometry.close_contacts", INFO,
                f"MolProbity clashscore {cs['clashscore']:.2f} "
                f"(clashes per 1000 atoms)",
                measured=True,
                basis="molprobity.clashscore, the program the archive's "
                      "own validation pipeline runs",
                evidence=f"measured in {cs['seconds']} s, CCP4 entered "
                         f"{cs['entered']}, "
                         f"{cs['contact_lines_printed']} contact line(s) "
                         f"printed. This instrument had no part in "
                         f"selecting any coordinate operation this "
                         f"package performs, which is why it is reported "
                         f"beside the local arm rather than instead of "
                         f"it. The archive publishes a percentile against "
                         f"structures of similar resolution and this is "
                         f"the raw value; no bar of this package's is "
                         f"applied to it.",
                fix="Compare it against the percentile in the validation "
                    "report for a structure of this resolution. A rise "
                    "after a coordinate edit is the signal that matters: "
                    "measure it before and after any refitting.",
                where=ctx.model_path))
        else:
            out.append(Finding(
                "geometry.close_contacts", UNCHECKED,
                "MolProbity's clashscore was not measured: "
                + ("the programs are not reachable here"
                   if cs["state"] == "UNAVAILABLE" else
                   "the program ran and printed no number this could read"),
                measured=False,
                evidence=cs["why"][:600] + " NOTHING was measured by the "
                         "instrument the archive uses, which is not a "
                         "pass.",
                fix=("MolProbity ships with CCP4. Source CCP4 so that "
                     "molprobity.clashscore can be entered through its "
                     "setup script."
                     if cs["state"] == "UNAVAILABLE" else
                     "A program that is present and produces no number is "
                     "a broken toolchain rather than an environment to "
                     "tolerate. KeyError 'CCP4' here means the suite "
                     "environment did not reach the program."),
                where=ctx.model_path))

    # ---- Arm 2, the local reproduction of one archive annotation -------
    if not ctx.st.cell.is_crystal() or not ctx.st.spacegroup_hm:
        out.append(Finding(
            "geometry.close_contacts", UNCHECKED,
            "the local contact scan did not run: the model declares no "
            "unit cell or no space group",
            measured=False,
            evidence="A scan blind to symmetry misses every pair across a "
                     "crystal contact and then returns zero, which is the "
                     "one empty answer that reads exactly like a clean "
                     "one. Nothing was scanned." + arm1_note,
            fix="Supply a model carrying CRYST1 or `_cell` and "
                "`_symmetry`, which any refinement program writes.",
            where=ctx.model_path))
        return out
    try:
        rec = scan_close_contacts(ctx)
    except symmetry.SymmetryNotSetUp as e:
        return out + [Finding(
            "geometry.close_contacts", UNCHECKED,
            "the local contact scan did not run: this structure's cell "
            "cannot produce the symmetry images its space group has",
            measured=False, evidence=str(e)[:500],
            fix="Call setup_cell_images() on a structure built or edited "
                "in memory. A structure read from a file carries them.",
            where=ctx.model_path)]
    if not rec["heavy_atoms_examined"]:
        return out + [Finding(
            "geometry.close_contacts", UNCHECKED,
            "the local contact scan examined no heavy atom",
            measured=False,
            evidence="Nothing was compared, so nothing was established.",
            fix="Check that the model carries atoms.",
            where=ctx.model_path)]

    c = rec["counts"]
    bounded = (f"{rec['heavy_atoms_examined']} heavy atom(s) examined; "
               f"excluded as bonded or not a pair: "
               f"{c['intra_residue']} intra-residue, "
               f"{c['polymer_link']} across a polymer link, "
               f"{c['different_altloc']} between different alternate "
               f"conformers, {c['declared_in_struct_conn']} declared in "
               f"{rec['declared_link_source']}, "
               f"{c['own_symmetry_image']} an atom against its own "
               f"symmetry image, {c['special_position']} in a residue on "
               f"or near a special position")
    if rec["n_pairs"]:
        shown = sorted(rec["pairs"].items(), key=lambda kv: kv[1])[:6]
        out.append(Finding(
            "geometry.close_contacts", INFO,
            f"{rec['n_pairs']} pair(s) of non-bonded heavy atoms sit "
            f"closer than {BAR_A} A, the distance the validation report "
            f"records a too-close contact at",
            measured=True,
            basis=f"symmetry-aware distance under {BAR_A} A, the "
                  f"archive's own annotation trigger",
            evidence="; ".join(
                f"{e1[0]}/{e1[1]}{e1[2]} {e1[3]} to "
                f"{e2[0]}/{e2[1]}{e2[2]} {e2[3]} at {d} A"
                + (" (symmetry)" if sym else "")
                for ((e1, e2), sym), d in shown)
            + (f"; and {rec['n_pairs'] - len(shown)} more"
               if rec["n_pairs"] > len(shown) else "")
            + arm1_note
            + f" {rec['n_symmetry_pairs']} of them involve a symmetry "
              f"image. {bounded}. This is a LOWER BOUND: hydrogens are "
              f"not placed and intra-residue pairs are excluded "
              f"wholesale. A large minority of released entries carry an "
              f"annotated contact at this distance, so a contact here is "
              f"ordinary rather than a defect, and the archive annotates "
              f"and releases them.",
            fix="Nothing is required. The archive will list these in the "
                "report it returns, so knowing which they are before "
                "submission saves reading it twice. Where one is not "
                "deliberate, it is fixed in refinement rather than by "
                "editing the file.",
            where=ctx.model_path))
    else:
        out.append(Finding(
            "geometry.close_contacts", INFO,
            f"no pair of non-bonded heavy atoms sits closer than "
            f"{BAR_A} A",
            measured=True,
            basis=f"symmetry-aware distance under {BAR_A} A, the "
                  f"archive's own annotation trigger",
            evidence=f"{bounded}. Silence here is a measurement: the "
                     f"atom count is what distinguishes it from a scan "
                     f"that never looked." + arm1_note,
            where=ctx.model_path))
    if c["declared_in_struct_conn"] == 0 and rec["declared_link_rows"] == 0:
        out.append(Finding(
            "geometry.close_contacts", INFO,
            "the model declares no covalent, disulfide or metal link, so "
            "any such bond it contains is counted above as a contact",
            measured=True,
            evidence=f"no row was read from `_struct_conn` or from LINK "
                     f"and SSBOND records, so {rec['n_pairs']} reported "
                     f"pair(s) are an upper bound on the pairs that are "
                     f"not bonds.",
            fix="Declare disulfides, metal coordination and covalent "
                "links in `_struct_conn`. OneDep derives them itself, and "
                "declaring them makes this count exact.",
            where=ctx.model_path))
    return out
