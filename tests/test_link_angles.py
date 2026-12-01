# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Controls for the restraints that span a peptide bond.

Under test: `depverdict.geometry.link` reads the CCP4 monomer library's
`_chem_link_angle` rows, decides which link id governs a pair of residues,
and resolves a three-atom angle to the two residues its atoms belong to. A
per-monomer restraint set defines no angle whose atoms come from two
residues, so the angle route consults the link table for such an angle and
reports the link, its target and its standard deviation.

Every control is paired. The proline variant must be selected for a proline
and the standard link for a non-proline, and the two must give different
numbers, so that the distinction is tested. A bonded pair must acquire a
link angle and a chain break must not.

The precondition arm needs no restraint library: it is a distance and an
adjacency, and it is checked on structures built here. The link-table arm
needs the library, and where the library is absent those controls report
NOT RUN rather than passing, so that a control that did not run is
distinguishable from one that passed. An absent library is also asserted to
raise `LibraryUnavailable` rather than to produce a verdict, by emptying the
module's own search roots: an environment variable cannot hide an installed
copy, since the roots are absolute paths in the module.

Run: ./.venv/bin/python -I -m pytest -q tests/test_link_angles.py
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suites run both under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path, so the
# directory is added here to make the sibling module importable.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import case_fixtures                                        # noqa: E402
import glob
import math
import pathlib

import gemmi
import pytest

from depverdict.geometry import library, link

ROOT = pathlib.Path(__file__).resolve().parent.parent
COHORT = sorted(
    p for p in glob.glob(str(ROOT / "bench" / "cohort_files" / "*.cif"))
    if "-sf" not in p)
CASE = pathlib.Path(
    case_fixtures.path("full_round5_model"))
#: The residues and the values measured on that structure, from the
#: local fixture map. None where the map does not hold them, and then
#: the arms below report that they could not run.
E = case_fixtures.expected("link_angles")


def _library_or_skip():
    try:
        return library.chosen()
    except library.LibraryUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: no CCP4 monomer library on this "
                    f"machine, so no link table can be read and nothing "
                    f"about the library's rows is established here. {exc}")


# --------------------------------------------------------------------------
# The precondition. No restraint library needed: a distance and an adjacency.
# --------------------------------------------------------------------------

def _two_residues(c_to_n_distance: float, seqid_1=10, seqid_2=11,
                  name_1="ALA", name_2="ALA"):
    """A chain of two residues whose C-N separation is set by the caller.

    Built here rather than loaded, so the precondition arm runs on a machine
    with neither CCP4 nor any structure on disk. Only the four backbone
    atoms the peptide link names are placed; the geometry is not meant to be
    a real residue and nothing here measures an angle.
    """
    st = gemmi.Structure()
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for name, seqid, origin in ((name_1, seqid_1, 0.0),
                                (name_2, seqid_2, 10.0)):
        r = gemmi.Residue()
        r.name = name
        r.seqid = gemmi.SeqId(seqid, " ")
        for atom_name, (dx, dy, dz) in (("N", (0.0, 0.0, 0.0)),
                                        ("CA", (1.4, 0.4, 0.0)),
                                        ("C", (2.4, -0.6, 0.3)),
                                        ("O", (2.2, -1.8, 0.3))):
            a = gemmi.Atom()
            a.name = atom_name
            a.element = gemmi.Element("N" if atom_name == "N"
                                      else "O" if atom_name == "O" else "C")
            a.pos = gemmi.Position(origin + dx, dy, dz)
            a.occ, a.b_iso = 1.0, 20.0
            r.add_atom(a)
        chain.add_residue(r)
    model.add_chain(chain)
    st.add_model(model)
    ch = st[0]["A"]
    # Put residue 2's N at exactly the requested separation from residue 1's C.
    c = ch[0].find_atom("C", "*").pos
    n = ch[1].find_atom("N", "*")
    n.pos = gemmi.Position(c.x + c_to_n_distance, c.y, c.z)
    return st, ch


def test_a_bonded_pair_passes_the_precondition():
    _st, ch = _two_residues(1.33)
    ev = link.bond_evidence(ch, 0, 1)
    assert ev["linked"] is True, ev["why"]
    assert ev["C_N_distance_A"] == pytest.approx(1.33, abs=1e-3)


def test_a_chain_break_does_not_acquire_a_link_angle():
    """Negative control: two residues side by side are not two bonded.

    3.0 A is the narrowest unambiguous break measured in the 200-structure
    cohort, so this is the hardest break to refuse rather than an easy one
    at 20 A.
    """
    _st, ch = _two_residues(3.0043)
    ev = link.bond_evidence(ch, 0, 1)
    assert ev["linked"] is False
    assert "3.004" in ev["why"] and str(link.C_N_BONDED_MAX) in ev["why"]
    # No angle is produced: the lookup returns no targets and gives the
    # reason.
    got = link.link_angles(ch, 0, 1)
    assert got["angles"] == []
    assert got["link"] is None
    assert got["declined"] == ev["why"]


def test_the_break_threshold_can_fail_and_is_not_a_formality():
    """The accept/decline boundary is where the module says it is."""
    _st, ch = _two_residues(link.C_N_BONDED_MAX - 0.01)
    assert link.bond_evidence(ch, 0, 1)["linked"] is True
    _st, ch = _two_residues(link.C_N_BONDED_MAX + 0.01)
    assert link.bond_evidence(ch, 0, 1)["linked"] is False


def test_an_impossibly_short_separation_is_refused_too():
    _st, ch = _two_residues(0.5)
    ev = link.bond_evidence(ch, 0, 1)
    assert ev["linked"] is False
    assert "under" in ev["why"]


def test_consecutive_numbering_is_not_the_test():
    """A bonded pair whose numbers skip is still bonded.

    219 of the 522 numbering-gapped pairs in the cohort sit at a peptide-bond
    distance. Gating on the numbering would refuse all of them, so the
    numbering is recorded and the distance decides. This control fails if
    the verdict is gated on the seqid.
    """
    _st, ch = _two_residues(1.33, seqid_1=211, seqid_2=218)
    ev = link.bond_evidence(ch, 0, 1)
    assert ev["linked"] is True, ev["why"]
    assert ev["seqid_delta"] == 7


def test_non_adjacent_residues_are_refused_whatever_the_distance():
    st, ch = _two_residues(1.33)
    # The same pair given in reverse order is not adjacent in the chain's
    # own ordering.
    assert link.bond_evidence(ch, 0, 1)["linked"] is True
    ev = link.bond_evidence(ch, 1, 0)
    assert ev["linked"] is False
    assert "not adjacent" in ev["why"]


def test_a_missing_backbone_atom_is_not_an_absent_bond():
    st, ch = _two_residues(1.33)
    for i, a in enumerate(ch[1]):
        if a.name == "N":
            del ch[1][i]
            break
    ev = link.bond_evidence(ch, 0, 1)
    assert ev["linked"] is False
    assert "not modelled" in ev["why"]
    assert "unmeasurable bond is not an absent one" in ev["why"]


# --------------------------------------------------------------------------
# The link table. These need the restraint library.
# --------------------------------------------------------------------------

def test_the_library_defines_the_peptide_link_angles():
    """The rows the `link` module's docstring quotes are the rows on disk."""
    _library_or_skip()
    rows = {(r["atom_1"], r["atom_2"], r["atom_3"]): r
            for r in link.angle_rows("TRANS")}
    assert rows[("CA", "C", "N")]["value_angle"] == pytest.approx(115.917)
    assert rows[("C", "N", "CA")]["value_angle"] == pytest.approx(122.095)
    assert rows[("C", "N", "CA")]["value_angle_esd"] == pytest.approx(1.76)
    prows = {(r["atom_1"], r["atom_2"], r["atom_3"]): r
             for r in link.angle_rows("PTRANS")}
    assert prows[("CA", "C", "N")]["value_angle"] == pytest.approx(118.415)
    # PTRANS writes the same angle reversed. A lookup keyed on the ordered
    # triple finds TRANS's C-N-CA and misses this one.
    assert ("CA", "N", "C") in prows
    assert prows[("CA", "N", "C")]["value_angle"] == pytest.approx(120.469)
    assert ("C", "N", "CA") not in prows


def test_the_proline_variant_is_used_for_a_proline():
    """The proline control.

    The distinction is tested only if the two links give different numbers,
    so the difference is asserted as well as the selection.
    """
    _library_or_skip()
    to_pro = link.candidate_links("LYS", "PRO")
    to_asn = link.candidate_links("PRO", "ASN")
    assert set(to_pro["selected"]) == {"PTRANS", "PCIS"}
    assert set(to_asn["selected"]) == {"TRANS", "CIS"}
    # The two links disagree, so the selection changes the target.
    pro = {(r["atom_1"], r["atom_2"], r["atom_3"]): r["value_angle"]
           for r in link.angle_rows("PTRANS")}
    std = {(r["atom_1"], r["atom_2"], r["atom_3"]): r["value_angle"]
           for r in link.angle_rows("TRANS")}
    assert pro[("CA", "C", "N")] != std[("CA", "C", "N")]
    assert abs(pro[("CA", "C", "N")] - std[("CA", "C", "N")]) > 2.0
    assert pro[("CA", "N", "C")] != std[("C", "N", "CA")]


def test_the_residue_that_donates_C_does_not_select_the_link():
    """A proline donating its C takes the standard link, not the proline one.

    The link is selected on the group of the residue that donates N, so a
    flagged angle at a proline is governed by the proline link only when the
    next residue is a proline.
    """
    _library_or_skip()
    assert set(link.candidate_links("PRO", "PRO")["selected"]) == {"PTRANS",
                                                                  "PCIS"}
    assert set(link.candidate_links("PRO", "GLY")["selected"]) == {"TRANS",
                                                                   "CIS"}


def test_the_three_methods_are_recorded_for_every_link_consulted():
    _library_or_skip()
    c = link.candidate_links("LYS", "PRO")
    assert c["matcher_usable"] is True, (
        "gemmi's test_link answers False for a component the MonLib never "
        "loaded, so its answer is only usable once both are loaded")
    by_id = {r["link_id"]: r for r in c["rows"]}
    # Method 2 accepts both, because a proline is a peptide residue.
    assert by_id["TRANS"]["method_2_gemmi_test_link"] is True
    assert by_id["PTRANS"]["method_2_gemmi_test_link"] is True
    # Method 1's specificity is what separates them.
    assert by_id["PTRANS"]["method_1_exact_sides"] > \
        by_id["TRANS"]["method_1_exact_sides"]
    # Method 3 refuses the standard link outright for a proline nitrogen.
    assert by_id["TRANS"]["method_3_mod_declares_N_as"] == "NH1"
    assert by_id["PTRANS"]["method_3_mod_declares_N_as"] == "NH0"
    assert by_id["TRANS"]["method_3_component_puts_on_N"] == 0
    assert by_id["TRANS"]["method_3_agrees"] is False
    assert by_id["PTRANS"]["method_3_agrees"] is True


def test_method_three_is_a_real_check_and_not_a_tautology():
    """Negative control on the nitrogen check.

    It must return the opposite verdict for a residue whose nitrogen carries
    a hydrogen, so that the check is shown to depend on its input.
    """
    _library_or_skip()
    assert link.nitrogen_substitution("PRO")["hydrogens_on_N_once_linked"] == 0
    assert link.nitrogen_substitution("ASN")["hydrogens_on_N_once_linked"] == 1
    to_asn = {r["link_id"]: r
              for r in link.candidate_links("ALA", "ASN")["rows"]}
    assert to_asn["TRANS"]["method_3_agrees"] is True
    assert to_asn["PTRANS"]["method_3_agrees"] is False


def test_only_the_backbone_links_are_candidates():
    """Sixteen links join two peptide sides; six join the backbone.

    `disulf` bonds SG to SG and `pept-LYS` bonds C to NZ. They are peptide
    links and they do not govern C to N, and the filter is the link's own
    `_chem_link_bond` row rather than its name.
    """
    _library_or_skip()
    table = link.peptide_links()
    backbone = {k for k, v in table.items() if v["bonds_C_to_N"]}
    assert backbone == {"TRANS", "CIS", "PTRANS", "PCIS",
                        "NMTRANS", "NMCIS"}
    assert "disulf" in table and table["disulf"]["bonds_C_to_N"] is False
    assert "pept-LYS" in table and table["pept-LYS"]["bonds_C_to_N"] is False
    kept = link.candidate_links("CYS", "CYS")["kept"]
    assert "disulf" not in kept and "Ddisul" not in kept


def test_the_groups_the_table_distinguishes_are_read_from_it():
    """Three, and they are the whole of the distinction the targets turn on."""
    _library_or_skip()
    assert link.peptide_groups() == ["Group.MPeptide", "Group.PPeptide",
                                     "Group.Peptide"]


def test_cis_and_trans_give_the_same_angle_targets_in_this_library():
    """Asserted from the rows of the library in use.

    If a later library makes them differ, this fails, and the omega
    determination then decides the angle targets, which it does not with
    this library.
    """
    _library_or_skip()
    assert link.angle_rows("TRANS") == link.angle_rows("CIS")
    assert link.angle_rows("PTRANS") == link.angle_rows("PCIS")


def test_a_lookup_that_covers_nothing_raises_rather_than_returning_empty():
    """A lookup that returns nothing is an error, not a skip.

    The error names the pair and every link id consulted, so the message
    describes the lookup rather than the model.
    """
    _library_or_skip()
    _st, ch = _two_residues(1.33, name_1="HOH", name_2="ALA")
    with pytest.raises(link.LinkLookupError) as e:
        link.link_angles(ch, 0, 1)
    msg = str(e.value)
    assert "HOH" in msg
    # Either the component is undefined, or no link covers the pair. Both
    # name what was consulted rather than falling through.
    assert ("defines no component" in msg
            or ("Consulted" in msg and "peptide link ids" in msg))
    assert "not a finding" in msg.lower()


def test_an_unknown_component_is_an_error_and_not_a_silent_absence():
    """The unknown code is four characters long.

    This library defines `ZZQ`, `QQQ` and `ZZZ` alike: its 35,642
    components cover nearly the whole three-character space, so a
    three-character code chosen as unused may be defined, and the negative
    control would then be a positive one. `ZZQ` is asserted to be defined
    for that reason.
    """
    _library_or_skip()
    assert "ZZQ" in library.restraints(["ZZQ"]), (
        "the library defines ZZQ, so it is not a negative control")
    with pytest.raises(link.LinkLookupError) as e:
        link.group_of("9ZQ8")
    assert "defines no component" in str(e.value)
    assert "not a finding" in str(e.value)


def test_the_atom_order_is_normalised_so_the_proline_rows_are_found():
    """PTRANS writes C-N-CA backwards and the lookup must still find it."""
    _library_or_skip()
    st = (gemmi.read_structure(str(CASE)) if CASE.exists() and E
          else None)
    if st is None:
        pytest.skip("NOT RUN, not a pass: the case structure or its "
                    "expected values are not on this machine, so the "
                    "reversed-row lookup is not exercised against a "
                    "real proline here.")
    st.setup_entities()
    ch, i = _the_proline(st)
    got = link.resolve_flagged_angle(ch, i, ["C", "N", "CA"])
    pro_framing = [c for c in got["candidates"] if c["link_id"] == "PTRANS"]
    assert len(pro_framing) == 1, [c["link_id"] for c in got["candidates"]]
    # The row the library writes as `2 CA 2 N 1 C`, found from `C-N-CA`.
    assert pro_framing[0]["target_deg"] == pytest.approx(120.469)
    assert pro_framing[0]["esd_deg"] == pytest.approx(1.50)


# --------------------------------------------------------------------------
# The threshold's own evidence, recomputed rather than quoted.
# --------------------------------------------------------------------------

def test_the_threshold_separates_the_two_populations_in_the_cohort():
    """`C_N_BONDED_MAX` is re-measured from the cohort files.

    The measurement is independent of the figures quoted in the module, so
    the constant is compared with the data rather than with its own
    documentation.
    """
    if not COHORT:
        pytest.skip("NOT RUN, not a pass: bench/cohort_files holds no model "
                    "files on this machine, so the threshold's evidence was "
                    "not recomputed and nothing about it is established here.")
    consecutive, gapped = [], []
    read = 0
    for path in COHORT:
        try:
            st = gemmi.read_structure(path)
            st.setup_entities()
        except Exception:                                    # noqa: BLE001
            continue
        read += 1
        for chain in st[0]:
            poly = chain.get_polymer()
            for i in range(len(poly) - 1):
                r1, r2 = poly[i], poly[i + 1]
                c, n = r1.find_atom("C", "*"), r2.find_atom("N", "*")
                if c is None or n is None:
                    continue
                d = c.pos.dist(n.pos)
                (consecutive if r2.seqid.num - r1.seqid.num == 1
                 else gapped).append(d)
    assert read >= 50, f"only {read} cohort files could be read"
    assert consecutive, "no consecutively numbered pairs were measured"
    # No plausible peptide bond is excluded.
    assert max(consecutive) < link.C_N_BONDED_MAX, (
        f"the widest consecutively numbered C-N is {max(consecutive):.4f} A, "
        f"at or past the {link.C_N_BONDED_MAX} A threshold, so the threshold "
        f"would refuse a real peptide bond")
    # No observation sits within 0.05 A of the threshold. The cohort holds
    # an observation at 1.8006 A, so a threshold of 1.8 would classify a
    # real measurement on a margin of 0.0006 A. The 0.05 A bar applies to
    # whatever value the constant takes.
    pooled = sorted(consecutive + gapped)
    nearest = min(abs(d - link.C_N_BONDED_MAX) for d in pooled)
    assert nearest > 0.05, (
        f"the nearest of {len(pooled)} cohort observations sits "
        f"{nearest:.4f} A from the {link.C_N_BONDED_MAX} A threshold, so "
        f"that observation is classified on a margin too small to mean "
        f"anything. Move the threshold into a band where nothing was seen.")
    # The threshold agrees with the models' own numbering, in both
    # directions.
    below = [d for d in pooled if d <= link.C_N_BONDED_MAX]
    above = [d for d in pooled if d > link.C_N_BONDED_MAX]
    assert below and above
    assert not [d for d in consecutive if d > link.C_N_BONDED_MAX], (
        "a consecutively numbered pair sits above the threshold, so a real "
        "peptide bond would be refused")
    # The numbering does not decide: many numbering-gapped pairs are bonded.
    bonded_but_gapped = [d for d in gapped if d <= link.C_N_BONDED_MAX]
    assert len(bonded_but_gapped) > 50, (
        f"only {len(bonded_but_gapped)} numbering-gapped pairs are bonded; "
        f"the claim that gating on the numbering would refuse real bonds "
        f"rests on there being many")


def test_the_quoted_cohort_evidence_matches_the_constant():
    ev = link.the_cohort_evidence()
    assert ev["threshold_A"] == link.C_N_BONDED_MAX
    assert ev["widest_with_consecutive_numbering_A"] < link.C_N_BONDED_MAX
    lo, hi = ev["empty_band_the_threshold_sits_in_A"]
    assert lo < link.C_N_BONDED_MAX < hi, (
        f"the constant is {link.C_N_BONDED_MAX} and the band it claims to "
        f"sit in is [{lo}, {hi}]")
    assert ev["widest_with_consecutive_numbering_A"] == lo


# --------------------------------------------------------------------------
# The real case.
# --------------------------------------------------------------------------

def _case_or_skip():
    _library_or_skip()
    if not CASE.exists() or not E:
        pytest.skip(f"NOT RUN, not a pass: {CASE} or its expected values "
                    f"are not on this machine, so the real link-angle "
                    f"outliers were not resolved here and nothing about "
                    f"them is established.")
    st = gemmi.read_structure(str(CASE))
    st.setup_entities()
    return st


def _the_proline(st):
    """(chain, index) of the flagged proline the map names."""
    p = E["proline"]
    ch = st[0][p["chain"]]
    return ch, next(i for i, r in enumerate(ch) if r.seqid.num == p["seqid"])


#: chain, flagged seqid, the value the wwPDB report states, the atoms it
#: resolves to, and the library's target and sigma, one row per outlier.
CASE_SITES = [tuple(row) for row in E["sites"]] if E else []


@pytest.mark.parametrize("chain_name,seqid,obs,atoms,link_id,target,esd",
                         CASE_SITES)
def test_the_real_outliers_resolve_to_a_library_target(
        chain_name, seqid, obs, atoms, link_id, target, esd):
    st = _case_or_skip()
    ch = st[0][chain_name]
    i = next(i for i, r in enumerate(ch) if r.seqid.num == seqid)
    got = link.resolve_flagged_angle(ch, i, ["C", "N", "CA"], observed=obs)
    sel = got["selected"]
    assert sel is not None, got["why_not_selected"]
    assert "-".join(sel["atoms"]) == atoms
    assert sel["link_id"] == link_id
    assert sel["target_deg"] == pytest.approx(target)
    assert sel["esd_deg"] == pytest.approx(esd)
    assert sel["measured_deg"] == pytest.approx(
        obs, abs=link.OBSERVED_MATCH_DEG)


def test_the_duplicate_report_ordering_selects_nothing():
    """The report writes each link outlier twice, and only one is the angle.

    `CA-C-N` carries the same obs as `C-N-CA` at the same residue, and no
    candidate under that ordering measures it. The route must say so rather
    than pick the nearest.
    """
    st = _case_or_skip()
    ch, i = _the_proline(st)
    got = link.resolve_flagged_angle(ch, i, ["CA", "C", "N"],
                                     observed=E["proline"]["observed"])
    assert got["selected"] is None
    assert "0 of 2" in got["why_not_selected"]


def test_the_names_alone_do_not_identify_the_angle():
    """Without the observed value, both framings stand and none is picked."""
    st = _case_or_skip()
    ch, i = _the_proline(st)
    got = link.resolve_flagged_angle(ch, i, ["C", "N", "CA"])
    assert len(got["candidates"]) == 2
    assert got["selected"] is None
    assert "do not identify the angle" in got["why_not_selected"]


def test_a_real_chain_break_declines_in_the_real_structure():
    """Negative control on real coordinates.

    Both chains of this structure are continuous, so the break is made here
    by removing the eight residues after the proline from its chain in
    memory. Nothing is written.
    """
    st = _case_or_skip()
    p = E["proline"]
    ch = st[0][p["chain"]]
    for i in reversed([i for i, r in enumerate(ch)
                       if p["seqid"] + 1 <= r.seqid.num <= p["seqid"] + 8]):
        del ch[i]
    i = next(i for i, r in enumerate(ch) if r.seqid.num == p["seqid"])
    ev = link.bond_evidence(ch, i, i + 1)
    assert ev["linked"] is False
    assert ev["C_N_distance_A"] > 10
    assert "chain break" in ev["why"]
    got = link.link_angles(ch, i, i + 1)
    assert got["angles"] == [] and got["link"] is None
    # No candidate crosses the break. The framing toward the preceding
    # residue is a real peptide bond and must survive; the framing toward
    # the residue after the removed span is the break and must not appear.
    # The lookup is not expected to raise here, because one of the two
    # framings is still a genuine bond.
    res = link.resolve_flagged_angle(ch, i, ["C", "N", "CA"])
    across = [c for c in res["candidates"]
              if p["after_the_span"] in "".join(c["atoms"])]
    assert across == [], across
    assert len(res["candidates"]) == 1
    assert p["before"] in "".join(res["candidates"][0]["atoms"])
    assert any("chain break" in n for n in res["notes"]), res["notes"]
    # The angle the report flagged needs the removed residue, so nothing
    # is selected for it.
    sel = link.resolve_flagged_angle(ch, i, ["C", "N", "CA"],
                                     observed=p["observed"])
    assert sel["selected"] is None
    assert "0 of 1" in sel["why_not_selected"]


def test_the_angle_route_no_longer_calls_a_defined_angle_undefined():
    """The message `fix.op_angle` emits for an inter-residue angle."""
    st = _case_or_skip()
    p = E["proline"]
    ch, i = _the_proline(st)
    msg, spans = link.explain_for_the_angle_route(
        st, ch, i, ["C", "N", "CA"], observed=p["observed"])
    assert spans is True
    assert "the library defines no angle" not in msg
    assert "TRANS" in msg and "122.095" in msg and "1.76" in msg
    assert f'{p["this"]}-{p["after"]}' in msg


def test_an_angle_that_does_not_span_a_peptide_bond_is_not_marked_as_one():
    """Negative control on the `spans_a_peptide_bond` flag.

    `explain_for_the_angle_route` also produces a message for an angle the
    link table does not define, naming what it consulted. The flag is
    therefore returned separately from the message, so that an undefined
    angle is not recorded as a link angle.
    """
    st = _case_or_skip()
    p = E["proline"]
    ch, i = _the_proline(st)
    msg, spans = link.explain_for_the_angle_route(st, ch, i,
                                                  ["CB", "CG", "O"])
    assert spans is False
    # The message names the links and the residue pairs consulted.
    assert "PTRANS" in msg and "TRANS" in msg
    assert (f'{p["before"]}-{p["this"]}' in msg
            and f'{p["this"]}-{p["after"]}' in msg)
    assert "none of them is CB-CG-O" in msg
    assert "No reason recorded" not in msg


def test_an_angle_the_link_defines_and_the_model_cannot_supply_is_named():
    """C-N-H is a TRANS row and this model carries no hydrogens.

    A row the model cannot supply is named in the error, with its target
    and standard deviation, so that an angle the link defines is not
    reported as one no link defines.
    """
    st = _case_or_skip()
    ch, i = _the_proline(st)
    with pytest.raises(link.LinkLookupError) as e:
        link.resolve_flagged_angle(ch, i, ["C", "N", "H"])
    msg = str(e.value)
    assert "DOES define C-N-H" in msg
    assert "119.176" in msg and "1.83" in msg
    assert f'H of {E["proline"]["after"]}' in msg


def test_the_dispatcher_reaches_the_link_route():
    """`fix.op_angle` consults the link table when given the neighbours.

    A call made without the neighbouring residues states that the link
    table was not consulted, so the two calls are distinguishable in the
    record.
    """
    from depverdict.geometry import fix
    st = _case_or_skip()
    p = E["proline"]
    ch, i = _the_proline(st)
    rt = library.restraints(["PRO"])["PRO"].rt
    op = {"op": "angle", "chain": p["chain"], "seqid": p["seqid"],
          "atoms": ["C", "N", "CA"], "observed": p["observed"]}
    blind = fix.op_angle(st, ch[i], rt, dict(op))
    assert "The link table was NOT consulted" in blind["declined"]
    assert "spans_a_peptide_bond" not in blind
    wired = fix.op_angle(st, ch[i], rt, dict(op), chain=ch, index=i)
    assert wired["spans_a_peptide_bond"] is True
    assert "122.095" in wired["declined"]
    # Nothing moves: this route reports a target and applies nothing.
    assert "applied" not in wired


def test_the_library_and_the_report_disagree_about_one_of_the_three():
    """The two references give different Z values, mainly through the sigma.

    The archive scores these against its own mean and its own standard
    deviation; the package moves toward the CCP4 library's. One of the
    three is past 4 by the report's reference and not by the library's,
    so an operation that clears the report's flag is distinct from one
    that reaches the library's ideal.
    """
    st = _case_or_skip()
    rows = {(r[0], r[1]): tuple(r[2:]) for r in E["report_and_library"]}
    for (ch_name, seqid), (obs, r_mean, r_sd, lib_z) in rows.items():
        ch = st[0][ch_name]
        i = next(i for i, r in enumerate(ch) if r.seqid.num == seqid)
        sel = link.resolve_flagged_angle(
            ch, i, ["C", "N", "CA"], observed=obs)["selected"]
        assert sel is not None
        assert sel["z_against_the_library"] == pytest.approx(lib_z, abs=0.01)
        report_z = (obs - r_mean) / r_sd
        assert abs(report_z) > 4.0, "every one of the three is a report flag"
    # Only two of the three pass a library bar of 4.
    over = [k for k, v in rows.items() if abs(v[3]) >= 4.0]
    below = tuple(E["below_the_library_bar"])
    assert len(over) == 2 and below not in over


def test_prepare_loads_the_model_in_one_pass():
    st = _case_or_skip()
    got = link.prepare(st)
    assert got["not_defined_by_the_library"] == [], got
    assert "PRO" in got["defined_by_the_library"]
    assert len(got["codes_in_the_model"]) > 15


def _no_ccp4(monkeypatch):
    """A machine with no CCP4: no search root, no library variable, and no
    installation whose refinement program names a library. The library
    the refinement program reads is a search input as well as the roots,
    so all three are removed to reproduce such a machine."""
    from depverdict import ccp4
    monkeypatch.setattr(library, "_ROOTS", ())
    monkeypatch.setattr(library, "_ENV", ())
    monkeypatch.setattr(ccp4, "root", lambda: None)
    for k in ("CLIBD_MON", "CCP4", "CINCL"):
        monkeypatch.delenv(k, raising=False)


def test_the_caches_are_keyed_on_the_library_and_not_global(monkeypatch):
    """A cache that survives a change of library would answer from the wrong
    one. With the search roots emptied, every cache must miss."""
    _library_or_skip()
    link.peptide_links()
    link.candidate_links("ALA", "PRO")
    assert link._PEPTIDE_LINK_CACHE and link._CANDIDATE_CACHE
    _no_ccp4(monkeypatch)
    with pytest.raises(library.LibraryUnavailable):
        link.peptide_links()
    with pytest.raises(library.LibraryUnavailable):
        link.candidate_links("ALA", "PRO")


def test_the_dispatcher_passes_the_neighbours_read_from_the_source():
    """A source-level control on the dispatcher's call.

    `op_angle` reads its neighbours only on the path where the per-monomer
    lookup found nothing, and the only production caller is the dispatch
    loop inside `fix.apply`, which writes a model to disk. A
    test that exercises the dispatcher would therefore perform a write.
    This parses `fix.py` instead and requires the angle branch to pass both
    `chain` and `index`, without which every angle spanning a peptide bond
    reads as one the per-monomer restraint set does not define.
    """
    import ast
    src = (ROOT / "depverdict" / "geometry" / "fix.py").read_text()
    tree = ast.parse(src)
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (isinstance(test, ast.Compare)
                and isinstance(test.left, ast.Name) and test.left.id == "kind"
                and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value == "angle"):
            continue
        # Only `node.body` is walked. An `elif` sits in the parent's
        # `orelse`, so its own `orelse` holds the final `else` branch, and
        # `ast.walk(node)` would also reach the generic dispatch call,
        # which passes no neighbours.
        for stmt in node.body:
            for sub in ast.walk(stmt):
                if (isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Name)
                        and sub.func.id == "fn"):
                    calls.append({k.arg for k in sub.keywords})
    assert len(calls) == 1, (
        f"expected exactly one dispatched call under `kind == \"angle\"`, "
        f"found {len(calls)}")
    assert {"chain", "index"} <= calls[0], (
        f"the angle branch passes {sorted(calls[0])}; without `chain` and "
        f"`index` the link table is never consulted and every angle "
        f"spanning a peptide bond reads as one the library does not define")


# --------------------------------------------------------------------------
# The environment without a library, reproduced by emptying the roots.
# --------------------------------------------------------------------------

def test_without_a_library_nothing_reports_a_verdict(monkeypatch):
    """An absent library must produce an error, never a geometry verdict.

    `CLIBD_MON` cannot reproduce this: the search roots are absolute paths
    compiled into the module, so an installed copy is found whatever the
    environment says. The roots themselves are emptied, and the CCP4
    installation whose refinement program names a library is removed.
    """
    _no_ccp4(monkeypatch)
    monkeypatch.setattr(library, "_MONLIB_CACHE", {})
    with pytest.raises(library.LibraryUnavailable) as e:
        link.peptide_links()
    assert "NO geometry verdict" in str(e.value)
    # The precondition arm still runs, because it consults no library.
    _st, ch = _two_residues(3.0043)
    assert link.bond_evidence(ch, 0, 1)["linked"] is False
