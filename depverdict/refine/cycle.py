# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Iterate refitting against recalculated maps, and judge each cycle by
quantities the refitting did not optimise.

A single pass of torsion refitting scored on 2mFo-DFc can raise the density
score at every residue it moves and still add rotamer outliers and clashes
in those same residues, because nothing in such a pass asks any other
question. Two properties of a single pass cause that, and this module
addresses both.

The map is recalculated. Coefficients computed once from the starting
model carry that model: an Fc computed from the old conformation carries
that conformation, so a search maximising 2mFo-DFc against them is partly
chasing its own starting model. The map is therefore recomputed from the
current coordinates each cycle, as is done between rounds of rebuilding
in Coot.

The judge is not the selector. Where density chooses the move and density
scores it, the result is technical compatibility, not benefit. So a cycle
here is accepted or rejected on quantities the refitting does not
optimise: MolProbity's clashscore and rotamer outlier percentage, the
count of clashing atom pairs, and the count of rotamer outliers. A cycle
that fails one of them is rejected and rolled back. `CRITERIA_VERSION`
states where a rise is advisory rather than a failure.

What each criterion is and is not independent of is on its own row in
`MEASURES`, per operation, because the answer differs per operation and
no single statement covers them. The coordinate-writing operations a row
names refuse their own write on clashscore and the rotamer percentage, so
for those this judge re-applies a test the operation already applied to
the same pair of files. Eight criteria here are run by no operation's
gate: `clashing_pairs`, R-free, R-free against the run's input, the total
of validation outliers, the local count of polymer standard-geometry
outliers, and the three of a zone refinement: the contacts at the atoms it moved,
symmetry mates included, whether its targets moved toward the library's
ideal, and whether it pushed a restraint or peptide link past the
collateral bar. On a driver cycle the zone refinement applies its result
wherever its engine ran (`geometry.fix.apply(judged=True)`), so those
three are the judge's alone. `clashing_pairs` reaches a verdict wherever
it is measured on both models. The three zone criteria are evaluated
only for a correction by zone refinement, and decide there. R-free is
judged against an interval: the caller's, or the one
`driver.iterate` computes for every cycle from that cycle's own free set
(`paired.free_set_interval`, half the width of the paired bootstrap 95
per cent interval). The total and the standard-geometry count decide
for a refinement and are reported for everything else.

R-free is a declared criterion and is optional: a cycle is judged where
it was not measured. Where it was measured on both models it decides. A
rise past the interval rejects the cycle, and the conditions that weigh
a gain against its cost, and every cycle against the run's input, are
R-free rules that reject. The free set is the class with the free-flag
value the refinement program used, read from its log. Where a pair's two
R-free values were measured and a calculated-amplitude definition was
compared with the program's printed R-free and none reproduced it, the
driver supplies the FALLBACK bar, the package's declared R-free
tolerance, and labels it so; an exception inside the interval
computation leaves the cycle NOT JUDGED; a pair with no map coefficients,
or no definition that could be compared, has no bar; where a model
carries no recalculated R-free it is UNDECIDED. See
`CRITERIA['r_free_policy']`
for why it is not required and how a caller for whom it is mandatory
asks for it.

The harmonic restraints keep a cycle attributable. They are not there to
stop a side chain moving: that would defeat the operation, and the
restraint class that stops a side chain folding onto its own backbone is
the geometry library, not a positional tether. Refitting moves tens of
atoms; an unrestrained refinement then moves every atom in the model,
and no change in R-free can be assigned to the refitting rather than to
the refinement. Holding the residues the density already supports keeps
the comparison between cycles about the residues that moved.
`depverdict.refine.anchor` emits them and reports success only where the
held set measurably moved less, because four of the five candidate
REFMAC keyword forms impose nothing while exiting `0`.

Scope. Acceptance here does not establish that a model is better. Only an
independent instrument can say that, and for a deposition that
instrument is the wwPDB validation service, which is not on this
machine. The criteria below are local proxies for it. A cycle this
module accepts is a cycle worth submitting, not a cycle shown to be good.
"""
from __future__ import annotations

import copy as _copy
import json
import math
import pathlib
import re

import gemmi

from ..safety import ReadOnlyGuard
from ..validate import molprobity as _mp

#: Incremented whenever `CRITERIA` changes, so a finished record carries
#: which judge produced it. `register()` refuses to continue a run under
#: changed criteria; the version is what lets a record that already
#: exists say which set it was decided under.
#:
#: Version `2`: MolProbity's two quantities are the primary criteria. The
#: two locally computed counts are measured and judged as secondary
#: criteria under their own names, because they are different
#: quantities: `clashscore` is clashes per 1000 atoms and
#: `clashing_pairs` is a count of pairs.
#:
#: Version `3`: R-free is a declared criterion with its own evaluator, so
#: it is accounted for in `compared` and in `not_evaluated` like the
#: other four and a caller may require it, and each entry names the
#: operations that select on its quantity in place of one independence
#: flag. Where R-free is absent from both measurements, `n_undecided` is
#: `0` and `not_evaluated` names it, where a version `2` record carries
#: `n_undecided` `1` and names nothing. R-free enters `compared`, and
#: `accepted` reads `bool(compared) and not failed and not not_judged`.
#: No failing quantity is tolerated that version `2` refuses.
#:
#: Version `4` changes what is kept, in two ways.
#:
#: A refinement is judged as a refinement. It moves every atom, so a
#: tolerance set for a local correction, which should change nothing
#: away from its site, refuses almost any refinement that does not
#: lower each score. A refinement is kept when R-free does not rise and
#: the total of validation outliers does not rise: clashes, rotamer
#: outliers and Ramachandran outliers, each a count from MolProbity on
#: both models. The individual scores are still measured and printed
#: and do not decide.
#:
#: The local contact count does not overrule the clashscore. It places
#: no hydrogens and is a declared lower bound. Where MolProbity's
#: clashscore was compared and did not worsen, a rise in the local
#: count is reported and does not fail the cycle. Where the clashscore
#: was not compared the count still decides, because it is then the
#: only measure of contacts the cycle has.
#:
#: No local correction accepted under version `3` is rejected under `4`.
#:
#: Version `5`: the budget counts the cycles that wrote a model, so a
#: declined or empty proposal does not spend it, and a ceiling of
#: `CYCLE_CEILING_FACTOR` times the budget on all cycles keeps the loop
#: finite. No cycle is judged differently.
#:
#: Version `6`: a standard-geometry correction, an operation whose claim
#: is a restraint, is judged on geometry. An R-free rise past the interval
#: is reported as advisory and does not reject it; a worse clashscore,
#: rotamer count or contact count still does.
#:
#: Version `7`: what a cycle gains against the R-free it costs. A
#: refinement that clears no validation outlier may not raise R-free at
#: all, and every cycle not judged on geometry alone is also compared with
#: the run's input on the paired free-set interval for that pair.
#:
#: Version `8`: the registered text states what the driver does. It
#: computes the R-free interval for every cycle from that cycle's own
#: free set, so R-free decides wherever it is measured, and a comparison
#: with the input that could not be made is reported as NOT COMPARED.
#: One stop reason is added, `routes_exhausted`, for the end of the
#: package's own policy, which version `7` recorded as `caller_stopped`
#: or as the last route's own reason. No cycle is judged differently.
#:
#: Version `9`: a correction toward a declared component. An operation
#: whose claim is `declared_composition` makes the model agree with the
#: component it declares: the stereochemistry of the named compound at a
#: ligand, or L at the C-alpha of a standard residue. Such a cycle is
#: kept when the corrected model agrees with that component, R-free is
#: not worse beyond the cycle's own paired interval, and MolProbity's
#: clashscore is not worse by more than
#: `DECLARED_COMPOSITION_CLASHSCORE_BAR`. The chemistry decides. Density
#: is measured and reported and never decides; the rotamer and contact
#: counts, the total of validation outliers and R-free against the run's
#: input are reported as advisory. Every other operation is judged as in
#: version `8`.
#:
#: Version `10`: a correction toward a declared component is judged
#: against its paired twin: the cycle's input through the identical
#: coordinates-only local refinement without the correction, which the
#: operation runs beside the correction. Such a cycle is kept when (1) the
#: corrected model agrees with the component it declares; (2) against the
#: twin, R-free is not worse beyond the paired interval computed for that
#: pair and MolProbity's clashscore is not higher by more than
#: `DECLARED_COMPOSITION_CLASHSCORE_BAR`; and (3) the twin against the
#: cycle's input meets the same two bars. The twin is measured by the
#: judge's own instruments on the file it wrote. A twin that did not run,
#: was not measured, or was not shown to be the identical refinement leaves
#: the cycle NOT JUDGED. The comparisons of the cycle's input with the
#: corrected model are reported and do not decide. A deciding difference
#: within `AT_THE_BAR_CLASHSCORE` of a clashscore bar or `AT_THE_BAR_R_FREE`
#: of an R-free bar is labelled AT_THE_BAR in the record; the label does
#: not change the decision. The contacts at the atoms the correction moved
#: are counted on both models (`local_contacts`): the clash contacts in
#: MolProbity's own list, overlap at least `LOCAL_CONTACT_OVERLAP_A`,
#: involving at least one atom the operation's record names as moved. The
#: cycle is kept only where the corrected model's count exceeds the twin's
#: by at most `LOCAL_CONTACT_BAR`; a difference of exactly that is
#: AT_THE_BAR, and a list that cannot be read leaves the cycle NOT JUDGED.
#: Density is measured and reported and never decides. Every other
#: operation is judged as in version `9`.
#:
#: Version `11`: a cycle whose operation corrected standard geometry by
#: zone refinement (`zone_corrections_applied`) is judged as in version
#: `10` and, in addition, on the contacts at the atoms the operation
#: moved, symmetry mates included (`zone_contacts`): van der Waals
#: overlaps of at least `ZONE_CONTACT_OVERLAP_A` that involve at least
#: one moved atom, counted on the cycle's input and on its result. The
#: cycle is kept only where the result carries at most `ZONE_CONTACT_BAR`
#: more of them than the input; a count that cannot be made leaves the
#: cycle NOT JUDGED. This criterion decides alongside the clashscore and
#: is not demoted where the clashscore passes, because MolProbity's
#: clashscore does not see symmetry mates. Every other operation is
#: judged as in version `10`.
#:
#: Version `12`: a cycle whose operation corrected standard geometry by
#: zone refinement is judged as in version `11` and, in addition, on the
#: geometry the operation recorded (`zone_geometry`): every targeted
#: restraint's |Z| against the library is lower on the result than on
#: the input, and no restraint of the zone and no peptide-link restraint
#: of the zone and its two junctions goes from inside `COLLATERAL_Z` to
#: past it. A measurement that was not made leaves the cycle NOT JUDGED.
#: The contact criterion counts the pairs at the moved atoms that
#: WORSENED, new on the result or deeper by more than
#: `ZONE_CONTACT_DEEPEN_A`, and the cycle is kept only where they number
#: at most `ZONE_CONTACT_BAR`; the net change in the count is reported
#: and does not decide. Every other operation is judged as in version
#: `11`.
#:
#: Version `13`: a refinement is judged on each guarded quantity, not on
#: their total alone. It is kept only where (1) the local count of polymer
#: standard-geometry outliers (`validate.standard_geometry`) does not rise
#: on the refined model against the cycle's input, a count that could not
#: be made leaving the cycle NOT JUDGED where the caller requires it;
#: (2) MolProbity's clashscore and rotamer outlier percentage each do not
#: rise by more than the program's printed precision, which for a
#: refinement were advisory under version `12`; (3) R-free does not rise
#: by more than the cycle's own interval nor by more than
#: `endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`, the archive comparison's own
#: tolerance; and the total of validation outliers and the rules of
#: version `12` still hold. The local contact and rotamer counts remain
#: advisory for a refinement. One stop reason is added,
#: `environment_failed`. Every other operation is judged as in version
#: `12`.
#:
#: Version `14`: R-free against the run's input decides for every
#: operation. A cycle is kept only where the R-free of its result, measured
#: by the package's own zero-cycle refinement program run, is no more than
#: `R_FREE_AGAINST_INPUT_MAX_RISE` above the R-free of the run's input
#: (or of the model named by `compare_to`), compared at the program's
#: printed precision. The criterion has its own verdict key,
#: `R_FREE_AGAINST_INPUT_KEY`, so no rule that demotes a verdict to
#: advisory reaches it: it decides a standard-geometry correction, a
#: correction toward the declared component, a refinement, a water
#: placement and every local correction alike. Where R-free was not
#: measured on the input or on the result the bar is not applied, the
#: cycle is judged as in version `13`, and the record says so
#: (`r_free_against_input_bar`). Every rule of version `13` still holds.
#:
#: Version `15`: the budget counts the cycles whose write was kept. A write
#: the judge rolled back (`ROLLED_BACK`, or `NOT_JUDGED`, which is rolled
#: back as well) leaves the model as it was and no longer spends the
#: budget, so a run whose writes are refused is not stopped early by them.
#: The ceiling of `CYCLE_CEILING_FACTOR` times the budget on all cycles,
#: kept, rolled back, declined or empty, is unchanged and still ends every
#: run. No cycle is judged differently.
CRITERIA_VERSION = 15

#: The verdict key of R-free against the run's input (version 14).
R_FREE_AGAINST_INPUT_KEY = "r_free_against_run_input"

#: The most R-free may rise from the run's input to a kept cycle's result
#: (version 14), as the package's own refinement program measures both. It
#: sits 0.0015 under the archive comparison's own R-free tolerance
#: (`endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`, 0.0020), because the
#: archive recalculates R-free with its own program run and its figure for
#: a model can differ from this package's: rises measured here at +0.0003
#: to +0.0016 have been reported by the archive at +0.0023 to +0.0026. A
#: rise of exactly this much, at the printed precision, keeps the cycle.
#:
#: This is the default. A run may set its own bar (`r_free_max_rise` on
#: `judge`, `driver.iterate`, `driver.run` and `endtoend.chain`, the
#: `--r-free-max-rise` option, and the server's `improve` and `end_to_end`
#: tools), from 0 up to `endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`
#: (`resolve_r_free_max_rise`). Up to that tolerance the program's own
#: comparison of two archive reports treats an R-free change as noise, so
#: a bar raised toward it keeps no rise, as measured here, that the
#: comparison would count as a change; it can keep more cycles, at the
#: cost the archive's own recalculation above describes. The bar is
#: measured against the run's input, so once a whole-model refinement is
#: kept and lowers R-free it rarely decides a later cycle.
R_FREE_AGAINST_INPUT_MAX_RISE = 0.0005

#: The claim an operation declares when it corrects the model toward the
#: component the model already names. The same string as
#: `orchestrate.catalogue.CLAIM_DECLARED_COMPOSITION`.
CLAIM_DECLARED_COMPOSITION = "declared_composition"

#: How far MolProbity's clashscore may rise, in its own units, before a
#: correction toward the declared component is rejected. A rise of exactly
#: this much keeps the cycle.
DECLARED_COMPOSITION_CLASHSCORE_BAR = 1.0

#: A deciding difference of the version 10 rule this close to its bar is
#: labelled AT_THE_BAR: about one clash on a structure of a few thousand
#: atoms, and one unit of R-free's printed precision. REFMAC on identical
#: input can differ by about one clash, so a decision inside these margins
#: may not repeat. The label does not change the decision.
AT_THE_BAR_CLASHSCORE = 0.1
AT_THE_BAR_R_FREE = 0.0001

#: The local contact check of the version 10 rule. A clash contact is a
#: pair in MolProbity's own contact list with an overlap of at least
#: `LOCAL_CONTACT_OVERLAP_A`, the clashscore's own definition, and it is
#: local when at least one of its atoms is one the correction moved. The
#: corrected model may carry at most `LOCAL_CONTACT_BAR` more of them than
#: its paired twin; a difference of exactly that is AT_THE_BAR.
LOCAL_CONTACT_OVERLAP_A = 0.4
LOCAL_CONTACT_BAR = 2

#: The contact check of a zone refinement, modelled on the local contact
#: check above and extended to symmetry mates: a contact is a van der
#: Waals overlap of at least `ZONE_CONTACT_OVERLAP_A` between heavy atoms,
#: measured by `geometry.fix._overlaps` across the asymmetric unit, its
#: symmetry images and its lattice translations, and it is counted when
#: at least one of its atoms moved. At most `ZONE_CONTACT_BAR` of them may
#: be worsened on the result: new, or deeper than on the cycle's input by
#: more than `ZONE_CONTACT_DEEPEN_A`.
ZONE_CONTACT_OVERLAP_A = LOCAL_CONTACT_OVERLAP_A
ZONE_CONTACT_BAR = LOCAL_CONTACT_BAR

#: How much deeper a contact present on both files must be on the result,
#: in Angstrom of overlap, to count as worsened (version 12). Compared at
#: the instrument's printed precision of `ZONE_CONTACT_DECIMALS`, so a
#: deepening of exactly this much is not worsened.
ZONE_CONTACT_DEEPEN_A = 0.1
ZONE_CONTACT_DECIMALS = 3

#: The restraint tolerance a zone correction may not push a satisfied
#: restraint past (version 12). The same value as
#: `geometry.fix.COLLATERAL_Z`, which records the comparison.
ZONE_COLLATERAL_Z = 5.0

#: The record value naming a correction made by zone refinement.
ZONE_ROUTE = "zone_real_space_refinement"

#: The smallest displacement between the cycle's input and its result
#: that counts an atom as moved, in Angstrom. The writer rewrites only the
#: rows of atoms it moved, at three decimals, so an unmoved atom differs
#: by zero.
ZONE_CONTACT_MOVED_EPS = 1.0e-4

#: The decimals each instrument prints. A difference of two printed values
#: is compared at this precision, so a change equal to a bar in the printed
#: digits is not read as beyond it through the binary representation of
#: the subtraction.
CLASHSCORE_DECIMALS = 2
R_FREE_DECIMALS = 4


def r_free_max_rise_ceiling() -> float:
    """The highest bar on R-free against the run's input a run may set.

    The archive comparison's own R-free tolerance,
    `endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`, read from there rather than
    restated, so the two cannot diverge.
    """
    from .. import endtoend as _e2e
    return float(_e2e.ARCHIVE_TOLERANCE["DCC_Rfree"])


def resolve_r_free_max_rise(value=None) -> float:
    """The bar on R-free against the run's input that a run applies.

    `None` returns the default, `R_FREE_AGAINST_INPUT_MAX_RISE`. A value
    given is accepted from 0 up to `r_free_max_rise_ceiling()`, both ends
    included, written to at most `R_FREE_DECIMALS` decimals: the rise is
    rounded to that precision before it is compared with the bar, so a
    finer bar would act as the printed value below it. Anything else
    raises `ValueError` naming the range, so a caller refuses it before
    anything runs. A boolean, a string that is not a number, NaN and an
    infinity are refused.
    """
    if value is None:
        return R_FREE_AGAINST_INPUT_MAX_RISE
    ceiling = r_free_max_rise_ceiling()
    allowed = (f"The bar on R-free against the run's input "
               f"(r_free_max_rise, --r-free-max-rise) is accepted from 0 to "
               f"{ceiling:.4f}, the archive comparison's own R-free "
               f"tolerance, at no more than {R_FREE_DECIMALS} decimals; the "
               f"default is {R_FREE_AGAINST_INPUT_MAX_RISE:.4f}")
    if isinstance(value, bool):
        raise ValueError(f"r_free_max_rise={value!r} is not a number. "
                         f"{allowed}")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"r_free_max_rise={value!r} is not a number. "
                         f"{allowed}") from None
    if not math.isfinite(v) or not (0.0 <= v <= ceiling):
        raise ValueError(f"r_free_max_rise={value!r} is outside the "
                         f"allowed range. {allowed}")
    if round(v, R_FREE_DECIMALS) != v:
        raise ValueError(
            f"r_free_max_rise={value!r} has more than {R_FREE_DECIMALS} "
            f"decimals. A rise is compared with the bar at "
            f"{R_FREE_DECIMALS} decimals, so this bar would act as "
            f"{math.floor(v * 10 ** R_FREE_DECIMALS) / 10 ** R_FREE_DECIMALS:.{R_FREE_DECIMALS}f}. "
            f"{allowed}")
    return 0.0 if v == 0 else v


def r_free_max_rise_record(value=None) -> dict:
    """The bar a run applies, as the run record and the registration carry
    it: the value in force, the default, the ceiling, and whether the
    caller gave a value and whether it differs from the default."""
    bar = resolve_r_free_max_rise(value)
    return {"value": bar,
            "default": R_FREE_AGAINST_INPUT_MAX_RISE,
            "ceiling": r_free_max_rise_ceiling(),
            "compared_at_decimals": R_FREE_DECIMALS,
            "given_by_the_caller": value is not None,
            "differs_from_the_default": bar != R_FREE_AGAINST_INPUT_MAX_RISE}


def r_free_max_rise_statement(record) -> str | None:
    """The sentence a run's summary carries where its bar on R-free against
    the run's input differs from the default, read from the record
    `r_free_max_rise_record` returns; None where it is the default or no
    record was given."""
    if not isinstance(record, dict) \
            or not record.get("differs_from_the_default"):
        return None
    return ("the bar on R-free against the run's input was %.4f for this "
            "run, not the default %.4f (the most allowed is %.4f)"
            % (record["value"], record["default"], record["ceiling"]))

#: The verdict keys of the version 10 rule's four deciding comparisons, in
#: the order they are printed, with the words a reason names each by.
TWIN_COMPARISONS = (
    ("clashscore_against_twin",
     "clashscore, corrected model against its paired twin"),
    ("r_free_against_twin",
     "R-free, corrected model against its paired twin"),
    ("twin_clashscore_against_input",
     "clashscore, paired twin against the cycle's input"),
    ("twin_r_free_against_input",
     "R-free, paired twin against the cycle's input"),
    ("local_contacts_against_twin",
     "clash contacts at the atoms the correction moved, corrected model "
     "against its paired twin"))

#: The three counts a refinement's total is made of, in the order they
#: are printed. Each has to be measured on both models or the total is
#: not compared and the cycle is not judged on it.
TOTAL_OUTLIER_COUNTS = ("molprobity_clashes", "rotamer_outliers",
                        "ramachandran_outliers")

#: Catalogue operations judged under the rule for a refinement, besides
#: any whose record claims `refinement`. Named here because the claim a
#: record makes about the structure and the way its result is judged
#: are different properties: a refinement under added restraints
#: claims a restraint and is still a refinement of every atom it frees.
JUDGED_AS_A_REFINEMENT = ("refine.refmac", "refine.external.solve",
                          "refine.local")

#: The criteria that decide a refinement individually (criteria version
#: 13), in addition to R-free, the total of validation outliers and the
#: standard-geometry count. Any other individual criterion that worsens is
#: reported as advisory for a refinement.
REFINEMENT_DECIDES_INDIVIDUALLY = ("clashscore", "rotamer_outlier_percent")

#: The key of the local standard-geometry criterion.
STANDARD_GEOMETRY_KEY = "standard_geometry_outliers"


def zone_corrections_applied(record) -> bool:
    """Whether an operation record carries an applied correction made by
    zone refinement (`geometry.fix.op_zone`), which brings in the
    version 11 contact check."""
    if not isinstance(record, dict):
        return False
    return any(isinstance(r, dict) and r.get("correction_route") == ZONE_ROUTE
               for r in record.get("operations_applied") or [])


ZONE_CONTACTS_MEANS = (
    "the van der Waals contacts between heavy atoms with an overlap of at "
    "least %.1f A (geometry.fix._overlaps: hydrogen bonds by element and "
    "distance, the peptide bond and declared links excluded, as for every "
    "contact this package measures) that involve at least one atom that "
    "differs in position between the cycle's input and its result, counted "
    "once per pair on each of the two files across the asymmetric unit, "
    "its symmetry images and its lattice translations. No hydrogens are "
    "placed and the radii are this package's heavy-atom radii, so the "
    "members are not a validation report's clash list, and a pair is "
    "compared only with the same pair on the other file: it is worsened "
    "where it is new on the result or deeper there by more than %.1f A"
    % (ZONE_CONTACT_OVERLAP_A, ZONE_CONTACT_DEEPEN_A))


def zone_contacts(model_before: str, model_after: str) -> dict:
    """The contacts at the atoms a cycle moved, symmetry mates included,
    on the cycle's input and on its result (`ZONE_CONTACTS_MEANS`).

    The moved atoms are those whose positions differ by more than
    `ZONE_CONTACT_MOVED_EPS` between the two files, identified by chain,
    residue number, insertion code, atom name and alternative location,
    so the set is measured rather than taken from the operation's record.

    Returns `counted`; where True, `before` and `after` (each `n` and its
    `pairs`, every member listed with its overlap and whether the partner
    is a copy outside the asymmetric unit), `worsened` (every pair new on
    the result or deeper on it by more than `ZONE_CONTACT_DEEPEN_A`, each
    with `why` and its overlap before), `n_worsened`, which decides,
    `difference` (after less before), `added` and `gone`, which are
    reported, and `n_moved_atoms`.

    ON NOTHING: a file that cannot be read, a structure whose symmetry is
    not set up, atoms present in one file and not the other, and no atom
    moved each return `counted: False` with `why_not`. That is NOT JUDGED
    for the rule, never a count of none.
    """
    from ..geometry import fix as _fix
    from ..geometry import measure as _measure
    from .. import symmetry as _symmetry

    out = {"counted": False, "what_this_is": ZONE_CONTACTS_MEANS,
           "overlap_at_least_A": ZONE_CONTACT_OVERLAP_A,
           "bar": ZONE_CONTACT_BAR}
    try:
        sts = []
        for path in (model_before, model_after):
            s = gemmi.read_structure(str(path))
            s.setup_entities()
            sts.append(s)
    except Exception as exc:                                  # noqa: BLE001
        out["why_not"] = (f"a model could not be read "
                          f"({type(exc).__name__}: {exc})")
        return out

    def positions(s):
        got = {}
        for ch in s[0]:
            for r in ch:
                for a in r:
                    got[(ch.name, r.seqid.num, (r.seqid.icode or "").strip(),
                         a.name, _measure.altloc_of(a))] = a.pos
        return got

    p0, p1 = positions(sts[0]), positions(sts[1])
    if set(p0) != set(p1):
        out["why_not"] = (
            f"the two files do not hold the same atoms "
            f"({len(set(p0) - set(p1))} only in the input, "
            f"{len(set(p1) - set(p0))} only in the result), so the atoms "
            f"the operation moved cannot be identified")
        return out
    moved = {k for k in p0 if p0[k].dist(p1[k]) > ZONE_CONTACT_MOVED_EPS}
    out["n_moved_atoms"] = len(moved)
    if not moved:
        out["why_not"] = ("no atom differs in position between the two "
                          "files, so no contact can be at a moved atom")
        return out
    residues = {k[:3] for k in moved}
    try:
        counted = _count_zone_contacts(sts, moved, residues, _fix, _symmetry)
    except _ZoneCountFailed as exc:
        out["why_not"] = str(exc)
        return out
    except Exception as exc:                                  # noqa: BLE001
        out["why_not"] = (f"the contacts could not be counted "
                          f"({type(exc).__name__}: {exc})")
        return out
    b, a = counted["before"], counted["after"]
    worsened = []
    for k in sorted(a):
        if k not in b:
            worsened.append({**a[k], "why": "new",
                             "overlap_before_A": None})
        elif round(a[k]["overlap_A_unrounded"]
                   - b[k]["overlap_A_unrounded"],
                   ZONE_CONTACT_DECIMALS) > ZONE_CONTACT_DEEPEN_A:
            worsened.append({**a[k], "why": "deeper",
                             "overlap_before_A": b[k]["overlap_A"]})
    out.update({
        "counted": True,
        "before": {"n": len(b), "pairs": [b[k] for k in sorted(b)]},
        "after": {"n": len(a), "pairs": [a[k] for k in sorted(a)]},
        "worsened": worsened,
        "n_worsened": len(worsened),
        "deepen_at_least_A": ZONE_CONTACT_DEEPEN_A,
        "difference": len(a) - len(b),
        "added": [a[k] for k in sorted(set(a) - set(b))],
        "gone": [b[k] for k in sorted(set(b) - set(a))]})
    return out


class _ZoneCountFailed(RuntimeError):
    """A side of `zone_contacts` could not be searched."""


def _count_zone_contacts(sts, moved, residues, _fix, _symmetry) -> dict:
    """`{"before": {pair: member}, "after": {...}}` for `zone_contacts`."""
    counted = {}
    for side, s in (("before", sts[0]), ("after", sts[1])):
        try:
            ns = _symmetry.neighbor_search(s, 5.0)
        except Exception as exc:                              # noqa: BLE001
            raise _ZoneCountFailed(
                f"the {side} model's symmetry could not be set up for the "
                f"search ({type(exc).__name__}: {exc})") from exc
        linked = _fix.linked_pairs(s)
        names = {(ch.name, r.seqid.num, (r.seqid.icode or "").strip()):
                 r.name for ch in s[0] for r in ch}
        pairs = {}
        for ch in s[0]:
            for r in ch:
                rk = (ch.name, r.seqid.num, (r.seqid.icode or "").strip())
                if rk not in residues:
                    continue
                full = {}
                _fix._overlaps(s, list(r), r, ns=ns, chain_name=ch.name,
                               linked=linked, pairs=full)
                for (an, al, pres, bn, bl, mate), d in full.items():
                    if d < ZONE_CONTACT_OVERLAP_A:
                        continue
                    me = rk + (an, al)
                    other = tuple(pres) + (bn, bl)
                    if me not in moved and other not in moved:
                        continue
                    ident = (tuple(sorted((me, other))), bool(mate))
                    pairs[ident] = max(pairs.get(ident, 0.0), d)

        def text(atom):
            c, n, ic, nm, alt = atom
            return (f"{c}/{n}{ic} {names.get((c, n, ic), '?')} {nm}"
                    + (f" alt {alt}" if alt else ""))
        counted[side] = {
            ident: {"atoms": [text(ident[0][0]), text(ident[0][1])],
                    "overlap_A": round(d, ZONE_CONTACT_DECIMALS),
                    "overlap_A_unrounded": d,
                    "partner_outside_the_asymmetric_unit": ident[1]}
            for ident, d in pairs.items()}
    return counted


def _zone_pair_text(p: dict) -> str:
    return ("%s - %s %s A%s%s" % (
        p["atoms"][0], p["atoms"][1],
        p["overlap_A"] if p.get("why") != "deeper"
        else "%s -> %s" % (p.get("overlap_before_A"), p["overlap_A"]),
        " (new)" if p.get("why") == "new" else
        " (deeper)" if p.get("why") == "deeper" else "",
        " (a symmetry mate)" if p["partner_outside_the_asymmetric_unit"]
        else ""))


ZONE_GEOMETRY_MEANS = (
    "the geometry each applied zone correction recorded, read from the "
    "operation's record (geometry.fix.op_zone): the targeted restraint's "
    "Z against the library on the cycle's input and on its result, "
    "unrounded, and the restraints of the zone and the peptide-link "
    "restraints of the zone and its two junctions that go from inside "
    "COLLATERAL_Z (%.1f) on the input to past it on the result. A "
    "restraint the operation could not compare on both files is listed "
    "as not measured. Omega is recorded as a dihedral and carries no Z, "
    "so it is not compared" % ZONE_COLLATERAL_Z)

#: The keys of an applied zone correction's `collateral` record that
#: `zone_geometry` reads. A record without one of them was not measured.
ZONE_COLLATERAL_KEYS = (
    "restraints_of_the_zone_pushed_past_collateral_z",
    "peptide_link_restraints_pushed_past_collateral_z",
    "restraints_of_the_zone_not_measured",
    "peptide_link_restraints_not_measured")


def zone_geometry(record) -> dict:
    """The geometry the zone corrections of one operation record carry,
    for the version 12 criteria (`ZONE_GEOMETRY_MEANS`).

    Returns `targets` (one per applied zone correction: where, Z before
    and after, and `closer_to_the_ideal`, |Z| after < |Z| before on the
    unrounded values), `targets_not_measured`, `pushed` (each restraint
    or peptide-link restraint pushed from inside the collateral bar to
    past it, once per zone), `restraints_not_measured`, and `measured`,
    False where anything was not measured, with `why_not`.

    ON NOTHING: a record with no applied zone correction returns
    `measured: False` with `why_not`, never a pass.
    """
    rows = [r for r in ((record or {}).get("operations_applied") or []
                        if isinstance(record, dict) else [])
            if isinstance(r, dict) and r.get("correction_route") == ZONE_ROUTE]
    out = {"what_this_is": ZONE_GEOMETRY_MEANS,
           "collateral_z": ZONE_COLLATERAL_Z,
           "n_zone_operations": len(rows), "targets": [],
           "targets_not_measured": [], "pushed": [],
           "restraints_not_measured": []}
    if not rows:
        out.update({"measured": False, "why_not": (
            "the operation record carries no applied zone correction, so "
            "there is no recorded geometry to judge")})
        return out
    pushed, not_measured = {}, {}
    for r in rows:
        where = (f"{r.get('chain')}/{r.get('seqid')}"
                 f"{(r.get('icode') or '').strip()} {r.get('op')} "
                 f"{'-'.join(str(x) for x in r.get('atoms') or [])}")
        z0, z1 = r.get("z_before_unrounded"), r.get("z_after_unrounded")
        if isinstance(z0, (int, float)) and isinstance(z1, (int, float)) \
                and not isinstance(z0, bool) and not isinstance(z1, bool):
            out["targets"].append({
                "where": where, "z_before": round(z0, 2),
                "z_after": round(z1, 2),
                "closer_to_the_ideal": bool(abs(z1) < abs(z0))})
        else:
            out["targets_not_measured"].append(
                f"{where}: the record carries no unrounded Z against the "
                f"library on both files")
        c = r.get("collateral")
        absent = [k for k in ZONE_COLLATERAL_KEYS
                  if not isinstance((c or {}).get(k), list)]
        if not isinstance(c, dict) or absent:
            not_measured[f"{where}: the record carries no "
                         f"{', '.join(absent) or 'collateral'}"] = None
            continue
        for w in (c["restraints_of_the_zone_pushed_past_collateral_z"]
                  + c["peptide_link_restraints_pushed_past_collateral_z"]):
            pushed[str(w)] = None
        for w in (c["restraints_of_the_zone_not_measured"]
                  + c["peptide_link_restraints_not_measured"]):
            not_measured[str(w)] = None
    out["pushed"] = list(pushed)
    out["restraints_not_measured"] = list(not_measured)
    out["measured"] = not (out["targets_not_measured"]
                           or out["restraints_not_measured"])
    if not out["measured"]:
        out["why_not"] = "; ".join(
            (out["targets_not_measured"] + out["restraints_not_measured"])[:4])
    return out


def judged_as_standard_geometry(claim: str = "") -> bool:
    """Whether a cycle is judged as a standard-geometry correction: the
    operation's claim is a restraint, so it asserts that a bond, angle or
    plane meets its target and nothing about the fit to the data."""
    return str(claim or "").strip().lower() == "restraint"


def judged_as_declared_composition(claim: str = "") -> bool:
    """Whether a cycle is judged as a correction toward the declared
    component: the operation's claim is that the model is made to agree
    with the component it names, which the chemistry decides."""
    return (str(claim or "").strip().lower()
            == CLAIM_DECLARED_COMPOSITION)


def judged_as_a_refinement(operation_id: str = "", claim: str = "") -> bool:
    """Whether a cycle of this operation is judged under that rule."""
    return (str(claim or "").strip().lower() == "refinement"
            or str(operation_id or "") in JUDGED_AS_A_REFINEMENT)


def refinement_rule(before: dict, after: dict,
                    r_free_interval: float | None = None) -> dict:
    """R-free does not rise, and the total of validation outliers does not.

    One statement of this part of the rule, used by the loop's judge and by
    an operation's own gate, so the two apply the same standard to one
    refinement. The loop's judge adds, for a refinement (criteria version
    13), the clashscore, the rotamer outlier percentage, the archive's
    R-free tolerance and the local standard-geometry count, each deciding
    on its own (`judge`); an operation's own gate that calls only this
    function applies the total and R-free.

    `before` and `after` carry `r_free` and the three counts named in
    `TOTAL_OUTLIER_COUNTS`. Where MolProbity's clash count is absent on
    either side and the local contact count is present on both, the
    local count stands in and the result says so: a total made of two
    instruments on one side and three on the other would not be a
    comparison.

    A component absent on either side means the total was not compared.
    That is reported as not judged, never as a pass: an absent count is
    not a count of zero.

    R-free "does not rise" is taken against the interval where one is
    supplied, so a rise the free set cannot resolve does not fail it.
    With no interval, any rise in the value as measured fails it and an
    equal value does not.
    """
    reasons, used = [], list(TOTAL_OUTLIER_COUNTS)
    stand_in = False
    if (before.get("molprobity_clashes") is None
            or after.get("molprobity_clashes") is None) \
            and before.get("clashing_pairs") is not None \
            and after.get("clashing_pairs") is not None:
        used[0] = "clashing_pairs"
        stand_in = True
    missing = [k for k in used
               if before.get(k) is None or after.get(k) is None]
    total = {"components": used,
             "local_contact_count_stands_in_for_molprobity_clashes":
                 stand_in}
    if missing:
        total.update({"compared": False, "missing": missing})
        reasons.append(
            "the total of validation outliers was NOT COMPARED: "
            + ", ".join(missing) + " was not measured on both models")
    else:
        tb = sum(int(before[k]) for k in used)
        ta = sum(int(after[k]) for k in used)
        total.update({
            "compared": True, "before": tb, "after": ta,
            "parts": {k: [int(before[k]), int(after[k])] for k in used},
            "rose": ta > tb})
        reasons.append(
            "total validation outliers %d -> %d (%s)" % (tb, ta, ", ".join(
                "%s %d -> %d" % (k.replace("_", " "), before[k], after[k])
                for k in used)))
    rb, ra = before.get("r_free"), after.get("r_free")
    rfree = {"interval": r_free_interval}
    if rb is None or ra is None:
        rfree.update({"compared": False})
        reasons.append("R-free was not measured on both models, so "
                       "whether it rose is not known")
    else:
        d = float(ra) - float(rb)
        bar = float(r_free_interval) if r_free_interval else 0.0
        rfree.update({"compared": True, "before": rb, "after": ra,
                      "change": round(d, 4), "rose": d > bar + 1e-9})
        reasons.append("R-free %.4f -> %.4f (%+.4f)" % (rb, ra, d)
                       + (", against an interval of %.4f" % bar
                          if r_free_interval else ""))
    compared = bool(total.get("compared")) and bool(rfree.get("compared"))
    failed = []
    if total.get("rose"):
        failed.append("total_validation_outliers")
    if rfree.get("rose"):
        failed.append("r_free")
    return {"compared": compared, "passes": compared and not failed,
            "failed": failed, "total": total, "r_free": rfree,
            "reasons": reasons,
            "nothing_measurable_changed": (
                compared and not failed
                and total.get("before") == total.get("after")
                and not (rfree.get("change") or 0.0) < 0)}

def _against_input_criterion(bar: float) -> str:
    """The registered statement of the bar on R-free against the run's
    input, at `bar`."""
    return (
        "FOR EVERY OPERATION, AND DECIDING (criteria version 14): the "
        "R-free of the cycle's result is no more than %.4f above the "
        "R-free of the run's input, both measured by the package's own "
        "zero-cycle refinement program run and compared at %d decimals; "
        "a rise of exactly %.4f keeps the cycle. No rule that demotes a "
        "verdict to advisory applies to it, so it decides a standard-"
        "geometry correction, a correction toward the declared "
        "component and a refinement alike. Where R-free was not "
        "measured on the input or on the result, and where the two "
        "were read by the refinement program in different file forms "
        "(one through a PDB-format copy, `against_input"
        "[\"not_comparable\"]`), the bar is NOT APPLIED: the cycle is "
        "judged by the other criteria, and "
        "`r_free_against_input_bar` records that the bar was not "
        "applied and why"
        % (bar, R_FREE_DECIMALS, bar))


#: Registered before any cycle runs, and emitted into the run directory
#: so a reader can tell what was decided in advance from what was
#: decided after seeing numbers. Changing one of these invalidates every
#: run recorded under the old values, which `register()` stamps. These
#: are the criteria at the default bar on R-free against the run's input;
#: `criteria()` gives them at the bar a run sets.
CRITERIA = {
    "criteria_version": CRITERIA_VERSION,
    "accept_a_cycle_when": {
        "clashscore": ("MolProbity's clashscore does not rise by more "
                       "than the precision the program prints. PRIMARY: "
                       "it is the quantity that caught the one run "
                       "independently known to be bad, and the "
                       "instrument computing it chooses no TARGET here, "
                       "which density and the validation report do. For "
                       "the operations named in "
                       "MEASURES['selects_for_operations'] it does "
                       "decide whether the candidate is kept, so for "
                       "those this criterion re-applies the operation's "
                       "own pre-write gate"),
        "rotamer_outlier_percent": (
            "MolProbity's rotamer outlier percentage does not rise by "
            "more than the precision the program prints. PRIMARY"),
        "clashing_pairs": ("does not increase. SECONDARY: a local van "
                           "der Waals count, kept because it NAMES the "
                           "pairs, which a single score does not. It does "
                           "NOT decide where the clashscore was compared "
                           "and did not worsen: it places no hydrogens "
                           "and is a lower bound"),
        "total_validation_outliers": (
            "FOR A REFINEMENT, AND DECIDING ONLY THERE: the sum of "
            "MolProbity clashes, rotamer outliers and Ramachandran "
            "outliers, each a count measured on both models, does not "
            "rise. For a refinement the clashscore, the rotamer outlier "
            "percentage, R-free and the standard-geometry count ALSO "
            "decide individually (criteria version 13); the local contact "
            "and rotamer counts are advisory. For a local correction it is "
            "measured and reported"),
        "rotamer_outliers": ("does not increase. SECONDARY: the local "
                             "evaluator's count, kept because it NAMES "
                             "the residues"),
        "standard_geometry_outliers": (
            "FOR A REFINEMENT, AND DECIDING THERE: the local count of "
            "polymer standard-geometry outliers listed by the wwPDB "
            "report's rules (bonds and angles at |Z| > 5 against Engh and "
            "Huber 2001 with the conformation-dependent library, side-"
            "chain, peptide and main-chain planes; "
            "depverdict.validate.standard_geometry) does not rise from the "
            "cycle's input to its result. The rows new on the result and "
            "those gone are named and do not decide. A count that could "
            "not be made on either model is not a pass: where the caller "
            "requires the criterion, as the driver does for every "
            "refinement, the cycle is NOT JUDGED and not kept"),
        "r_free": ("does not rise by more than the free set's own "
                   "resampling interval: the caller's `r_free_interval`, "
                   "or, where none is given, half the width of the paired "
                   "bootstrap 95 per cent interval that `driver.iterate` "
                   "computes for the cycle from its own before and after "
                   "maps (`paired.free_set_interval`), over the free "
                   "reflections the refinement program used, read from "
                   "its log. Where a pair's two R-free values were "
                   "measured and a calculated-amplitude definition was "
                   "compared with the program's printed R-free and none "
                   "reproduced it, the bar is the FALLBACK, the package's "
                   "declared R-free tolerance "
                   "(`endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`), and the "
                   "row and its reason say so; an exception inside the "
                   "interval computation leaves the cycle NOT JUDGED. A "
                   "rise inside the "
                   "interval is "
                   "UNDECIDED on this criterion, not a pass. OPTIONAL: "
                   "it is not among the criteria this package's driver "
                   "requires, so a cycle is accepted with R-free "
                   "unresolved. A rise past the interval REJECTS. A rise "
                   "inside it, a change with no interval given, and an "
                   "R-free measured on one side only are UNDECIDED and "
                   "are not a pass. Absent from both measurements it is "
                   "NOT EVALUATED. Two further conditions weigh the gain "
                   "against the cost: a refinement that clears no "
                   "validation outlier REJECTS on any R-free rise, and "
                   "R-free against the run's input REJECTS where it rises "
                   "past the paired interval for that pair. A comparison "
                   "with the input that could not be made, because R-free "
                   "was not measured on one of the two, is reported as NOT "
                   "COMPARED on the cycle's verdict and is not a pass"),
        R_FREE_AGAINST_INPUT_KEY: _against_input_criterion(
            R_FREE_AGAINST_INPUT_MAX_RISE),
        "declared_composition": (
            "FOR A CORRECTION TOWARD THE DECLARED COMPONENT, AND DECIDING "
            "ONLY THERE, judged against its PAIRED TWIN: the cycle's input "
            "through the identical coordinates-only local refinement "
            "without the correction, run by the operation beside the "
            "correction and measured by this judge's own instruments on "
            "the file it wrote. Three conditions, each of which must be "
            "established. (1) The corrected model agrees with the "
            "component it declares, measured on the model the cycle "
            "wrote: the stereochemistry the dictionary declares for a "
            "named ligand, or the hand the dictionary declares at the "
            "C-alpha of a residue (L for a standard residue, D for a D "
            "code). (2) Against the twin: R-free is not worse beyond the "
            "paired interval computed for that pair (a fall or no change "
            "passes, a rise inside the interval passes, a rise past it "
            "REJECTS, a rise with no interval leaves the cycle NOT "
            "JUDGED; where a calculated-amplitude definition was "
            "compared with the program's printed R-free for a pair and "
            "none reproduced it, the bar is the FALLBACK, the package's "
            "declared R-free tolerance, labelled in the record and the "
            "reason; an exception inside the interval computation leaves "
            "the cycle NOT JUDGED), and MolProbity's clashscore is not "
            "higher by more "
            "than %.1f (exactly that much keeps the cycle). (3) The twin "
            "against the cycle's input meets the same two bars, on the "
            "interval computed for that pair. (4) The clash contacts in "
            "MolProbity's own contact list (overlap at least %.1f A, the "
            "clashscore's definition) that involve at least one atom the "
            "correction moved number at most %d more on the corrected "
            "model than on the twin; a difference of exactly %d is "
            "AT_THE_BAR, and a list that cannot be read leaves the cycle "
            "NOT JUDGED. Each difference is taken at "
            "the instrument's printed precision. A twin that did not run, "
            "was not measured, or was not shown to be the identical "
            "refinement (identical keyword files), an agreement that could "
            "not be measured, and any of the four comparisons that could "
            "not be made leave the cycle NOT JUDGED, which is not kept. A "
            "deciding difference within %.1f of a clashscore bar or %.4f "
            "of an R-free bar is labelled AT_THE_BAR, which does not "
            "change the decision. The kept model is the corrected one. "
            "Density is measured and reported and never decides. The "
            "comparisons of the cycle's input with the corrected model "
            "(clashscore, R-free, the rotamer and contact counts, the "
            "total of validation outliers) and the paired comparison of "
            "R-free with the run's input are reported as ADVISORY. The bar "
            "on R-free above the run's input (`%s`, criteria version 14) is "
            "not: it decides here as it does for every operation, wherever "
            "both values were measured and can be compared"
            % (DECLARED_COMPOSITION_CLASHSCORE_BAR, LOCAL_CONTACT_OVERLAP_A,
               LOCAL_CONTACT_BAR, LOCAL_CONTACT_BAR, AT_THE_BAR_CLASHSCORE,
               AT_THE_BAR_R_FREE, R_FREE_AGAINST_INPUT_KEY)),
        "zone_contacts_at_moved_atoms": (
            "FOR A CORRECTION BY ZONE REFINEMENT, AND DECIDING THERE: of "
            "the van der Waals contacts between heavy atoms with an "
            "overlap of at least %.1f A that involve at least one atom "
            "the operation moved, counted across the asymmetric unit, "
            "its symmetry images and its lattice translations on the "
            "cycle's input and on its result, at most %d WORSENED: a pair "
            "is worsened where it is new on the result or its overlap is "
            "deeper on the result by more than %.1f A, compared at %d "
            "decimals. Every worsened pair is named, with whether its "
            "partner is a symmetry mate. The net change in the number of "
            "pairs is reported and does not decide, so a contact that "
            "disappears does not pay for one that appears or deepens. "
            "The moved atoms are read from the two files. A count that "
            "cannot be made leaves the cycle NOT JUDGED. It decides "
            "alongside the clashscore, which does not see symmetry "
            "mates, and is not demoted where the clashscore passes. It "
            "places no hydrogens, skips polar pairs at hydrogen-bond "
            "distance and uses this package's heavy-atom radii, so its "
            "members are not a validation report's clash list; the "
            "criterion is a difference between two files measured by one "
            "instrument"
            % (ZONE_CONTACT_OVERLAP_A, ZONE_CONTACT_BAR,
               ZONE_CONTACT_DEEPEN_A, ZONE_CONTACT_DECIMALS)),
        "zone_targets_closer_to_the_ideal": (
            "FOR A CORRECTION BY ZONE REFINEMENT, AND DECIDING THERE: "
            "every restraint the operation targeted has a lower |Z| "
            "against the monomer library on the result than on the "
            "cycle's input, compared on the unrounded values the "
            "operation records. Reaching TARGET_Z or clearing the "
            "report's bar is recorded and does not decide. A target "
            "whose Z was not recorded on both files leaves the cycle NOT "
            "JUDGED"),
        "zone_restraints_kept_inside_collateral_z": (
            "FOR A CORRECTION BY ZONE REFINEMENT, AND DECIDING THERE: no "
            "restraint of the refined zone, and no peptide-link "
            "restraint (the link's angles and its C-N bond) of the zone "
            "and its two junctions, goes from |Z| <= %.1f on the cycle's "
            "input to |Z| > %.1f on the result, as the operation "
            "recorded them. A restraint that could not be compared on "
            "both files leaves the cycle NOT JUDGED. Omega is recorded "
            "as a dihedral, carries no Z and is not compared"
            % (ZONE_COLLATERAL_Z, ZONE_COLLATERAL_Z)),
    },
    "r_free_policy": (
        "R-FREE IS OPTIONAL HERE, AND WHERE IT IS MEASURED IT DECIDES. "
        "It is not in `PRIMARY_CRITERIA`, so `driver.REQUIRE` does not "
        "carry it and a cycle is judged where it was not measured. The "
        "reason is the one given for the local counts: R-free needs a "
        "refinement program and a free set, and on a machine with "
        "neither every cycle would be NOT JUDGED and the loop would be a "
        "refusal. THE INTERVAL IS COMPUTED FOR EVERY CYCLE. Where the "
        "caller supplies no `r_free_interval`, `driver.iterate` calls "
        "`paired.free_set_interval` on the cycle's before and after map "
        "coefficients: the free reflections are resampled with "
        "replacement, both models on the same indices, and the bar is "
        "half the width of the 95 per cent interval of the difference. "
        "Each row records the interval and its source under "
        "`r_free_interval`. The free reflections are those with the "
        "free-flag value the refinement program used, read from its "
        "log, which REFMAC switches from 0 to 1 where the class 0 holds "
        "most reflections. No interval is computed where either model "
        "carries no map coefficients, or where no calculated-amplitude "
        "definition can be read or reproduces the refinement program's "
        "printed R-free within `paired.REPRODUCES_WITHIN`. Where both "
        "R-free values were measured and a definition was compared and "
        "none reproduced the printed value, the bar is the FALLBACK, "
        "the package's declared R-free tolerance "
        "(`endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`), and the row's "
        "source and reason say it is the fallback and why no interval "
        "was computed; with no map coefficients, or no definition that "
        "could be compared, there is no bar; and an exception inside "
        "the interval computation leaves the cycle NOT JUDGED with the "
        "exception named. Where either model carries no recalculated R-free "
        "there is nothing to compare and the change is UNDECIDED. Where "
        "a bar exists R-free decides: a rise past it "
        "REJECTS; a refinement that clears no validation outlier "
        "REJECTS on any rise; a standard-geometry correction reports a "
        "rise against its own input as ADVISORY; and every cycle is also "
        "compared with the run's input on the paired interval for that "
        "pair, and REJECTS past it, while a comparison with the input that "
        "could not be made is reported as NOT COMPARED. WHATEVER THE "
        "OPERATION, a cycle whose R-free is more than "
        "`R_FREE_AGAINST_INPUT_MAX_RISE` above the run's input REJECTS "
        "(criteria version 14, `R_FREE_AGAINST_INPUT_KEY`); where either "
        "R-free is missing, or the two were read in different file forms, "
        "that bar is not applied and the record says so. A caller for "
        "whom R-free IS "
        "mandatory passes `require=('r_free',)`, which is satisfied by a "
        "comparison having happened and not by its coming out one way."),
    "reject_and_roll_back_when": "any accept condition fails",
    "the_primary_criteria_must_be_evaluated": (
        "a caller passing `require` gets `accepted: false` and "
        "`not_judged: true` when a required criterion was not compared. "
        "Nothing was measured there, which is not a pass, and a cycle "
        "nothing judged must not be kept as though it had been"),
    "stop_when": {
        "converged": "no target qualifies under the refit's acceptance",
        "rejected": "a cycle was rolled back; a second attempt would "
                    "differ only by the map, which the rejected cycle "
                    "did not change",
        "oscillating": "the set of residues moved repeats a set moved in "
                       "an earlier cycle",
        "budget": ("max_cycles cycles wrote a model that was kept, or "
                   "the ceiling on all cycles was reached"),
        # Each of the states below is one the loop arrives at, and each
        # is named rather than folded into `converged`, which is a
        # statement about the structure and would be false of them.
        "not_judged": "a cycle's primary criteria were not measured, so "
                      "nothing was established about it. Continuing "
                      "would stack unjudged writes",
        # Every phase has been left and the caller is still offering
        # work that none of them owns. That is a gap in the phase
        # table rather than a statement about the structure, and it is
        # worded that way so a reader does not take it for a verdict
        # on the model.
        "phases_exhausted":
            "the deciding caller offered an operation that no "
            "remaining phase owns, so the run has passed through "
            "every phase of the pipeline. This describes the phase "
            "table, not the structure: an operation owned by no phase "
            "is a gap in the table",
        "maps_stale": "the operation is scored on a map, and the map "
                      "cannot be recomputed from the new coordinates, "
                      "so a further cycle would be scored against the "
                      "previous conformation",
        # A decline is not a failure. An operation that refuses because
        # the evidence does not license the move has done its job, so
        # it is reported apart from an operation that raised.
        "declined_on_evidence":
            "the operation declined every site it was given, because the "
            "evidence did not license the move. Nothing was written and "
            "nothing is wrong: this is the gate working, and it is NOT "
            "the same as the operation failing",
        "operation_failed": "the operation raised. Nothing is concluded "
                            "from a cycle that did not complete",
        # A tool the run needs is absent or fails on a known-good input.
        # Every later cycle would meet the same fault, so the run stops,
        # and the stop says it is the machine and not the structure.
        "environment_failed": (
            "an operation failed for a reason the run's environment "
            "carries: a tool absent, unable to start, or failing on a "
            "known-good input. Nothing is concluded about the structure"),
        "decision_refused": (
            "the deciding caller proposed a decision that cannot be "
            "executed, and then proposed nothing else, or the same one "
            "again. Nothing was applied by a refused decision and "
            "nothing is established about the structure by it"),
        "caller_stopped": "the deciding caller proposed no further "
                          "operation. That is the caller's statement "
                          "about what to do next and not a measurement "
                          "of the structure",
        # The end of the package's own policy, told apart from a caller
        # that decides for itself. `policy.chooser()` declares it, and
        # the run then ends here when the policy has nothing further to
        # offer, whatever the last cycle's outcome was.
        "routes_exhausted": (
            "the package's own policy proposed no further operation: "
            "every route it proposes for the state in hand has been run "
            "in this log or refused. That is the end of the pipeline, "
            "and the run completed. Whether any operation failed on the "
            "way is recorded separately, under `operations_failed`"),
    },
    "what_is_not_optimised_by_the_refit": [
        "r_free", "clashing_pairs", "rotamer_outliers",
        "clashscore", "rotamer_outlier_percent"],
    "what_is_optimised_by_the_refit": ["2mFo-DFc at the moved atoms"],
    "the_judge_is_local": ("R-free, clash count and rotamer count are "
                           "computed here. They are proxies for the "
                           "wwPDB report and are not it"),
}


def criteria(r_free_max_rise=None) -> dict:
    """The criteria a run registers and is judged by, at its bar on R-free
    against the run's input.

    At the default bar this is `CRITERIA` itself. At another bar the
    statement of that criterion and the R-free policy state the bar the
    run was given, with the default beside it, so the registration and
    the readable log describe the bar the run applied, and `register`
    refuses to continue a run directory under a different bar. A bar
    outside the allowed range raises `ValueError`
    (`resolve_r_free_max_rise`).
    """
    bar = resolve_r_free_max_rise(r_free_max_rise)
    if bar == R_FREE_AGAINST_INPUT_MAX_RISE:
        return CRITERIA
    c = _copy.deepcopy(CRITERIA)
    c["accept_a_cycle_when"][R_FREE_AGAINST_INPUT_KEY] = (
        _against_input_criterion(bar)
        + ". The bar is the one this run was given (`r_free_max_rise`); "
          "the default is %.4f" % R_FREE_AGAINST_INPUT_MAX_RISE)
    name = "`R_FREE_AGAINST_INPUT_MAX_RISE`"
    policy = c["r_free_policy"]
    if policy.count(name) != 1:
        raise RuntimeError(
            "the R-free policy no longer names %s once, so the bar this "
            "run was given cannot be stated in it" % name)
    c["r_free_policy"] = policy.replace(
        name, "%.4f (the bar this run was given; the default, %s, is %.4f)"
        % (bar, name, R_FREE_AGAINST_INPUT_MAX_RISE))
    return c

#: Every criterion, as data, so the judge walks a table rather than
#: carrying a branch per quantity. A criterion added to `CRITERIA` and
#: not added here would go unevaluated, which a control asserts against,
#: and a reader can print what is compared without reading the code that
#: compares it.
#:
#: `tolerance` is a rise that is not acted on. `0` for a count, where a
#: rise of one is a rise. `molprobity.TOLERANCE` for the two MolProbity
#: quantities, because both programs print two decimals and two values
#: each rounded to `0.01` can differ by `0.01` while the underlying
#: values are equal. What that bar costs is stated in
#: `depverdict.validate.molprobity`: a genuine rise of `0.01` or less is
#: invisible, because the programs do not report it.
#:
#: What selects on each quantity is named per operation, because whether
#: a quantity took part in choosing an operation is a property of that
#: operation. The coordinate-writing operations a row names refuse their
#: own write on clashscore and the rotamer percentage at
#: `molprobity.TOLERANCE`, and `rotamer.propose` has rotalyze choose its
#: target set. For the gated operations the judge's two primary criteria
#: re-apply the test the operation's own gate already applied to the
#: same pair of files. For the remaining operations MolProbity chooses
#: no target: density and the validation report do that.
#:
#: `selects_for_operations` is checked against the catalogue by
#: `tests/test_cycle.py`, which derives the set from each operation's
#: own signature and call sites.
MEASURES = (
    {"key": "clashscore", "name": "clashscore",
     "tolerance": _mp.TOLERANCE, "primary": True,
     "measured_by": "molprobity.clashscore via depverdict.validate.molprobity",
     "selects_for_operations": (
         "real_space.torsion_refit", "coot_rsr.all_atom_refit",
         "refine.place_waters", "refine.external.solve",
         "geometry.declash"),
     "checked_after_for_operations": (
         "every operation. For those named above this re-applies the "
         "test the operation's own pre-write gate applied to the same "
         "pair of files, so on a gated write it can refuse nothing the "
         "gate accepted except through the programs' own run-to-run "
         "variation",)},
    {"key": "rotamer_outlier_percent", "name": "rotamer outliers (%)",
     "tolerance": _mp.TOLERANCE, "primary": True,
     "measured_by": "molprobity.rotalyze via depverdict.validate.molprobity",
     "selects_for_operations": (
         "real_space.torsion_refit", "coot_rsr.all_atom_refit",
         "refine.place_waters", "refine.external.solve",
         "rotamer.propose", "geometry.declash"),
     "checked_after_for_operations": (
         "every operation. For the first four this re-applies their own "
         "pre-write gate; for `rotamer.propose` rotalyze chose the "
         "target set, so this quantity selected what was attempted",)},
    {"key": "clashing_pairs", "name": "clashing pairs (local count)",
     "tolerance": 0, "primary": False,
     "measured_by": "depverdict.refine.cycle.clashing_pairs",
     "selects_for_operations": (),
     "checked_after_for_operations": (
         "every operation. No operation's gate runs it, so its "
         "comparison is not a second reading of a test already applied. "
         "R-free is the other criterion here that no gate runs. It "
         "reaches a verdict where the cycle's free-set interval exists "
         "and is UNDECIDED where none does (see "
         "CRITERIA['r_free_policy']), so this count is the one of the "
         "two compared on every cycle that measures it. It places no "
         "hydrogens and is a declared lower bound",)},
    {"key": "total_validation_outliers",
     "name": "total validation outliers",
     "tolerance": None, "primary": False,
     "measured_by": (
         "the sum of three counts on one model: MolProbity's own "
         "contact list, rotalyze's outliers and ramalyze's outliers, "
         "counted by depverdict.refine.cycle.molprobity_clashes, "
         "rotamer_outliers and ramachandran_outliers"),
     "evaluated_by": (
         "`refinement_rule`, because it is a sum compared as a whole "
         "and it DECIDES only for a refinement. The generic loop is "
         "per quantity against a fixed tolerance and would fail a local "
         "correction on it, which is not the rule"),
     "selects_for_operations": (),
     "checked_after_for_operations": (
         "every operation. It decides for an operation judged as a "
         "refinement and is reported for every other",)},
    {"key": STANDARD_GEOMETRY_KEY,
     "name": "polymer standard-geometry outliers (local count)",
     "tolerance": None, "primary": False,
     "measured_by": "depverdict.validate.standard_geometry.count",
     "evaluated_by": (
         "`judge`, from the comparison the caller passes as "
         "`standard_geometry_count`, because both models are counted by "
         "one external program run and the count decides only for a "
         "refinement"),
     "selects_for_operations": (),
     "checked_after_for_operations": (
         "every operation judged as a refinement. The aligned restraint "
         "library the refinement is run with and this count share Engh "
         "and Huber 2001 as their reference, so a fall is partly by "
         "construction; clashscore, rotamers and R-free are the "
         "independent evidence",)},
    {"key": "rotamer_outliers", "name": "rotamer outliers (local count)",
     "tolerance": 0, "primary": False,
     "measured_by": ("molprobity.rotalyze via "
                     "depverdict.geometry.rotamer.evaluate, counted by "
                     "depverdict.refine.cycle.rotamer_outliers"),
     "selects_for_operations": ("rotamer.propose",),
     "checked_after_for_operations": (
         "every operation. It is the SAME PROGRAM as "
         "`rotamer_outlier_percent` read a different way, a count of "
         "residues rather than a percentage, so it is not a second "
         "instrument for rotamers and the two cannot disagree "
         "independently",)},
    # R-free is last so that the insertion order of `verdicts` is
    # unchanged, and it declares its own evaluator so the generic loop
    # skips it: the comparison is three-valued against a per-run
    # interval and the loop is two-valued against a fixed tolerance.
    # `tolerance` stays None because the bar is the free set's own
    # resampling interval, which is supplied per run and is not a
    # module constant.
    {"key": "r_free", "name": "R-free",
     "tolerance": None, "primary": False,
     "measured_by": ("the refinement program, on reflections held out "
                     "of refinement, read from "
                     "state.JUDGING_QUANTITIES"
                     "['global_fit.recalculated.r_free']"),
     "evaluated_by": (
         "the R-free branch of `judge`, because the comparison is "
         "three-valued against a per-run interval and the generic loop "
         "is two-valued against a fixed tolerance"),
     "selects_for_operations": (),
     "checked_after_for_operations": (
         "every operation, and resolvable where an interval exists: "
         "the caller's, or the one the driver computes from the cycle's "
         "own free set. See CRITERIA['r_free_policy']",)},
    # Evaluated by its own branch after every rule that demotes a
    # verdict to advisory, so the generic loop skips it and no demotion
    # reaches it (criteria version 14).
    {"key": R_FREE_AGAINST_INPUT_KEY,
     "name": "R-free against the run's input",
     "tolerance": None, "primary": False,
     "measured_by": ("the refinement program, zero cycles, on the run's "
                     "input and on the cycle's result, read from "
                     "state.JUDGING_QUANTITIES"
                     "['global_fit.recalculated.r_free'] of each"),
     "evaluated_by": (
         "the against-input branch of `judge`, because its bar is the "
         "run's `r_free_max_rise` (by default "
         "`R_FREE_AGAINST_INPUT_MAX_RISE`) against a model the cycle did "
         "not start from, and it is evaluated after the rules that demote "
         "a verdict to advisory so that it decides for every operation"),
     "selects_for_operations": (),
     "checked_after_for_operations": (
         "every operation whose result and whose run input both carry a "
         "recalculated R-free. No operation selects on it",)},
    # Last, and evaluated by its own branch, so the generic loop skips it
    # and the order of every other verdict is unchanged.
    {"key": "declared_composition",
     "name": "agreement with the declared component",
     "tolerance": None, "primary": False,
     "measured_by": (
         "depverdict.refine.composition.agreement on the model the cycle "
         "wrote: depverdict.ligand.stereo.assess at a ligand, and the "
         "signed chiral volume at the C-alpha against the monomer "
         "library's declared sign at a residue"),
     "evaluated_by": (
         "the declared-composition branch of `judge`, because it is "
         "three-valued (agrees, differs, could not be measured) and it "
         "DECIDES only for an operation whose claim is "
         "`declared_composition`"),
     # Every operation that declares the claim chooses its sites by this
     # quantity, so it is selected on by claim rather than by name.
     "selects_for_operations": (),
     "selected_by_claim": CLAIM_DECLARED_COMPOSITION,
     "checked_after_for_operations": (
         "only the operations whose claim is `declared_composition`. "
         "It is the measurement their correction is about, so for them "
         "it is not independent of the operation: the other "
         "conditions, R-free and the clashscore against the paired twin "
         "and of the twin against the cycle's input, are",)},
    # Last, and evaluated by its own branch, so the generic loop skips it
    # and the order of every other verdict is unchanged.
    {"key": "zone_contacts_at_moved_atoms",
     "name": "contacts at the atoms the zone refinement moved, symmetry "
             "mates included, that worsened",
     "tolerance": None, "primary": False,
     "measured_by": (
         "depverdict.refine.cycle.zone_contacts on the cycle's input and "
         "its result: geometry.fix._overlaps over heavy atoms, symmetry "
         "images and lattice translations included, at the atoms that "
         "differ between the two files; a pair is worsened where it is "
         "new on the result or deeper by more than "
         "ZONE_CONTACT_DEEPEN_A"),
     "evaluated_by": (
         "the zone branch of `judge`, because it is evaluated only for a "
         "correction by zone refinement and a count that cannot be made "
         "leaves the cycle NOT JUDGED"),
     "selects_for_operations": (),
     "checked_after_for_operations": (
         "only a cycle whose operation record carries a correction by "
         "zone refinement (`geometry.angle` and `geometry.bond` at a "
         "standard amino acid). No operation selects on it",)},
    {"key": "zone_targets_closer_to_the_ideal",
     "name": "targeted restraints of the zone refinement closer to the "
             "library's ideal",
     "tolerance": None, "primary": False,
     "measured_by": (
         "depverdict.refine.cycle.zone_geometry over the operation "
         "record: each targeted restraint's unrounded Z against the "
         "library on the cycle's input and on its result, as "
         "geometry.fix.op_zone measured them"),
     "evaluated_by": (
         "the zone branch of `judge`, because it is evaluated only for a "
         "correction by zone refinement and a measurement that was not "
         "made leaves the cycle NOT JUDGED"),
     "selects_for_operations": (),
     "checked_after_for_operations": (
         "only a cycle whose operation record carries a correction by "
         "zone refinement. The operation targets this quantity, so it is "
         "not independent of it: it states that the correction moved "
         "its target toward the ideal, and the criteria the operation "
         "does not optimise decide whether that cost anything",)},
    {"key": "zone_restraints_kept_inside_collateral_z",
     "name": "restraints and peptide links of the zone refinement kept "
             "inside the collateral bar",
     "tolerance": None, "primary": False,
     "measured_by": (
         "depverdict.refine.cycle.zone_geometry over the operation "
         "record: the restraints of the zone and the peptide-link "
         "restraints of the zone and its two junctions that "
         "geometry.fix.op_zone recorded as going from inside "
         "COLLATERAL_Z to past it, and those it could not compare"),
     "evaluated_by": (
         "the zone branch of `judge`, because it is evaluated only for a "
         "correction by zone refinement and a measurement that was not "
         "made leaves the cycle NOT JUDGED"),
     "selects_for_operations": (),
     "checked_after_for_operations": (
         "only a cycle whose operation record carries a correction by "
         "zone refinement. No operation selects on it",)},
)

#: The criteria a driver requires to have been evaluated before it keeps
#: a cycle. They are MolProbity's two quantities. Density and the
#: validation report choose what is attempted, and the part MolProbity
#: takes for each operation is named on its `MEASURES` row. The local
#: counts are not required: on a machine without CCP4 they are the only
#: thing measurable, and a cycle resting on them alone is reported as
#: NOT JUDGED rather than as judged by a weaker instrument.
#:
#: R-free is not required either, as a matter of policy. See
#: CRITERIA['r_free_policy'].
PRIMARY_CRITERIA = tuple(m["key"] for m in MEASURES if m["primary"])

#: The criteria read from MolProbity's programs. Where the before and the
#: after measurement were not made by one copy of MolProbity, these are
#: not compared and the cycle is NOT JUDGED: two builds need not give one
#: model the same number. See `validate.molprobity.same_copy`.
MOLPROBITY_CRITERIA = ("clashscore", "rotamer_outlier_percent",
                       "rotamer_outliers", "total_validation_outliers")

#: The record keys that come from MolProbity's programs. A measurement
#: that names no copy and carries one of these cannot be shown to share
#: a copy with the other side.
MOLPROBITY_KEYS = ("clashscore", "rotamer_outlier_percent",
                   "rotamer_outliers", "molprobity_clashes",
                   "ramachandran_outliers")

#: A clashing pair, in Angstrom of van der Waals overlap. The same value
#: the geometry operations use, so the orchestrator and the operation it
#: drives cannot disagree about what a clash is.
from ..geometry.fix import CLASH  # noqa: E402  (re-exported deliberately)

#: The default budget: how many cycles may write a model that is kept in
#: one run (version 15). A write rolled back does not count.
MAX_CYCLES = 20

#: All cycles, kept, rolled back, declined or empty, are capped at this
#: multiple of the budget, so a run cannot go on proposing writes the
#: judge refuses.
CYCLE_CEILING_FACTOR = 4


class CycleAborted(RuntimeError):
    """A cycle could not be completed, so nothing is concluded from it."""


def register(out_dir: str, model: str, mtz: str, *,
             r_free_max_rise=None, **extra) -> dict:
    """Write the criteria to disk before the first cycle runs.

    A criterion that exists only in the code that applies it is a
    criterion a reader cannot tell was fixed in advance.

    `r_free_max_rise` is the run's bar on R-free against the run's input
    (`resolve_r_free_max_rise`; `None` is the default). The criteria are
    registered at that bar (`criteria`) and the bar is recorded under
    `r_free_max_rise`, so a run continued in the same directory under a
    different bar is refused as a change of criteria.
    """
    crit = criteria(r_free_max_rise)
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reg = {"what_this_is": "criteria registered before any cycle ran",
           "criteria": crit, "clash_overlap_A": CLASH,
           "max_cycles": MAX_CYCLES, "model": str(model), "mtz": str(mtz),
           "r_free_max_rise": r_free_max_rise_record(r_free_max_rise),
           **extra}
    p = out / "cycle_registration.json"
    if p.exists():
        prior = json.loads(p.read_text())
        if prior.get("criteria") != crit:
            raise CycleAborted(
                f"{p} registers criteria that differ from the ones in this "
                f"code at this run's bar on R-free against the run's input "
                f"({resolve_r_free_max_rise(r_free_max_rise):.4f}). A run "
                f"cannot be continued under changed criteria: "
                f"start a new directory, or state which run the old one was.")
    p.write_text(json.dumps(reg, indent=2) + "\n")
    return reg


def clashing_pairs(model: str) -> dict:
    """Every van der Waals overlap past CLASH, over the whole model.

    Counted with the same measure the refitting uses to decide, and
    including contacts within a residue, because a torsion change is
    exactly what moves a side-chain atom against its own backbone, and
    a count that excluded them would not see such a clash.
    """
    from ..geometry import fix as _fix
    from .. import symmetry

    st = gemmi.read_structure(str(model))
    st.setup_entities()
    ns = symmetry.neighbor_search(st, 5.0)
    # Built once: the pairs bonded through a declared link, which are
    # bonds and not contacts.
    linked = _fix.linked_pairs(st)
    pairs: dict = {}
    for ch in st[0]:
        for res in ch:
            who: dict = {}
            ov = _fix._overlaps(st, list(res), res, ns=ns,
                                chain_name=ch.name, linked=linked,
                                partners=who)
            icode = (res.seqid.icode or "").strip()
            for key, d in ov.items():
                if d <= CLASH:
                    continue
                # One contact, one entry. Every residue is queried, so a
                # contact between two residues is found from each end,
                # and keying on the querying residue alone would count it
                # twice. The identity of a contact is its two atoms, in a
                # fixed order.
                me = (ch.name, res.seqid.num, icode, key[0], key[1])
                other = tuple(who[key]) + (key[2], key[3])
                ident = (tuple(sorted((me, other))), key[4] != 0)
                pairs[ident] = max(pairs.get(ident, 0.0), round(d, 3))
    return {"n": len(pairs), "worst": max(pairs.values(), default=0.0),
            "n_pairs_bonded_through_a_declared_link_and_not_counted":
                len(linked),
            "measure": (f"van der Waals overlap > {CLASH} A, heavy atoms, "
                        f"each contact counted once, pairs bonded through "
                        f"a declared link excluded"),
            "caveat": ("hydrogens are not placed, so a polar contact at "
                       "2.5 A is indistinguishable here from a hydrogen "
                       "bond and is not counted. A LOWER BOUND, and the "
                       "wwPDB report, which places hydrogens, is the "
                       "authority")}


def molprobity_clashes(model: str, copy: dict | None = None) -> dict:
    """How many clashes MolProbity lists for this model, with hydrogens.

    The count of the program's own contact list, which is what its
    clashscore is a rate of. A count, because the total a refinement is
    judged on is a sum of counts and a rate cannot be added to one.
    `copy` is the MolProbity copy to run; without one the default is
    chosen.
    """
    from ..validate import molprobity as _mpx
    got = _mpx.clash_pairs(str(model), **({"copy": copy} if copy else {}))
    if got.get("state") not in (None, "MEASURED"):
        raise RuntimeError(
            f"MolProbity's contact list was not measured: "
            f"{got.get('why') or got.get('state')}")
    return {"n": int(got["n_pairs"]),
            "rows_unparsed": got.get("rows_unparsed"),
            "molprobity_copy": (got.get("molprobity_copy") or {}).get("label"),
            "measure": "MolProbity's own contact list, hydrogens placed",
            # The members, so a difference between two models can name
            # the contacts and not only count them: each pair as its two
            # atoms (`chain/number code atom`, with the alternate location
            # where MolProbity gives one) and the overlap in Angstrom.
            "pairs": [[_contact_atom(p, 0), _contact_atom(p, 1),
                       p.get("overlap")] for p in got.get("pairs") or []]}


def _contact_atom(pair: dict, i: int) -> str:
    """One atom of a MolProbity contact, as `chain/number code atom`,
    the number followed by its insertion code where it carries one."""
    c, n, a = pair["atoms_at"][i]
    names = pair.get("resnames")
    code = (str(names[i]) if names else
            str(pair["residues"][i]).split("/", 1)[-1][:3])
    ic = (pair.get("icodes") or ["", ""])[i] or ""
    alt = (pair.get("altloc") or ["", ""])[i]
    return f"{c}/{n}{ic} {code} {a}" + (f" alt {alt}" if alt else "")


def _contact_atom_key(text: str):
    """`(chain, number, insertion code, atom)` of an atom written by
    `_contact_atom`, or None where it does not read."""
    try:
        chain, rest = str(text).split("/", 1)
        num_ic, _code, atom = rest.split()[:3]
    except ValueError:
        return None
    i = 1 if num_ic[:1] == "-" else 0
    while i < len(num_ic) and num_ic[i].isdigit():
        i += 1
    num, ic = num_ic[:i], num_ic[i:]
    try:
        return chain, int(num), ic, atom
    except ValueError:
        return None


#: What the local contact check counts, printed beside its figures.
LOCAL_CONTACTS_MEANS = (
    "the clash contacts in MolProbity's own contact list (molprobity."
    "clashscore, the judge's copy, hydrogens placed) with an overlap of at "
    "least %.1f A, the clashscore's definition, that involve at least one "
    "atom the correction moved, as the operation's record names them "
    "(`moved_atoms`: the atoms the operation itself wrote at a new position, "
    "with their hydrogens; an atom of the residue or component that only "
    "the cycle's local refinement moves afterwards is not in that set, on "
    "either model); counted once per pair on the corrected model and on its "
    "paired twin" % LOCAL_CONTACT_OVERLAP_A)


def local_contacts(corrected: dict | None, twin: dict | None,
                   moved: dict | None) -> dict:
    """The contacts at the atoms a correction moved, on the corrected
    model and on its paired twin (`LOCAL_CONTACTS_MEANS`).

    `corrected` and `twin` are measurements carrying MolProbity's own
    contact list under `secondary_detail.molprobity_clashes`
    (`molprobity_clashes`), and `moved` is the operation's `moved_atoms`
    record: `chain`, `seqid`, `icode` and the atom names under `atoms`.

    Returns `counted`; where True, `corrected` and `twin` (each `n` and its
    `pairs`, every member listed), `difference` (the corrected model's
    count less the twin's), `added` and `gone` (pairs on one and not the
    other), and `below_overlap`, the local members MolProbity listed under
    the overlap bar, which are not counted.

    ON NOTHING: no moved atom named, a list not recorded on either model,
    a list with a row its reader could not read, and two lists from
    different MolProbity copies each return `counted: False` with
    `why_not`. That is NOT JUDGED for the rule, never a count of none.
    """
    out = {"counted": False, "what_this_is": LOCAL_CONTACTS_MEANS,
           "overlap_at_least_A": LOCAL_CONTACT_OVERLAP_A,
           "bar": LOCAL_CONTACT_BAR, "moved_atoms": moved}
    atoms = list((moved or {}).get("atoms") or [])
    if not atoms:
        out["why_not"] = ("the operation's record names no atom the "
                          "correction moved, so no contact can be told to "
                          "be at one")
        return out
    try:
        site = (str(moved["chain"]), int(moved["seqid"]),
                str(moved.get("icode") or ""))
    except (KeyError, TypeError, ValueError):
        out["why_not"] = ("the operation's record names the moved atoms "
                          "without their chain and residue number")
        return out
    keys = {site + (str(a),) for a in atoms}
    lists, copies = {}, {}
    for side, m in (("corrected", corrected), ("twin", twin)):
        d = (((m or {}).get("secondary_detail") or {})
             .get("molprobity_clashes"))
        if not isinstance(d, dict) or not isinstance(d.get("pairs"), list):
            out["why_not"] = (
                f"MolProbity's contact list was not recorded on the {side} "
                f"model (the secondary counts were not measured, or the "
                f"list was not made), so the contacts at the moved atoms "
                f"cannot be counted")
            return out
        if d.get("rows_unparsed"):
            out["why_not"] = (
                f"{d['rows_unparsed']} row(s) of MolProbity's contact list "
                f"on the {side} model could not be read, and a row not "
                f"read may be a contact at a moved atom")
            return out
        lists[side], copies[side] = d["pairs"], d.get("molprobity_copy")
    if copies["corrected"] != copies["twin"]:
        out["why_not"] = (
            f"the two contact lists come from different MolProbity copies "
            f"({copies['corrected']!r} and {copies['twin']!r}), so their "
            f"counts are not comparable")
        return out
    counted, below = {}, {}
    for side, pairs in lists.items():
        got, low = {}, []
        for p in pairs:
            k1, k2 = _contact_atom_key(p[0]), _contact_atom_key(p[1])
            if k1 is None or k2 is None:
                out["why_not"] = (
                    f"a member of MolProbity's contact list on the {side} "
                    f"model does not name its atoms ({p!r})")
                return out
            if k1 not in keys and k2 not in keys:
                continue
            member = {"atoms": sorted([str(p[0]), str(p[1])]),
                      "overlap_A": p[2]}
            if p[2] is None or float(p[2]) < LOCAL_CONTACT_OVERLAP_A:
                low.append(member)
                continue
            got[tuple(member["atoms"])] = member
        counted[side], below[side] = got, low
    c, t = counted["corrected"], counted["twin"]
    out.update({
        "counted": True,
        "corrected": {"n": len(c), "pairs": [c[k] for k in sorted(c)]},
        "twin": {"n": len(t), "pairs": [t[k] for k in sorted(t)]},
        "difference": len(c) - len(t),
        "added": [c[k] for k in sorted(set(c) - set(t))],
        "gone": [t[k] for k in sorted(set(t) - set(c))],
        "below_overlap": below})
    return out


def ramachandran_outliers(model: str, copy: dict | None = None) -> dict:
    """How many residues are Ramachandran outliers, by ramalyze.

    `copy` is the MolProbity copy to run; without one the default is
    chosen.
    """
    from ..validate import molprobity as _mpx
    got = _mpx.ramachandran_outliers(str(model),
                                     **({"copy": copy} if copy else {}))
    return {"n": int(got["n_outliers"]),
            "molprobity_copy": (got.get("molprobity_copy") or {}).get("label"),
            "n_residues": got["n_residues"],
            "residues": [r["residue"] for r in got["outliers"]],
            "measure": "molprobity.ramalyze"}


#: The key `depverdict.geometry.rotamer.evaluate` returns its rows under.
#: Named here so the read is by one name rather than by a chain of
#: fallbacks ending in an empty list. Such a chain reports `n: 0` for
#: every model when no key matches, and a criterion whose two sides are
#: always zero passes every comparison.
ROTAMER_ROWS_KEY = "rows"


#: The SUMMARY line `molprobity.rotalyze` ends its output with, and the
#: percentage it states. A full output without it was cut short.
ROTAMER_SUMMARY_RE = re.compile(r"^SUMMARY:\s*([0-9.]+)%\s*outliers")


def _has_protein_side_chain(model) -> bool:
    """Whether any residue is an amino acid with a side chain beyond
    CB, the residues a rotamer evaluator scores."""
    import gemmi
    try:
        st = gemmi.read_structure(str(model))
    except Exception:                                      # noqa: BLE001
        # Unreadable here: eligibility is not decided, and the evaluator
        # measures or refuses the model itself.
        return True
    for ch in st[0]:
        for r in ch:
            info = gemmi.find_tabulated_residue(r.name)
            if (info is not None and info.is_amino_acid()
                    and r.name not in ("GLY", "ALA")):
                return True
    return False


def rotamer_outliers(model: str, copy: dict | None = None) -> dict:
    """How many side chains are rotamer outliers, by the local evaluator.

    The count is taken from the program's FULL output, which prints a row
    for every scored residue, as the rows marked outlier. The
    outliers-only output prints no row at all on a model with no outlier,
    which the evaluator rightly refuses as nothing measured, so a model
    with none could not be judged.

    A lookup returning nothing is an error and not a skip. The row key is
    read by name and its absence raises, rather than falling through to a
    default that reports a clean model; an output with no row raises in
    the evaluator; an output without the program's SUMMARY line was cut
    short and raises; and a SUMMARY percentage that disagrees with the
    counted rows about whether there are any outliers raises. `copy` is
    the MolProbity copy the evaluator runs; without one it runs
    `molprobity.rotalyze` by name.
    """
    from ..geometry import rotamer as _rot
    kw = {"copy": copy} if copy else {}
    if not _has_protein_side_chain(model):
        # Not a failed measurement: the criterion has no member here,
        # and both arms of a comparison read the same.
        return {"n": 0, "n_scored": 0, "applicable": False,
                "summary": None, "evaluator_version": None,
                "molprobity_copy": (copy or {}).get("label"),
                "residues": [],
                "why": "the model carries no protein side chain, so "
                       "the rotamer criterion does not apply"}
    ev = _rot.evaluate(str(model), **kw)
    if ROTAMER_ROWS_KEY not in ev:
        raise CycleAborted(
            f"the rotamer evaluator returned a record with no "
            f"{ROTAMER_ROWS_KEY!r} key (it carries "
            f"{sorted(ev)}), so the number of outliers was NOT measured. "
            f"This is not zero outliers.")
    summary = ev.get("summary")
    m = ROTAMER_SUMMARY_RE.match(str(summary or ""))
    if m is None:
        raise CycleAborted(
            f"the rotamer evaluator's output on {model} carries no "
            f"SUMMARY line the program ends with (read: {summary!r}), so "
            f"it may have been cut short and the number of outliers was "
            f"NOT measured. This is not zero outliers.")
    rows = ev[ROTAMER_ROWS_KEY]
    outliers = [k for k, v in rows.items()
                if isinstance(v, dict) and v.get("outlier") is True]
    # Compared at the two decimals the program prints: one outlier in a
    # very large model prints as 0.00%, which is agreement.
    _rows_pct = round(100.0 * len(outliers) / max(len(rows), 1), 2)
    if (float(m.group(1)) > 0) != (_rows_pct > 0):
        raise CycleAborted(
            f"the rotamer evaluator's SUMMARY on {model} states "
            f"{m.group(1)}% outliers and {len(outliers)} of {len(rows)} "
            f"row(s) are marked outlier, so the rows and the program's own "
            f"count disagree and the number of outliers was NOT measured.")
    # The rows are keyed by (chain, seqid, icode, altloc, comp) and the
    # value carries the score. The names are taken from the key, because
    # the value does not repeat the residue.
    names = []
    for k in outliers:
        if isinstance(k, (tuple, list)) and len(k) >= 2:
            names.append(f"{k[0]}/{k[1]}{(k[2] or '').strip() if len(k) > 2 else ''}")
        else:
            names.append(str(k))
    return {"n": len(outliers),
            "n_scored": len(rows),
            "summary": summary,
            "evaluator_version": _rot.evaluator_version(**kw),
            "molprobity_copy": (copy or {}).get("label"),
            "measured_by": (f"depverdict.geometry.rotamer.evaluate()"
                            f"[{ROTAMER_ROWS_KEY!r}], the rows marked "
                            f"outlier, with the program's SUMMARY line"),
            "residues": sorted(names)}


def measure(model: str, r_free: float | None = None, *,
            molprobity: bool = True, timeout: int = 1800,
            report: str | None = None) -> dict:
    """Every quantity a cycle is judged on, measured on one model.

    None of them is the quantity the refitting optimises, which is what
    lets them judge it.

    The primary two are MolProbity's. `clashscore` and
    `rotamer_outlier_percent` come from `molprobity.clashscore` and
    `molprobity.rotalyze`, which agree with the wwPDB archive's report
    on the two structures compared to `0.11` and `0.00` of a clashscore
    unit and to `0.01` percentage points. The locally computed
    `clashing_pairs` and `rotamer_outliers` are kept and still judged,
    as secondary criteria, because they name the pairs and the residues
    and a single score does not. They are not independent instruments:
    the clash count places no hydrogens and is a lower bound.

    When MolProbity cannot run, the two primary keys are absent from the
    record rather than present and null, and `molprobity_measured` is
    false with the reason. An absent key is reported by `judge` as a
    criterion that was not evaluated, which is not a pass; a null would
    be reported as a comparison that could not be resolved, which is a
    different statement. A program that is present and fails raises,
    because a broken toolchain is a defect and not an environment to
    tolerate.

    One copy of MolProbity measures every MolProbity quantity here,
    chosen once by `validate.molprobity.select(report)`, and the record
    names it under `molprobity_copy`, which `judge` compares between
    the two sides of a cycle.
    """
    c = clashing_pairs(model)
    copy, unavailable = None, None
    if molprobity:
        try:
            copy = _mp.select(report)
        except _mp.MolprobityUnavailable as exc:
            unavailable = exc
    r = rotamer_outliers(model, copy=copy)
    out = {"model": str(model),
           "criteria_version": CRITERIA_VERSION,
           "clashing_pairs": c["n"], "worst_overlap_A": c["worst"],
           "rotamer_outliers": r["n"], "r_free": r_free,
           "clash_detail": c, "rotamer_detail": r}
    if not molprobity:
        out["molprobity_measured"] = False
        out["molprobity_not_measured_because"] = (
            "the caller asked for the local measures alone. The two "
            "primary criteria were NOT measured, so a cycle judged on "
            "this record has not been judged by the one instrument here "
            "that chooses no target")
        return out
    try:
        if copy is None:
            raise unavailable or _mp.MolprobityUnavailable(
                "no MolProbity copy was selected")
        mp = _mp.measure(str(model), timeout=timeout, copy=copy)
    except _mp.MolprobityUnavailable as exc:
        out["molprobity_measured"] = False
        out["molprobity_not_measured_because"] = (
            f"the MolProbity programs are not reachable here, so the two "
            f"primary criteria were NOT measured. This is not a pass: "
            f"{exc}")
        return out
    out["molprobity_measured"] = True
    out["molprobity_copy"] = mp["molprobity_copy"]
    out["clashscore"] = mp["clashscore"]
    out["rotamer_outlier_percent"] = mp["rotamer_outlier_percent"]
    out["molprobity"] = mp
    return out


def _fmt(v) -> str:
    """A count prints as a count and a MolProbity value as it is printed."""
    return str(v) if isinstance(v, int) else f"{float(v):.2f}"


def _twin_comparisons(before: dict, after: dict,
                      paired_twin: dict | None) -> dict:
    """The four deciding comparisons of the version 10 rule.

    The corrected model (`after`) against the paired twin, and the twin
    against the cycle's input (`before`), each on MolProbity's clashscore
    against `DECLARED_COMPOSITION_CLASHSCORE_BAR` and on R-free against the
    paired interval for that pair. Each difference is taken at the
    instrument's printed precision (`CLASHSCORE_DECIMALS`,
    `R_FREE_DECIMALS`).

    Returns `verdicts` (PASS, FAIL or UNDECIDED per key of
    `TWIN_COMPARISONS`), `reasons`, `not_established` (what leaves the
    cycle NOT JUDGED), `at_the_bar` (the keys whose deciding difference
    lies within `AT_THE_BAR_CLASHSCORE` or `AT_THE_BAR_R_FREE` of its bar)
    and `record`, the twin's figures and each comparison.

    ON NOTHING: an absent twin, one that did not run, one with no
    measurement, and one not shown to be the identical refinement
    (`same_keywords` not True) are each NOT JUDGED, never a pass, and no
    comparison is made.
    """
    tw = dict(paired_twin or {})
    tm = tw.get("measurement") if isinstance(tw.get("measurement"),
                                             dict) else None
    out = {"verdicts": {}, "reasons": [], "not_established": [],
           "at_the_bar": [],
           "record": {
               "supplied": bool(tw), "ran": tw.get("ran"),
               "measured": tm is not None,
               "model": tw.get("model"),
               "same_keywords": tw.get("same_keywords"),
               "clashscore": (tm or {}).get("clashscore"),
               "r_free": (tm or {}).get("r_free"),
               "interval_against_corrected":
                   tw.get("interval_against_corrected"),
               "interval_against_input": tw.get("interval_against_input"),
               "comparisons": {}}}
    why_not = None
    if not tw:
        why_not = "no paired twin was supplied"
    elif not tw.get("ran"):
        why_not = ("the paired twin did not run: "
                   + str(tw.get("why_not") or "no reason was recorded"))
    elif tm is None:
        why_not = ("the paired twin was not measured: "
                   + str(tw.get("why_not") or "no reason was recorded"))
    elif tw.get("same_keywords") is not True:
        why_not = ("the paired twin is not shown to be the correction's "
                   "refinement without the correction: its keyword file "
                   "and the correction's compare as "
                   + repr(tw.get("same_keywords")))
    if why_not is not None:
        out["not_established"].append("paired_twin")
        out["verdicts"]["paired_twin"] = "UNDECIDED"
        out["record"]["why_not"] = why_not
        out["reasons"].append(
            why_not + ", so the correction's cost cannot be told from its "
            "refinement's and the correction is NOT JUDGED. This is not a "
            "pass")
        return out
    names = dict(TWIN_COMPARISONS)
    copies = {
        "corrected": _mp.same_copy(tm, after, quantities=MOLPROBITY_KEYS),
        "input": _mp.same_copy(before, tm, quantities=MOLPROBITY_KEYS)}
    plan = (
        ("clashscore_against_twin", "clashscore", tm, after, "corrected"),
        ("r_free_against_twin", "r_free", tm, after, "corrected"),
        ("twin_clashscore_against_input", "clashscore", before, tm,
         "input"),
        ("twin_r_free_against_input", "r_free", before, tm, "input"))
    for key, q, lo, hi, pair in plan:
        b, a = lo.get(q), hi.get(q)
        entry = {"before": b, "after": a, "quantity": q}
        if q == "clashscore":
            entry["bar"] = DECLARED_COMPOSITION_CLASHSCORE_BAR
            entry["bar_is"] = "the clashscore bar of this rule"
            if not copies[pair]["comparable"] or b is None or a is None:
                out["verdicts"][key] = "UNDECIDED"
                out["not_established"].append(key)
                entry["verdict"] = "UNDECIDED"
                entry["why"] = (copies[pair]["why"]
                                if not copies[pair]["comparable"] else
                                "the clashscore was not measured on both")
                out["reasons"].append(
                    "%s was NOT COMPARED, so the correction is NOT "
                    "JUDGED: %s" % (names[key], entry["why"]))
                out["record"]["comparisons"][key] = entry
                continue
            d = round(float(a) - float(b), CLASHSCORE_DECIMALS)
            bar = DECLARED_COMPOSITION_CLASHSCORE_BAR
            verdict = "FAIL" if d > bar else "PASS"
            near = abs(d - bar) <= AT_THE_BAR_CLASHSCORE + 1e-9
            entry.update({"change": d, "verdict": verdict,
                          "at_the_bar": near})
            text = "%s %s -> %s (%+.2f, bar %.1f)" % (
                names[key], _fmt(b), _fmt(a), d, bar)
        else:
            iv = (tw.get("interval_against_corrected") if pair == "corrected"
                  else tw.get("interval_against_input"))
            entry["bar"] = iv
            _src = (tw.get("interval_against_corrected_source")
                    if pair == "corrected"
                    else tw.get("interval_against_input_source"))
            if isinstance(_src, dict) and _src.get("fallback") is True:
                entry["bar_is"] = str(_src.get("bar_is"))
                entry["bar_is_fallback"] = True
            else:
                entry["bar_is"] = ("half the width of the paired bootstrap "
                                   "95 per cent interval for this pair")
            if b is None or a is None:
                out["verdicts"][key] = "UNDECIDED"
                out["not_established"].append(key)
                entry.update({"verdict": "UNDECIDED",
                              "why": "R-free was not measured on both"})
                out["reasons"].append(
                    "%s was NOT COMPARED, so the correction is NOT "
                    "JUDGED: R-free was not measured on both" % names[key])
                out["record"]["comparisons"][key] = entry
                continue
            d = round(float(a) - float(b), R_FREE_DECIMALS)
            near = iv is not None and (
                abs(d - float(iv)) <= AT_THE_BAR_R_FREE + 1e-9)
            if d <= 0:
                verdict = "PASS"
            elif iv is None:
                verdict = "UNDECIDED"
            elif d > float(iv):
                verdict = "FAIL"
            else:
                verdict = "PASS"
            entry.update({"change": d, "verdict": verdict,
                          "at_the_bar": near})
            text = "%s %.4f -> %.4f (%+.4f, %s)" % (
                names[key], float(b), float(a), d,
                ("interval %.5f" % float(iv)) if iv is not None else
                "no paired interval")
            if verdict == "UNDECIDED":
                out["not_established"].append(key)
                text += (", a rise with no interval, so whether it is worse "
                         "beyond the interval is not established and the "
                         "correction is NOT JUDGED")
        out["verdicts"][key] = verdict
        if near:
            out["at_the_bar"].append(key)
            text += ". AT_THE_BAR"
        out["reasons"].append(text)
        out["record"]["comparisons"][key] = entry
    # The local contact check: the contacts at the atoms the correction
    # moved, on the corrected model against its paired twin.
    key = "local_contacts_against_twin"
    lc = local_contacts(after, tm, tw.get("moved_atoms"))
    out["record"]["local_contacts"] = lc
    entry = {"quantity": "local clash contacts",
             "bar": LOCAL_CONTACT_BAR,
             "bar_is": ("at most this many more on the corrected model "
                        "than on its paired twin")}
    if not lc["counted"]:
        out["verdicts"][key] = "UNDECIDED"
        out["not_established"].append(key)
        entry.update({"verdict": "UNDECIDED", "why": lc["why_not"]})
        out["reasons"].append(
            "%s was NOT COMPARED, so the correction is NOT JUDGED: %s"
            % (names[key], lc["why_not"]))
        out["record"]["comparisons"][key] = entry
        return out
    d = lc["difference"]
    verdict = "FAIL" if d > LOCAL_CONTACT_BAR else "PASS"
    near = d == LOCAL_CONTACT_BAR
    entry.update({"before": lc["twin"]["n"], "after": lc["corrected"]["n"],
                  "change": d, "verdict": verdict, "at_the_bar": near})
    text = "%s %d -> %d (%+d, bar %d)" % (
        names[key], lc["twin"]["n"], lc["corrected"]["n"], d,
        LOCAL_CONTACT_BAR)
    if lc["corrected"]["pairs"]:
        text += "; on the corrected model: " + "; ".join(
            "%s %s" % (" - ".join(p["atoms"]), p["overlap_A"])
            for p in lc["corrected"]["pairs"])
    out["verdicts"][key] = verdict
    if near:
        out["at_the_bar"].append(key)
        text += ". AT_THE_BAR"
    out["reasons"].append(text)
    out["record"]["comparisons"][key] = entry
    return out


def judge(before: dict, after: dict,
          r_free_interval: float | None = None, *,
          require: tuple = (), refinement: bool = False,
          standard_geometry: bool = False,
          against_input: dict | None = None,
          declared_composition: dict | None = None,
          paired_twin: dict | None = None,
          zone_contacts: dict | None = None,
          zone_geometry: dict | None = None,
          standard_geometry_count: dict | None = None,
          r_free_max_rise: float | None = None) -> dict:
    """Accept or reject one cycle, on quantities the refit did not optimise.

    Every verdict and every reason is computed from the two measurements
    this call is given.

    The criteria are walked from `MEASURES`, not written out here, so a
    criterion declared in `CRITERIA` is evaluated through the table.
    Each measure carries its own tolerance: `0` for a count and the
    programs' printed precision for MolProbity's two.

    Three outcomes per criterion. PASS and FAIL are comparisons. A
    criterion absent from both records was not evaluated at all, is
    listed in `not_evaluated` with the reason, and is not a pass. A
    criterion present on one side and absent on the other is UNDECIDED:
    something was measured and not compared, which is a different fact.

    `require` names criteria that must have been compared. Where one was
    not, `accepted` is false and `not_judged` is true, so a caller
    cannot keep a cycle on the strength of criteria it did not ask for.
    A compared but unresolvable criterion, which is what R-free is
    inside its interval, satisfies `require`: the question `require`
    answers is whether the comparison happened, not whether it came out
    one way.

    `refinement=True` applies the rule for a refinement (criteria version
    13): R-free, the total of validation outliers, the clashscore, the
    rotamer outlier percentage and, where `standard_geometry_count` is
    given, the local standard-geometry count each decide; any other
    individual score that worsened is ADVISORY. R-free fails a refinement
    on a rise past the cycle's interval and on a rise past
    `endtoend.ARCHIVE_TOLERANCE['DCC_Rfree']`. A cycle whose only compared
    criterion is R-free is reported as not judged.

    `standard_geometry_count` is `validate.standard_geometry.compare(...)`
    on the cycle's input and result. Compared, it FAILS a refinement where
    the count rose. Given and not compared, the criterion is NOT JUDGED.
    Not given, it is listed in `not_evaluated`; a caller for whom it is
    mandatory passes it in `require`, as the driver does for every
    refinement.

    ONE COPY. Where the two measurements were not made by one copy of
    MolProbity (`validate.molprobity.same_copy` over `MOLPROBITY_KEYS`),
    the criteria in `MOLPROBITY_CRITERIA` are NOT_JUDGED rather than
    compared, and the cycle is not judged and not accepted. Where
    neither measurement names a copy the check cannot be made, and
    `molprobity_copy_check` says so.

    `declared_composition`, for an operation whose claim is
    `declared_composition`, applies the rule for a correction toward the
    declared component. It is the measured agreement of the model the
    cycle wrote with that component, as `refine.composition.agreement`
    returns it: `agrees` is True, False or None (could not be measured),
    and any `density` it carries is copied into the record and never
    read. Under criteria version 10 the cost is judged against
    `paired_twin`, the measurement of the operation's paired baseline as
    `driver.paired_twin` builds it: `ran`, `same_keywords`, `measurement`
    (the twin's quantities, read as `before` and `after` are) and the two
    paired R-free intervals, `interval_against_corrected` for the twin and
    the corrected model and `interval_against_input` for the cycle's input
    and the twin. The cycle is kept when `agrees` is True, against the twin
    R-free is not worse beyond its pair's interval, the clashscore is
    not higher by more than `DECLARED_COMPOSITION_CLASHSCORE_BAR` and the
    clash contacts at the atoms the correction moved (`local_contacts`,
    over `paired_twin["moved_atoms"]`) number at most `LOCAL_CONTACT_BAR`
    more, and the twin against `before` meets the R-free and clashscore
    bars. A twin that is absent, unmeasured or not the identical
    refinement, and a contact list that cannot be read, leave the cycle
    NOT JUDGED. Every comparison of `before` with `after` is reported as
    advisory. Every record of this rule's figures is under
    `declared_composition`, so the record of any other operation's
    judgement is unchanged. Combined with `refinement` or
    `standard_geometry` it raises `ValueError`: the three rules disagree
    about what decides, and a cycle is judged under one.

    `zone_contacts` and `zone_geometry`, for a cycle whose operation
    corrected standard geometry by zone refinement, are
    `zone_contacts(input, result)` and `zone_geometry(record)`. Either
    one given brings in three criteria, each never demoted to advisory:
    `zone_contacts_at_moved_atoms` FAILS where more than
    `ZONE_CONTACT_BAR` pairs at the moved atoms worsened (new on the
    result, or deeper by more than `ZONE_CONTACT_DEEPEN_A`), naming every
    worsened pair; `zone_targets_closer_to_the_ideal` FAILS where a
    targeted restraint's |Z| against the library is not lower on the
    result; `zone_restraints_kept_inside_collateral_z` FAILS where a
    restraint or peptide-link restraint of a zone went from inside
    `ZONE_COLLATERAL_Z` to past it. A count or a measurement that was not
    made, including the other argument being absent, leaves the cycle NOT
    JUDGED with the reason.

    `r_free_max_rise` is the bar on R-free against the run's input
    (`against_input`), from 0 up to `endtoend.ARCHIVE_TOLERANCE
    ['DCC_Rfree']`. `None` applies the default,
    `R_FREE_AGAINST_INPUT_MAX_RISE`. A value outside that range raises
    `ValueError` before anything is judged. The bar applied is recorded
    under `r_free_against_input_bar["bar"]`, beside the default.
    """
    _bar = resolve_r_free_max_rise(r_free_max_rise)
    if declared_composition is not None and (refinement
                                             or standard_geometry):
        raise ValueError(
            "a cycle is judged under one rule: `declared_composition` was "
            "given with `refinement` or `standard_geometry`, and the rules "
            "disagree about what decides")
    copy_check = _mp.same_copy(before, after, quantities=MOLPROBITY_KEYS)
    copy_ok = bool(copy_check["comparable"])
    reasons, verdicts = [], {}
    compared, not_evaluated = [], {}
    direction = {"improved": [], "unchanged": [], "worsened": []}

    for m in MEASURES:
        # An entry declaring its own evaluator is not evaluated here.
        # This loop is two-valued against a fixed tolerance, `d > tol`
        # giving FAIL and anything else PASS. R-free is three-valued
        # against a per-run interval, so running it through here would
        # turn a rise inside the interval into a criterion met, where
        # nothing was resolved. Its tolerance is None for the same
        # reason, and `d > None` raises, so the skip is also what keeps
        # that from being reached.
        #
        # The entry is in the table so that it cannot be left
        # unevaluated by omission: every criterion announced in
        # `CRITERIA` then appears in `compared` or in `not_evaluated`.
        if m.get("evaluated_by"):
            continue
        key, name, tol = m["key"], m["name"], m["tolerance"]
        b, a = before.get(key), after.get(key)
        if key not in before and key not in after:
            not_evaluated[key] = (
                f"neither measurement carries {name}, so it was not "
                f"compared. NOTHING was established on this criterion "
                f"and it is not a pass")
            continue
        if not copy_ok and key in MOLPROBITY_CRITERIA:
            verdicts[key] = "NOT_JUDGED"
            reasons.append(f"{name} was not compared: {copy_check['why']}")
            continue
        if b is None or a is None:
            missing = [n for n, v in (("before", b), ("after", a))
                       if v is None]
            verdicts[key] = "UNDECIDED"
            reasons.append(
                f"{name} is absent from the {' and '.join(missing)} "
                f"measurement, so the two models were not compared on it")
            continue
        d = float(a) - float(b)
        verdicts[key] = "FAIL" if d > tol else "PASS"
        compared.append(key)
        if d > tol:
            direction["worsened"].append(key)
        elif d < -tol:
            direction["improved"].append(key)
        else:
            direction["unchanged"].append(key)
        bar = "" if tol == 0 else f", tolerance {tol}"
        delta = f"{d:+.0f}" if isinstance(b, int) and isinstance(a, int) \
            else f"{d:+.2f}"
        reasons.append(
            f"{name} {_fmt(b)} -> {_fmt(a)} ({delta}{bar})")

    # R-free is UNDECIDED when the free set cannot resolve the change.
    # Reported as UNDECIDED rather than PASS: nothing was established.
    # A free set of 801 reflections, as on one structure here, cannot
    # separate a real difference from zero.
    #
    # Three cases, not two, because "neither side measured it" and
    # "one side measured it" are different states and only the first is
    # an absence of measurement. The first goes to `not_evaluated` and
    # the second is UNDECIDED, so R-free appears once in the readable
    # log and `n_undecided` counts only criteria that were measured.
    if "r_free" not in before and "r_free" not in after:
        not_evaluated["r_free"] = (
            "neither measurement carries R-free, so it was not "
            "compared. NOTHING was established on this criterion and "
            "it is not a pass")
    elif before.get("r_free") is None or after.get("r_free") is None:
        verdicts["r_free"] = "UNDECIDED"
        reasons.append("R-free was not measured on both sides, so nothing "
                       "was compared")
    else:
        # Compared, whatever the comparison then establishes. `require`
        # asks whether the comparison happened, so a caller for whom
        # R-free is mandatory is satisfied by this and not by the
        # verdict coming out one way.
        compared.append("r_free")
        drf = after["r_free"] - before["r_free"]
        if r_free_interval is None:
            verdicts["r_free"] = "UNDECIDED"
            direction["unchanged"].append("r_free")
            reasons.append(f"R-free {before['r_free']:.4f} -> "
                           f"{after['r_free']:.4f} ({drf:+.4f}), with no "
                           f"interval, so whether the change is resolvable "
                           f"is not established")
        elif drf > r_free_interval:
            verdicts["r_free"] = "FAIL"
            direction["worsened"].append("r_free")
            reasons.append(f"R-free rises {drf:+.4f}, past the "
                           f"{r_free_interval:.4f} this free set resolves")
        elif abs(drf) <= r_free_interval:
            verdicts["r_free"] = "UNDECIDED"
            direction["unchanged"].append("r_free")
            reasons.append(f"R-free moves {drf:+.4f}, inside the "
                           f"{r_free_interval:.4f} this free set resolves, "
                           f"so the change is not resolvable either way")
        else:
            verdicts["r_free"] = "PASS"
            direction["improved"].append("r_free")
            reasons.append(f"R-free falls {drf:+.4f}, past the "
                           f"{r_free_interval:.4f} this free set resolves")

    # The local contact count does not overrule the clashscore. Where
    # the clashscore was compared and did not worsen, a rise in the
    # local count is reported and does not decide.
    advisory: dict = {}
    if verdicts.get("clashing_pairs") == "FAIL" \
            and verdicts.get("clashscore") == "PASS":
        verdicts["clashing_pairs"] = "ADVISORY"
        advisory["clashing_pairs"] = (
            "the local heavy-atom contact count rose and does not decide "
            "this cycle: MolProbity's clashscore, which places hydrogens, "
            "was compared on the same two models and did not worsen")
        reasons.append(advisory["clashing_pairs"])

    # The total of validation outliers, measured for every cycle and
    # deciding only for a refinement.
    rule = refinement_rule(before, after, r_free_interval)
    total_ok = bool(rule["total"].get("compared")) and copy_ok
    if total_ok:
        compared.append("total_validation_outliers")
    elif rule["total"].get("compared"):
        verdicts["total_validation_outliers"] = "NOT_JUDGED"
        reasons.append("the total of validation outliers was not "
                       "compared: " + copy_check["why"])
    else:
        not_evaluated["total_validation_outliers"] = rule["reasons"][0]
    if refinement:
        # A refinement is judged on each guarded quantity (criteria
        # version 13): clashscore, rotamer outlier percentage, R-free and
        # the standard-geometry count each decide, with the total. Every
        # other individual score that worsened is kept in the record as
        # advisory, with its numbers, so that a reader sees what moved.
        for key, verdict in list(verdicts.items()):
            if verdict == "FAIL" and key != "r_free" \
                    and key not in REFINEMENT_DECIDES_INDIVIDUALLY:
                verdicts[key] = "ADVISORY"
                advisory[key] = (
                    "worsened, and does not decide a refinement: the "
                    "clashscore, the rotamer outlier percentage, R-free, "
                    "the standard-geometry count and the total of "
                    "validation outliers do")
        if total_ok:
            verdicts["total_validation_outliers"] = (
                "FAIL" if rule["total"]["rose"] else "PASS")
        if rule["r_free"].get("compared"):
            verdicts["r_free"] = "FAIL" if rule["r_free"]["rose"] else (
                "PASS" if (rule["r_free"]["change"] or 0.0) <= 0
                else "UNDECIDED")
            # The archive comparison's own tolerance caps the rise a
            # refinement may spend, whatever the interval: a rise the free
            # set cannot resolve can still be one the archive reports as
            # worse.
            from .. import endtoend as _e2e
            _cap = float(_e2e.ARCHIVE_TOLERANCE["DCC_Rfree"])
            if round(float(rule["r_free"]["change"] or 0.0),
                     R_FREE_DECIMALS) > _cap:
                verdicts["r_free"] = "FAIL"
                reasons.append(
                    "R-free rises %+.4f, past %.4f, the archive "
                    "comparison's own R-free tolerance, which caps what a "
                    "refinement may spend" % (rule["r_free"]["change"],
                                              _cap))
        # NO GAIN, NO COST. A rise inside the interval is not a measured
        # loss of fit, so a refinement that clears outliers may spend it.
        # A refinement that clears none has bought nothing with it, and
        # repeated, each step stays inside its own interval while R-free
        # drifts up.
        if total_ok and rule["r_free"].get("compared"):
            _gain = int(rule["total"]["before"]) - int(rule["total"]["after"])
            if _gain <= 0 and (rule["r_free"]["change"] or 0.0) > 0:
                verdicts["r_free"] = "FAIL"
                reasons.append(
                    "R-free rises %+.4f and the refinement clears no "
                    "validation outlier (%d -> %d), so the rise buys "
                    "nothing" % (rule["r_free"]["change"],
                                 rule["total"]["before"],
                                 rule["total"]["after"]))
        reasons.extend(r for r in rule["reasons"] if r not in reasons
                       and (total_ok or not r.startswith(
                           "total validation outliers")))
    elif total_ok:
        verdicts["total_validation_outliers"] = "REPORTED"
        reasons.append(rule["reasons"][0])

    # AGAINST THE INPUT. The cycle's R-free is compared with the run's
    # input on the paired interval for that pair, so a drift made of
    # steps each inside its own interval is caught when the sum is not.
    _ai = against_input or {}
    # TWO FIGURES READ FROM DIFFERENT FILES ARE NOT COMPARED. Where the
    # input and the result were given to the refinement program in
    # different forms (`against_input["not_comparable"]`, set where one
    # was read through a PDB-format copy), both comparisons with the input
    # are made as for a missing figure, with that reason.
    _not_comparable = _ai.get("not_comparable")
    if _not_comparable:
        _ai = {**_ai, "before": None, "after": None}
    # A comparison that was owed and could not be made is named, so a
    # row whose input carries no R-free does not read as having passed.
    against_input_not_compared = None
    if _not_comparable:
        against_input_not_compared = (
            "R-free against the input was NOT COMPARED: "
            + str(_not_comparable) + ". This is not a pass")
        reasons.append(against_input_not_compared)
    elif against_input is not None and (_ai.get("before") is None
                                        or _ai.get("after") is None):
        _unmeasured = [w for k, w in (("before", "the run's input"),
                                      ("after", "this cycle's model"))
                       if _ai.get(k) is None]
        against_input_not_compared = (
            "R-free against the input was NOT COMPARED: no R-free was "
            "measured for " + " or ".join(_unmeasured) + ", so the "
            "comparison every cycle owes the run's input did not happen. "
            "This is not a pass")
        reasons.append(against_input_not_compared)
    if _ai.get("before") is not None and _ai.get("after") is not None:
        _d_in = float(_ai["after"]) - float(_ai["before"])
        if _ai.get("interval") is not None:
            if _d_in > float(_ai["interval"]):
                verdicts["r_free"] = "FAIL"
                reasons.append(
                    "R-free against the input rises %+.4f (%.4f -> %.4f), "
                    "past the %.4f the free set resolves for that pair"
                    % (_d_in, float(_ai["before"]), float(_ai["after"]),
                       float(_ai["interval"])))
            else:
                reasons.append(
                    "R-free against the input moves %+.4f, inside the %.4f "
                    "the free set resolves for that pair"
                    % (_d_in, float(_ai["interval"])))
        else:
            reasons.append(
                "R-free against the input moves %+.4f; no interval for "
                "that pair, so the comparison does not decide" % _d_in)
    # A CORRECTION TOWARD THE DECLARED COMPONENT (criteria version 10).
    # The chemistry decides that the model is corrected: it has to agree
    # with the component it names. The cost is judged against the paired
    # twin, the cycle's input through the identical coordinates-only local
    # refinement without the correction, so the refinement's own effect is
    # measured apart from the correction's: the corrected model against
    # the twin, and the twin against the cycle's input, each on R-free and
    # the clashscore. Every comparison of the input with the corrected
    # model is reported, and a FAIL among them is ADVISORY. Density is
    # copied into the record and never read.
    composition = None
    composition_missing: list = []
    if declared_composition is not None:
        _dc = dict(declared_composition)
        # R-free against the run's input rose past its pair's interval
        # where the cycle's own pair did not: named as such, reported.
        _rb, _ra = before.get("r_free"), after.get("r_free")
        _against_failed = verdicts.get("r_free") == "FAIL" and (
            _rb is None or _ra is None or r_free_interval is None
            or float(_ra) - float(_rb) <= float(r_free_interval))
        for key, verdict in list(verdicts.items()):
            if verdict == "FAIL":
                verdicts[key] = "ADVISORY"
                advisory[key] = (
                    "worsened from the cycle's input to the corrected "
                    "model, and does not decide a correction toward the "
                    "declared component: agreement with the component and "
                    "the comparisons with the paired twin do")
        reasons.append(
            "the comparisons of the cycle's input with the corrected model "
            "above are reported and do not decide a correction toward the "
            "declared component (criteria version %d); agreement with the "
            "component and the comparisons with the paired twin below do"
            % CRITERIA_VERSION)
        # (1) Agreement, measured on the model the cycle wrote.
        _agrees = _dc.get("agrees")
        if _agrees is True or _agrees is False:
            verdicts["declared_composition"] = "PASS" if _agrees else "FAIL"
            compared.append("declared_composition")
            reasons.append(
                "the corrected model %s the declared component%s"
                % ("agrees with" if _agrees else "does NOT agree with",
                   (": " + str(_dc.get("summary"))) if _dc.get("summary")
                   else ""))
        else:
            verdicts["declared_composition"] = "UNDECIDED"
            composition_missing.append("declared_composition")
            reasons.append(
                "agreement with the declared component could not be "
                "measured, so the correction is NOT JUDGED: "
                + str(_dc.get("why") or "no reason was recorded"))
        # (2) and (3): against the paired twin, and the twin against the
        # cycle's input, each on the clashscore and on R-free.
        _twin = _twin_comparisons(before, after, paired_twin)
        composition_missing.extend(_twin["not_established"])
        for _k, _v in _twin["verdicts"].items():
            verdicts[_k] = _v
            if _v in ("PASS", "FAIL"):
                compared.append(_k)
        reasons.extend(_twin["reasons"])
        if _against_failed:
            advisory["r_free_against_input"] = (
                "R-free against the run's input rose past the interval "
                "for that pair. Reported, and it does not decide a "
                "correction toward the declared component")
            reasons.append(advisory["r_free_against_input"])
        composition = {
            "agrees": _agrees,
            "measured": {k: v for k, v in _dc.items() if k != "density"},
            "rule": ("criteria version %d: against the paired twin"
                     % CRITERIA_VERSION),
            "clashscore_bar": DECLARED_COMPOSITION_CLASHSCORE_BAR,
            "paired_twin": _twin["record"],
            "at_the_bar": list(_twin["at_the_bar"]),
            "not_established": list(composition_missing),
            "density_reported": _dc.get("density"),
            "density_is": ("measured and reported, never the reason a "
                           "correction toward the declared component is "
                           "kept or rejected")}
    # THE CONTACTS AT A ZONE REFINEMENT'S MOVED ATOMS (version 11),
    # symmetry mates included. Deciding wherever it is given, and not
    # demoted where the clashscore passes, which cannot see a mate.
    zone_record, zone_missing, zone_why = None, [], []
    geometry_record = None
    if zone_contacts is not None or zone_geometry is not None:
        _names = {m["key"]: m["name"] for m in MEASURES}

        def _not_compared(key, why):
            verdicts[key] = "UNDECIDED"
            zone_missing.append(key)
            zone_why.append("%s: %s" % (_names[key], why))
            reasons.append("%s was NOT COMPARED, so the correction is NOT "
                           "JUDGED: %s" % (_names[key], why))
        # (1) The contacts at the moved atoms that worsened.
        _zk = "zone_contacts_at_moved_atoms"
        zone_record = None if zone_contacts is None else dict(zone_contacts)
        if zone_contacts is None:
            _not_compared(_zk, "no contact count was given")
        elif not zone_contacts.get("counted"):
            _not_compared(_zk, zone_contacts.get("why_not"))
        elif not isinstance(zone_contacts.get("worsened"), list):
            _not_compared(_zk, "the count names no worsened pairs")
        else:
            _w = zone_contacts["worsened"]
            _d = int(zone_contacts["difference"])
            verdicts[_zk] = "FAIL" if len(_w) > ZONE_CONTACT_BAR else "PASS"
            compared.append(_zk)
            direction["worsened" if _w else "unchanged"].append(_zk)
            _txt = ("%s: %d pair(s) worsened, new or deeper by more than "
                    "%.1f A (bar %d); %d -> %d pairs in all (%+d, "
                    "reported)" % (
                        _names[_zk], len(_w), ZONE_CONTACT_DEEPEN_A,
                        ZONE_CONTACT_BAR, zone_contacts["before"]["n"],
                        zone_contacts["after"]["n"], _d))
            if _w:
                _txt += "; worsened: " + "; ".join(
                    _zone_pair_text(p) for p in _w)
            reasons.append(_txt)
        # (2) and (3): the geometry the zone corrections recorded.
        _tk = "zone_targets_closer_to_the_ideal"
        _ck = "zone_restraints_kept_inside_collateral_z"
        geometry_record = (None if zone_geometry is None
                           else dict(zone_geometry))
        if zone_geometry is None:
            _not_compared(_tk, "no zone geometry record was given")
            _not_compared(_ck, "no zone geometry record was given")
        else:
            _targets = zone_geometry.get("targets") or []
            _far = [t for t in _targets if not t.get("closer_to_the_ideal")]
            if _far:
                verdicts[_tk] = "FAIL"
                compared.append(_tk)
                direction["worsened"].append(_tk)
                reasons.append("%s: not closer for %s" % (
                    _names[_tk], "; ".join(
                        "%s |Z| %.2f -> %.2f" % (
                            t["where"], abs(t["z_before"]),
                            abs(t["z_after"])) for t in _far)))
            elif zone_geometry.get("targets_not_measured") or not _targets:
                _not_compared(_tk, "; ".join(
                    zone_geometry.get("targets_not_measured")
                    or [zone_geometry.get("why_not")
                        or "the record carries no target"]))
            else:
                verdicts[_tk] = "PASS"
                compared.append(_tk)
                direction["improved"].append(_tk)
                reasons.append("%s: %s" % (_names[_tk], "; ".join(
                    "%s |Z| %.2f -> %.2f" % (t["where"], abs(t["z_before"]),
                                             abs(t["z_after"]))
                    for t in _targets)))
            _pushed = zone_geometry.get("pushed") or []
            if _pushed:
                verdicts[_ck] = "FAIL"
                compared.append(_ck)
                direction["worsened"].append(_ck)
                reasons.append("%s: %d pushed from inside %.1f to past it: "
                               "%s" % (_names[_ck], len(_pushed),
                                       ZONE_COLLATERAL_Z,
                                       "; ".join(_pushed)))
            elif zone_geometry.get("restraints_not_measured") \
                    or not zone_geometry.get("n_zone_operations"):
                _not_compared(_ck, "; ".join(
                    zone_geometry.get("restraints_not_measured")
                    or [zone_geometry.get("why_not")
                        or "the record carries no zone correction"]))
            else:
                verdicts[_ck] = "PASS"
                compared.append(_ck)
                direction["unchanged"].append(_ck)
                reasons.append("%s: none pushed past %.1f" % (
                    _names[_ck], ZONE_COLLATERAL_Z))
    # STANDARD GEOMETRY IS CORRECTED, NOT WEIGHED AGAINST THE FIT. A
    # correction whose claim is a restraint is judged on geometry: an
    # R-free rise is reported and does not reject it, while a worse
    # clashscore, rotamer count or contact count still does.
    if standard_geometry and not refinement \
            and verdicts.get("r_free") == "FAIL":
        verdicts["r_free"] = "ADVISORY"
        advisory["r_free"] = (
            "rose, and does not decide a standard-geometry correction: "
            "standard geometry is corrected rather than weighed against "
            "the fit, so R-free against the cycle's input is reported and "
            "the geometry criteria decide. R-free against the run's input "
            "still decides (criteria version 14)")
        reasons.append(advisory["r_free"])
    # R-FREE AGAINST THE RUN'S INPUT DECIDES FOR EVERY OPERATION (criteria
    # version 14). Evaluated here, after the declared-composition and the
    # standard-geometry rules have demoted what they demote, under its own
    # key, so neither reaches it. The difference is taken at the printed
    # precision, so a rise equal to the bar in the printed digits is not
    # read as past it through the binary representation of the
    # subtraction.
    _rk = R_FREE_AGAINST_INPUT_KEY
    bar_record = {"bar": _bar, "default": R_FREE_AGAINST_INPUT_MAX_RISE,
                  "applied": False, "rise": None,
                  "input": (against_input or {}).get("before"),
                  "result": (against_input or {}).get("after"),
                  "why_not_applied": None}
    if against_input is None:
        bar_record["why_not_applied"] = (
            "the caller gave no measurement of the run's input, so R-free "
            "against the input was not compared and the %.4f bar was not "
            "applied; the cycle is judged by the other criteria" % _bar)
        not_evaluated[_rk] = bar_record["why_not_applied"]
    elif _not_comparable:
        bar_record["why_not_applied"] = (
            "%s, so the %.4f bar against the run's input was NOT APPLIED and "
            "the cycle is judged by the other criteria. This is not a pass "
            "on R-free" % (_not_comparable, _bar))
        not_evaluated[_rk] = bar_record["why_not_applied"]
        reasons.append(bar_record["why_not_applied"])
    elif _ai.get("before") is None or _ai.get("after") is None:
        bar_record["why_not_applied"] = (
            "R-free was not measured on %s, so the %.4f bar against the "
            "run's input was NOT APPLIED and the cycle is judged by the "
            "other criteria. This is not a pass on R-free"
            % (" or ".join(w for k, w in (("before", "the run's input"),
                                          ("after", "this cycle's result"))
                           if _ai.get(k) is None), _bar))
        not_evaluated[_rk] = bar_record["why_not_applied"]
        reasons.append(bar_record["why_not_applied"])
    else:
        _rise = round(float(_ai["after"]) - float(_ai["before"]),
                      R_FREE_DECIMALS)
        bar_record.update({"applied": True, "rise": _rise})
        compared.append(_rk)
        if _rise > _bar:
            verdicts[_rk] = "FAIL"
            direction["worsened"].append(_rk)
            reasons.append(
                "R-free against the run's input %.4f -> %.4f (%+.4f), past "
                "the %.4f a kept cycle may add to the input's R-free, "
                "whatever the operation"
                % (float(_ai["before"]), float(_ai["after"]), _rise, _bar))
        else:
            verdicts[_rk] = "PASS"
            direction["improved" if _rise < 0 else "unchanged"].append(_rk)
            reasons.append(
                "R-free against the run's input %.4f -> %.4f (%+.4f), "
                "within the %.4f a kept cycle may add to the input's R-free"
                % (float(_ai["before"]), float(_ai["after"]), _rise, _bar))
    # THE STANDARD-GEOMETRY COUNT (criteria version 13).
    _sgk = STANDARD_GEOMETRY_KEY
    _sg = standard_geometry_count
    if _sg is None:
        not_evaluated[_sgk] = (
            "no standard-geometry count was supplied, so it was not "
            "compared. NOTHING was established on this criterion and it "
            "is not a pass")
    elif not _sg.get("compared"):
        verdicts[_sgk] = "NOT_JUDGED"
        reasons.append("the standard-geometry count was not compared: "
                       + str(_sg.get("why_not")))
    else:
        compared.append(_sgk)
        _d = int(_sg["after"]) - int(_sg["before"])
        if _d > 0:
            direction["worsened"].append(_sgk)
        elif _d < 0:
            direction["improved"].append(_sgk)
        else:
            direction["unchanged"].append(_sgk)
        _txt = ("polymer standard-geometry outliers (local count) %d -> %d "
                "(%+d; %d new, %d gone)" % (
                    _sg["before"], _sg["after"], _d,
                    len(_sg.get("new") or []), len(_sg.get("gone") or [])))
        if refinement:
            verdicts[_sgk] = "FAIL" if _d > 0 else "PASS"
        else:
            verdicts[_sgk] = "REPORTED"
        reasons.append(_txt)
    failed = [k for k, v in verdicts.items() if v == "FAIL"]
    missing_required = [k for k in require if k not in compared]
    if composition_missing:
        missing_required = sorted(set(missing_required)
                                  | set(composition_missing))
    if zone_missing:
        missing_required = sorted(set(missing_required) | set(zone_missing))
    if refinement and not rule["compared"]:
        # Not judged, and so not kept, on an absent count. The rule for
        # a refinement needs R-free and all three counts on both models.
        missing_required = sorted(set(missing_required) | {
            k for k, part in (("total_validation_outliers", rule["total"]),
                              ("r_free", rule["r_free"]))
            if not part.get("compared")})
    # R-free alone is not a judgement. R-free enters `compared` before
    # any comparison resolves, so a record carrying it and nothing else
    # would satisfy `bool(compared)` with its only verdict UNDECIDED and
    # no criterion resolved. `require` guards against that only for a
    # caller that passes it, and it defaults to empty: `gate.cycle_judge`
    # lists `before` and `after` as required and `require` among the
    # optional arguments at `[]`. Every other criterion enters `compared`
    # only after a PASS or a FAIL is computed, so a comparison on one
    # that is not R-free is one that resolved. R-free does not stand in
    # for the others: a cycle that added 15 clashing pairs and 4 rotamer
    # outliers moved R-free by +0.0004.
    judged_on_r_free_alone = bool(compared) and set(compared) <= {
        "r_free", R_FREE_AGAINST_INPUT_KEY}
    not_judged = (bool(missing_required) or judged_on_r_free_alone
                  or not copy_ok)
    accepted = bool(compared) and not failed and not not_judged
    return {"accepted": accepted, "verdicts": verdicts,
            "judged_as": ("a refinement: R-free, the clashscore, the "
                          "rotamer outlier percentage, the polymer "
                          "standard-geometry count and the total of "
                          "validation outliers each do not get worse"
                          if refinement else
                          "a correction toward the declared component, "
                          "against its paired twin: the corrected model "
                          "agrees with it; against the twin, R-free is not "
                          "worse beyond the pair's interval and the "
                          "clashscore is not higher by more than %.1f, and "
                          "the clash contacts at the atoms it moved number "
                          "at most %d more; and the twin against the "
                          "cycle's input meets the same two bars"
                          % (DECLARED_COMPOSITION_CLASHSCORE_BAR,
                             LOCAL_CONTACT_BAR)
                          if composition is not None else
                          "a standard-geometry correction by zone "
                          "refinement: every targeted restraint's |Z| "
                          "against the library is lower, no restraint of "
                          "the zone or peptide-link restraint goes from "
                          "inside %.1f to past it, no geometry criterion "
                          "got worse, and at most %d contacts at the atoms "
                          "it moved, symmetry mates included, are new or "
                          "deeper by more than %.1f A; R-free against "
                          "the cycle's input reported, and against the "
                          "run's input it rises by no more than %.4f"
                          % (ZONE_COLLATERAL_Z, ZONE_CONTACT_BAR,
                             ZONE_CONTACT_DEEPEN_A, _bar)
                          if standard_geometry
                          and (zone_record is not None
                               or geometry_record is not None)
                          else
                          "a standard-geometry correction: no geometry "
                          "criterion got worse; R-free against the cycle's "
                          "input reported, and against the run's input it "
                          "rises by no more than %.4f" % _bar
                          if standard_geometry else
                          "a local correction: no criterion the operation "
                          "does not optimise got worse"),
            "refinement_rule": rule,
            "declared_composition": composition,
            "zone_contacts": zone_record,
            "zone_geometry": geometry_record,
            "standard_geometry_count": _sg,
            "r_free_against_input_bar": bar_record,
            "advisory": advisory,
            "criteria_version": CRITERIA_VERSION,
            "failed_criteria": failed, "reasons": reasons,
            "n_undecided": sum(1 for v in verdicts.values()
                               if v == "UNDECIDED"),
            "compared": compared,
            "n_compared": len(compared),
            "not_evaluated": not_evaluated,
            "direction": direction,
            "required": list(require),
            "required_but_not_compared": missing_required,
            "not_judged": not_judged,
            "judged_on_r_free_alone": judged_on_r_free_alone,
            "against_input_not_compared": bool(against_input_not_compared),
            "against_input_not_compared_because": against_input_not_compared,
            "molprobity_copy_check": copy_check,
            "why_not_judged": (
                None if not not_judged else
                ("the before and after measurements were not made by one "
                 "copy of MolProbity, so its criteria were not compared: "
                 + copy_check["why"]) if not copy_ok else
                "R-free was the only criterion compared, and a cycle "
                "judged on R-free alone is not judged: every other "
                "criterion here was never evaluated, and R-free's own "
                "verdict is UNDECIDED unless an interval was supplied"
                if judged_on_r_free_alone and not missing_required else
                "these criteria were required and were not compared, so "
                "nothing was established about this cycle: "
                + ", ".join(missing_required)
                + ("; for the zone refinement, " + "; ".join(zone_why)
                   if zone_missing else "")),
            "nothing_was_compared": not compared,
            "what_acceptance_means": (
                "no criterion the refitting does not optimise got worse. "
                "It does not mean the model improved: an UNDECIDED "
                "criterion established nothing and is counted here, a "
                "criterion in `not_evaluated` was never compared at all, "
                "and `direction` says how many actually moved")}
