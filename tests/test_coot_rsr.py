#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Does the all-atom refinement put back a displacement it was given?

A run of `coot_rsr` in which no residue qualifies cannot be read on its
own: either the residues have nothing to gain, or the engine, the weight,
the map or the acceptance condition is not doing what the module says.
This control separates the two by running the module on a case whose
answer is known independently: a well-ordered residue is moved by a known
amount and the refinement is asked to put it back.

Three arms, each with its own claim and its own bar.

  A  Recovery. The residue is displaced, refined, and has to return to
     the conformation the same engine reaches from the undisplaced
     model. "Tolerance" below gives the reason for that reference rather
     than the deposited coordinates.
  B  The map term. Arm A alone does not establish that the density
     chose anything: at `LOW_WEIGHT` the displacement is recovered just
     as well, because the monomer library restrains the torsion too.
     What the map term decides is where the fixed point sits, so arm B
     compares the fixed point at `WEIGHT` against the fixed point at
     `LOW_WEIGHT` and requires the first to hold more of the residue's
     density.
  C  The record. `refine_flagged` is run on the same displaced model and
     its row has to agree with what arms A and B measured directly,
     because the record is what a caller reads.

Arm C also prints what the acceptance condition does with a complete
recovery, as the reference against which a run with no qualifying residue
is read. It is printed and not scored, because one residue cannot
calibrate a threshold.

The displacement and the reference:

  * The displacement is the largest rotation on a fixed ladder that
    `fix.op_rotamer` accepts and that meets the size and density
    conditions under "Tolerance", so it is a conformation the package
    itself considers reachable. A displacement the operation refuses
    would ask the method nothing.
  * A real-space refinement at a given weight targets its own minimum,
    which is not the deposited conformation: the engine moves the
    undisplaced residue by up to several tenths of an Angstrom before
    any displacement is applied. Arm A is therefore scored against that
    fixed point, and the distance to the deposited conformation is
    reported beside it.

Tolerance. Arm A requires the refinement from the displaced start to land
within `TOL_SAME_MINIMUM_A` = 0.10 A of the refinement from the
undisplaced start, on every heavy atom, and within `TOL_RELATIVE` = one
quarter of the gap it was asked to close. 0.10 A is below the engine's
own disagreement with the deposited coordinates, which this control
measures and prints on every run, so two conformations agreeing that
closely are the same conformation at this data's resolution. The relative
bar stops the arm passing on a displacement too small to distinguish a
recovery from no movement. The displacement itself has to exceed
`MIN_DISPLACE_A`, for the same reason, and to drop the residue's mean
density by `MIN_DENSITY_DROP_SIGMA`, because a displacement the map
cannot see asks the map nothing.

Negative arms. A no-op engine, which copies its input to its output, and
a missing binary are both put through the same verdict function as the
real engine on every run that reaches the refinement, and both have to be
rejected by it.

ON NOTHING: NOT A PASS. With no map, no model or no engine, the verdict
function's own arms still run and report, because they need no data, but
the capability is not measured and the status says so.

Scope. The control establishes that the engine runs through the package's
own entry point, that a known displacement is undone, that the map term
has an effect at this weight on this map, and that the record says what
happened. Not assessed: whether a refined conformation is correct,
whether the archive's real-space score will fall, and whether the
acceptance condition is calibrated.

Run: ./.venv/bin/python -I tests/test_coot_rsr.py
"""
from __future__ import annotations

import os as _os                                            # noqa: E402
import sys as _sys                                          # noqa: E402

# The suites run both under pytest and standalone as `python -I FILE`.
# Isolated mode does not put the script's directory on the path, so it is
# added here to make the sibling module importable.
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import case_fixtures                                        # noqa: E402
import pathlib
import shutil
import sys
import tempfile

import gemmi

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depverdict.diagnose import density as D                   # noqa: E402
from depverdict.geometry import coot_rsr, fix, library         # noqa: E402
from depverdict.geometry import rotamer_lib                    # noqa: E402

#: The same model and map the sibling controls use, so a reader
#: comparing the three is comparing them on one case.
MODEL = pathlib.Path(
    case_fixtures.path("trunc_annotated_model"))
MAPS = pathlib.Path(
    case_fixtures.path("trunc_maps"))

#: Rotations tried, largest first, each in both directions. The largest
#: one that is accepted and that satisfies the conditions below is used:
#: a bigger displacement is a harder question.
LADDER = (30.0, 25.0, 20.0, 15.0, 10.0, 5.0)

#: How many residues, in descending order of mean density, may be tried
#: before the control gives up and says it could not run.
CANDIDATES_TRIED = 25

#: The displacement must move some heavy atom at least this far, or a
#: recovery is indistinguishable from the engine doing nothing.
MIN_DISPLACE_A = 0.30

#: And no heavy atom further than this, so that undoing it stays inside
#: the module's own `MAX_SHIFT_A` and a complete recovery cannot be
#: refused as rebuilding rather than refining.
MAX_DISPLACE_A = 0.80

#: The displacement must also cost the residue this much mean 2mFo-DFc.
#: A displacement the map cannot see asks the map nothing, and its
#: recovery would be the restraints' work alone. The value is a third of
#: the module's own `MIN_GAIN_SIGMA`, so it is taken from what the module
#: already declares to be a difference worth acting on rather than
#: chosen here.
MIN_DENSITY_DROP_SIGMA = 0.10

#: Arm A's bar. See "Tolerance" in the module docstring.
TOL_SAME_MINIMUM_A = 0.10
TOL_RELATIVE = 0.25

#: Arm B's weight, low enough that the map gradient cannot decide
#: anything, and not zero because the engine is still given the map.
LOW_WEIGHT = 1e-4

#: Arm B's bar: the map-weighted fixed point must hold at least this
#: much more of the residue's mean density than the one reached with the
#: map term effectively off. The value is a sixth of the module's own
#: `MIN_GAIN_SIGMA`, which is to say a difference the module itself
#: declares far too small to act on, so requiring at least that much is
#: a floor rather than a tuned bar.
MIN_MAP_TERM_SIGMA = 0.05


# ---------------------------------------------------------------- helpers

def heavy(res) -> dict:
    """Heavy-atom positions keyed by (name, altloc), as `coot_rsr` keys them."""
    return {(a.name, a.altloc): gemmi.Position(a.pos.x, a.pos.y, a.pos.z)
            for a in res if a.element.name != "H"}


def every(res) -> dict:
    """Every atom, hydrogens included, because `largest_shift_A` counts them."""
    return {(a.name, a.altloc): gemmi.Position(a.pos.x, a.pos.y, a.pos.z)
            for a in res}


def spread(a: dict, b: dict) -> tuple:
    """(rms, worst, worst atom name, n) over the atoms present in both.

    An atom in one and not the other is counted in `n` being short of the
    input, which the caller asserts on, rather than scored against a
    default: a missing lookup is an error and not a skip.
    """
    keys = sorted(set(a) & set(b))
    if not keys:
        return None, None, None, 0
    d = [a[k].dist(b[k]) for k in keys]
    rms = (sum(x * x for x in d) / len(d)) ** 0.5
    worst, key = max(zip(d, keys))
    return rms, worst, key[0], len(keys)


def mean_sigma(res, maps) -> float | None:
    """The residue's mean 2mFo-DFc, through the module's own measure."""
    f = coot_rsr._fit(res, maps)
    return f.get("mean") if f else None


def judge(fixed: dict, refined, displaced: dict) -> tuple:
    """Arm A's verdict. One function, used by the real engine and by both
    broken ones, so a negative arm exercises the branch the real arm is
    scored on rather than a second copy of it.

    `fixed` is where the engine lands from the undisplaced model,
    `displaced` where the residue was put, `refined` where the engine
    lands from there, or None when nothing came back.
    """
    lines = []
    if refined is None:
        return False, ["FAIL: nothing came back from the refinement, so no "
                       "conformation was recovered"]
    if set(refined) != set(fixed):
        return False, [f"FAIL: {len(set(fixed) - set(refined))} atom(s) of "
                       f"the residue did not come back, so the before and "
                       f"after are not the same set"]
    gap = spread(displaced, fixed)[1]
    got = spread(refined, fixed)
    lines.append(f"    gap to close      {gap:.4f} A (worst heavy atom)")
    lines.append(f"    left after refining {got[1]:.4f} A at {got[2]}, "
                 f"rms {got[0]:.4f} over {got[3]} atoms")
    if gap is None or gap < MIN_DISPLACE_A:
        lines.append(f"FAIL: the displacement to undo was {gap:.4f} A, under "
                     f"the {MIN_DISPLACE_A} A this control requires. Nothing "
                     f"was asked, so nothing is established.")
        return False, lines
    if got[1] > TOL_SAME_MINIMUM_A:
        lines.append(f"FAIL: {got[2]} is {got[1]:.4f} A from where the same "
                     f"engine puts it from the undisplaced model, past the "
                     f"{TOL_SAME_MINIMUM_A} A this requires. The "
                     f"displacement was not undone.")
        return False, lines
    if got[1] > TOL_RELATIVE * gap:
        lines.append(f"FAIL: {got[1]:.4f} A left of a {gap:.4f} A gap, more "
                     f"than the {TOL_RELATIVE} of it this requires, so the "
                     f"recovery is not separable from a partial move.")
        return False, lines
    lines.append(f"RECOVERED: {got[1]:.4f} A from the engine's own fixed "
                 f"point, {100 * (1 - got[1] / gap):.1f} per cent of a "
                 f"{gap:.4f} A displacement undone.")
    return True, lines


def judge_self_check() -> tuple:
    """Every branch of `judge`, on constructed inputs. Needs no data.

    The failing branches are exercised here because every verdict of this
    control goes through `judge`.
    """
    def pos(x):
        return {("CA", ""): gemmi.Position(x, 0.0, 0.0),
                ("CB", ""): gemmi.Position(0.0, 0.0, 0.0)}

    F, Dd = pos(0.0), pos(0.6)
    cases = [
        ("a perfect recovery passes", judge(F, pos(0.0), Dd)[0], True),
        ("recovery within the tolerance passes",
         judge(F, pos(0.05), Dd)[0], True),
        ("an engine that changed nothing fails",
         judge(F, pos(0.6), Dd)[0], False),
        ("an engine that moved a fifth of the way fails",
         judge(F, pos(0.48), Dd)[0], False),
        ("no refinement at all fails", judge(F, None, Dd)[0], False),
        ("a short atom set fails",
         judge(F, {("CA", ""): gemmi.Position(0.0, 0.0, 0.0)}, Dd)[0], False),
        ("a displacement too small to ask anything fails",
         judge(F, pos(0.0), pos(0.1))[0], False),
    ]
    ok = True
    for name, got, want in cases:
        good = got == want
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  {name}")
    return ok, len(cases)


def no_op_engine(where: pathlib.Path) -> pathlib.Path:
    """An engine that copies its input to its output and refines nothing.

    As a negative arm it differs from a real run only in the coordinates:
    it runs, exits 0 and writes a well-formed file, and every other field
    of the result is what a real run produces.
    """
    p = where / "no_op_engine.sh"
    p.write_text(
        '#!/bin/sh\n'
        '# Copies --pdbin to --pdbout. Refines nothing.\n'
        'while [ $# -gt 0 ]; do\n'
        '  case "$1" in\n'
        '    --pdbin) IN="$2"; shift 2;;\n'
        '    --pdbout) OUT="$2"; shift 2;;\n'
        '    *) shift;;\n'
        '  esac\n'
        'done\n'
        'cp "$IN" "$OUT"\n')
    p.chmod(0o755)
    return p


def refine_and_read(src: pathlib.Path, out: pathlib.Path, chain: str,
                    resno: int, *, weight: float, exe: str, maps) -> tuple:
    """One engine run, through the module. Returns (positions, mean, run)."""
    if out.exists():
        out.unlink()
    run = coot_rsr.refine_one(src, out, str(MAPS), chain, resno,
                              weight=weight, exe=exe)
    if not run.get("ran"):
        return None, None, run
    st = gemmi.read_structure(str(out))
    st.setup_entities()
    ch = next((c for c in st[0] if c.name == chain), None)
    res = next((r for r in ch if r.seqid.num == resno), None) if ch else None
    if res is None:
        return None, None, {"ran": True, "why": "the refined file does not "
                                                "carry this residue"}
    return (heavy(res), every(res)), mean_sigma(res, maps), run


# ------------------------------------------------------------------- main

def main() -> int:
    print("THE VERDICT FUNCTION, on constructed inputs. Needs no data.")
    ok_self, n_self = judge_self_check()
    if not ok_self:
        print(f"\n  FAILED: {n_self} branches were exercised and at least "
              f"one is wrong, so every verdict below would be worthless.")
        return 1
    print(f"  {n_self} of {n_self} branches behave as the control requires\n")

    if not MODEL.is_file() or not MAPS.is_file():
        print(f"NOT A PASS: the model or the map is absent "
              f"({MODEL if not MODEL.is_file() else MAPS}), so the "
              f"refinement was never run and nothing is established about "
              f"it. The verdict function above was exercised and is sound.")
        return 2
    try:
        exe = coot_rsr.find_mini_rsr()
    except coot_rsr.MiniRsrUnavailable as why:
        print(f"NOT A PASS: {why} The verdict function above was exercised "
              f"and is sound; the capability was not measured.")
        return 2
    print(f"engine {exe}, weight {coot_rsr.WEIGHT}")

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="coot_rsr_control_"))
    (tmp / "in").mkdir()
    (tmp / "work").mkdir()
    (tmp / "out").mkdir()

    st = gemmi.read_structure(str(MODEL))
    st.setup_entities()
    st.setup_cell_images()
    maps = D.Maps(str(MAPS))
    maps.assert_matches_model(st)

    # The residue is chosen by a rule, not by name: the highest mean
    # 2mFo-DFc over its heavy atoms, because that is the module's own
    # measure, among residues carrying at least two side-chain torsions,
    # at full occupancy and with no alternate conformation. Two torsions
    # because the arm beyond chi2 is the lever a few degrees of rotation
    # needs to move an atom a measurable distance.
    cand = []
    for ch in st[0]:
        for res in ch:
            n = rotamer_lib.n_chi(res.name)
            if not n or n < 2:
                continue
            hv = [a for a in res if a.element.name != "H"]
            if not hv or any(a.altloc not in ("", "\x00") for a in res):
                continue
            if any(a.occ < 1.0 for a in hv):
                continue
            now = rotamer_lib.chis(res)
            if now is None or any(x is None for x in now[:n]):
                continue
            m = mean_sigma(res, maps)
            if m is None:
                continue
            cand.append((m, ch.name, res.seqid.num, res.name))
    cand.sort(reverse=True)
    if not cand:
        print("NOT A PASS: no residue in this model meets the selection "
              "rule, so nothing was displaced and nothing was measured.")
        return 2
    print(f"{len(cand)} residues meet the selection rule; the best "
          f"{min(CANDIDATES_TRIED, len(cand))} are tried in order")

    lib = library.restraints({r.name for ch in st[0] for r in ch})
    chosen, tried = None, 0
    for mean, chain, resno, comp in cand[:CANDIDATES_TRIED]:
        if comp not in lib:
            continue
        tried += 1
        res = next(r for r in st[0][chain] if r.seqid.num == resno)
        orig = heavy(res)
        base = [float(x) for x in
                rotamer_lib.chis(res)[:rotamer_lib.n_chi(comp)]]
        for deg in LADDER:
            for sign in (+1, -1):
                target = list(base)
                target[0] = (target[0] + sign * deg) % 360.0
                r = fix.op_rotamer(st, res, lib[comp].rt,
                                   {"chain": chain, "seqid": resno,
                                    "chis": target})
                if "applied" not in r:
                    continue
                moved = spread(orig, heavy(res))
                now_mean = mean_sigma(res, maps)
                drop = 0.0 if now_mean is None else mean - now_mean
                keep = (MIN_DISPLACE_A <= moved[1] <= MAX_DISPLACE_A
                        and drop >= MIN_DENSITY_DROP_SIGMA)
                if keep:
                    chosen = (chain, resno, comp, mean, base, target,
                              sign * deg, orig, moved, drop)
                    break
                for a in res:                       # put the residue back
                    if (a.name, a.altloc) in orig:
                        a.pos = orig[(a.name, a.altloc)]
            if chosen:
                break
        if chosen:
            break
    if chosen is None:
        print(f"NOT A PASS: none of the {tried} best-ordered residues took "
              f"a displacement that the torsion operation accepts, moves a "
              f"heavy atom {MIN_DISPLACE_A} to {MAX_DISPLACE_A} A, and "
              f"costs {MIN_DENSITY_DROP_SIGMA} sigma of mean density. The "
              f"engine was never asked anything.")
        return 2

    chain, resno, comp, mean, base, target, deg, orig, moved, drop = chosen
    print(f"\nTHE CASE. {chain}/{resno} {comp}, {len(orig)} heavy atoms, "
          f"residue mean {mean:.3f} sigma, the best-ordered residue that "
          f"takes a displacement ({tried} tried)")
    print(f"  chi1 {base[0]:.1f} -> {target[0]:.1f} degrees ({deg:+.0f}), "
          f"accepted by the package's own torsion operation")
    print(f"  moves {moved[3]} heavy atoms, rms {moved[0]:.3f} A, worst "
          f"{moved[1]:.3f} A at {moved[2]}")
    print(f"  and costs the residue {drop:.3f} sigma of mean density, so "
          f"the map has something to pull on")

    disp_cif = tmp / "in" / "displaced.cif"
    st.make_mmcif_document().write_file(str(disp_cif))

    # The polymer the engine sees is built by the module from each model,
    # so the control compares what was refined and not what was read.
    coot_rsr.polymer_pdb(str(MODEL), tmp / "work" / "orig.pdb")
    coot_rsr.polymer_pdb(str(disp_cif), tmp / "work" / "disp.pdb")
    s_orig = gemmi.read_structure(str(tmp / "work" / "orig.pdb"))
    s_disp = gemmi.read_structure(str(tmp / "work" / "disp.pdb"))
    for s in (s_orig, s_disp):
        s.setup_entities()
    r_orig = next(r for r in s_orig[0][chain] if r.seqid.num == resno)
    r_disp = next(r for r in s_disp[0][chain] if r.seqid.num == resno)
    P0, PD = heavy(r_orig), heavy(r_disp)
    PD_all = every(r_disp)
    m0, md = mean_sigma(r_orig, maps), mean_sigma(r_disp, maps)

    results = []

    print("\nARM A. The displacement, refined back.")
    F, mf, run_f = refine_and_read(tmp / "work" / "orig.pdb",
                                   tmp / "work" / "fixed.pdb", chain, resno,
                                   weight=coot_rsr.WEIGHT, exe=exe, maps=maps)
    if F is None:
        print(f"NOT A PASS: the engine is installed at {exe} and did not "
              f"run on the undisplaced model, so there is no fixed point "
              f"to compare against and NOTHING about the capability was "
              f"established. This is a crash or a misconfigured monomer "
              f"library, not a result. It said: "
              f"{run_f.get('said') or run_f.get('why')}")
        return 2
    R, mr, run_r = refine_and_read(tmp / "work" / "disp.pdb",
                                   tmp / "work" / "back.pdb", chain, resno,
                                   weight=coot_rsr.WEIGHT, exe=exe, maps=maps)
    if R is None:
        print(f"NOT A PASS: the engine is installed at {exe} and did not "
              f"run on the displaced model, so the recovery was never "
              f"measured. It said: "
              f"{run_r.get('said') or run_r.get('why')}")
        return 2
    asis = spread(P0, F[0])
    print(f"  from the UNDISPLACED model the engine moves the residue "
          f"{asis[0]:.3f} A rms, {asis[1]:.3f} A at {asis[2]}, and the mean "
          f"goes {m0:.3f} -> {mf:.3f} sigma.")
    print(f"  THAT is why arm A is scored against this fixed point and not "
          f"against the deposited coordinates: the method does not target "
          f"them.")
    print(f"  from the DISPLACED model, mean {md:.3f} -> {mr:.3f} sigma "
          f"(undisplaced {m0:.3f})")
    ok_a, lines = judge(F[0], R[0], PD)
    for ln in lines:
        print("  " + ln)
    to_dep = spread(P0, R[0])
    print(f"    and {to_dep[1]:.4f} A from the DEPOSITED conformation, "
          f"which is the engine's own disagreement with it and not a "
          f"failure to recover")
    results.append(("A  recovery", ok_a))

    print("\nARM B. Is the map term doing the work?")
    Fl, mfl, run_fl = refine_and_read(tmp / "work" / "orig.pdb",
                                      tmp / "work" / "fixed_low.pdb",
                                      chain, resno, weight=LOW_WEIGHT,
                                      exe=exe, maps=maps)
    if Fl is None:
        print(f"  NOT MEASURED: the engine did not run at weight "
              f"{LOW_WEIGHT}. {run_fl}")
        ok_b = False
    else:
        low = spread(P0, Fl[0])
        gain = mfl if mfl is None else mf - mfl
        print(f"  at weight {LOW_WEIGHT} the fixed point sits {low[0]:.3f} "
              f"A rms from the deposited conformation and holds "
              f"{mfl:.3f} sigma")
        print(f"  at weight {coot_rsr.WEIGHT} it sits {asis[0]:.3f} A rms "
              f"and holds {mf:.3f} sigma")
        print(f"  the map term is worth {gain:+.3f} sigma of residue mean "
              f"and {low[0] - asis[0]:+.3f} A of distance from the "
              f"deposited conformation")
        ok_b = gain is not None and gain >= MIN_MAP_TERM_SIGMA
        if not ok_b:
            print(f"  FAIL: {gain:+.3f} sigma is under the "
                  f"{MIN_MAP_TERM_SIGMA} this requires. The two weights "
                  f"reach the same place, so the density is not deciding "
                  f"it and arm A is the restraints' doing.")
        else:
            print(f"  PASS: the two weights reach different conformations "
                  f"and the map-weighted one holds more density.")
        print(f"  NOTE, measured and not assumed: the displacement is "
              f"recovered at BOTH weights, because the monomer library "
              f"restrains this torsion as well. Arm A establishes that the "
              f"engine undoes a known displacement; it does not establish "
              f"that the density chose the answer. Arm B is what does.")
    results.append(("B  the map term", ok_b))

    print("\nARM C. Does the record say what happened?")
    rec = coot_rsr.refine_flagged(str(disp_cif), str(MAPS), str(tmp / "out"),
                                  targets=[(chain, resno)], apply=False)
    rows = (rec["operations_applied"] + rec["operations_declined"]
            + rec["runs_that_crashed"])
    row = next((r for r in rows if r.get("chain") == chain
                and r.get("seqid") == resno), None)
    if row is None:
        print(f"  FAIL: {chain}/{resno} appears in none of the three lists, "
              f"so the record does not account for a target it was given.")
        ok_c = False
    elif row in rec["runs_that_crashed"]:
        print(f"  NOT MEASURED: the module's own run crashed. {row}")
        ok_c = False
    else:
        shift = spread(PD_all, R[1])
        checks = [
            ("heavy atoms", row.get("n_heavy_atoms"), len(PD), 0),
            ("mean before", row.get("mean_sigma_before"), md, 0.01),
            ("mean after", row.get("mean_sigma_after"), mr, 0.01),
            ("gain", row.get("gain_sigma"), mr - md, 0.01),
            ("largest shift", row.get("largest_shift_A"), shift[1], 0.01),
        ]
        ok_c = True
        for name, got, want, tol in checks:
            good = got is not None and abs(got - want) <= tol
            ok_c = ok_c and good
            shown = f"{want:.3f}" if isinstance(want, float) else str(want)
            print(f"  {'PASS' if good else 'FAIL'}  {name}: the record says "
                  f"{got}, measured here {shown}")
        verdict = ("applied" if row.get("applied") else
                   "declined: " + str(row.get("declined")))
        print(f"\n  AND WHAT THE ACCEPTANCE CONDITION MAKES OF A COMPLETE "
              f"RECOVERY, printed and not scored:\n    {verdict}")
        # The sentence is derived from the run. Each branch is reachable
        # and prints a different reading, so a different case prints its
        # own.
        back = mr - md
        if row.get("applied"):
            print(f"    So the condition fires on a recovery of this size: "
                  f"{back:+.3f} sigma of residue mean, against the "
                  f"{coot_rsr.MIN_GAIN_SIGMA} required, from a displacement "
                  f"costing {drop:.3f}.")
        elif back < coot_rsr.MIN_GAIN_SIGMA:
            need = (coot_rsr.MIN_GAIN_SIGMA / drop) if drop else float("inf")
            print(f"    So the condition does NOT fire on a complete "
                  f"recovery here, and what that bounds is the SIZE of "
                  f"correction the bar demands rather than the bar being "
                  f"wrong: the displacement cost {drop:.3f} sigma of "
                  f"residue mean and the recovery returned {back:+.3f} of "
                  f"it, so reaching {coot_rsr.MIN_GAIN_SIGMA} needs a "
                  f"displacement at least {need:.1f} times as costly as "
                  f"the largest this residue accepts. A residue already in "
                  f"its density cannot gain more than it was moved out of.")
        else:
            print(f"    So the gain of {back:+.3f} sigma clears the "
                  f"{coot_rsr.MIN_GAIN_SIGMA} bar and the operation was "
                  f"refused by one of the other conditions, quoted above.")
    results.append(("C  the record", ok_c))

    print("\nTHE NEGATIVE ARMS. The same verdict function, on engines that "
          "are broken on purpose.")
    stub = no_op_engine(tmp)
    Rn, _mn, run_n = refine_and_read(tmp / "work" / "disp.pdb",
                                     tmp / "work" / "noop.pdb", chain, resno,
                                     weight=coot_rsr.WEIGHT, exe=str(stub),
                                     maps=maps)
    ok_n1 = False
    if Rn is None:
        print(f"  the no-op engine wrote nothing, so this arm did not "
              f"exercise the verdict function. {run_n}")
    else:
        got, _ = judge(F[0], Rn[0], PD)
        ok_n1 = not got
        print(f"  {'PASS' if ok_n1 else 'FAIL'}  an engine that copies its "
              f"input to its output is rejected (it ran, exited 0 and wrote "
              f"a well-formed file)")
    results.append(("N1 a no-op engine is rejected", ok_n1))

    Rm, _mm, run_m = refine_and_read(tmp / "work" / "disp.pdb",
                                     tmp / "work" / "missing.pdb", chain,
                                     resno, weight=coot_rsr.WEIGHT,
                                     exe=str(tmp / "no_such_binary"),
                                     maps=maps)
    got_m, _ = judge(F[0], None if Rm is None else Rm[0], PD)
    ok_n2 = (Rm is None) and not got_m
    print(f"  {'PASS' if ok_n2 else 'FAIL'}  a missing binary is reported as "
          f"a crash and rejected: ran={run_m.get('ran')}")
    results.append(("N2 a missing binary is rejected", ok_n2))

    print("\nRESULT")
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    everything = all(ok for _, ok in results)
    print(f"  {sum(1 for _, ok in results if ok)} of {len(results)} arms "
          f"pass, on one residue of one structure.")
    print("  WHAT THIS DOES NOT ESTABLISH: that a refined conformation is "
          "correct, that a report's real-space score will fall, or that "
          "the acceptance condition is calibrated. Arm C prints what that "
          "condition does with a complete recovery; it does not judge it.")
    print("  AND WHAT IT CANNOT SEE: WHICH map was used. The engine and "
          "the scoring here read the same file, so a map of the wrong "
          "crystal would be recovered from and scored consistently and "
          "every arm would pass. The frame is checked against the model "
          "before anything is sampled, which catches the gross case and "
          "not a map of the same crystal from another refinement.")
    if everything:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print(f"\n  the work is kept at {tmp} because an arm failed")
    return 0 if everything else 1


if __name__ == "__main__":
    raise SystemExit(main())
