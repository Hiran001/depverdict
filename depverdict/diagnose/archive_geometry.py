# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Standard geometry measured with the instrument the archive uses.

The wwPDB flags a bond or angle whose |Z| passes `5` against its own
targets. Three properties of those targets make the outcome hard to
anticipate from a refinement program's own geometry report:

  1. **The refinement library and the archive disagree.** CCP4's monomer
     library targets `THR CA-CB-OG1` at `105.245`; the archive validates
     it at `109.600` with sigma `1.500`, a built-in disagreement of `2.9`
     sigma. A refinement against the library cannot clear such an
     outlier however well it converges, because it is restrained to a
     different value from the one being scored.

  2. **Some archive targets are conformation dependent.** One report
     carries `GLN C-CA-CB` at both `110.630` +/- `1.850` and `110.080`
     +/- `1.150`, for two instances of one angle in one model. No fixed
     library value can match that. Of the restraint groups whose atoms
     are backbone or C-beta only, most vary; of the side-chain groups
     seen more than once, none did.

  3. **A report shows only what crossed the bar.** The restraints just
     under it do not appear in the report a depositor receives, and they
     are the ones a refinement can move across it. In one structure `6`
     restraints stood at `4.5` to `4.8` sigma, and `5` of them were
     outliers after a routine refinement.

This module therefore runs Phenix's MolProbity with the
conformation-dependent library, which reproduces the archive's verdict,
and reports the near-bar population alongside the outliers.

CCP4's `molprobity.mp_validate_bonds` is not used. On a model the archive
flags at `7.5` sigma it reports no outlier at its own `4` sigma cutoff,
because its targets are the refinement library's: it is a different
check, not a more lenient one. `depverdict.phenix` locates the Phenix copy
for that reason.

Scope. Agreement with the archive is validated on one structure, where
every metric matched and every outlier came back at the report's own
sigma with the report's own ideal value. Agreement on another structure
is expected and is not established by a result here.
"""
from __future__ import annotations

import pathlib
import re
import tempfile

from .. import phenix
from ..decide import reasoning as R

#: The archive's own flag threshold for standard geometry.
ARCHIVE_BAR = 5.0

#: Below the bar but close enough that an ordinary refinement can cross
#: it. Set from one observed case, in which 5 restraints at 4.59 to 4.79
#: sigma all crossed on one refinement and the largest move was 1.0 sigma.
NEAR_BAR = 4.0

#: Atoms whose restraints a conformation-dependent library governs.
BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "CB"})

_ROW = re.compile(
    r"^\s+(\S+)\s+(\d+)\s+(\S+)\s+(\S+)\s*$")
_FINAL = re.compile(
    r"^\s+(\S+)\s+(\d+)\s+(\S+)\s+(\S+)\s+([\d.]+)\s+([\d.-]+)\s+"
    r"([\d.-]+)\s+(\S+)\s+(?:(\S+)\s+)?(\S+)\s+([\d.]+)\*sigma\s*$")


def conformation_dependent(atoms) -> bool:
    """Is this restraint one a conformation-dependent library governs?

    True where every atom is backbone or C-beta. A side-chain atom in the
    set puts it outside the CDL's scope, in line with the split observed
    in archive reports (module docstring, point 2).
    """
    return all(a in BACKBONE_ATOMS for a in atoms)


def _parse(text: str) -> list:
    """Outliers from a molprobity.molprobity report, with their sigma.

    The report writes one atom per line and the numbers on the last, so a
    row is assembled across lines. Returns the rows and the number of
    rows that did not parse: an unparsed row is counted rather than
    dropped, so that a skipped outlier cannot pass unnoticed.
    """
    out, unparsed, pending, section = [], 0, [], None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("----------Bond lengths"):
            section, pending = "bond", []
            continue
        if s.startswith("----------Bond angles"):
            section, pending = "angle", []
            continue
        if s.startswith("----------") or s.startswith("Min. delta"):
            section, pending = None, []
            continue
        if section is None or not s:
            continue
        m = _FINAL.match(line)
        if m:
            g = m.groups()
            chain, resnum, resname, atom = g[0], int(g[1]), g[2], g[3]
            try:
                ideal, model, delta = float(g[4]), float(g[5]), float(g[6])
                sigmas = float(g[10])
            except (TypeError, ValueError):
                unparsed += 1
                pending = []
                continue
            atoms = [a[3] for a in pending] + [atom]
            # The residue of every atom, as the program printed it. The
            # row is filed under the last atom's residue, so without
            # these a restraint across two residues (a peptide bond, a
            # disulfide) reads as one inside a residue.
            atom_residues = ([[a[0], int(a[1]), a[2]] for a in pending]
                             + [[chain, resnum, resname]])
            # The restraint's own sigma as printed. A value that does not
            # convert is carried as None and does not make the row
            # unparsed: `sigmas` is what places a row against the bar.
            try:
                sigma = float(g[7])
            except (TypeError, ValueError):
                sigma = None
            out.append({
                "kind": section, "chain": chain, "resnum": resnum,
                "resname": resname, "atoms": atoms,
                "ideal": ideal, "model": model, "delta": delta,
                "sigma": sigma,
                "sigmas": sigmas,
                "atom_residues": atom_residues,
                "spans_residues": len({(c, n) for c, n, _ in
                                       atom_residues}) > 1,
                "conformation_dependent": conformation_dependent(atoms),
            })
            pending = []
            continue
        m2 = _ROW.match(line)
        if m2:
            pending.append(m2.groups())
            continue
        # A line carrying the sigma marker is a data row. Reaching here,
        # it did not match `_FINAL`, so it is a row this parser could not
        # read, and it is counted. This catches a changed column layout,
        # which stops the match altogether; the conversion check above
        # catches only a matched row whose numbers fail to convert.
        if "*sigma" in s:
            unparsed += 1
            pending = []
            continue
        if s and not s.startswith("atoms"):
            pending = []
    return out, unparsed


def assess(model: str, restraint_dictionary: str = "",
           timeout: int = 1800) -> dict:
    """Standard geometry against the archive's targets.

    `restraint_dictionary` is required for any model carrying a component
    Phenix does not know.

    Phenix does not refuse such a model. It exits 0, names the
    components on stdout and reports geometry for the rest of the model:
    on a model with 3 undefined residues it returns code 0 with
    `Unknown residues: {'ZQX': 3}` and `28` atoms with no nonbonded type.
    The condition is therefore detected from the output rather than from
    the exit status, and the result is `not_assessed` with the components
    named, because a verdict over a model that was not fully restrained
    would not describe the whole model.

    Returns `state` `clean`, `outliers` or `not_assessed`, with the rows
    at or past `ARCHIVE_BAR` under `above_bar` and the rows from
    `NEAR_BAR` up to it under `near_bar_rows`. Any unparsed row, and
    output lacking either restraint section, gives `not_assessed`. A
    `decision` accompanies `clean`, `outliers` and a parser fault.
    """
    out = {"model": model, "bar": ARCHIVE_BAR, "near_bar": NEAR_BAR}
    env = phenix.describe()
    out["phenix"] = env
    if not env.get("usable"):
        out.update({"state": "not_assessed", "why": env.get("why")})
        return out

    argv = ["molprobity.molprobity", str(pathlib.Path(model).resolve())]
    if restraint_dictionary:
        argv.append(str(pathlib.Path(restraint_dictionary).resolve()))
    argv.append("cdl=True")

    with tempfile.TemporaryDirectory() as d:
        r = phenix.run(argv, timeout=timeout, cwd=d)
        if r is None:
            out.update({"state": "not_assessed",
                        "why": "Phenix could not be entered from here"})
            return out
        proc, how = r
        out["invocation"] = how
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        # A component with no restraints is detected from the output,
        # not from the exit status. molprobity.molprobity exits 0 on a
        # model carrying components it has no restraints for, says so on
        # stdout (`Unknown residues: {...}` and `atoms with unknown
        # nonbonded energy type symbols: N`) and reports geometry for
        # everything else, so this test comes before the test of the
        # return code.
        unknown_res = re.search(
            r"Unknown residues:\s*(\{[^}]*\})", text)
        unknown_atoms = re.search(
            r"atoms with unknown nonbonded energy type symbols:\s*(\d+)",
            text)
        n_unknown_atoms = (int(unknown_atoms.group(1))
                           if unknown_atoms else 0)
        has_unknown = bool(
            (unknown_res and unknown_res.group(1).strip() not in ("{}", ""))
            or n_unknown_atoms > 0)
        if has_unknown:
            out.update({
                "state": "not_assessed",
                "returncode": proc.returncode,
                "unknown_residues": (unknown_res.group(1)
                                     if unknown_res else None),
                "atoms_with_unknown_type": n_unknown_atoms,
                "why": ("the model carries components this run had no "
                        "restraints for"
                        + (f" {unknown_res.group(1)}" if unknown_res else "")
                        + f", and {n_unknown_atoms} atom(s) were given no "
                          "nonbonded type. Geometry for the rest of the "
                          "model was computed, but a verdict over a model "
                          "that was not fully restrained would not mean "
                          "what it says. Supply `restraint_dictionary`."),
            })
            return out
        if proc.returncode != 0:
            out.update({
                "state": "not_assessed",
                "returncode": proc.returncode,
                "why": f"molprobity.molprobity exited {proc.returncode}",
            })
            return out
        rows, unparsed = _parse(text)
        # Both section headers are required, as evidence that the restraint
        # tables were read. `rows == []` with `unparsed == 0` is the same
        # pair of values for a model with no outlier and for output whose
        # sections this parser could not place: with the two headers of real
        # molprobity.molprobity output respaced to "---------- Bond lengths",
        # 26 parsed rows become 0 and `unparsed` stays 0, while
        # 27 sigma-marked lines remain in the text.
        #
        # The sigma-marker counter in `_parse` applies inside the two
        # sections only, because real output carries sigma-marked rows in
        # sections this parser does not read: 5 under "Dihedral angles" on
        # one model and 1 each under "Chiral volumes" and "Planar groups" on
        # another. Both headers are present on every real capture, including
        # one whose "Bond lengths" section lists no outlier.
        missing = [h for h in ("----------Bond lengths",
                               "----------Bond angles") if h not in text]
        if missing:
            out.update({
                "state": "not_assessed",
                "returncode": proc.returncode,
                "rows_unparsed": unparsed,
                "why": (f"molprobity.molprobity exited {proc.returncode} and "
                        f"its output carries no "
                        f"{' or '.join(h.strip('-') for h in missing)} "
                        f"section, so no restraint row was read and a clean "
                        f"verdict would rest on nothing. This is a parser or "
                        f"an output-format fault, not a property of the "
                        f"model."),
            })
            out["decision"] = {
                "do": ("fix the parser before trusting any verdict from "
                       "this model. The output format may have changed."),
                "worse_error": ("reporting clean geometry over rows nobody "
                                "read"),
            }
            return out

    out["rows_unparsed"] = unparsed
    out["above_bar"] = [r for r in rows if r["sigmas"] >= ARCHIVE_BAR]
    out["near_bar_rows"] = [r for r in rows
                            if NEAR_BAR <= r["sigmas"] < ARCHIVE_BAR]
    for key in ("clashscore", "Rotamer outliers", "Ramachandran outliers",
                "MolProbity score", "C-beta deviations"):
        m = re.search(rf"{re.escape(key)}\s*=\s*([\d.]+)", text,
                      re.IGNORECASE)
        if m:
            out[key.lower().replace(" ", "_")] = float(m.group(1))

    cd = [r for r in out["above_bar"] if r["conformation_dependent"]]
    fixed = [r for r in out["above_bar"] if not r["conformation_dependent"]]
    out["above_bar_conformation_dependent"] = len(cd)
    out["above_bar_fixed_target"] = len(fixed)
    # A row that did not parse may have been an outlier. The report writes
    # one atom per line and the numbers on the last, so a row is assembled
    # across lines and a layout change can lose it. Any unparsed row
    # therefore gives `not_assessed` rather than `clean`, so that the count
    # restrains the verdict.
    if unparsed:
        out.update({
            "state": "not_assessed",
            "why": (f"{unparsed} row(s) of the instrument's output could "
                    f"not be parsed, so an outlier may have been missed "
                    f"and a clean verdict cannot be given. This is a "
                    f"parser fault, not a property of the model."),
        })
        out["decision"] = {
            "do": ("fix the parser before trusting any verdict from this "
                   "model. The output format may have changed."),
            "worse_error": "reporting clean geometry over rows nobody read",
        }
        return out
    out["state"] = "clean" if not out["above_bar"] else "outliers"
    out["decision"] = _decide(out, bool(restraint_dictionary))
    return out


def _decide(result: dict, had_dictionary: bool) -> dict:
    """What to do, as a `depverdict.decide.reasoning` decision.

    The asymmetry is stated because it drives the answer: refining again
    against a library that disagrees with the archive costs a refinement
    cycle and cannot succeed, while leaving a clearable outlier in a
    deposition is the worse error.
    """
    n_above = len(result.get("above_bar", []))
    n_near = len(result.get("near_bar_rows", []))
    n_cd = result.get("above_bar_conformation_dependent", 0)

    lines = [
        R.Line("outliers at the archive's bar", "phenix molprobity cdl",
               n_above, R.AGAINST if n_above else R.SUPPORTS,
               independent_of=("near-bar population",),
               why=f"{n_above} restraint(s) at or past |Z| = {ARCHIVE_BAR}"),
        R.Line("near-bar population", "phenix molprobity cdl", n_near,
               R.AGAINST if n_near else R.SUPPORTS,
               independent_of=("outliers at the archive's bar",),
               why=(f"{n_near} restraint(s) between |Z| = {NEAR_BAR} and "
                    f"{ARCHIVE_BAR}, which an ordinary refinement can cross "
                    f"and which no validation report shows")),
    ]
    d = R.decide(
        "this model's standard geometry is ready to deposit",
        lines,
        worse_error="leaving a clearable outlier in a deposition",
        default_when_unclear="report the geometry and refine again")

    if n_above == 0 and n_near == 0:
        d["do"] = ("nothing: no restraint is at or near the archive's bar")
    elif n_above and n_cd == n_above:
        d["do"] = (
            f"refine with `phenix.refine ... "
            f"pdb_interpretation.restraints_library.cdl=True`. All "
            f"{n_above} outlier(s) are conformation dependent, so no "
            f"monomer dictionary value can address them and REFMAC has no "
            f"option that targets them.")
    elif n_above:
        d["do"] = (
            f"refine with `phenix.refine ... "
            f"pdb_interpretation.restraints_library.cdl=True`, which uses "
            f"the archive's own targets for both classes. "
            f"{n_cd} of {n_above} outlier(s) are conformation dependent and "
            f"the rest are fixed-target, where the refinement library may "
            f"simply disagree with the archive.")
    else:
        d["do"] = (
            f"no outlier is at the bar, but {n_near} restraint(s) sit "
            f"between |Z| = {NEAR_BAR} and {ARCHIVE_BAR}. A refinement can "
            f"push them over, so re-run this check after any further "
            f"refinement rather than trusting the last report.")
    if not had_dictionary:
        d["limit"] = ("no restraint dictionary was supplied, so this holds "
                      "only for a model whose every component Phenix "
                      "already knows")
    return d
