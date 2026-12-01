# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""One ligand report, assembled from the parts, in the order a reader needs.

The order follows the rule used throughout the package: what blocks a
deposition comes first, the evidence behind it second, and the inventory
last, so that a report cut off part way still carries the blocking findings.
"""
from __future__ import annotations

from . import restraints as restr
from .. import ligand as _pkg
# The registry owns the severity names and the Finding shape, so the findings
# built here use its constants and its class rather than a second copy of the
# strings.
from ..checks.registry import Finding, BLOCKER, WARNING

BAR = "=" * 78


def density_finding(a: dict, model: str) -> dict | None:
    """The finding one ligand density verdict produces, or None.

    The mapping from verdict to severity is held in this one function, so
    that a test calls the mapping the program uses rather than a copy of it.

    * `unsupported`: a BLOCKER. Neither measurement separates the ligand from
      this map's empty space, and depositing it claims an observation the
      experiment did not make. The message says that a failure to distinguish
      is not a demonstration of absence.
    * `evidence_conflicting`: a WARNING. The count and the magnitude
      measurements point opposite ways, so the evidence has not decided and a
      severity that refuses a deposition would assert that it had.
    * `refuted_by_difference_density`: a WARNING, because the commonest cause
      is an occupancy that is too high rather than a ligand that is absent.
    """
    v = a["verdict"]
    if v == "unsupported":
        # The evidence quotes the solvent comparison, because that is what
        # the verdict rests on. A ligand can be unsupported with an atom or
        # two above the threshold, so the evidence does not state that every
        # atom is below it.
        t = a.get("solvent_test") or {}
        above = t.get("observed_above")
        exp = t.get("expected_above")
        ev = (f"{above} of {a['n_heavy_atoms']} atoms clear "
              f"{a.get('atom_threshold_sigma')} sigma against "
              f"{exp} expected from this map's own solvent noise "
              f"(p = {t.get('p_value')})"
              if above is not None else
              f"no atom reaches {a.get('atom_threshold_sigma')} sigma")
        return Finding(
            "ligand.density", BLOCKER,
            f"{a['ligand']}: indistinguishable from empty solvent in "
            f"this map",
            evidence=ev + f"; threshold from "
                          f"{a.get('atom_threshold_source')}; "
                          f"strongest 2mFo-DFc "
                          f"{a['max_2fofc_sigma']} sigma, local "
                          f"correlation {a['rscc']}",
            fix=a["recommendation"], where=model,
            basis="a statistical comparison against this map's own empty "
                  "space, not a deterministic check of the file").as_dict()
    if v == "evidence_conflicting":
        t = a.get("solvent_test") or {}
        m = a.get("magnitude_test") or {}
        return Finding(
            "ligand.density", WARNING,
            f"{a['ligand']}: the two density measurements disagree, so "
            f"this map does not decide it",
            evidence=f"atoms above {a.get('atom_threshold_sigma')} sigma: "
                     f"{t.get('observed_above')} of {a['n_heavy_atoms']} "
                     f"against {t.get('expected_above')} expected "
                     f"(p = {t.get('p_value')}); mean 2mFo-DFc "
                     f"{m.get('observed_mean')} sigma against "
                     f"{m.get('null_mean_of_means')} from "
                     f"{m.get('placements')} empty-space placements "
                     f"(p = {m.get('p_value')})",
            fix=a["recommendation"], where=model,
            basis="two statistical comparisons against this map's own empty "
                  "space, which disagree").as_dict()
    if v == "refuted_by_difference_density":
        return Finding(
            "ligand.density", WARNING,
            f"{a['ligand']}: negative difference density on "
            f"{len(a['refuted_atoms'])} atom(s)",
            evidence=f"atoms: {', '.join(a['refuted_atoms'][:8])}",
            fix=a["recommendation"], where=model,
            basis="a threshold on the difference map, not a deterministic "
                  "check of the file").as_dict()
    return None


def full_report(model: str, maps: str = "", smiles: str = "",
                expect_code: str = "", ligand: str = "",
                expect_heavy_atoms: int = 0,
                restraint_dictionary: str = "") -> dict:
    """Everything the ligand layer can say about one model.

    `restraint_dictionary` is the dictionary the refinement used. The
    ligand checks compare its bond orders with the formula the model
    states; without it that comparison reports that it did not run.
    """
    from ..run import run as _run

    checks = _run(model, "", [],
                  restraint_dictionaries=(
                      [restraint_dictionary] if restraint_dictionary
                      else None))
    lig_findings = [f for f in checks["findings"]
                    if f["check"].startswith("ligand")]
    out = {
        "model": model,
        "findings": lig_findings,
        "blockers": [f for f in lig_findings
                     if f["severity"] in ("BLOCKER", "REQUIRED")],
        "identity": _pkg.identity(model, smiles=smiles,
                                  expect_code=expect_code, ligand=ligand),
        "inputs_intact": checks.get("inputs_intact"),
    }
    codes = [r["code"] for r in out["identity"].get("ligands", [])]
    out["restraints"] = restr.coverage(codes)
    if maps:
        out["density"] = _pkg.assess(model, maps=maps, ligand=ligand,
                                     expect_heavy_atoms=expect_heavy_atoms)
        for a in out["density"].get("density") or []:
            f = density_finding(a, model)
            if f is None:
                continue
            out["findings"].append(f)
            if f["severity"] == BLOCKER:
                out["blockers"].append(f)
    else:
        out["density"] = None
        out["density_note"] = (
            "No map coefficients given, so no ligand was checked against the "
            "density. Chemistry and annotation can be checked without the "
            "maps; whether the experiment supports the ligand cannot. This is "
            "not a pass. Add --maps with a map-coefficients MTZ from your "
            "refinement (FWT/PHWT, and DELFWT/PHDELWT for unmodelled density).")
    return out


def _names(label: str, names, show: int = 6) -> str:
    """A named atom list with its count, stating when it is truncated.

    At most `show` names are printed. The total is always given, and a
    longer list says how many names were left out, so a truncated list is
    not read as the whole. The total is what separates a naming slip on a
    few atoms from a component code that describes a different molecule.
    """
    if not names:
        return ""
    head = ", ".join(names[:show])
    if len(names) <= show:
        return f"; {label} ({len(names)}): {head}"
    return (f"; {label} ({len(names)}, first {show} shown): {head}, "
            f"and {len(names) - show} more")


def text(r: dict) -> str:
    L = [BAR, "LIGAND REPORT", BAR, "", f"model  {r['model']}"]
    if r.get("density"):
        L.append(f"maps   {r['density'].get('maps')}")
    L.append("")

    blockers = r.get("blockers") or []
    L.append(f"VERDICT: {'NOT READY' if blockers else 'no ligand blockers'}"
             f"   ({len(blockers)} blocking, "
             f"{len(r.get('findings', [])) - len(blockers)} other)")
    L.append("")

    # What each component resolves to, from the identity measurement.
    resolved = (r.get("identity") or {}).get("resolved") or []
    if resolved:
        L += [BAR, "WHAT EACH COMPONENT RESOLVES TO", BAR]
        for row in resolved:
            if row.get("error"):
                L.append(f"  {row['ligand']:<14} NOT RESOLVED: the "
                         f"resolver raised, {row['error']}")
            elif row.get("declared_code_disagrees"):
                L.append(f"  {row['ligand']:<14} DECLARED CODE DISAGREES: "
                         f"{row['declared_code_disagrees']} "
                         f"(separated by {row.get('separated_by')})")
                if row.get("basis"):
                    L.append(f"      {row['basis']}")
            elif row.get("decided"):
                L.append(f"  {row['ligand']:<14} resolves to "
                         f"{row.get('code')}, the declared code "
                         f"(separated by {row.get('separated_by')})")
            else:
                L.append(f"  {row['ligand']:<14} not decided"
                         + (f"; candidates {row['candidates']}"
                            if row.get("candidates") else ""))
            if row.get("candidates_not_considered"):
                L.append(f"      not compared, absent from the monomer "
                         f"library: {row['candidates_not_considered'][:8]}")
        L.append("  This settles which component the atoms are of. It "
                 "does not settle bond order, protonation or tautomer.")
        L.append("")

    for sev in ("BLOCKER", "REQUIRED", "WARNING", "INFO"):
        rows = [f for f in r.get("findings", []) if f["severity"] == sev]
        if not rows or (sev == "INFO" and len(rows) == len(r.get("findings", []))):
            if not rows:
                continue
        L += ["", BAR, sev, BAR]
        for f in rows:
            L.append(f"\n  [{f['check']}]"
                     + ("   DECIDED BY A MEASUREMENT, NOT BY READING THE "
                        "FILE" if f.get("basis") else ""))
            L.append(f"  {f['summary']}")
            if f.get("basis"):
                L.append(f"      basis: {f['basis']}")
            if f.get("evidence"):
                L.append(f"      {f['evidence']}")
            if f.get("fix"):
                L.append(f"  -> {f['fix']}")

    ident = r.get("identity") or {}
    exp = ident.get("expected") or {}
    if exp:
        L += ["", BAR, "EXPECTED COMPOUND", BAR]
        if exp.get("from") == "smiles":
            L.append(f"  SMILES      {exp.get('smiles', '')}")
            L.append(f"  InChIKey    {exp.get('inchikey', '-')}")
            L.append(f"  CCD exact   {', '.join(exp.get('exact_matches') or []) or '-'}")
            L.append(f"  CCD skeleton{', '.join(exp.get('skeleton_matches') or []) or ' -'}")
            if exp.get("error"):
                L.append(f"  PROBLEM     {exp['error']}")
        else:
            L.append(f"  code        {', '.join(exp.get('codes') or [])}")

    for lg in ident.get("ligands", []):
        L += ["", f"  {lg['ligand']}  ({lg['code']}, {lg['n_heavy_atoms']} heavy "
                  f"atoms, occ {', '.join(f'{o:g}' for o in lg['occupancies'])}, "
                  f"mean B {lg['mean_b']})"]
        if lg.get("ccd_name"):
            L.append(f"      CCD name     {lg['ccd_name'][:60]}")
            L.append(f"      formula      {lg['formula']}  "
                     f"charge {lg['formal_charge']:g}")
        own = lg.get("against_own_code") or {}
        if own:
            # Leaving atoms are subtracted from the expected count rather than
            # reported as missing. A sugar in a glycan has no O1 because the
            # glycosidic bond replaced it, and printing "11 of 12 atoms
            # modelled" on every sugar of every glycan would obscure the lines
            # that report an atom that is in fact missing.
            leaving = own.get("missing_leaving_atoms") or []
            expected = own["n_ccd_heavy"] - len(leaving)
            L.append(f"      vs its code  modelled {own['n_model_heavy']} of "
                     f"{expected} heavy atoms"
                     + (f" ({', '.join(leaving)} absent as a leaving atom, "
                        f"which is what a covalent link replaces)"
                        if leaving else "")
                     + _names("MISSING", own.get("missing_atoms"))
                     + _names("NAMES NOT IN CCD",
                              own.get("unknown_atom_names")))
        for c in lg.get("against_expected", []):
            L.append(f"      vs {c['code']:<9} skeleton "
                     f"{'MATCHES' if c['skeleton_matches'] else 'does NOT match'}"
                     + (", complete" if c.get("complete") else "")
                     + (f", {c['n_atoms_to_rename']} atom(s) to rename"
                        if c.get("n_atoms_to_rename") else "")
                     + (" (renaming available)" if c.get("rename_available")
                        and c.get("n_atoms_to_rename") else ""))
        inverted = [x for x in (lg.get("chirality") or []) if x["inverted"]]
        if inverted:
            L.append(f"      chirality    {len(inverted)} centre(s) INVERTED: "
                     + ", ".join(x["atom"] for x in inverted[:6]))

    d = r.get("density")
    if d is None:
        L += ["", BAR, "DENSITY", BAR, "  " + r.get("density_note", "")]
    elif d.get("density"):
        L += ["", BAR, "DENSITY", BAR,
              f"  maps at {d.get('resolution_of_maps')} A; residue baseline "
              f"correlation median "
              f"{(d.get('residue_baseline') or {}).get('median')}"]
        for a in d["density"]:
            L.append(f"\n  {a['ligand']:<14} {a['verdict']}")
            L.append(f"      rscc {a['rscc']}  "
                     f"2mFo-DFc min {a['min_2fofc_sigma']} sigma  "
                     f"mean B {a['mean_b']}"
                     + (f"  (environment {a['environment']['mean_b_of_contacts']})"
                        if a.get("environment", {}).get("mean_b_of_contacts")
                        else ""))
            if a.get("rscc_percentile_withheld"):
                L.append(f"      percentile withheld: "
                         f"{a['rscc_percentile_withheld']}")
            if a.get("absent_atoms"):
                L.append(f"      below density: "
                         f"{', '.join(a['absent_atoms'][:10])}")
            L.append(f"      -> {a['recommendation']}")
        blobs = d.get("unmodelled_density") or {}
        if blobs.get("available"):
            lv = blobs["levels"].get("3.0sigma", {})
            L += ["", f"  unmodelled density at 3.0 sigma: "
                      f"{lv.get('n_blobs', 0)} blob(s)"]
            for b in (lv.get("blobs") or [])[:6]:
                L.append(f"      peak {b['peak_sigma']} sigma, "
                         f"{b['volume_A3']} A^3, nearest {b['nearest_modelled']} "
                         f"at {b['nearest_modelled_A']} A"
                         + (f" (symmetry {b['nearest_modelled_symmetry']})"
                            if b.get("nearest_modelled_symmetry") else "")
                         + (f" [at {b['nearest_modelled_ligand']}]"
                            if b.get("at_a_modelled_ligand") else ""))
                _room = b.get("room_for_expected")
                if _room:
                    L.append(
                        f"        against the expected compound: "
                        f"{_room['blob_volume_A3']} of "
                        f"{_room['volume_needed_A3']} A^3, ratio "
                        f"{_room['ratio']}, "
                        + ("BELOW the capacity bar"
                           if _room["below_capacity_bar"]
                           else "not below the capacity bar, which "
                                "supports nothing")
                        + (" (bar not calibrated)"
                           if not _room.get("calibrated") else ""))
            L.append("  " + blobs.get("caveat", ""))

    rc = r.get("restraints") or {}
    if rc.get("needs_restraints"):
        L += ["", BAR, "REFINEMENT WILL NOT KNOW THESE", BAR,
              "  " + ", ".join(rc["needs_restraints"]),
              "  " + rc.get("note", "")]

    L += ["", BAR,
          "inputs verified unmodified" if r.get("inputs_intact")
          else "WARNING: an input file changed during the run", BAR]
    return "\n".join(L)
