# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Bond, angle and planarity restraint scores of a model's polymer
residues, against Engh and Huber 2001 with the conformation-dependent
library, as the wwPDB validation report's geometry section computes them.

This file is run as a script under the Python that ships with CCP4
(`ccp4-python`), which carries cctbx's `mmtbx` and the `chem_data/geostd`
restraint library. It imports nothing from depverdict, because it does not
run in depverdict's interpreter. `depverdict.validate.standard_geometry`
calls it and applies the listing rules to what it writes.

Restraints are built as `mmtbx.mp_geo` builds them for the report: geostd
for the standard residues, the conformation-dependent library for the
backbone, hydrogens ignored. Only polymer residues are kept before the
restraints are built, so a ligand with no restraint dictionary cannot stop
the measurement; a link to a ligand is therefore absent, and only link
rows, which the count does not list, are affected.

Every bond and angle with |Z| above `--zcut` is written, keyed on the
residue of the central atom for an angle and of the second atom for a
bond, with the atoms' residue names and numbers. Every planarity
restraint of origin `covalent geometry` is written with the unweighted
least-squares plane rms of its atoms.

Usage: ccp4-python _standard_geometry_worker.py MODEL --out JSON [--zcut Z]
Exit 0 written, 2 the model could not be processed. Nothing else is
written, and an empty list is never written for a model that failed.
"""
import argparse
import json
import math
import sys


POLYMER_CLASSES = ("common_amino_acid", "modified_amino_acid",
                   "common_rna_dna", "modified_rna_dna", "d_amino_acid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--zcut", type=float, default=4.0)
    a = ap.parse_args()
    import iotbx.pdb
    from iotbx.pdb import common_residue_names_get_class as residue_class
    from mmtbx.monomer_library import server, pdb_interpretation
    from mmtbx.validation import restraints
    from cctbx.geometry_restraints.linking_class import linking_class
    import cctbx.geometry_restraints
    from six.moves import cStringIO as StringIO

    pdb_inp = iotbx.pdb.input(file_name=a.model)
    h = pdb_inp.construct_hierarchy()
    cs = pdb_inp.crystal_symmetry()
    dropped = {}
    for m in h.models():
        for ch in m.chains():
            for rg in ch.residue_groups():
                if not any(residue_class(ag.resname) in POLYMER_CLASSES
                           for ag in rg.atom_groups()):
                    for ag in rg.atom_groups():
                        dropped[ag.resname] = dropped.get(ag.resname, 0) + 1
                    ch.remove_residue_group(rg)
            if len(ch.residue_groups()) == 0:
                m.remove_chain(ch)
        break
    for m in list(h.models())[1:]:
        h.remove_model(m)
    h = h.select(h.atom_selection_cache().selection(
        "not (element H or element D)"))
    raw = h.as_pdb_or_mmcif_string(crystal_symmetry=cs).splitlines()
    params = pdb_interpretation.master_params.extract()
    params.restraints_library.cdl = True
    params.clash_guard.nonbonded_distance_threshold = None
    params.allow_polymer_cross_special_position = True
    params.flip_symmetric_amino_acids = False
    ppf = pdb_interpretation.process(
        params=params, mon_lib_srv=server.server(),
        ener_lib=server.ener_lib(), raw_records=raw,
        strict_conflict_handling=False,
        restraints_loading_flags={"use_neutron_distances": False},
        force_symmetry=True,
        substitute_non_crystallographic_unit_cell_if_necessary=True,
        log=StringIO())
    grm = ppf.geometry_restraints_manager()
    hier = ppf.all_chain_proxies.pdb_hierarchy
    xrs = ppf.xray_structure()
    rc = restraints.combined(pdb_hierarchy=hier, xray_structure=xrs,
                             geometry_restraints_manager=grm,
                             ignore_hd=True, outliers_only=True,
                             sigma_cutoff=a.zcut)

    def alt_of(atoms_info):
        for x in atoms_info:
            if x.altloc.strip():
                return x.altloc.strip()
        return ""

    out = {"model": a.model, "cdl": True, "zcut": a.zcut,
           "dropped_nonpolymer": dropped,
           "bonds": [], "angles": [], "planes": []}
    for kind, res in (("bonds", rc.bonds.results),
                      ("angles", rc.angles.results)):
        for r in res:
            ai = r.atoms_info
            c = ai[1]
            out[kind].append({
                "chain": c.chain_id.strip(), "resnum": c.resseq.strip(),
                "icode": c.icode.strip(), "alt": alt_of(ai),
                "resname": c.resname.strip(),
                "atoms": [x.name.strip() for x in ai],
                "resnames": [x.resname.strip() for x in ai],
                "resseqs": [x.resseq.strip() for x in ai],
                "model": r.model, "ideal": r.target, "sigma": r.sigma,
                "z": (r.model - r.target) / r.sigma})
    sites = xrs.sites_cart()
    atoms = hier.atoms()
    covalent = linking_class().get_origin_id("covalent geometry")
    for p in grm.planarity_proxies:
        if p.origin_id != covalent:
            continue
        ats = [atoms[i] for i in p.i_seqs]
        ags = [x.parent() for x in ats]
        rgs = [ag.parent() for ag in ags]
        keys = sorted(set((rg.parent().id.strip(), rg.resseq.strip(),
                           rg.icode.strip()) for rg in rgs))
        alt = ""
        for ag in ags:
            if ag.altloc.strip():
                alt = ag.altloc.strip()
                break
        xyz = [sites[i] for i in p.i_seqs]
        n = len(xyz)
        cx = sum(v[0] for v in xyz) / n
        cy = sum(v[1] for v in xyz) / n
        cz = sum(v[2] for v in xyz) / n
        import numpy as np
        mat = np.array([[v[0] - cx, v[1] - cy, v[2] - cz] for v in xyz])
        sv = np.linalg.svd(mat, compute_uv=False)
        out["planes"].append({
            "residues": keys,
            "resnames": sorted(set(ag.resname.strip() for ag in ags)),
            "atoms": [x.name.strip() for x in ats], "alt": alt,
            "rms_unweighted": float(sv[-1] / math.sqrt(n))})
    out["n_bond_angle_restraints"] = [
        grm.pair_proxies().bond_proxies.simple.size(),
        grm.angle_proxies.size()]
    with open(a.out, "w") as fh:
        json.dump(out, fh)
    print("ok", len(out["bonds"]), len(out["angles"]), len(out["planes"]))


if __name__ == "__main__":
    try:
        main()
    except Exception:                                         # noqa: BLE001
        import traceback
        traceback.print_exc()
        sys.exit(2)
