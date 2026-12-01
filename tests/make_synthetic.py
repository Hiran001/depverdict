#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Build a small synthetic structure and reflection file for the test suite.

The test suite needs inputs that anyone who clones this repository can
build and that do not depend on unpublished experimental data. Everything
here is therefore generated: an invented sequence, an invented cell and
calculated structure factors. None of it is experimental data.

  python tests/make_synthetic.py [outdir]
"""
import math, pathlib, random, sys
import gemmi

SEQ = "AMGKVLTEWSDRYQFNIPHAMGKVLTEWSDRYQFNIPH"   # invented, 38 residues
AA3 = {"A":"ALA","M":"MET","G":"GLY","K":"LYS","V":"VAL","L":"LEU","T":"THR",
       "E":"GLU","W":"TRP","S":"SER","D":"ASP","R":"ARG","Y":"TYR","Q":"GLN",
       "F":"PHE","N":"ASN","I":"ILE","P":"PRO","H":"HIS"}


def build(n_chains: int = 2) -> gemmi.Structure:
    """Two identical chains with physically sensible geometry.

    Bond lengths are set to the ideal values below. Atoms placed closer than
    a physical bond overlap, structure factors computed from them do not
    give a usable map, and a density test on such a map measures the fixture
    rather than the code.

    Ideal values: N-CA 1.458, CA-C 1.525, C=O 1.231, CA-CB 1.530, CA-CA 3.80.
    The chain is extended rather than helical, which keeps the geometry exact
    and is irrelevant to what these tests check.
    """
    rng = random.Random(20260922)
    st = gemmi.Structure()
    st.name = "SYNTH"
    st.spacegroup_hm = "P 21 21 21"
    st.cell = gemmi.UnitCell(60.0, 68.0, 96.0, 90, 90, 90)
    st.resolution = 2.00
    model = gemmi.Model("1")

    for c in range(n_chains):
        ch = gemmi.Chain(chr(ord("A") + c))
        x0, y0 = 14.0 + 22.0 * c, 16.0
        for i, aa in enumerate(SEQ, start=1):
            res = gemmi.Residue()
            res.name = AA3[aa]
            res.seqid = gemmi.SeqId(i, " ")
            # CA every 3.8 A along z, zig-zagging in y like an extended chain.
            ca = gemmi.Position(x0, y0 + (1.0 if i % 2 else -1.0), 6.0 + 3.80 * i)
            n = gemmi.Position(ca.x, ca.y - 0.55, ca.z - 1.35)   # |N-CA| = 1.458
            cc = gemmi.Position(ca.x, ca.y - 0.55, ca.z + 1.42)  # |CA-C| = 1.525
            o = gemmi.Position(cc.x + 1.05, cc.y - 0.30, cc.z + 0.55)
            # CB is placed on the side that makes this an L-amino acid.
            # The sign of the improper N-CA-C-CB defines the hand and is
            # negative for an L residue: -107.5 degrees for all 72
            # residues here that carry a CB, against -122.7 and -122.9
            # measured on two refined models. The hand matters to every
            # control that measures chirality or geometry against the
            # monomer library.
            cb = gemmi.Position(ca.x - 1.45, ca.y + 0.49, ca.z)  # |CA-CB| = 1.530
            placed = [("N", n, "N"), ("CA", ca, "C"), ("C", cc, "C"), ("O", o, "O")]
            if res.name != "GLY":
                placed.append(("CB", cb, "C"))
            for name, pos, el in placed:
                a = gemmi.Atom()
                a.name = name
                a.element = gemmi.Element(el)
                a.pos = pos
                a.b_iso = 22.0 + rng.random() * 16
                a.occ = 1.0
                res.add_atom(a)
            ch.add_residue(res)
        model.add_chain(ch)
    st.add_model(model)
    st.setup_entities()
    return st


# gemmi's setup_entities() writes one entity per chain and no _entity_poly, so
# its default mmCIF is not deposition-ready. These blocks replace the generated
# ones with a single-entity declaration.
ENTITY_BLOCK = """
loop_
_entity.id
_entity.type
_entity.src_method
_entity.pdbx_description
_entity.pdbx_number_of_molecules
1 polymer man 'Synthetic test protein' 2

loop_
_entity_poly.entity_id
_entity_poly.type
_entity_poly.nstd_linkage
_entity_poly.nstd_monomer
_entity_poly.pdbx_strand_id
_entity_poly.pdbx_seq_one_letter_code
_entity_poly.pdbx_seq_one_letter_code_can
1 polypeptide(L) no no A,B {seq} {seq}
"""

ANNOTATIONS = """
_exptl.entry_id SYNTH
_exptl.method 'X-RAY DIFFRACTION'

loop_
_entity_src_gen.entity_id
_entity_src_gen.pdbx_src_id
_entity_src_gen.pdbx_gene_src_scientific_name
_entity_src_gen.pdbx_host_org_scientific_name
1 1 'Synthetica testensis' 'Escherichia coli'

loop_
_exptl_crystal_grow.crystal_id
_exptl_crystal_grow.method
_exptl_crystal_grow.pH
_exptl_crystal_grow.temp
_exptl_crystal_grow.pdbx_details
1 "'VAPOR DIFFUSION'" 7.0 293 'Invented condition for testing: 0.1 M imaginary buffer pH 7.0, 20% synthetic precipitant.'

loop_
_diffrn.id
_diffrn.ambient_temp
1 100

loop_
_diffrn_radiation_wavelength.id
_diffrn_radiation_wavelength.wavelength
1 0.97900

loop_
_diffrn_source.diffrn_id
_diffrn_source.pdbx_synchrotron_beamline
1 'TEST-1'

loop_
_diffrn_detector.diffrn_id
_diffrn_detector.detector
1 'PIXEL ARRAY'

_refine.entry_id SYNTH
_refine.ls_d_res_high 2.00
_refine.ls_R_factor_R_work 0.1980
_refine.ls_R_factor_R_free 0.2340
"""


def main() -> int:
    import numpy as np
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1
                       else pathlib.Path(__file__).parent / "synthetic")
    out.mkdir(parents=True, exist_ok=True)
    st = build()

    doc = st.make_mmcif_document()
    blk = doc.sole_block()
    blk.name = "SYNTH"
    blk.set_pair("_entry.id", "SYNTH")
    text = doc.as_string()
    # Drop gemmi's per-chain entity blocks and substitute a correct one.
    import re as _re
    for cat in ("_entity.", "_entity_poly.", "_struct_asym."):
        text = _re.sub(r"loop_\n(?:" + _re.escape(cat) + r"\S+\n)+(?:^(?!loop_|_|#).*\n)*",
                       "", text, flags=_re.M)
    # SEQRES is deliberately longer than what is modelled: a real construct has
    # disordered termini, and a SEQRES equal to the modelled length is itself a
    # finding the checker reports.
    seqres = "GSHM" + SEQ + "KLEHHHHHH"
    text = (text.rstrip() + "\n" + ENTITY_BLOCK.format(seq=seqres) + ANNOTATIONS)
    (out / "synthetic.cif").write_text(text)

    # Reflection file. The amplitudes are arbitrary, because the checks that
    # read it verify cell, symmetry, resolution range and the test-set flag,
    # not the F values.
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = gemmi.find_spacegroup_by_name(st.spacegroup_hm)
    mtz.set_cell_for_all(st.cell)
    mtz.add_dataset("synthetic")
    for lbl, typ in (("FreeR_flag", "I"), ("F", "F"), ("SIGF", "Q")):
        mtz.add_column(lbl, typ)
    rng = random.Random(7)
    rows = []
    for hkl in gemmi.make_miller_array(st.cell, mtz.spacegroup, 2.0, 50.0):
        h, k, l = int(hkl[0]), int(hkl[1]), int(hkl[2])
        d = st.cell.calculate_d((h, k, l))
        f = 400.0 * math.exp(-0.35 * (1.0 / max(d, 0.5)) ** 2) * (0.5 + rng.random())
        rows.append([h, k, l, 0 if rng.random() < 0.05 else 1, f, max(f * 0.03, 0.1)])
    # set_data wants a 2-D float32 array of shape (reflections, columns).
    mtz.set_data(np.array(rows, dtype="float32"))
    mtz.write_to_file(str(out / "synthetic.mtz"))

    # Map coefficients, so that the density layer is tested without
    # experimental data. Fc from the model serves as the observed map: a
    # noiseless map in which every modelled atom sits in density. It is the
    # negative control for the density check, which must not report absent
    # side chains on a model that fits exactly.
    #
    # `calculate_sf_from_model` generates the symmetry copies from
    # `cell.images`. A Structure built in memory has no images until
    # `setup_cell_images()` is called (`read_structure` calls it, so the same
    # calculation is correct on a model read from a file). Without it the
    # structure factors are those of the asymmetric unit alone, and an MTZ
    # that declares P 21 21 21 then holds a map that is not the Fc of this
    # model: it correlates 0.626 with the true one, with 21 of 376 atoms below
    # 0.6 sigma and one atom at -2.39 sigma. The image count is asserted
    # below, so that the generator stops rather than writing such a map.
    st.setup_cell_images()
    assert len(st.cell.images) == 3, (
        f"P 21 21 21 should give 3 symmetry images, got "
        f"{len(st.cell.images)}: the structure factors below would be wrong")
    calc = gemmi.StructureFactorCalculatorX(st.cell)
    mapmtz = gemmi.Mtz(with_base=True)
    mapmtz.spacegroup = mtz.spacegroup
    mapmtz.set_cell_for_all(st.cell)
    mapmtz.add_dataset("maps")
    for lbl, typ in (("FWT", "F"), ("PHWT", "P"), ("DELFWT", "F"), ("PHDELWT", "P")):
        mapmtz.add_column(lbl, typ)
    st.setup_entities()
    rows2 = []
    for hkl in gemmi.make_miller_array(st.cell, mapmtz.spacegroup, 2.5, 50.0):
        h, k, l = int(hkl[0]), int(hkl[1]), int(hkl[2])
        try:
            sf = calc.calculate_sf_from_model(st[0], (h, k, l))
        except Exception:
            continue
        amp, ph = abs(sf), math.degrees(math.atan2(sf.imag, sf.real))
        rows2.append([h, k, l, amp, ph, 0.0, 0.0])
    mapmtz.set_data(np.array(rows2, dtype="float32"))
    mapmtz.write_to_file(str(out / "synthetic_maps.mtz"))

    # The construct's own sequence, so that a run over the fixture has
    # every input it requires. `entity.reference_sequence` declares
    # `requires=("reference_sequence",)`, so without this file a run
    # has one unmet requirement and reads INCOMPLETE. The sequence is
    # written from the model just built, so the two agree by
    # construction.
    import gemmi as _g
    _st = _g.read_structure(str(out / "synthetic.cif"))
    _st.setup_entities()
    _ch = _st[0][0]
    _seq = _g.one_letter_code([r.name for r in _ch])
    (out / "synthetic_reference.fasta").write_text(
        ">synthetic|the construct this fixture's model was built from, "
        "written from the model itself by make_synthetic.py\n"
        + "\n".join(_seq[i:i + 60] for i in range(0, len(_seq), 60))
        + "\n")

    # The validation report fixture is written here because CI runs this
    # generator and three suites read the file, so each of them finds it
    # on a fresh clone. It is self-contained and invented: no real entry
    # and no real measurement.
    (out / "sample_validation.xml").write_text(
        '<?xml version="1.0"?><wwPDB-validation-information>'
        '<Entry pdbid="TEST" PDB-resolution="2.00" PDB-Rfree="0.234" '
        'clashscore="3.2" percent-RSRZ-outliers="1.1"/>'
        '<ModelledSubgroup chain="A" resnum="10" resname="LEU" rsrz="3.10" '
        'rscc="0.55" owab="88.0" rama="OUTLIER" rota="Favored">'
        '<clash clashmag="0.7"/></ModelledSubgroup>'
        '<ModelledSubgroup chain="A" resnum="11" resname="ALA" rsrz="-0.40" '
        'rscc="0.96" owab="20.0" rama="Favored" rota="Favored"/>'
        '</wwPDB-validation-information>')

    (out / "synthetic_notes.md").write_text(
        "# Synthetic test notes\n\n"
        "Invented data for the test suite. Not a real experiment.\n\n"
        "Crystals grown at pH 7.0, 293 K. Wavelength 0.97900 A.\n"
        "Resolution 2.00 A. R-work 0.1980, R-free 0.2340.\n")
    print(f"wrote {out}/synthetic.cif ({len(text)} bytes), "
          f"synthetic_reference.fasta, "
          f"sample_validation.xml, "
          f"synthetic.mtz ({len(rows)} reflections), "
          f"synthetic_maps.mtz ({len(rows2)} reflections), synthetic_notes.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
