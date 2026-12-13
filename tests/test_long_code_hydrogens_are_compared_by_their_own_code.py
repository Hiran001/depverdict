# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A refinement of a component under a substitute code keeps its hydrogens.

`refine.refmac.run` asserts afterwards that the written model carries the
input's hydrogens by chain, residue, component code, atom name and
alternate location. A five-character component is given to the program
under a three-character substitute (`refine.longcode`), and the output is
renamed back before that check reads it. The input's hydrogens were read
from the renamed copy, so every hydrogen of the component counted once as
lost and once as added, and a refinement that carried all of them was
refused ("23 missing and 23 not in the input"). The input's set is now
keyed by the caller's own code. Needs refmac5 and the monomer library.
"""
from __future__ import annotations

import shutil

import gemmi
import pytest

from depverdict import ccp4
from depverdict.refine import refmac


def test_the_components_hydrogens_come_back_and_the_refinement_is_used(
        tmp_path):
    if not (ccp4.find_program("refmac5") or shutil.which("refmac5")):
        pytest.skip("NOT RUN, not a pass: refmac5 is not installed")
    from depverdict.geometry import library
    try:
        root = library.chosen()["path"]
    except library.LibraryUnavailable as exc:
        pytest.skip(f"NOT RUN, not a pass: no monomer library ({exc})")
    from test_covalent_link_refinement import _fixture, _long_code
    fx = _fixture(tmp_path)
    model, dictionary = _long_code(tmp_path, fx)
    st = gemmi.read_structure(model)
    st.setup_entities()
    # No link: the component's own hydrogens are the subject here, and a
    # link would remove the one on the linked atom.
    st.connections.clear()
    names = [n for n in st[0].get_all_residue_names() if n != "A1AIX"]
    monlib = gemmi.read_monomer_lib(str(root), names)
    monlib.read_monomer_cif(dictionary)
    gemmi.prepare_topology(st, monlib,
                           h_change=gemmi.HydrogenChange.ReAddButWater,
                           reorder=True)
    for c in st[0]:
        for r in c:
            for a in r:
                a.occ = 1.0
    (tmp_path / "with_h").mkdir()
    model_h = tmp_path / "with_h" / "model.cif"
    doc = st.make_mmcif_document()
    doc.sole_block().set_pair("_exptl.method", "'X-RAY DIFFRACTION'")
    doc.write_file(str(model_h))
    lig_in = {k for k in refmac.hydrogen_atoms(model_h) if k[3] == "A1AIX"}
    assert lig_in, "the fixture's component carries no hydrogen"
    res = refmac.run(str(model_h), fx["sf"], str(tmp_path / "out"), ncyc=1,
                     libin=dictionary)
    assert res["component_code_substituted"]["mapping"], res[
        "component_code_substituted"]
    out_h = refmac.hydrogen_atoms(res["xyzout"])
    assert lig_in <= out_h, sorted(lig_in - out_h)[:5]
