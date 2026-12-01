# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""Map coefficients from a model and its data, with no library.

These controls pin one property: a blocker on a later part of the
pipeline does not block an earlier one. REFMAC refuses a whole model
when one component is absent from the monomer library, so a map written
by a refinement run is then unavailable. `maps_from_model.compute`
works from element form factors and needs no library, so the
density-gated protein routes stay reachable for such a model.
"""
from __future__ import annotations

import pathlib

import gemmi
import pytest

from depverdict import maps_from_model as MM


@pytest.fixture
def a_model_and_its_data(tmp_path):
    """A small structure and an MTZ of amplitudes computed from it.

    The fixture is built here rather than read from disk, so the
    control names no path on a particular machine and runs anywhere.
    """
    st = gemmi.Structure()
    st.spacegroup_hm = "P 21 21 21"
    st.cell = gemmi.UnitCell(30, 40, 50, 90, 90, 90)
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    # Enough atoms to give a hundred common reflections, the floor
    # below which `compute` refuses.
    for i in range(1, 13):
        res = gemmi.Residue()
        res.name, res.seqid = "ALA", gemmi.SeqId(str(i))
        for nm, el, dx in (("N", "N", 0.0), ("CA", "C", 1.4),
                           ("C", "C", 2.5), ("O", "O", 3.1)):
            a = gemmi.Atom()
            a.name, a.element = nm, gemmi.Element(el)
            a.pos = gemmi.Position(3.0 + i * 1.8 + dx,
                                   5.0 + (i % 3) * 2.0,
                                   7.0 + (i % 5) * 1.5)
            a.b_iso, a.occ = 20.0, 1.0
            res.add_atom(a)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    mp = tmp_path / "m.cif"
    st.make_mmcif_document().write_file(str(mp))

    # The data are computed from this model, so the scale is
    # meaningful and the join is non-empty.
    st2 = gemmi.read_structure(str(mp))
    st2.setup_entities()
    dc = gemmi.DensityCalculatorX()
    dc.d_min = 2.5
    dc.rate = 1.5
    dc.set_grid_cell_and_spacegroup(st2)
    dc.set_refmac_compatible_blur(st2[0])
    dc.put_model_density_on_grid(st2[0])
    sf = gemmi.transform_map_to_f_phi(dc.grid, half_l=True)
    asu = sf.prepare_asu_data(dmin=dc.d_min)

    import numpy as np
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = st2.find_spacegroup()
    mtz.cell = st2.cell
    mtz.add_dataset("obs")
    mtz.add_column("F", "F")
    mtz.add_column("SIGF", "Q")
    rows = [list(r.hkl) + [abs(r.value), 0.1 * abs(r.value) + 0.01]
            for r in asu]
    mtz.set_data(np.asarray(rows, dtype=np.float32))
    dp = tmp_path / "d.mtz"
    mtz.write_to_file(str(dp))
    return str(mp), str(dp)


def test_the_route_runs_and_depverdicts_OWN_reader_opens_it(
        a_model_and_its_data, tmp_path):
    """The postcondition is checked on the consumer, not on the labels.

    `compute` checks that the four column labels exist. This control
    additionally requires that the package's own `Maps` reader opens
    the file, matches it to the model and samples it at an atom, which
    is what a density gate does with it.
    """
    model, data = a_model_and_its_data
    out = tmp_path / "computed.mtz"
    rep = MM.compute(model, data, str(out))

    assert rep["route"] == MM.ROUTE_COMPUTED
    assert rep["needs_no_library"] is True
    assert rep["n_reflections"] > 0, rep
    assert pathlib.Path(out).is_file()

    # The consumer: the route is usable only if `Maps` opens what it
    # wrote.
    from depverdict.diagnose.density import Maps
    maps = Maps(str(out))
    assert maps.best_labels == ("FWT", "PHWT"), maps.best_labels
    assert maps.diff_labels == ("DELFWT", "PHDELWT"), maps.diff_labels

    # The map must match the model, which is the check a gate makes
    # before sampling anything.
    st = gemmi.read_structure(model)
    st.setup_entities()
    maps.assert_matches_model(st)

    # It must be sampleable at an atom, which is what a gate does.
    atom = st[0]["A"][0][1]
    v = maps.best.interpolate_value(atom.pos)
    assert isinstance(float(v), float)


def test_it_states_what_it_is_NOT():
    """The route declares its limits and is distinguishable by name.

    The computed map is not the archive's map and not what a refinement
    program writes: it carries no sigma-A weighting and no bulk solvent
    correction. A verdict taken on it is therefore a weaker statement
    than the same verdict on the archive's map.
    """
    assert MM.ROUTE_COMPUTED != MM.ROUTE_REFINEMENT
    joined = " ".join(MM.COMPUTED_LIMITS).lower()
    assert "sigma-a" in joined or "sigma-a weighting" in joined
    assert "bulk solvent" in joined
    assert "no monomer library" in joined or "needs no monomer" in joined


def test_intensities_are_REFUSED_and_not_converted(
        a_model_and_its_data, tmp_path):
    """A naive square root biases the weak reflections.

    Those are exactly the ones a difference map depends on, and
    nothing in this package would detect the bias, so the route
    refuses rather than converting badly.
    """
    model, data = a_model_and_its_data
    with pytest.raises(RuntimeError) as exc:
        MM.compute(model, data, str(tmp_path / "x.mtz"),
                   observation_kind="intensity")
    assert "French-Wilson" in str(exc.value), str(exc.value)


def test_a_mismatched_space_group_is_REFUSED(a_model_and_its_data,
                                             tmp_path):
    """A model and an MTZ from different crystals are refused.

    The arithmetic would succeed on such a pair, and the resulting map
    would describe neither crystal.
    """
    model, data = a_model_and_its_data
    st = gemmi.read_structure(model)
    st.setup_entities()
    st.spacegroup_hm = "P 1"
    other = tmp_path / "wrong_sg.cif"
    st.make_mmcif_document().write_file(str(other))
    with pytest.raises(RuntimeError) as exc:
        MM.compute(str(other), data, str(tmp_path / "y.mtz"))
    assert "different crystals" in str(exc.value), str(exc.value)
