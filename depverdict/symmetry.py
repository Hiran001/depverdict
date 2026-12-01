# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Lamabadu Warnakulasuriya Patabendige Hiran Malinda
"""A neighbour search that sees the symmetry copies.

Guards against one failure mode: a distance computed as though the crystal had
no symmetry.

A periodic image must be taken from the neighbour-search mark rather than from
image 0, and the mark can only carry a symmetry image if the unit cell knows
its symmetry images. A `gemmi.Structure` does not necessarily know them.

    gemmi.read_structure(path)   ->  cell.images populated from the file
    Structure() built in memory  ->  cell.images empty
    st.setup_entities()          ->  does not populate cell.images
    st.setup_cell_images()       ->  populates them
    st.clone()                   ->  carries whatever the original had

So an in-memory or rebuilt structure loses every symmetry copy without an
error, and `NeighborSearch` then reports only the asymmetric unit. On a
four-atom structure in P 21 21 21 with the images unset, a point the search
reports as empty at a 6.0 Angstrom clearance is **5.778 Angstrom** from a
symmetry image of an atom, as computed by expanding the space group's
operations over the 27 neighbouring cells.

The error matters wherever "is this space empty" decides something. A point
sitting against a neighbouring molecule is counted as solvent, so a solvent
distribution picks up real density, its high percentile rises, the per-atom
threshold rises with it, and real ligand atoms fall below it. The result is a
false blocker against a correct model.

A structure read with `gemmi.read_structure` carries its images. The guard
costs one function call and protects any caller that builds or rebuilds a
structure in memory.
"""
from __future__ import annotations

import gemmi


class SymmetryNotSetUp(ValueError):
    """The cell does not know its symmetry images, so no search can see them."""


def n_symmetry_operations(st) -> int:
    """How many operations this structure's space group has, identity included."""
    sg = None
    if getattr(st, "spacegroup_hm", None):
        sg = gemmi.find_spacegroup_by_name(st.spacegroup_hm)
    if sg is None:
        return 1
    return len(list(sg.operations()))


def assert_symmetry_set_up(st, what: str = "this operation") -> None:
    """Raise if the cell cannot produce the symmetry images it should have.

    A genuine P 1 structure has no images and that is correct, so the check is
    not "images exist" but "images exist if the space group has operations
    beyond the identity". Zero images under P 21 21 21 means they were not
    computed, not that the crystal has no symmetry.
    """
    n_ops = n_symmetry_operations(st)
    n_img = len(st.cell.images)
    if n_ops > 1 and n_img == 0:
        raise SymmetryNotSetUp(
            f"{what} needs symmetry-aware distances, but this structure's "
            f"unit cell carries NO symmetry images while its space group "
            f"({st.spacegroup_hm}) has {n_ops} operations. Every neighbour "
            f"search would see the asymmetric unit only, and would report "
            f"points that sit against a neighbouring molecule as empty "
            f"solvent. Call st.setup_cell_images() after building or editing "
            f"the structure. setup_entities() does NOT do this, and "
            f"gemmi.read_structure() does, which is why reading from a file "
            f"hides the problem.")


def neighbor_search(st, radius: float, model_index: int = 0):
    """A populated `gemmi.NeighborSearch`, after checking it can see symmetry."""
    assert_symmetry_set_up(st, f"a neighbour search at {radius} A")
    return gemmi.NeighborSearch(st[model_index], st.cell, radius).populate()
