"""Meshes made of octrees, with hanging nodes, that p4est refines."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from petsctools import get_external_packages
from pyop3.mpi import MPI, collective, temp_internal_comm

from firedrake.cython import dmcommon, forestimpl
from firedrake.mesh.geometry import Mesh, MeshGeometry, coordinates_from_topology
from firedrake.mesh.topology import DISTRIBUTION_PARAMETERS_NOOP
from firedrake.petsc import PETSc
from firedrake.utils import IntType

if TYPE_CHECKING:
    from firedrake.function import Function


# PETSc's DMAdaptFlag values, for the adapt label.
_DM_ADAPT_KEEP = 0
_DM_ADAPT_REFINE = 1

_REFINEMENTS_LABEL = "_firedrake_forest_refinements"


@PETSc.Log.EventDecorator()
@collective
def OctreeMesh(base_mesh: MeshGeometry, refinement_level: int = 0) -> MeshGeometry:
    """Make a mesh that can be refined locally with hanging nodes.

    Each cell of the base mesh becomes the root of a quadtree or an octree.
    Use `~firedrake.mesh.geometry.MeshGeometry.refine_marked_elements` to
    refine the new mesh. Each refinement splits a cell into 4 quadrilaterals
    or 8 hexahedra, and does not split its neighbours. It keeps a size ratio of
    at most 2 between cells that touch.

    Parameters
    ----------
    base_mesh
        A quadrilateral or hexahedral mesh with coordinates of degree 1.
    refinement_level
        The number of uniform refinements of the base mesh.

    Returns
    -------
    MeshGeometry
        The new mesh. It does not share its parallel distribution with
        ``base_mesh``.

    Notes
    -----
    The mesh supports only discontinuous function spaces. In integrals over
    the facets between cells of different size, the ``'+'`` side is the smaller
    cell.

    On these facets, `ufl.FacetArea` is the area of the facet of the smaller
    cell on both sides. The usual cell size ``CellVolume(mesh)/FacetArea(mesh)``
    is thus larger on the ``'-'`` side than the length of the larger cell: 2
    times on quadrilaterals and 4 times on hexahedra. Take this into account in
    penalty terms.

    The mesh always has an overlap of one layer of cells. The overlap of
    ``base_mesh`` has no effect.

    This function requires PETSc with p4est
    (configure PETSc with ``--download-p4est``).
    """
    if "p4est" not in get_external_packages():
        raise RuntimeError("OctreeMesh requires PETSc to be configured with '--download-p4est'")

    topology = base_mesh.topology
    if topology.extruded or topology.ufl_cell().cellname not in {"quadrilateral", "hexahedron"}:
        raise ValueError(f"OctreeMesh requires a quadrilateral or hexahedral mesh, not {topology.ufl_cell()}")
    if topology.has_hanging_facets:
        raise ValueError("The base mesh must not have hanging nodes")
    if topology.submesh_parent is not None:
        raise NotImplementedError("Cannot make an OctreeMesh from a submesh")
    _check_plex_coordinates(base_mesh)

    # p4est makes its own partition, so it needs the base mesh without overlap
    from firedrake.mg.mesh import make_unoverlapped_dm
    dm = topology.topology_dm
    if topology._is_globally_orientable:
        dmcommon.label_quad_orientations(topology, topology._flat_cell_closures_and_perms[1])
    try:
        base_dm = make_unoverlapped_dm(dm)
    finally:
        dm.removeLabel(dmcommon.QUAD_ORIENTATION_LABEL)

    forest = forestimpl.create_forest(base_dm, refinement_level, 1)
    return _mesh_from_forest(forest, forest.convert(PETSc.DM.Type.PLEX), base_mesh)


def refine_octree_mesh(mesh: MeshGeometry, cell_marker: Function) -> MeshGeometry:
    """Refine a mesh made by `OctreeMesh`.

    Parameters
    ----------
    mesh
        The mesh to refine.
    cell_marker
        A scalar DG0 function on ``mesh``: cells with a positive value ``n``
        are refined ``n`` times.

    Returns
    -------
    MeshGeometry
        The refined mesh. It does not share its parallel distribution with
        ``mesh``.
    """
    V = cell_marker.function_space()
    if V.mesh() is not mesh:
        raise ValueError("The marker must be defined on the mesh to refine")
    element = V.ufl_element()
    if element.family() not in {"DQ", "Discontinuous Lagrange"} or element.degree() != 0 or V.value_size != 1:
        raise ValueError(f"The marker must be a scalar function in DG0, not {element}")
    _check_plex_coordinates(mesh)

    forest = mesh._forest
    plex = mesh.topology_dm
    marks = cell_marker.dat.data_ro_with_halos.real[mesh.topology._old_to_new_cell_numbering]
    # The number of refinements that remain for each cell of the DMPlex. Each
    # positive value refines the cell at least one time.
    refinements = np.maximum(np.rint(marks), marks > 0).astype(IntType)

    while True:
        # PETSc copies the labels of a cell to its children, and moves them to
        # other processes with the cells.
        adapt_label = PETSc.DMLabel().create("adapt", comm=PETSc.COMM_SELF)
        adapt_label.setDefaultValue(_DM_ADAPT_KEEP)
        marked, = np.nonzero(refinements > 0)
        adapt_label.setStratumIS(
            _DM_ADAPT_REFINE, PETSc.IS().createGeneral(marked.astype(IntType), comm=PETSc.COMM_SELF)
        )
        forest.removeLabel(_REFINEMENTS_LABEL)
        forest.createLabel(_REFINEMENTS_LABEL)
        for remaining in np.unique(refinements[refinements > 1]):
            cells, = np.nonzero(refinements == remaining)
            forest.getLabel(_REFINEMENTS_LABEL).setStratumIS(
                remaining - 1, PETSc.IS().createGeneral(cells.astype(IntType), comm=PETSc.COMM_SELF)
            )

        new_forest = forestimpl.adapt_forest(forest, adapt_label)
        forest.removeLabel(_REFINEMENTS_LABEL)
        plex = new_forest.convert(PETSc.DM.Type.PLEX)
        forestimpl.forget_adaptivity_forest(new_forest)
        forest = new_forest

        c_start, c_end = plex.getHeightStratum(0)
        refinements = np.zeros(c_end - c_start, dtype=IntType)
        label = plex.getLabel(_REFINEMENTS_LABEL)
        for remaining in label.getValueIS().indices:
            if remaining > 0:
                points = label.getStratumIS(remaining).indices
                refinements[points[(c_start <= points) & (points < c_end)] - c_start] = remaining
        with temp_internal_comm(mesh.comm) as icomm:
            if not icomm.allreduce(bool((refinements > 0).any()), MPI.LOR):
                break

    forest.removeLabel(_REFINEMENTS_LABEL)
    plex.removeLabel(_REFINEMENTS_LABEL)
    return _mesh_from_forest(forest, plex, mesh)


def _check_plex_coordinates(mesh: MeshGeometry) -> None:
    """Raise an error if the DMPlex does not hold the coordinates of a mesh.

    p4est reads the coordinates of the DMPlex, so it ignores any other change
    of the coordinates.
    """
    coordinates = mesh.coordinates
    element = coordinates.function_space().ufl_element()
    if element.family() != "Q" or element.degree() != 1:
        raise NotImplementedError(
            f"OctreeMesh requires continuous coordinates of degree 1, not {element}"
        )
    plex_coordinates = coordinates_from_topology(mesh.topology, element)
    expected = plex_coordinates.dat.data_ro
    error = np.max(np.abs(coordinates.dat.data_ro - expected), initial=0)
    scale = np.max(np.abs(expected), initial=0)
    with temp_internal_comm(mesh.comm) as icomm:
        error = icomm.allreduce(error, MPI.MAX)
        scale = icomm.allreduce(scale, MPI.MAX)
    # Written such that NaN coordinates are also an error
    if not error <= 1e-12*scale:
        raise NotImplementedError("Octree refinement does not support a mesh with changed coordinates")


def _mesh_from_forest(forest: PETSc.DM, plex: PETSc.DMPlex, source_mesh: MeshGeometry) -> MeshGeometry:
    """Make a Firedrake mesh from a forest and its conversion to a DMPlex."""
    # This label describes the points of the base mesh, not of the new mesh.
    # Mesh() makes it again.
    plex.removeLabel("firedrake_is_ghost")
    plex.setName(source_mesh.topology.name)
    mesh = Mesh(
        plex,
        name=source_mesh.name,
        reorder=False,
        distribution_parameters=DISTRIBUTION_PARAMETERS_NOOP,
        comm=source_mesh.comm,
        tolerance=source_mesh.tolerance,
    )
    mesh._forest = forest
    return mesh
