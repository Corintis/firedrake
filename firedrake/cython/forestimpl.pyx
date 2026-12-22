# cython: language_level=3

# Wrappers for the PETSc DMForest functions that petsc4py does not expose
from firedrake.petsc import PETSc

cimport mpi4py.MPI as MPI
cimport petsc4py.PETSc as PETSc

include "petschdr.pxi"


def create_forest(PETSc.DM base, PetscInt refinement_level, PetscInt overlap) -> PETSc.DM:
    """Create a forest of octrees with one tree for each cell of a mesh.

    Parameters
    ----------
    base : petsc4py.PETSc.DMPlex
        A quadrilateral or hexahedral mesh without overlap.
    refinement_level : int
        The number of uniform refinements of each tree.
    overlap : int
        The number of layers of ghost cells.

    Returns
    -------
    petsc4py.PETSc.DM
        The forest.
    """
    cdef PETSc.DM forest = PETSc.DM().create(comm=base.comm)

    forest.setType({2: "p4est", 3: "p8est"}[base.getDimension()])
    CHKERR(DMForestSetBaseDM(forest.dm, base.dm))
    CHKERR(DMForestSetInitialRefinement(forest.dm, refinement_level))
    CHKERR(DMForestSetPartitionOverlap(forest.dm, overlap))
    forest.setUp()
    return forest


def adapt_forest(PETSc.DM forest, PETSc.DMLabel adapt_label) -> PETSc.DM:
    """Create a new forest from the adaptation flags of the cells of a forest.

    Parameters
    ----------
    forest : petsc4py.PETSc.DM
        The forest to adapt.
    adapt_label : petsc4py.PETSc.DMLabel
        The label that gives the PETSc ``DMAdaptFlag`` of each cell.

    Returns
    -------
    petsc4py.PETSc.DM
        The new forest. It refers to ``forest`` until
        `forget_adaptivity_forest` is called.
    """
    cdef PETSc.DM new_forest = PETSc.DM()
    cdef PETSc.Comm comm = forest.comm

    CHKERR(DMForestTemplate(forest.dm, comm.comm, &new_forest.dm))
    CHKERR(DMForestSetAdaptivityLabel(new_forest.dm, <DMLabel>adapt_label.dmlabel))
    CHKERR(DMForestSetComputeAdaptivitySF(new_forest.dm, PETSC_FALSE))
    new_forest.setUp()
    return new_forest


def forget_adaptivity_forest(PETSc.DM forest) -> None:
    """Release the forest that a forest was adapted from.

    Parameters
    ----------
    forest : petsc4py.PETSc.DM
        The adapted forest. Convert it to a DMPlex first, because PETSc copies
        the labels from the previous forest during this conversion.
    """
    CHKERR(DMForestSetAdaptivityForest(forest.dm, NULL))
