import itertools

import numpy as np
import pytest

from firedrake import *
from firedrake.mesh import plex_from_cell_list


pytestmark = pytest.mark.skipp4est


def rotated_mesh(dim, n=3, distortion=0.):
    """Make a mesh whose cells have random rotations.

    The mesh has affine cells if ``distortion`` is zero.
    """
    # DMPlex vertex orders of the reference cells
    if dim == 2:
        corners = np.array([(0, 0), (1, 0), (1, 1), (0, 1)])
    else:
        corners = np.array([(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0),
                            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
    rotations = []
    for axes in itertools.permutations(range(dim)):
        for signs in itertools.product((1, -1), repeat=dim):
            matrix = np.eye(dim, dtype=int)[list(axes)] * signs
            if round(np.linalg.det(matrix)) == 1:
                rotations.append(((2*corners - 1) @ matrix + 1) // 2)

    rng = np.random.default_rng(1)
    cells = []
    for cell in itertools.product(range(n), repeat=dim):
        vertices = np.asarray(cell) + rotations[rng.integers(len(rotations))]
        cells.append(np.ravel_multi_index(vertices.T, (n+1,)*dim))
    coords = np.stack(np.meshgrid(*[np.linspace(0, 1, n+1)]*dim, indexing="ij"), axis=-1).reshape(-1, dim)
    coords += rng.uniform(-distortion/n, distortion/n, size=coords.shape)
    # An affine map keeps polynomials in the DQ space
    coords = coords @ (np.eye(dim) + np.triu(np.full((dim, dim), 0.2), 1))
    if COMM_WORLD.rank != 0:
        cells = np.empty((0, 2**dim), dtype=int)
        coords = np.empty((0, dim))
    return Mesh(plex_from_cell_list(dim, np.asarray(cells), coords, COMM_WORLD))


def refine_near(mesh, point, radius, value=1):
    """Refine the cells whose centre is near a point."""
    x = SpatialCoordinate(mesh)
    distance = sqrt(sum((xi - pi)**2 for xi, pi in zip(x, point)))
    centre_distance = Function(FunctionSpace(mesh, "DG", 0)).interpolate(distance)
    marker = Function(FunctionSpace(mesh, "DG", 0))
    marker.interpolate(conditional(centre_distance < radius, value, 0))
    return mesh.refine_marked_elements(marker)


def base_mesh(name):
    return {
        "quad": lambda: UnitSquareMesh(3, 3, quadrilateral=True),
        "hex": lambda: UnitCubeMesh(3, 3, 3, hexahedral=True),
        "quad_rotated": lambda: rotated_mesh(2),
        "hex_rotated": lambda: rotated_mesh(3),
    }[name]()


@pytest.fixture(params=["quad", "hex", "quad_rotated", "hex_rotated"])
def mesh(request):
    mesh = OctreeMesh(base_mesh(request.param))
    dim = mesh.topological_dimension
    mesh = refine_near(mesh, (0.3,)*dim, 0.4)
    return refine_near(mesh, (0.3,)*dim, 0.2)


def polynomial(mesh, degree):
    x = SpatialCoordinate(mesh)
    return sum((i + 1) * xi**degree for i, xi in enumerate(x)) + x[0]*x[1]**(degree-1) + 1


def sipg(V, exact):
    """Return the SIPG solution of a Poisson problem with a known solution."""
    mesh = V.mesh()
    n = FacetNormal(mesh)
    u, v = TrialFunction(V), TestFunction(V)
    degree = V.ufl_element().degree()
    h = CellVolume(mesh)/FacetArea(mesh)
    alpha = Constant(4*(degree+1)**2)
    h_avg = (h("+") + h("-"))/2
    a = (
        inner(grad(u), grad(v))*dx
        - inner(avg(grad(u)), jump(v, n))*dS
        - inner(jump(u, n), avg(grad(v)))*dS
        + alpha/h_avg*inner(jump(u), jump(v))*dS
        - inner(dot(grad(u), n), v)*ds
        - inner(u, dot(grad(v), n))*ds
        + alpha/h*inner(u, v)*ds
    )
    L = (
        inner(-div(grad(exact)), v)*dx
        - inner(exact, dot(grad(v), n))*ds
        + alpha/h*inner(exact, v)*ds
    )
    uh = Function(V)
    solve(a == L, uh, solver_parameters={"ksp_type": "cg", "pc_type": "bjacobi",
                                         "sub_pc_type": "icc", "ksp_rtol": 1e-13})
    return uh


@pytest.mark.parallel([1, 2, 3])
def test_facet_area():
    mesh = OctreeMesh(UnitSquareMesh(2, 2, quadrilateral=True))
    # Refine the lower left cell of 4 cells
    mesh = refine_near(mesh, (0.25, 0.25), 0.1)
    assert mesh.comm.allreduce(mesh.cells.owned.local_size) == 7
    # 2 lines of length 1 between the base cells, and 2 of length 1/2 in the
    # refined cell
    assert np.isclose(assemble(Constant(1)*dS(domain=mesh)), 3)


@pytest.mark.parallel([1, 2, 3])
def test_volume(mesh):
    dim = mesh.topological_dimension
    x = SpatialCoordinate(mesh)
    n = FacetNormal(mesh)
    # The affine map of the rotated mesh has determinant 1
    assert np.isclose(assemble(1*dx(domain=mesh)), 1)
    assert np.isclose(assemble(dot(x, n)*ds), dim)


@pytest.mark.parallel([1, 2, 3])
def test_mesh_has_hanging_facets(mesh):
    # The fine cell is always on the '+' side
    volume = CellVolume(mesh)
    difference = assemble(abs(volume("+") - volume("-"))*dS)
    assert difference > 1e-6


@pytest.mark.parallel([1, 2, 3])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_polynomial_is_continuous(mesh, degree):
    V = FunctionSpace(mesh, "DQ", degree)
    p = Function(V).interpolate(polynomial(mesh, degree))
    assert abs(assemble(jump(p)**2*dS)) < 1e-18


@pytest.mark.parallel([1, 2, 3])
def test_polynomial_gradient_is_continuous(mesh):
    V = FunctionSpace(mesh, "DQ", 2)
    p = Function(V).interpolate(polynomial(mesh, 2))
    assert abs(assemble(inner(jump(grad(p)), jump(grad(p)))*dS)) < 1e-17


@pytest.mark.parallel([1, 2, 3])
def test_coordinates_are_continuous(mesh):
    x = SpatialCoordinate(mesh)
    assert abs(assemble(inner(jump(x), jump(x))*dS)) < 1e-20


@pytest.mark.parallel([1, 2, 3])
@pytest.mark.parametrize("dim", [2, 3])
def test_distorted_cells_have_no_gaps(dim):
    mesh = OctreeMesh(rotated_mesh(dim, distortion=0.15))
    mesh = refine_near(mesh, (0.3,)*dim, 0.4)
    x = SpatialCoordinate(mesh)
    assert abs(assemble(inner(jump(x), jump(x))*dS)) < 1e-20


@pytest.mark.parallel([1, 2, 3])
def test_normals_are_opposite(mesh):
    n = FacetNormal(mesh)
    assert abs(assemble(inner(n("+") + n("-"), n("+") + n("-"))*dS)) < 1e-20


@pytest.mark.parallel([1, 2, 3])
def test_divergence_theorem(mesh):
    dim = mesh.topological_dimension
    x = SpatialCoordinate(mesh)
    n = FacetNormal(mesh)
    V = VectorFunctionSpace(mesh, "DQ", 2)
    # Make a field that is discontinuous across all facets
    scale = Function(FunctionSpace(mesh, "DQ", 0)).interpolate(sin(7*x[0]) + cos(5*x[1]))
    v = Function(V).interpolate(scale*as_vector([x[(i+1) % dim]*x[i] for i in range(dim)]))
    lhs = assemble(div(v)*dx)
    rhs = assemble(jump(v, n)*dS + dot(v, n)*ds)
    assert np.isclose(lhs, rhs)


@pytest.mark.parallel([1, 2, 3])
@pytest.mark.parametrize("degree", [1, 2])
def test_poisson_patch(mesh, degree):
    V = FunctionSpace(mesh, "DQ", degree)
    exact = polynomial(mesh, degree)
    uh = sipg(V, exact)
    assert errornorm(exact, uh) < 1e-9


@pytest.mark.parallel([1, 2, 3])
def test_matrix_free_action(mesh):
    V = FunctionSpace(mesh, "DQ", 1)
    x = SpatialCoordinate(mesh)
    n = FacetNormal(mesh)
    u, v = TrialFunction(V), TestFunction(V)
    a = inner(jump(u, n), avg(grad(v)))*dS + inner(jump(u), jump(v))*dS
    f = Function(V).interpolate(sin(5*x[0])*cos(3*x[1]))
    from_matrix = assemble(action(assemble(a), f))
    from_form = assemble(action(a, f))
    assert np.allclose(from_matrix.dat.data_ro, from_form.dat.data_ro)


@pytest.mark.parallel([1, 2, 3])
@pytest.mark.parametrize("cell", ["quad", "hex"])
def test_repeated_refinement(cell):
    # A marker value of 3 gives the same mesh as 3 markers of value 1
    mesh = OctreeMesh(base_mesh(cell))
    dim = mesh.topological_dimension
    centre = (0.5,)*dim
    mesh_all = refine_near(mesh, centre, 0.1, value=3)
    mesh_each = mesh
    for _ in range(3):
        mesh_each = refine_near(mesh_each, centre, sqrt(dim)/6)
    ncells = [m.comm.allreduce(m.cells.owned.local_size) for m in (mesh_all, mesh_each)]
    assert ncells[0] == ncells[1]
    p = Function(FunctionSpace(mesh_all, "DQ", 2)).interpolate(polynomial(mesh_all, 2))
    assert abs(assemble(jump(p)**2*dS)) < 1e-18


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("cell", ["quad", "hex"])
def test_facet_subdomains(cell):
    mesh = OctreeMesh(base_mesh(cell))
    dim = mesh.topological_dimension
    mesh = refine_near(mesh, (0.,)*dim, 0.4)
    for marker in range(1, 2*dim + 1):
        assert np.isclose(assemble(Constant(1)*ds(marker, domain=mesh)), 1)


@pytest.mark.parallel([1, 3])
def test_poisson_convergence():
    errors = []
    for n in [4, 8, 16]:
        mesh = OctreeMesh(UnitSquareMesh(n, n, quadrilateral=True))
        mesh = refine_near(mesh, (0.5, 0.5), 0.3)
        x = SpatialCoordinate(mesh)
        exact = sin(pi*x[0])*exp(x[1])
        errors.append(errornorm(exact, sipg(FunctionSpace(mesh, "DQ", 1), exact)))
    orders = np.log2(np.asarray(errors[:-1])/errors[1:])
    assert (orders > 1.8).all()


def test_continuous_space_is_an_error():
    mesh = OctreeMesh(UnitSquareMesh(2, 2, quadrilateral=True))
    with pytest.raises(NotImplementedError, match="discontinuous"):
        FunctionSpace(mesh, "Q", 1)


@pytest.mark.parametrize("operation", [
    lambda mesh: MeshHierarchy(mesh, 1),
    lambda mesh: ExtrudedMesh(mesh, 2),
    lambda mesh: Submesh(mesh, 2, 0),
    lambda mesh: Tensor(jump(TestFunction(FunctionSpace(mesh, "DQ", 0)))*dS),
], ids=["MeshHierarchy", "ExtrudedMesh", "Submesh", "Slate"])
def test_unsupported_operation_is_an_error(operation):
    mesh = OctreeMesh(UnitSquareMesh(2, 2, quadrilateral=True))
    with pytest.raises(NotImplementedError, match="hanging nodes"):
        operation(mesh)


def test_moved_mesh_is_an_error():
    mesh = UnitSquareMesh(2, 2, quadrilateral=True)
    mesh.coordinates.dat.data_wo[:] *= 2
    with pytest.raises(NotImplementedError, match="changed coordinates"):
        OctreeMesh(mesh)


def test_triangles_are_an_error():
    with pytest.raises(ValueError, match="quadrilateral or hexahedral"):
        OctreeMesh(UnitSquareMesh(2, 2))


def test_conforming_kernels_are_not_reused():
    # The two forms have the same signature, but need different kernels
    base = UnitSquareMesh(2, 2, quadrilateral=True)
    assert np.isclose(assemble(Constant(1)*dS(domain=base)), 2)
    mesh = refine_near(OctreeMesh(base), (0.25, 0.25), 0.1)
    assert np.isclose(assemble(Constant(1)*dS(domain=mesh)), 3)
