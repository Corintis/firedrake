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
    plex = plex_from_cell_list(dim, np.asarray(cells), coords, COMM_WORLD)
    return Mesh(plex)


def refine_near(mesh, point, radius, value=1):
    """Refine the cells whose centre is near a point."""
    x = SpatialCoordinate(mesh)
    distance = sqrt(sum((xi - pi)**2 for xi, pi in zip(x, point)))
    W = FunctionSpace(mesh, "DG", 0)
    centre_distance = Function(W)
    centre_distance.interpolate(distance)
    marker = Function(W)
    marker.interpolate(conditional(real(centre_distance) < radius, value, 0))
    return mesh.refine_marked_elements(marker)


def base_mesh(name):
    return {
        "quad": lambda: UnitSquareMesh(3, 3, quadrilateral=True),
        "hex": lambda: UnitCubeMesh(3, 3, 3, hexahedral=True),
        "quad_rotated": lambda: rotated_mesh(2),
        "hex_rotated": lambda: rotated_mesh(3),
    }[name]()


def number_of_cells(mesh):
    return mesh.comm.allreduce(mesh.cells.owned.local_size)


@pytest.fixture(params=["quad", "hex", "quad_rotated", "hex_rotated"])
def mesh(request):
    base = base_mesh(request.param)
    mesh = OctreeMesh(base)
    dim = mesh.topological_dimension
    mesh = refine_near(mesh, (0.3,)*dim, 0.4)
    return refine_near(mesh, (0.3,)*dim, 0.2)


@pytest.fixture
def octree_square():
    """Make an octree mesh of 4 cells of the same size."""
    base = UnitSquareMesh(2, 2, quadrilateral=True)
    return OctreeMesh(base)


def polynomial(mesh, degree):
    x = SpatialCoordinate(mesh)
    return sum((i + 1) * xi**degree for i, xi in enumerate(x)) + x[0]*x[1]**(degree-1) + 1


def sipg(V, exact):
    """Return the SIPG solution of a Poisson problem with a known solution."""
    mesh = V.mesh()
    n = FacetNormal(mesh)
    u = TrialFunction(V)
    v = TestFunction(V)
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
def test_facet_area(octree_square):
    # Refine the lower left cell of 4 cells
    mesh = refine_near(octree_square, (0.25, 0.25), 0.1)
    assert number_of_cells(mesh) == 7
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
    volume = CellVolume(mesh)
    difference = assemble(abs(volume("+") - volume("-"))*dS)
    assert abs(difference) > 1e-6


@pytest.mark.parallel([1, 2, 3])
def test_smaller_cell_is_on_plus_side(mesh):
    volume = CellVolume(mesh)
    # The volumes on both sides of a hanging facet differ by a factor of 4 or 8
    wrong_side = conditional(real(volume("+")) > 1.5*real(volume("-")), 1, 0)
    assert abs(assemble(wrong_side*dS)) == 0


@pytest.mark.parallel([1, 2, 3])
@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("cell", ["quad", "hex"])
def test_refinement_level_number_of_cells(cell, level):
    base = base_mesh(cell)
    mesh = OctreeMesh(base, refinement_level=level)
    dim = mesh.topological_dimension
    assert number_of_cells(mesh) == (3 * 2**level)**dim


@pytest.mark.parallel([1, 2, 3])
@pytest.mark.parametrize("cell", ["quad_rotated", "hex_rotated"])
def test_refinement_level_polynomial_is_continuous(cell):
    base = base_mesh(cell)
    mesh = OctreeMesh(base, refinement_level=1)
    mesh = refine_near(mesh, (0.3,)*mesh.topological_dimension, 0.2)
    V = FunctionSpace(mesh, "DQ", 2)
    p = Function(V)
    p.interpolate(polynomial(mesh, 2))
    assert abs(assemble(jump(p)**2*dS)) < 1e-18


@pytest.mark.parallel([1, 2, 3])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_polynomial_is_continuous(mesh, degree):
    V = FunctionSpace(mesh, "DQ", degree)
    p = Function(V)
    p.interpolate(polynomial(mesh, degree))
    assert abs(assemble(jump(p)**2*dS)) < 1e-18


@pytest.mark.parallel([1, 2, 3])
def test_polynomial_gradient_is_continuous(mesh):
    V = FunctionSpace(mesh, "DQ", 2)
    p = Function(V)
    p.interpolate(polynomial(mesh, 2))
    assert abs(assemble(inner(jump(grad(p)), jump(grad(p)))*dS)) < 1e-17


@pytest.mark.parallel([1, 2, 3])
def test_coordinates_are_continuous(mesh):
    x = SpatialCoordinate(mesh)
    assert abs(assemble(inner(jump(x), jump(x))*dS)) < 1e-20


@pytest.mark.parallel([1, 2, 3])
@pytest.mark.parametrize("dim", [2, 3])
def test_distorted_cells_have_no_gaps(dim):
    base = rotated_mesh(dim, distortion=0.15)
    mesh = OctreeMesh(base)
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
    W = FunctionSpace(mesh, "DQ", 0)
    scale = Function(W)
    scale.interpolate(sin(7*x[0]) + cos(5*x[1]))
    v = Function(V)
    v.interpolate(scale*as_vector([x[(i+1) % dim]*x[i] for i in range(dim)]))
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
    u = TrialFunction(V)
    v = TestFunction(V)
    a = inner(jump(u, n), avg(grad(v)))*dS + inner(jump(u), jump(v))*dS
    f = Function(V)
    f.interpolate(sin(5*x[0])*cos(3*x[1]))
    from_matrix = assemble(action(assemble(a), f))
    from_form = assemble(action(a, f))
    assert np.allclose(from_matrix.dat.data_ro, from_form.dat.data_ro)


@pytest.mark.parallel([1, 2, 3])
@pytest.mark.parametrize("cell", ["quad", "hex"])
def test_repeated_refinement(cell):
    # A marker value of 3 gives the same mesh as 3 markers of value 1
    base = base_mesh(cell)
    mesh = OctreeMesh(base)
    dim = mesh.topological_dimension
    centre = (0.5,)*dim
    mesh_all = refine_near(mesh, centre, 0.1, value=3)
    mesh_each = mesh
    for _ in range(3):
        mesh_each = refine_near(mesh_each, centre, sqrt(dim)/6)
    assert number_of_cells(mesh_all) == number_of_cells(mesh_each)
    V = FunctionSpace(mesh_all, "DQ", 2)
    p = Function(V)
    p.interpolate(polynomial(mesh_all, 2))
    assert abs(assemble(jump(p)**2*dS)) < 1e-18


@pytest.mark.parallel([1, 3])
@pytest.mark.parametrize("cell", ["quad", "hex"])
def test_facet_subdomains(cell):
    base = base_mesh(cell)
    mesh = OctreeMesh(base)
    dim = mesh.topological_dimension
    mesh = refine_near(mesh, (0.,)*dim, 0.4)
    for marker in range(1, 2*dim + 1):
        assert np.isclose(assemble(Constant(1)*ds(marker, domain=mesh)), 1)


@pytest.mark.parallel([1, 3])
def test_poisson_convergence():
    errors = []
    for n in [4, 8, 16]:
        base = UnitSquareMesh(n, n, quadrilateral=True)
        mesh = OctreeMesh(base)
        mesh = refine_near(mesh, (0.5, 0.5), 0.3)
        V = FunctionSpace(mesh, "DQ", 1)
        x = SpatialCoordinate(mesh)
        exact = sin(pi*x[0])*exp(x[1])
        uh = sipg(V, exact)
        errors.append(errornorm(exact, uh))
    orders = np.log2(np.asarray(errors[:-1])/errors[1:])
    assert (orders > 1.8).all()


def test_continuous_space_is_an_error(octree_square):
    with pytest.raises(NotImplementedError, match="discontinuous"):
        FunctionSpace(octree_square, "Q", 1)


def slate_interior_facet_tensor(mesh):
    V = FunctionSpace(mesh, "DQ", 0)
    v = TestFunction(V)
    return Tensor(jump(v)*dS)


def relabeled_mesh(mesh):
    V = FunctionSpace(mesh, "DG", 0)
    indicator = Function(V)
    return RelabeledMesh(mesh, [indicator], [1])


def interior_facet_par_loop(mesh):
    V = FunctionSpace(mesh, "DG", 0)
    f = Function(V)
    par_loop(("{[i]: 0 <= i < 2}", "f[i, 0] = 1"), dS(domain=mesh), {"f": (f, WRITE)})


@pytest.mark.parametrize("operation", [
    pytest.param(lambda mesh: MeshHierarchy(mesh, 1), id="MeshHierarchy"),
    pytest.param(lambda mesh: ExtrudedMesh(mesh, 2), id="ExtrudedMesh"),
    pytest.param(lambda mesh: Submesh(mesh, 2, 0), id="Submesh"),
    pytest.param(slate_interior_facet_tensor, id="Slate"),
    pytest.param(relabeled_mesh, id="RelabeledMesh"),
    pytest.param(interior_facet_par_loop, id="par_loop"),
])
def test_unsupported_operation_is_an_error(octree_square, operation):
    with pytest.raises(NotImplementedError, match="hanging nodes"):
        operation(octree_square)


def test_checkpoint_is_an_error(octree_square, tmp_path):
    with CheckpointFile(str(tmp_path / "mesh.h5"), "w") as checkpoint:
        with pytest.raises(NotImplementedError, match="hanging nodes"):
            checkpoint.save_mesh(octree_square)


@pytest.mark.parametrize("length", [1, 1e-8])
def test_moved_base_mesh_is_an_error(length):
    mesh = SquareMesh(2, 2, length, quadrilateral=True)
    mesh.coordinates.dat.data_wo[:] *= 2
    with pytest.raises(NotImplementedError, match="changed coordinates"):
        OctreeMesh(mesh)


@pytest.mark.parallel([1, 2])
def test_refine_moved_mesh_is_an_error(octree_square):
    octree_square.coordinates.assign(2*octree_square.coordinates)
    V = FunctionSpace(octree_square, "DG", 0)
    marker = Function(V)
    marker.assign(1)
    with pytest.raises(NotImplementedError, match="changed coordinates"):
        octree_square.refine_marked_elements(marker)


def test_marker_on_other_mesh_is_an_error(octree_square):
    other = UnitSquareMesh(2, 2, quadrilateral=True)
    V = FunctionSpace(other, "DG", 0)
    marker = Function(V)
    with pytest.raises(ValueError, match="mesh to refine"):
        octree_square.refine_marked_elements(marker)


@pytest.mark.parametrize("make_space", [
    pytest.param(lambda mesh: FunctionSpace(mesh, "DQ", 1), id="DQ1"),
    pytest.param(lambda mesh: VectorFunctionSpace(mesh, "DG", 0), id="vector"),
    pytest.param(lambda mesh: FunctionSpace(mesh, "R", 0), id="Real"),
])
def test_marker_not_in_dg0_is_an_error(octree_square, make_space):
    V = make_space(octree_square)
    marker = Function(V)
    with pytest.raises(ValueError, match="DG0"):
        octree_square.refine_marked_elements(marker)


def test_triangles_are_an_error():
    mesh = UnitSquareMesh(2, 2)
    with pytest.raises(ValueError, match="quadrilateral or hexahedral"):
        OctreeMesh(mesh)


def test_conforming_kernels_are_not_reused(octree_square):
    # The two forms have the same signature, but need different kernels
    conforming = UnitSquareMesh(2, 2, quadrilateral=True)
    assert np.isclose(assemble(Constant(1)*dS(domain=conforming)), 2)
    mesh = refine_near(octree_square, (0.25, 0.25), 0.1)
    assert np.isclose(assemble(Constant(1)*dS(domain=mesh)), 3)


@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("conforming_measure, octree_measure, expected", [
    pytest.param(dS, dx, 2 + 1, id="conforming_dS"),
    pytest.param(dx, dS, 1 + 3, id="octree_dS"),
    pytest.param(dS, dS, 2 + 3, id="both_dS"),
])
def test_form_on_conforming_and_octree_meshes(octree_square, conforming_measure, octree_measure, expected):
    conforming = UnitSquareMesh(2, 2, quadrilateral=True)
    mesh = refine_near(octree_square, (0.25, 0.25), 0.1)
    one = Constant(1)
    form = one*conforming_measure(domain=conforming) + one*octree_measure(domain=mesh)
    assert np.isclose(assemble(form), expected)


@pytest.mark.parallel([1, 2])
def test_mixed_form_plus_matrix(octree_square):
    mesh = refine_near(octree_square, (0.25, 0.25), 0.1)
    V = FunctionSpace(mesh, "DQ", 1)
    W = V * V
    u = TrialFunction(W)
    v = TestFunction(W)
    a = inner(u, v)*dx + inner(jump(u), jump(v))*dS
    A = assemble(a, mat_type="aij")
    b = Cofunction(W.dual())
    with b.dat.vec_wo as vec:
        vec.set(1)
    # The operator a + A is 2*a
    expected = Function(W)
    solve(A, expected, b, solver_parameters={"ksp_type": "preonly", "pc_type": "lu"})
    uh = Function(W)
    problem = LinearVariationalProblem(a + A, 2*b, uh)
    solver = LinearVariationalSolver(problem, solver_parameters={
        "mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu"})
    solver.solve()
    assert errornorm(expected, uh) < 1e-10
