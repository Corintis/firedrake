Local refinement of quadrilaterals with hanging nodes
=====================================================

This demo shows how to refine a quadrilateral mesh locally. The same functions
work for hexahedral meshes. A refined cell splits into 4 quadrilaterals or 8
hexahedra. Its neighbours do not split, so the mesh has *hanging nodes*: vertices
of a small cell that are in the middle of a facet of a larger cell.

The library `p4est <https://www.p4est.org>`__ supplies the refinement.
Configure PETSc with ``--download-p4est`` to use it. Meshes with hanging nodes
support only discontinuous function spaces.

We solve the Poisson equation

.. math::

   -\nabla^2 u = f \quad \text{in } \Omega = [0, 1]^2, \qquad
   u = g \quad \text{on } \partial \Omega,

where the exact solution has a steep circular front:

.. math::

   u = \arctan(50 (r - 0.7)), \qquad r = \sqrt{x^2 + y^2}.

We start with a conforming mesh. The function :func:`~.OctreeMesh` makes
each of its cells the root of a quadtree.

.. code-block:: python

   from firedrake import *

   mesh = OctreeMesh(UnitSquareMesh(8, 8, quadrilateral=True))

   def exact_solution(mesh):
       x, y = SpatialCoordinate(mesh)
       return atan(50*(sqrt(x**2 + y**2 + 1e-12) - 0.7))

We use the symmetric interior penalty method. The form is the same as on a
conforming mesh. Firedrake finds the facets between cells of different size, and
integrates over each small facet one time. On these facets the ``'+'`` side is the
smaller cell.

.. code-block:: python

   def solve_poisson(mesh, degree=2):
       V = FunctionSpace(mesh, "DQ", degree)
       u = TrialFunction(V)
       v = TestFunction(V)
       n = FacetNormal(mesh)
       h = CellVolume(mesh)/FacetArea(mesh)
       h_avg = (h("+") + h("-"))/2
       alpha = Constant(4*(degree + 1)**2)
       g = exact_solution(mesh)
       f = -div(grad(g))

       a = (inner(grad(u), grad(v))*dx
            - inner(avg(grad(u)), jump(v, n))*dS
            - inner(jump(u, n), avg(grad(v)))*dS
            + alpha/h_avg*inner(jump(u), jump(v))*dS
            - inner(dot(grad(u), n), v)*ds
            - inner(u, dot(grad(v), n))*ds
            + alpha/h*inner(u, v)*ds)
       L = (inner(f, v)*dx
            - inner(g, dot(grad(v), n))*ds
            + alpha/h*inner(g, v)*ds)

       uh = Function(V, name="Solution")
       solve(a == L, uh, solver_parameters={"ksp_type": "preonly", "pc_type": "lu"})
       return uh

To choose the cells to refine, we use the jump of the solution and the jump of its
normal derivative on the facets of each cell.

.. code-block:: python

   def error_indicator(uh):
       mesh = uh.function_space().mesh()
       W = FunctionSpace(mesh, "DG", 0)
       w = TestFunction(W)
       n = FacetNormal(mesh)
       h = CellDiameter(mesh)
       eta = (avg(h)*jump(grad(uh), n)**2 + jump(uh)**2/avg(h))
       return assemble(eta*(w("+") + w("-"))*dS).riesz_representation("l2")

The marker is a function in the ``"DG"`` space of degree 0. A positive value ``n``
refines the cell ``n`` times. The refinement can also split some cells that are not
marked, because cells that touch must not differ by more than one level.

.. code-block:: python

   for level in range(6):
       uh = solve_poisson(mesh)
       error = errornorm(exact_solution(mesh), uh)
       PETSc.Sys.Print(f"Level {level}: {uh.function_space().dim()} DoFs, L2 error {error:.2e}")

       eta = error_indicator(uh)
       with eta.dat.vec_ro as vec:
           _, eta_max = vec.max()
       marker = Function(eta.function_space()).interpolate(conditional(eta > 0.1*eta_max, 1, 0))
       mesh = mesh.refine_marked_elements(marker)

A runnable python version of this demo can be found :demo:`here<octree_refinement.py>`.
