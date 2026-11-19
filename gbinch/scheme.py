"""Decoupled, linear, energy-stable scheme for the generalized CH-Bingham model.

One call to `Scheme.step()` performs the three sub-steps of the paper (Sec. 3):
  1. (phi, mu, u_hat)  CH system with stabilisation beta and auxiliary velocity
  2. u_tilde           linearised momentum (Huber viscosity lagged at u^k)
  3. (u, p)            pressure projection with constant alpha
Elements: Taylor-Hood P2/P1 for (u, p), P1 for (phi, mu); zero-mean pressure
enforced by a global Lagrange multiplier (scifem real space).
All forms are compiled once; the step-3 matrix is factorised only once.
"""
import numpy as np
import ufl
import dolfinx
from dolfinx import fem
from dolfinx.fem import Function, functionspace
import dolfinx.fem.petsc as fpetsc
from dolfinx.cpp.la.petsc import get_local_vectors
from basix.ufl import element
from petsc4py import PETSc
from scifem import create_real_functionspace
from ufl import dx, grad, inner, div, sym, sqrt

from .params import Params


def clamp(phi):
    """Cut-off phi_hat = max(-1, min(phi, 1))."""
    return ufl.max_value(-1.0, ufl.min_value(phi, 1.0))


def mix(a1, a2, ph):
    """Linear mixture rule: a(phi) = (a1-a2)/2 phi + (a1+a2)/2."""
    return 0.5 * (a1 - a2) * ph + 0.5 * (a1 + a2)


def _lu(comm, A, prefix):
    ksp = PETSc.KSP().create(comm)
    ksp.setOptionsPrefix(prefix)
    ksp.setOperators(A)
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    ksp.getPC().setFactorSolverType("mumps")
    opts = PETSc.Options()
    opts[prefix + "mat_mumps_icntl_14"] = 80
    opts[prefix + "ksp_error_if_not_converged"] = 1
    ksp.setFromOptions()
    return ksp


class Scheme:
    def __init__(self, mesh, prm: Params, wall_velocity=None, wall_facets=None):
        """wall_velocity: callable x -> (2, N) array (default: no slip).
        wall_facets: boundary facets carrying the Dirichlet condition (default: all)."""
        self.mesh, self.prm = mesh, prm
        comm = mesh.comm
        gdim, tdim = mesh.geometry.dim, mesh.topology.dim
        cell = mesh.basix_cell()
        self.V = functionspace(mesh, element("Lagrange", cell, 2, shape=(gdim,)))
        self.Y = functionspace(mesh, element("Lagrange", cell, 1))  # phi, mu, p
        self.R = create_real_functionspace(mesh)
        V, Y = self.V, self.Y

        # State at t^k and solutions at t^{k+1}
        self.phi, self.mu, self.u, self.p = Function(Y), Function(Y), Function(V), Function(Y)
        self.phi_n, self.mu_n, self.uhat = Function(Y), Function(Y), Function(V)
        self.ut, self.u_n, self.p_n = Function(V), Function(V), Function(Y)
        for f, n in [(self.phi, "phi"), (self.mu, "mu"), (self.u, "u"), (self.p, "p")]:
            f.name = n

        # Dirichlet condition for every velocity (u_hat, u_tilde, u)
        mesh.topology.create_connectivity(tdim - 1, tdim)
        if wall_facets is None:
            wall_facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
        self.uD = Function(V)
        if wall_velocity is not None:
            self.uD.interpolate(wall_velocity)
        self.bc = fem.dirichletbc(self.uD, fem.locate_dofs_topological(V, tdim - 1, wall_facets))
        self.t, self.k = 0.0, 0
        self._build_forms()
        self._build_solvers()

    # ------------------------------------------------------------------ forms
    def coefficients(self, phi):
        """rho, eta, taus, mobility evaluated at the clamped phase field."""
        P = self.prm
        ph = clamp(phi)
        rho = mix(P.rho1, P.rho2, ph)
        taus = mix(P.taus1, P.taus2, ph)
        if P.viscosity == "linear":
            eta = mix(P.eta1, P.eta2, ph)
        else:  # power-law blend (rotating drum, Balachtsis et al. 2025)
            sn = (0.5 * (ph + 1.0)) ** P.visc_n
            eta = sn * P.eta1 + (1.0 - sn) * P.eta2
        mob = P.M if P.mobility == "constant" else P.M * ufl.max_value(1.0 - ph**2, 0.0)
        return rho, eta, taus, mob

    def F(self, c):
        return (0.25 * (1.0 + c**4) - 0.5 * c**2) / self.prm.eps2

    def f(self, c):
        return (c**3 - c) / self.prm.eps2

    def _build_forms(self):
        P, mesh = self.prm, self.mesh
        V, Y, R = self.V, self.Y, self.R
        dt, lm, beta, gam, alpha = P.dt, P.lmbda, P.beta, P.gamma, P.alpha
        phi, mu, u, p = self.phi, self.mu, self.u, self.p
        rho, eta, taus, mob = self.coefficients(phi)
        Eps = lambda w: sym(grad(w))
        zero = fem.Constant(mesh, PETSc.ScalarType(0.0))

        # Step 1: (phi^{k+1}, mu^{k+1}, u_hat^{k+1})
        W1 = ufl.MixedFunctionSpace(Y, Y, V)
        ph_, mu_, uh_ = ufl.TrialFunctions(W1)
        y, w, vh = ufl.TestFunctions(W1)
        a1 = [[ph_ * y / dt * dx, mob * inner(grad(mu_), grad(y)) * dx, -phi * inner(uh_, grad(y)) * dx],
              [(-lm * inner(grad(ph_), grad(w)) - lm * beta * ph_ * w) * dx, mu_ * w * dx, None],
              [None, dt / rho * phi * inner(grad(mu_), vh) * dx, inner(uh_, vh) * dx]]
        L1 = [phi * y / dt * dx,
              (lm * self.f(phi) - lm * beta * phi) * w * dx,
              inner(u, vh) * dx]
        self.W1, self.a1, self.L1 = W1, fem.form(a1), fem.form(L1)

        # Step 2: u_tilde^{k+1}
        ut_, vt = ufl.TrialFunction(V), ufl.TestFunction(V)
        J = 0.5 * (P.rho2 - P.rho1) * mob * grad(self.mu_n)   # J uses mu^{k+1} (Shen & Yang 2015)
        nu = P.eta_factor * eta
        if P.plastic:  # Huber: gamma*taus / max(taus, gamma*|D u^k|)
            nu = nu + gam * taus / ufl.max_value(taus, gam * sqrt(inner(Eps(u), Eps(u))))
        a2 = (rho / dt * inner(ut_, vt)
              + rho * (inner(grad(ut_) * u, vt) + 0.5 * div(u) * inner(ut_, vt))
              + nu * inner(Eps(ut_), Eps(vt))
              + inner(grad(ut_) * J, vt) + 0.5 * div(J) * inner(ut_, vt)) * dx
        L2 = (rho / dt * inner(u, vt) + p * div(vt)
              - phi * inner(grad(self.mu_n), vt)) * dx
        if P.gravity is not None:
            L2 += rho * inner(ufl.as_vector(P.gravity), vt) * dx
        self.a2, self.L2 = fem.form(a2), fem.form(L2)

        # Step 3: (u^{k+1}, p^{k+1}, l), int p = 0
        W3 = ufl.MixedFunctionSpace(V, Y, R)
        u3, p3, l3 = ufl.TrialFunctions(W3)
        v3, q3, x3 = ufl.TestFunctions(W3)
        a3 = [[alpha / dt * inner(u3, v3) * dx, inner(grad(p3), v3) * dx, None],
              [q3 * div(u3) * dx, None, l3 * q3 * dx],
              [None, p3 * x3 * dx, None]]
        L3 = [(alpha / dt * inner(self.ut, v3) + inner(grad(p), v3)) * dx,
              zero * q3 * dx, zero * x3 * dx]
        self.W3, self.a3, self.L3 = W3, fem.form(a3), fem.form(L3)

        # Diagnostics (discrete energy of the stability theorem, mass, gravity potential)
        x = ufl.SpatialCoordinate(mesh)
        self.E_form = fem.form((0.5 * rho * inner(u, u) + 0.5 * dt**2 / alpha * inner(grad(p), grad(p))
                                + lm * self.F(phi) + 0.5 * lm * inner(grad(phi), grad(phi))) * dx)
        self.Eg_form = (fem.form(-rho * inner(ufl.as_vector(P.gravity), x) * dx)
                        if P.gravity is not None else None)
        self.mass_form = fem.form(phi * dx)
        self.yielded_expr = ufl.conditional(ufl.ge(gam * sqrt(inner(Eps(u), Eps(u))), taus), 1.0, 0.0)
        self.rho_expr = rho

    def _build_solvers(self):
        comm, bcs = self.mesh.comm, [self.bc]
        self.A1 = fpetsc.create_matrix_block(self.a1)
        self.b1 = fpetsc.create_vector_block(self.L1)
        self.x1 = fpetsc.create_vector_block(self.L1)
        self.ksp1 = _lu(comm, self.A1, "s1_")
        self.A2 = fpetsc.create_matrix(self.a2)
        self.b2 = fpetsc.create_vector(self.L2)
        self.ksp2 = _lu(comm, self.A2, "s2_")
        self.A3 = fpetsc.assemble_matrix_block(self.a3, bcs=bcs)  # constant: factor once
        self.A3.assemble()
        self.b3 = fpetsc.create_vector_block(self.L3)
        self.x3 = fpetsc.create_vector_block(self.L3)
        self.ksp3 = _lu(comm, self.A3, "s3_")
        self.maps1 = [(W.dofmap.index_map, W.dofmap.index_map_bs) for W in self.W1.ufl_sub_spaces()]
        self.maps3 = [(W.dofmap.index_map, W.dofmap.index_map_bs) for W in self.W3.ufl_sub_spaces()]

    # ------------------------------------------------------------------ step
    @staticmethod
    def _copy(dst, src):
        dst.x.array[: len(src)] = src
        dst.x.scatter_forward()

    def step(self):
        bcs = [self.bc]
        # 1) Cahn-Hilliard + auxiliary velocity
        self.A1.zeroEntries()
        fpetsc.assemble_matrix_block(self.A1, self.a1, bcs=bcs)
        self.A1.assemble()
        with self.b1.localForm() as b:
            b.set(0.0)
        fpetsc.assemble_vector_block(self.b1, self.L1, self.a1, bcs=bcs)
        self.ksp1.setOperators(self.A1)
        self.ksp1.solve(self.b1, self.x1)
        self.x1.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        xs = get_local_vectors(self.x1, self.maps1)
        self._copy(self.phi_n, xs[0]); self._copy(self.mu_n, xs[1]); self._copy(self.uhat, xs[2])
        # 2) momentum (u_hat enters only the stability proof, not the update)
        self.A2.zeroEntries()
        fpetsc.assemble_matrix(self.A2, self.a2, bcs=bcs)
        self.A2.assemble()
        with self.b2.localForm() as b:
            b.set(0.0)
        fpetsc.assemble_vector(self.b2, self.L2)
        fpetsc.apply_lifting(self.b2, [self.a2], bcs=[bcs])
        self.b2.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        fpetsc.set_bc(self.b2, bcs)
        self.ksp2.setOperators(self.A2)
        self.ksp2.solve(self.b2, self.ut.x.petsc_vec)
        self.ut.x.scatter_forward()
        # 3) pressure projection
        with self.b3.localForm() as b:
            b.set(0.0)
        fpetsc.assemble_vector_block(self.b3, self.L3, self.a3, bcs=bcs)
        self.ksp3.solve(self.b3, self.x3)
        self.x3.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)
        xs = get_local_vectors(self.x3, self.maps3)
        self._copy(self.u_n, xs[0]); self._copy(self.p_n, xs[1])
        # advance state
        for a, b in [(self.phi, self.phi_n), (self.mu, self.mu_n), (self.u, self.u_n), (self.p, self.p_n)]:
            a.x.array[:] = b.x.array
        self.k += 1
        self.t = self.k * self.prm.dt
        return self.diagnostics()

    # ------------------------------------------------------------------ output
    def _sum(self, form):
        return self.mesh.comm.allreduce(fem.assemble_scalar(form), op=MPI_SUM())

    def diagnostics(self):
        E = self._sum(self.E_form)
        Eg = self._sum(self.Eg_form) if self.Eg_form is not None else 0.0
        comm = self.mesh.comm
        umax = comm.allreduce(np.max(np.abs(self.u.x.array)) if self.u.x.array.size else 0.0, op=MPI_MAX())
        pmin = comm.allreduce(self.phi.x.array.min(), op=MPI_MIN())
        pmax = comm.allreduce(self.phi.x.array.max(), op=MPI_MAX())
        return dict(step=self.k, t=self.t, energy=E, energy_total=E + Eg,
                    mass=self._sum(self.mass_form), umax=umax, phi_min=pmin, phi_max=pmax)


def MPI_SUM():
    from mpi4py import MPI
    return MPI.SUM


def MPI_MAX():
    from mpi4py import MPI
    return MPI.MAX


def MPI_MIN():
    from mpi4py import MPI
    return MPI.MIN
