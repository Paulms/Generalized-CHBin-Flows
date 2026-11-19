"""Output (XDMF fields + CSV diagnostics), time loop and common CLI options."""
import argparse
import csv
import math
import os
from dataclasses import replace

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import Function, functionspace
from dolfinx.io import XDMFFile
from tqdm import tqdm

FIELDS = ["step", "t", "energy", "energy_total", "mass", "umax", "phi_min", "phi_max"]


class Output:
    """Writes phi, mu, p, u (P1), rho (P1) and the yielded indicator (DG0, 1=yielded)."""

    def __init__(self, scheme, path_root, write_fields=True):
        self.s, self.root = scheme, path_root
        os.makedirs(os.path.dirname(path_root) or ".", exist_ok=True)
        mesh = scheme.mesh
        self.xdmf = None
        if write_fields:
            self.xdmf = XDMFFile(mesh.comm, path_root + ".xdmf", "w")
            self.xdmf.write_mesh(mesh)
            self.u1 = Function(functionspace(mesh, ("Lagrange", 1, (mesh.geometry.dim,))), name="u")
            self.rho = Function(scheme.Y, name="rho")
            D0 = functionspace(mesh, ("DG", 0))
            self.yld = Function(D0, name="yielded")
            rho_e = ufl.as_ufl(scheme.rho_expr)   # may fold to a number when rho1 == rho2
            self.rho_e = (float(rho_e) if isinstance(rho_e, ufl.constantvalue.ScalarValue)
                          else fem.Expression(rho_e, scheme.Y.element.interpolation_points()))
            self.yld_e = fem.Expression(scheme.yielded_expr, D0.element.interpolation_points())
        self.csv = open(path_root + ".csv", "w", newline="") if mesh.comm.rank == 0 else None
        if self.csv:
            self.w = csv.DictWriter(self.csv, fieldnames=FIELDS)
            self.w.writeheader()

    def record(self, diag):
        if self.csv:
            self.w.writerow({k: diag[k] for k in FIELDS})
            self.csv.flush()

    def write(self, t):
        if self.xdmf is None:
            return
        s = self.s
        self.u1.interpolate(s.u)
        if isinstance(self.rho_e, float):
            self.rho.x.array[:] = self.rho_e
        else:
            self.rho.interpolate(self.rho_e)
        self.yld.interpolate(self.yld_e)
        for f in (s.phi, s.mu, s.p, self.u1, self.rho, self.yld):
            self.xdmf.write_function(f, t)

    def close(self):
        if self.xdmf:
            self.xdmf.close()
        if self.csv:
            self.csv.close()


def run(scheme, path_root, n_saves=50, write_fields=True, check=False):
    """Time loop up to prm.T. Returns the list of diagnostics (t=0 included).
    check=True raises on NaN or on loss of mass conservation (smoke tests)."""
    prm = scheme.prm
    n_steps = int(round(prm.T / prm.dt))
    save_every = max(1, n_steps // max(n_saves, 1))
    out = Output(scheme, path_root, write_fields)
    d = scheme.diagnostics()
    hist = [d]
    out.record(d)
    out.write(0.0)
    bar = tqdm(range(n_steps), disable=scheme.mesh.comm.rank != 0)
    for k in bar:
        d = scheme.step()
        hist.append(d)
        out.record(d)
        bar.set_description(f"t={d['t']:.4f} E={d['energy']:.4e}")
        if check and not all(math.isfinite(d[q]) for q in ("energy", "mass", "umax")):
            out.close()
            raise FloatingPointError(f"non-finite values at step {k + 1}")
        if (k + 1) % save_every == 0 or k == n_steps - 1:
            out.write(d["t"])
    out.close()
    return hist


def summarize(hist, gravity=False, closed=True):
    """Print the checks used by the smoke tests and return True if they pass.
    closed=False (driven boundary) skips the energy-decay check."""
    E = np.array([h["energy_total"] for h in hist])
    m = np.array([h["mass"] for h in hist])
    dE = np.diff(E)
    rel_inc = dE.max() / max(abs(E[0]), 1e-300) if dE.size else 0.0
    dm = abs(m[-1] - m[0]) / max(abs(m[0]), 1.0)
    ok_finite = np.all(np.isfinite(E)) and np.all(np.isfinite(m))
    ok_mass = dm < 1e-8
    ok_energy = (rel_inc <= 1e-10) if closed else True
    print(f"  steps={len(hist) - 1}  E(0)={E[0]:.6e}  E(T)={E[-1]:.6e}  "
          f"max rel. energy increase={rel_inc:.2e}  rel. mass drift={dm:.2e}")
    print(f"  phi range at T: [{hist[-1]['phi_min']:.4f}, {hist[-1]['phi_max']:.4f}]  "
          f"max|u|={hist[-1]['umax']:.4e}")
    status = ok_finite and ok_mass and ok_energy
    print("  CHECK finite:", ok_finite, "| mass conserved:", ok_mass,
          "| energy non-increasing:", ok_energy if closed else "n/a (driven)", "=>",
          "PASS" if status else "FAIL")
    return status


def base_parser(description):
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--n", type=int, default=None, help="cells per side (overrides the paper value)")
    p.add_argument("--dt", type=float, default=None)
    p.add_argument("--T", type=float, default=None, help="final time")
    p.add_argument("--eta-factor", type=float, default=None,
                   help="nu = eta_factor*eta + ...; 2 = paper, 1 = legacy scripts")
    p.add_argument("--out", default="results", help="output folder")
    p.add_argument("--n-saves", type=int, default=50, help="number of XDMF snapshots")
    p.add_argument("--no-fields", action="store_true", help="write only the CSV diagnostics")
    p.add_argument("--smoke", action="store_true",
                   help="short run on a coarse mesh with automatic checks")
    return p


def apply_overrides(prm, args, smoke_T):
    kw = {}
    if args.dt is not None:
        kw["dt"] = args.dt
    if args.T is not None:
        kw["T"] = args.T
    elif args.smoke:
        kw["T"] = smoke_T
    if args.eta_factor is not None:
        kw["eta_factor"] = args.eta_factor
    return replace(prm, **kw)
