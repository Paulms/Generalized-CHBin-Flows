"""Convergence tests with two merging bubbles in [0,2pi]^2 (paper Sec. 5.1, Tables 1-2).

  space: reference n=250 (250,000 cells), levels n=5,10,25,75,125, dt=0.0025, T=1
  time : reference dt=1e-4, levels dt=1/250,...,1/5000, n=50 (10,000 cells), T=1
The reference and all levels advance in lockstep, so no history is stored in memory.
Errors at each step: H1 for u, phi, mu; L2 for p; |E_ref - E_h| for the energy.
Reported: max over time and the l2-in-time norm (dt*sum ||e^n||^2)^(1/2) defined in the paper.
"""
import math, os, sys
import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import Function
from mpi4py import MPI
from tabulate import tabulate
from tqdm import tqdm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gbinch import Params, Scheme, rectangle, base_parser

PI = math.pi
NAMES = ["u", "p", "phi", "mu", "energy"]


def params(dt, T, eta_factor):
    return Params(rho1=1.0, rho2=0.5, eta1=1.0, eta2=0.5, taus1=0.01, taus2=0.005,
                  M=0.02, lmbda=1e-3, eps2=0.02**2, gamma=1e3, dt=dt, T=T, eta_factor=eta_factor)


def bubbles(x):
    r2 = PI**2 / 16
    in1 = (x[0] - 0.75 * PI)**2 + (x[1] - PI)**2 <= r2
    in2 = (x[0] - 1.25 * PI)**2 + (x[1] - PI)**2 <= r2
    return np.where(in1 | in2, 1.0, -1.0)


def make(n, dt, T, ef):
    s = Scheme(rectangle(2 * PI, 2 * PI, n), params(dt, T, ef))
    s.phi.interpolate(bubbles)
    return s


class Comparator:
    """Error of scheme `s` w.r.t. reference `r` (interpolated onto the reference spaces)."""

    def __init__(self, r, s):
        self.r, self.s = r, s
        self.same = r.mesh is s.mesh
        self.pairs = []
        for fr, fs, h1 in [(r.u, s.u, True), (r.p, s.p, False), (r.phi, s.phi, True), (r.mu, s.mu, True)]:
            e = Function(fr.function_space)
            d = None
            if not self.same:
                cm = r.mesh.topology.index_map(r.mesh.topology.dim)
                cells = np.arange(cm.size_local + cm.num_ghosts, dtype=np.int32)
                d = (cells, fem.create_interpolation_data(fr.function_space, fs.function_space, cells, padding=1e-14))
            expr = ufl.inner(e, e) + (ufl.inner(ufl.grad(e), ufl.grad(e)) if h1 else 0)
            self.pairs.append((fr, fs, e, d, fem.form(expr * ufl.dx)))

    def errors(self, Er, Es):
        out = []
        for fr, fs, e, d, form in self.pairs:
            if self.same:
                e.x.array[:] = fs.x.array
            else:
                e.interpolate_nonmatching(fs, d[0], interpolation_data=d[1])
                e.x.scatter_forward()
            e.x.array[:] = fr.x.array - e.x.array
            out.append(math.sqrt(self.r.mesh.comm.allreduce(fem.assemble_scalar(form), op=MPI.SUM)))
        return out + [abs(Er - Es)]


def report(rows, xs, xname, dts):
    rate = lambda e, e0, x, x0: math.log(e / e0) / math.log(x / x0) if e > 0 and e0 > 0 else float("nan")
    for kind in ("max", "l2"):
        tab = []
        for i, (row, x) in enumerate(zip(rows, xs)):
            err = [max(c) if kind == "max" else math.sqrt(dts[i] * sum(v * v for v in c)) for c in row]
            line = [x]
            for j, e in enumerate(err):
                line += [e, rate(e, tab[-1][1 + 2 * j], x, xs[i - 1]) if i else float("nan")]
            tab.append(line)
        hdr = [xname] + sum([[f"e({n})", f"r({n})"] for n in NAMES], [])
        print(f"\nErrors ({'max over t' if kind == 'max' else 'l2 in time'}):")
        print(tabulate(tab, headers=hdr, floatfmt=".4g"))


def space(a):
    nref, levels = (a.nref or (20 if a.smoke else 250)), (a.levels or ([5, 10] if a.smoke else [5, 10, 25, 75, 125]))
    dt, T = a.dt or 0.0025, a.T or (0.01 if a.smoke else 1.0)
    ref = make(nref, dt, T, a.eta_factor)
    runs = [make(n, dt, T, a.eta_factor) for n in levels]
    comps = [Comparator(ref, s) for s in runs]
    rows = [[[] for _ in NAMES] for _ in runs]
    for _ in tqdm(range(int(round(T / dt)))):
        Er = ref.step()["energy"]
        for s, c, row in zip(runs, comps, rows):
            for lst, e in zip(row, c.errors(Er, s.step()["energy"])):
                lst.append(e)
    hs = [1.0 / n for n in levels]   # hmax/(2pi) of the crossed mesh
    nd = lambda s: 3 * (s.V.dofmap.index_map.size_global * 2 + s.Y.dofmap.index_map.size_global)
    print(f"reference n={nref}, dt={dt}, T={T}; d.o.f. per level (paper convention, 3*(dim V_h + dim Y_h)):",
          [nd(s) for s in runs])
    report(rows, hs, "h/2pi", [dt] * len(runs))
    return rows


def time(a):
    n, dt_ref = a.n or (10 if a.smoke else 50), a.dt or (1e-3 if a.smoke else 1e-4)
    T = a.T or (0.02 if a.smoke else 1.0)
    inv = a.levels or ([100, 200] if a.smoke else [250, 500, 1000, 2000, 5000])
    stride = [int(round(1 / (k * dt_ref))) for k in inv]
    assert all(abs(m * dt_ref * k - 1) < 1e-12 for m, k in zip(stride, inv)), "dt must be multiples of dt_ref"
    ref = make(n, dt_ref, T, a.eta_factor)
    runs = [make(n, 1.0 / k, T, a.eta_factor) for k in inv]
    comps = [Comparator(ref, s) for s in runs]
    rows = [[[] for _ in NAMES] for _ in runs]
    for i in tqdm(range(int(round(T / dt_ref)))):
        Er = ref.step()["energy"]
        for m, s, c, row in zip(stride, runs, comps, rows):
            if (i + 1) % m == 0:
                for lst, e in zip(row, c.errors(Er, s.step()["energy"])):
                    lst.append(e)
    print(f"reference dt={dt_ref}, n={n}, T={T}")
    report(rows, [1.0 / k for k in inv], "dt", [1.0 / k for k in inv])
    return rows


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("test", choices=["space", "time"])
    ap.add_argument("--nref", type=int, default=None, help="space test: reference cells per side")
    ap.add_argument("--levels", type=int, nargs="+", default=None,
                    help="space: cells per side; time: 1/dt values")
    a = ap.parse_args()
    a.eta_factor = 2.0 if a.eta_factor is None else a.eta_factor
    rows = space(a) if a.test == "space" else time(a)
    if a.smoke:
        ok = all(np.isfinite(v).all() for r in rows for v in r)
        e_phi = [math.sqrt(sum(v * v for v in r[2])) for r in rows]
        dec = all(e1 < e0 for e0, e1 in zip(e_phi, e_phi[1:]))
        print("CHECK finite:", ok, "| phi error decreases with refinement:", dec, "=>", "PASS" if ok and dec else "FAIL")
        sys.exit(0 if ok and dec else 1)
