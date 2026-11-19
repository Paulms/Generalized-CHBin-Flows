"""Partially filled rotating drum, qualitative validation (paper Sec. 5.5, Balachtsis et al. 2025).

Paper runs: --omega 1.45 | 4.08   (dt=2.5e-3, T=5). omega=8.91 is reported as not reachable.
Degenerate mobility M0*max(1-phi^2,0), power-law viscosity (n=5), gravity (0,-9.8),
wall velocity u=(-omega*y, omega*x). Writes <name>_final.npz for plots/plot_drum_interface.py.
"""
import math, os, sys
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gbinch import Params, Scheme, disk, run, summarize, base_parser, apply_overrides

R, FILL = 0.0975, 0.314

if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--omega", type=float, default=4.08)
    ap.add_argument("--h-wall", type=float, default=2.0e-3)
    ap.add_argument("--h-center", type=float, default=4.5e-3)
    a = ap.parse_args()
    prm = Params(rho1=1476.0, rho2=1.0, eta1=0.53, eta2=1e-3, taus1=150.0, taus2=1e-6,
                 M=1e-2, lmbda=1e-4, eps2=6e-5, gamma=1e3, dt=2.5e-3, T=5.0,
                 gravity=(0.0, -9.8), mobility="degenerate", viscosity="power", visc_n=5)
    prm = apply_overrides(prm, a, smoke_T=0.05)
    hw, hc = (4 * a.h_wall, 4 * a.h_center) if a.smoke else (a.h_wall, a.h_center)
    mesh, wall = disk(R, hw, hc)
    om = a.omega
    s = Scheme(mesh, prm, wall_velocity=lambda x: np.vstack([-om * x[1], om * x[0]]), wall_facets=wall)
    # chord y = y_fill enclosing the fraction FILL of the disk (circular segment)
    th = brentq(lambda t: (t - math.sin(t)) / (2 * math.pi) - FILL, 1e-6, 2 * math.pi - 1e-6)
    y_fill = -R * math.cos(th / 2)
    s.phi.interpolate(lambda x: np.where(x[1] <= y_fill, 1.0, -1.0))
    name = f"drum_w{om:g}_dt{prm.dt:g}_T{prm.T:g}"
    root = os.path.join(a.out, name)
    hist = run(s, root, a.n_saves, not a.no_fields, check=a.smoke)
    if mesh.comm.size == 1:   # final phi on the P1 nodes, for the interface plot
        geo, cells = s.Y.tabulate_dof_coordinates(), s.Y.dofmap.list
        np.savez(root + "_final.npz", x=geo[:, 0], y=geo[:, 1], triangles=cells,
                 phi=s.phi.x.array, R=R, omega=om, t=s.t)
    ok = summarize(hist, closed=False)   # driven wall: no energy-decay law
    sys.exit(0 if ok or not a.smoke else 1)
