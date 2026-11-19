"""Lighter rising bubble in [0,2]x[0,3] with gravity g=(0,-1) (paper Sec. 5.4, Shen & Yang 2015).

Paper runs (n=50 -> 10,000 cells, dt=0.0025, T=5): --variant gchbin | gchns
Bubble (phi=+1): rho1=1, eta1=0.2, taus1=0.5; ambient (phi=-1): rho2=50, eta2=5, taus2=2.5.
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gbinch import Params, Scheme, rectangle, run, summarize, base_parser, apply_overrides

VARIANTS = {"gchbin": dict(taus1=0.5, taus2=2.5), "gchns": dict(taus1=0.0, taus2=0.0)}

if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--variant", choices=VARIANTS, default="gchbin")
    ap.add_argument("--alpha-factor", type=float, default=0.5,
                    help="alpha = factor*min(rho); paper 0.5 (legacy script used 1.0)")
    a = ap.parse_args()
    prm = Params(rho1=1.0, rho2=50.0, eta1=0.2, eta2=5.0, M=0.04, lmbda=0.005, eps2=0.01,
                 gamma=1e3, dt=0.0025, T=5.0, gravity=(0.0, -1.0),
                 alpha_factor=a.alpha_factor, **VARIANTS[a.variant])
    prm = apply_overrides(prm, a, smoke_T=0.025)
    n = a.n or (10 if a.smoke else 50)
    s = Scheme(rectangle(2.0, 3.0, n), prm)
    w = math.sqrt(2 * prm.eps2)   # tanh profile width; radius 0.5 centred at (1, 1)
    s.phi.interpolate(lambda x: np.tanh((0.5 - np.hypot(x[0] - 1.0, x[1] - 1.0)) / w))
    name = f"rb_{a.variant}_n{n}_dt{prm.dt:g}_T{prm.T:g}"
    hist = run(s, os.path.join(a.out, name), a.n_saves, not a.no_fields, check=a.smoke)
    ok = summarize(hist)
    sys.exit(0 if ok or not a.smoke else 1)
