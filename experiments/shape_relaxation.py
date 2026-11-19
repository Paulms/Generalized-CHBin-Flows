"""Shape relaxation of a triangular drop (paper Sec. 5.2, Figs. tr_*).

Paper runs:
  snapshots   : --variant gchbin / gchns            (n=50, dt=0.0025, T=1.5)
  energy vs h : --n 20|40|60|80|100 --T 1.0
  energy vs dt: --dt 0.01|0.005|0.0025|0.001 --T 1.0
  mass        : --T 15
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gbinch import Params, Scheme, rectangle, run, summarize, base_parser, apply_overrides

VARIANTS = {"gchbin": dict(taus1=0.06, taus2=0.02),   # Bingham
            "gchns": dict(taus1=0.0, taus2=0.0)}     # Newtonian limit


def triangle(x):
    """+1 inside the equilateral triangle of side 1/2 centred at (1/2, 1/2), -1 outside."""
    s3 = math.sqrt(3.0)
    A, B, C = (0.25, 0.5 - s3 / 12), (0.75, 0.5 - s3 / 12), (0.5, 0.5 + s3 / 6)
    edge = lambda P, Q: (Q[0] - P[0]) * (x[1] - P[1]) - (Q[1] - P[1]) * (x[0] - P[0])
    inside = (edge(A, B) >= 0) & (edge(B, C) >= 0) & (edge(C, A) >= 0)
    return np.where(inside, 1.0, -1.0)


if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--variant", choices=VARIANTS, default="gchbin")
    a = ap.parse_args()
    prm = Params(rho1=1.0, rho2=0.5, eta1=1.0, eta2=0.5, M=0.004, lmbda=8e-4, eps2=8e-4,
                 gamma=1e3, dt=0.0025, T=1.5, **VARIANTS[a.variant])
    prm = apply_overrides(prm, a, smoke_T=0.025)
    n = a.n or (10 if a.smoke else 50)
    s = Scheme(rectangle(1.0, 1.0, n), prm)
    s.phi.interpolate(triangle)
    name = f"tr_{a.variant}_n{n}_dt{prm.dt:g}_T{prm.T:g}"
    hist = run(s, os.path.join(a.out, name), a.n_saves, not a.no_fields, check=a.smoke)
    ok = summarize(hist)
    sys.exit(0 if ok or not a.smoke else 1)
