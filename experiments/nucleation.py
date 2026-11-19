"""Nucleation dynamics in [0, 2pi]^2 (paper Sec. 5.3, Chen & Zhao 2020).

Paper runs (n=50, dt=0.0025):
  model comparison, T=15 : --variant chns | chbin | gchbin
  viscosity sweep,  T=50 : --variant gchbin --eta1 1.0 | 0.1 | 0.01   (eta2 = eta1/2)
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gbinch import Params, Scheme, rectangle, run, summarize, base_parser, apply_overrides

VARIANTS = {
    "chns": dict(rho1=1.0, rho2=1.0, eta1=1.0, eta2=1.0, taus1=0.0, taus2=0.0),
    "chbin": dict(rho1=1.0, rho2=1.0, eta1=1.0, eta2=1.0, taus1=0.01, taus2=0.01),
    "gchbin": dict(rho1=1.0, rho2=0.5, eta1=1.0, eta2=0.5, taus1=0.01, taus2=0.005),
}

if __name__ == "__main__":
    ap = base_parser(__doc__)
    ap.add_argument("--variant", choices=VARIANTS, default="gchbin")
    ap.add_argument("--eta1", type=float, default=None, help="viscosity sweep; sets eta2=eta1/2")
    ap.add_argument("--seed", type=int, default=0, help="seed of the 1e-3 random perturbation")
    a = ap.parse_args()
    v = dict(VARIANTS[a.variant])
    if a.eta1 is not None:
        v.update(eta1=a.eta1, eta2=0.5 * a.eta1)
    prm = Params(M=0.02, lmbda=0.05**2, eps2=0.05**2, gamma=1e3, dt=0.0025, T=15.0, **v)
    prm = apply_overrides(prm, a, smoke_T=0.025)
    n = a.n or (10 if a.smoke else 50)
    s = Scheme(rectangle(2 * math.pi, 2 * math.pi, n), prm)
    rng = np.random.default_rng(a.seed)   # serial runs are reproducible; parallel depend on partition
    s.phi.interpolate(lambda x: np.abs(x[0] - math.pi) / (2 * math.pi) + 1e-3 * rng.uniform(-1, 1, x.shape[1]))
    name = f"nuc_{a.variant}_eta{prm.eta1:g}_n{n}_dt{prm.dt:g}_T{prm.T:g}"
    hist = run(s, os.path.join(a.out, name), a.n_saves, not a.no_fields, check=a.smoke)
    ok = summarize(hist)
    sys.exit(0 if ok or not a.smoke else 1)
