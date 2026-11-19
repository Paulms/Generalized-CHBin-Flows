"""Model and discretisation parameters (notation of the paper, Sec. 2-3)."""
from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple
import json


@dataclass
class Params:
    # Phase j=1 is phi=+1, phase j=2 is phi=-1 (rho(+1)=rho1).
    rho1: float = 1.0
    rho2: float = 0.5
    eta1: float = 1.0
    eta2: float = 0.5
    taus1: float = 0.01
    taus2: float = 0.005
    # Cahn-Hilliard
    M: float = 0.02            # mobility (M0 if mobility="degenerate")
    lmbda: float = 1e-3        # mixing energy density lambda
    eps2: float = 4e-4         # epsilon^2 in F(phi)
    beta: Optional[float] = None   # stabilisation; default 1/eps2 = max_{[-1,1]} F''/2
    # Bingham / Huber
    gamma: float = 1e3
    eta_factor: float = 2.0    # nu = eta_factor*eta + ...; paper: 2. Legacy code: 1.
    # Time stepping
    dt: float = 2.5e-3
    T: float = 1.0
    alpha_factor: float = 0.5  # alpha = alpha_factor*min(rho1, rho2); paper: 1/2
    # Optional extensions (rising bubble, rotating drum)
    gravity: Optional[Tuple[float, float]] = None
    mobility: str = "constant"     # "constant" | "degenerate": M0*max(1-phi^2,0)
    viscosity: str = "linear"      # "linear" | "power": s^n eta1 + (1-s^n) eta2
    visc_n: int = 5

    def __post_init__(self):
        if self.beta is None:
            self.beta = 1.0 / self.eps2
        assert self.mobility in ("constant", "degenerate")
        assert self.viscosity in ("linear", "power")

    @property
    def alpha(self):
        return self.alpha_factor * min(self.rho1, self.rho2)

    @property
    def plastic(self):
        return self.taus1 > 0.0 or self.taus2 > 0.0

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)
