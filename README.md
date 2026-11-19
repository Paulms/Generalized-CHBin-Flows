# Generalized Cahn–Hilliard–Bingham flows

FEniCSx code for the decoupled, linear, unconditionally energy-stable scheme of

> S. González-Andrade and P. E. Méndez Silva, *A Generalized Cahn–Hilliard–Bingham Model
> for Phase Separation in Viscoplastic Fluids with Variable Rheological Parameters*,
> J. Non-Newtonian Fluid Mech. 350 (2026) 105651. https://doi.org/10.1016/j.jnnfm.2026.105651

The model has phase-dependent density, plastic viscosity and yield stress, with a
Huber-regularised Bingham stress. Each time step solves three linear problems
(paper, Sec. 3):

1. the Cahn–Hilliard system for (φ, μ) with stabilisation β, plus an auxiliary velocity û;
2. a linearised momentum equation for ũ, with the Huber viscosity lagged at uᵏ;
3. a pressure projection for (u, p) with constant α = ½ min(ρ₁, ρ₂).

Discretisation: Taylor–Hood P2/P1 for (u, p) and P1 for (φ, μ). Zero-mean pressure is
enforced with a Lagrange multiplier.

## Layout

```
gbinch/               shared core
  params.py           Params dataclass: all model/discretisation parameters
  scheme.py           Scheme: spaces, the 3 sub-steps, energy/mass diagnostics
  meshes.py           crossed rectangle mesh, gmsh disk
  io.py               XDMF/CSV output, time loop, smoke checks, common CLI
experiments/          one script per section of the paper (only the test setup)
  convergence.py      Sec. 5.1  merging bubbles, space/time convergence (Tables 1-2)
  shape_relaxation.py Sec. 5.2  triangular drop (Figs. tr_*)
  nucleation.py       Sec. 5.3  nucleation, model comparison + viscosity sweep (Figs. nuc_*)
  rising_bubble.py    Sec. 5.4  light bubble with gravity (Figs. rb_*)
  rotating_drum.py    Sec. 5.5  partially filled rotating drum (Figs. drum_*)
plots/                matplotlib post-processing
  plot_diagnostics.py energy / mass / max|u| vs time from the CSV files
  plot_drum_interface.py  drum phase field, phi=0 interface and tilt angle
```

## Installation

```bash
conda env create -f environment.yml      # or: micromamba create -f environment.yml
conda activate gbinch
```

`environment.yml` pins the exact versions listed below. These are the versions used to
verify the code: Python 3.12.8 on macOS arm64, packages from conda-forge. dolfinx 0.10
changed the block-assembly API, so stay on the 0.9 series.

| Package | Version | Used for |
|---|---|---|
| python | 3.12.8 | |
| fenics-dolfinx | 0.9.0 | finite elements, assembly, XDMF output |
| fenics-basix / fenics-ffcx | 0.9.0 / 0.9.0 | elements / form compiler (installed with dolfinx) |
| fenics-ufl | 2024.2.0 | variational forms |
| petsc / petsc4py | 3.23.5 (real build) | linear algebra |
| mumps-mpi | 5.8.1 | direct LU solver, through PETSc |
| openmpi / mpi4py | 5.0.8 / 4.1.1 | MPI |
| scifem | 0.6.0 | real space for the pressure Lagrange multiplier |
| gmsh (pip) | 4.15.2 | drum mesh |
| numpy | 2.2.2 | |
| scipy | 1.17.1 | drum filling chord (`brentq`) |
| matplotlib | 3.10.9 | `plots/` |
| tabulate | 0.9.0 | convergence tables |
| tqdm | 4.67.1 | progress bars |

## Reproducing the paper

Run the commands from `experiments/`. Outputs go to `--out` (default `results/`):

- `<name>.xdmf/.h5`: fields φ, μ, p, u (P1), ρ, and `yielded` (DG0; 1 = yielded, 0 = rigid). Open them in ParaView.
- `<name>.csv`: step, t, energy, energy_total (adds the gravity potential), mass, max|u|, min/max φ.

| Paper | Command |
|---|---|---|
| Table 1 (space) | `python convergence.py space` | 
| Table 2 (time) | `python convergence.py time` | 
| Shape relaxation, GCHBin / GCHNS snapshots | `python shape_relaxation.py --variant gchbin` (resp. `gchns`) | 
| Energy vs h | `python shape_relaxation.py --T 1 --n 20` (40, 60, 80, 100) | 
| Energy vs Δt | `python shape_relaxation.py --T 1 --dt 0.01` (0.005, 0.0025, 0.001) | 
| Mass conservation | `python shape_relaxation.py --T 15 --no-fields` | 
| Nucleation, model comparison | `python nucleation.py --variant chns` (`chbin`, `gchbin`) | 
| Nucleation, viscosity sweep | `python nucleation.py --T 50 --eta1 1.0` (0.1, 0.01) |
| Rising bubble | `python rising_bubble.py --variant gchbin` (`gchns`) | 
| Rotating drum | `python rotating_drum.py --omega 1.45` (4.08) | 

Post-processing examples:

```bash
python ../plots/plot_diagnostics.py results/tr_gchbin_*.csv results/tr_gchns_*.csv --quantity energy
python ../plots/plot_diagnostics.py results/tr_gchbin_n50_dt0.0025_T15.csv --quantity mass --relative
python ../plots/plot_drum_interface.py results/drum_w1.45_*_final.npz results/drum_w4.08_*_final.npz
```

## Using the core for a new test

```python
from gbinch import Params, Scheme, rectangle, run
prm = Params(rho1=1, rho2=0.5, eta1=1, eta2=0.5, taus1=0.01, taus2=0.005,
             M=0.02, lmbda=1e-3, eps2=4e-4, dt=2.5e-3, T=1.0)   # gravity=(0,-1), mobility="degenerate", ...
s = Scheme(rectangle(1.0, 1.0, 50), prm)          # wall_velocity=callable for driven walls
s.phi.interpolate(lambda x: ...)                   # initial phase field (phi=+1 is phase 1)
hist = run(s, "results/mytest")                    # or call s.step() yourself
```

Conventions: φ = +1 is phase 1 (ρ₁, η₁, τₛ₁) and φ = −1 is phase 2. Material laws are
evaluated at the clamped field φ̂ = max(−1, min(φ, 1)). The default stabilisation is
β = 1/ε². Setting τₛ₁ = τₛ₂ = 0 gives the Newtonian (CHNS) limit exactly.

Serial runs are deterministic: the nucleation noise uses a seeded generator (`--seed`).
MPI runs (`mpirun -n 4 python ...`) work, but the nucleation noise then depends on the
partition, and the drum `_final.npz` file is written only in serial.

## License and citation

The code is released under the [MIT License](LICENSE). If you use it, please cite the article
(GitHub's "Cite this repository" button reads the same data from [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{GonzalezAndrade2026GCHBin,
  author  = {Gonz{\'a}lez-Andrade, Sergio and M{\'e}ndez Silva, Paul E.},
  title   = {A generalized {Cahn--Hilliard--Bingham} model for phase separation in
             viscoplastic fluids with variable rheological parameters},
  journal = {Journal of Non-Newtonian Fluid Mechanics},
  volume  = {350},
  pages   = {105651},
  year    = {2026},
  doi     = {10.1016/j.jnnfm.2026.105651}
}
```
