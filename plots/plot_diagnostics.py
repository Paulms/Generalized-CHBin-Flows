"""Plot diagnostics time traces (energy, mass, umax) from simulation CSV files.

Expects header: step,t,energy,energy_total,mass,umax,phi_min,phi_max
Also prints first/last values and a monotonic non-increasing check per file.
"""
import matplotlib

matplotlib.use("Agg")

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

QUANTITY_LABELS = {
    "energy": r"$E(t)$",
    "energy_total": r"$E_{\mathrm{tot}}(t)$",
    "mass": r"$m(t)$",
    "umax": r"$u_{\max}(t)$",
}


def load(path):
    # Structured read by header name; atleast_1d handles single-row files.
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv", nargs="+", help="diagnostics CSV file(s)")
    p.add_argument("--labels", nargs="+", help="legend labels (default: file stems)")
    p.add_argument("--quantity", default="energy", choices=list(QUANTITY_LABELS))
    p.add_argument("--relative", action="store_true",
                   help="mass only: plot (m(t)-m(0))/|m(0)|, or m(t)-m(0) if m(0)==0")
    p.add_argument("--logy", action="store_true", help="logarithmic y axis")
    p.add_argument("-o", "--output", default="diagnostics.png")
    p.add_argument("--title", default=None)
    args = p.parse_args()

    labels = args.labels or [os.path.splitext(os.path.basename(f))[0] for f in args.csv]
    if len(labels) != len(args.csv):
        p.error("--labels must have the same number of entries as CSV files")
    if args.relative and args.quantity != "mass":
        print("note: --relative only applies to --quantity mass; ignored", file=sys.stderr)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for path, label in zip(args.csv, labels):
        d = load(path)
        t = d["t"]
        y = d[args.quantity]

        # Monotonic check on the raw quantity, tolerance relative to its magnitude.
        inc = np.diff(y)
        scale = max(np.max(np.abs(y)), np.finfo(float).tiny)
        max_inc = max(float(inc.max()) if inc.size else 0.0, 0.0)
        monotone = max_inc <= 1e-12 * scale
        print(f"{label}: {args.quantity} at t={t[0]:.6g}: {y[0]:.10e}, "
              f"at t={t[-1]:.6g}: {y[-1]:.10e}; monotone non-increasing: "
              f"{'yes' if monotone else 'no'} (max increment {max_inc:.3e})")

        plot_y = y
        if args.relative and args.quantity == "mass":
            m0 = y[0]
            plot_y = (y - m0) / abs(m0) if m0 != 0 else y - m0

        ax.plot(t, plot_y, marker=".", ms=3, lw=1.3, label=label)

    ax.set_xlabel(r"$t$")
    ax.set_ylabel(QUANTITY_LABELS[args.quantity] if not (args.relative and args.quantity == "mass")
                  else r"$(m(t)-m(0))/|m(0)|$")
    if args.logy:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    if args.title:
        ax.set_title(args.title)
    fig.tight_layout()
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
