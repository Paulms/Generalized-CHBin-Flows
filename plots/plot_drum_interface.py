"""Plot phi fields of rotating-drum snapshots (.npz) side by side, with the free-surface interface.

Each .npz holds x, y, triangles, phi, R, omega, t. Also writes <name>_interface.txt
(x y in metres) and prints the free-surface tilt angle from a line fit near the axis.
"""
import matplotlib

matplotlib.use("Agg")

import argparse
import os

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

RED = "#8B1A1A"


def interface_longest(x, y, tri, phi):
    # Extract the phi=0 contour on a scratch figure and keep the longest path (by arc length).
    fig, ax = plt.subplots()
    cs = ax.tricontour(mtri.Triangulation(x, y, tri), phi, levels=[0.0])
    segs = cs.allsegs[0] if cs.allsegs else []
    plt.close(fig)
    if not segs:
        return np.empty((0, 2))
    lengths = [np.sum(np.hypot(*np.diff(s, axis=0).T)) if len(s) > 1 else 0.0 for s in segs]
    return segs[int(np.argmax(lengths))]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("npz", nargs="+", help="snapshot .npz file(s)")
    p.add_argument("-o", "--output", default="drum_interface.png")
    args = p.parse_args()

    n = len(args.npz)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n + 0.8, 4.4), squeeze=False)
    axes = axes[0]

    for i, (ax, path) in enumerate(zip(axes, args.npz)):
        d = np.load(path)
        x, y = np.asarray(d["x"], float), np.asarray(d["y"], float)
        tri = np.asarray(d["triangles"], int)
        phi = np.asarray(d["phi"], float)
        R, omega, t = float(d["R"]), float(d["omega"]), float(d["t"])

        # Plot in cm.
        tri_cm = mtri.Triangulation(100 * x, 100 * y, tri)
        lo, hi = min(phi.min(), 0.0) - 1.0, max(phi.max(), 0.0) + 1.0
        ax.tricontourf(tri_cm, phi, levels=[lo, 0.0, hi], colors=["white", RED])
        ax.tricontour(tri_cm, phi, levels=[0.0], colors="k", linewidths=1.2)
        ax.add_patch(plt.Circle((0, 0), 100 * R, fill=False, ec="k", lw=1.5))

        lim = 105 * R
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(rf"$\omega$ = {omega:.2f} rad/s, t = {t:.2f} s")
        ax.set_xlabel("x [cm]")
        if i == 0:
            ax.set_ylabel("y [cm]")

        # Interface in metres, written next to the npz.
        iface = interface_longest(x, y, tri, phi)
        out_txt = os.path.splitext(path)[0] + "_interface.txt"
        np.savetxt(out_txt, iface, header="x[m] y[m]")

        # Tilt from a straight-line fit to points with |x| < 0.5 R.
        sel = iface[np.abs(iface[:, 0]) < 0.5 * R] if len(iface) else iface
        if len(sel) >= 2:
            slope, _ = np.polyfit(sel[:, 0], sel[:, 1], 1)
            angle = np.degrees(np.arctan(slope))
        else:
            angle = float("nan")
        print(f"{path}: interface points={len(iface)}, fit points={len(sel)}, "
              f"tilt={angle:.3f} deg, wrote {out_txt}")

    fig.tight_layout()
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
