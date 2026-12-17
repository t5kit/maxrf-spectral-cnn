"""Step 5 check: are the weak reference values cross-talk from a strong line?

Where the CNN finds a line absent (CNN < 1 count, "quiet" pixels) but the reference map
of the scan file has counts, the counts are either a real weak signal (missed by the CNN)
or leakage of a strong overlapping line into the fit (a false positive of the
deconvolution, the paper's argument for Au-L and Hg-L with Pb-L, Mn-K with Fe-K, ...).

For each weak line and each candidate strong ("parent") line, on the quiet pixels:
    ref_weak = a + b * cnn_parent       (least squares)
- r: correlation of ref_weak with the parent map
- slope b: reference counts of the weak line per count of the parent line
- explained: share of the quiet-pixel reference sum given by b * parent (cross-talk)
The parent with the highest r is reported. A high r with a structure-free remainder
points to cross-talk; a low r points to a real (or noise-like) signal.

The parent maps are the CNN maps (they agree with the reference for the strong lines).

Usage:
    uv run python scripts/crosstalk.py --maps results/step4/Vergine/maps.h5 \
        --scan data/raw/Vergine_1024.h5 --out results/step5/Vergine
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

from maxrf_spectral_cnn.infer import read_reference, read_scan_info

WEAK = ["Hg-L", "Au-L", "Bi-L", "Se-K", "Sr-K", "Co-K", "Mn-K", "Zn-K", "Ba-L", "Cr-K", "K-K"]
PARENTS = ["Pb-L", "Pb-M", "Fe-K", "Cu-K", "Ca-K"]


def fit_crosstalk(weak_ref: np.ndarray, parent: np.ndarray) -> dict:
    """Least squares weak_ref = a + b * parent; r, slope, intercept, explained share."""
    x, y = parent.astype(np.float64), weak_ref.astype(np.float64)
    if x.std() == 0 or y.std() == 0:
        return {"r": np.nan, "slope": np.nan, "intercept": np.nan, "explained": np.nan}
    b, a = np.polyfit(x, y, 1)
    return {
        "r": float(np.corrcoef(x, y)[0, 1]),
        "slope": float(b),
        "intercept": float(a),
        "explained": float(np.clip(b * x.sum() / y.sum(), 0, None)) if y.sum() > 0 else np.nan,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, required=True, help="CNN maps (infer.py output)")
    p.add_argument("--scan", type=Path, required=True, help="scan file with reference labels")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quiet-below", type=float, default=1.0, help="CNN counts for 'absent'")
    args = p.parse_args()

    with h5py.File(args.maps, "r") as f:
        maps = f["maps"][()]
        lines = [str(s) for s in f.attrs["lines"]]
    info = read_scan_info(args.scan)
    weak = [n for n in WEAK if n in lines and n in info.reference_names]
    parents = [n for n in PARENTS if n in lines]
    ref = read_reference(args.scan, weak)
    cnn = {n: maps[..., lines.index(n)] for n in set(weak) | set(parents)}

    rows, best = [], {}
    for j, name in enumerate(weak):
        quiet = cnn[name] < args.quiet_below
        y = ref[..., j][quiet]
        for par in parents:
            if par == name:
                continue
            r = fit_crosstalk(y, cnn[par][quiet])
            rows.append({"line": name, "parent": par, "n_quiet": int(quiet.sum()),
                         "quiet_frac": float(quiet.mean()), "ref_mean_quiet": float(y.mean()),
                         "ref_sum_share_quiet": float(y.sum() / max(ref[..., j].sum(), 1e-9)),
                         **r})  # fmt: skip
        cand = [x for x in rows if x["line"] == name and not np.isnan(x["r"])]
        if cand:
            best[name] = max(cand, key=lambda x: x["r"])

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "crosstalk.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("quiet pixels = CNN < 1 count; best parent = highest correlation")
    print(f"{'line':6} {'quiet':>6} {'ref share':>9} {'ref mean':>8} {'parent':>6} {'r':>6} "
          f"{'slope':>8} {'explained':>9}")  # fmt: skip
    for name in weak:
        if name not in best:
            continue
        b = best[name]
        print(f"{name:6} {b['quiet_frac']:6.1%} {b['ref_sum_share_quiet']:9.1%} "
              f"{b['ref_mean_quiet']:8.2f} {b['parent']:>6} {b['r']:6.3f} {b['slope']:8.4f} "
              f"{b['explained']:9.1%}")  # fmt: skip

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [n for n in weak if n in best]
    ncol = 4
    nrow = -(-len(show) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 3, nrow * 3), squeeze=False)
    for ax, name in zip(axes.ravel(), show, strict=False):
        b = best[name]
        quiet = cnn[name] < args.quiet_below
        x, y = cnn[b["parent"]][quiet], ref[..., weak.index(name)][quiet]
        hx, hy = max(np.percentile(x, 99.9), 1), max(np.percentile(y, 99.9), 1)
        ax.hexbin(x, y, gridsize=60, extent=(0, hx, 0, hy), bins="log", cmap="viridis")
        ax.plot([0, hx], [b["intercept"], b["intercept"] + b["slope"] * hx], "w-", lw=0.8)
        ax.set_title(f"{name} (ref) vs {b['parent']} (CNN), r={b['r']:.2f}", fontsize=8)
        ax.set_xlabel(f"{b['parent']} counts", fontsize=7)
        ax.set_ylabel(f"{name} reference counts", fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes.ravel()[len(show) :]:
        ax.axis("off")
    fig.suptitle("Pixels where the CNN finds the line absent (< 1 count)", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out / "crosstalk.png", dpi=110)
    print(f"saved {args.out}/crosstalk.csv, crosstalk.png")


if __name__ == "__main__":
    main()
