"""Step 4/5 check: CNN maps against the reference maps stored in the scan file.

For every line present in both (our outputs and the scan's ``labels``):
- sum_ratio: total counts CNN / reference
- pearson: correlation of the two maps over all pixels
- median_ratio: median CNN / reference over pixels with reference >= 10 counts
- cnn_lt1_frac / ref_lt1_frac: fraction of pixels below 1 count (the paper's argument:
  the CNN gives < 1 count where the element is absent, the deconvolution gives noise)

Figures: side-by-side maps (CNN | reference, same colour scale) and per-pixel scatter.

Usage:
    uv run python scripts/compare_reference.py --maps results/step4/Vergine_maps.h5 \
        --scan data/raw/Vergine_1024.h5 --out results/step4/Vergine
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

from maxrf_spectral_cnn.infer import read_reference, read_scan_info

SHOW = [
    "Pb-L",
    "Hg-L",
    "Fe-K",
    "Mn-K",
    "Cu-K",
    "Ca-K",
    "K-K",
    "Zn-K",
    "Au-L",
    "S-K",
    "Sn-L",
    "Pb-M",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--scan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    with h5py.File(args.maps, "r") as f:
        maps = f["maps"][()]
        lines = [str(s) for s in f.attrs["lines"]]
    info = read_scan_info(args.scan)
    common = [n for n in lines if n in info.reference_names]
    only_ref = [n for n in info.reference_names if n not in lines]
    print(f"lines in both: {len(common)}; reference only: {only_ref}")
    ref = read_reference(args.scan, common)
    cnn = maps[..., [lines.index(n) for n in common]]

    rows = []
    for j, name in enumerate(common):
        a, b = cnn[..., j].ravel(), ref[..., j].ravel()
        big = b >= 10
        rows.append({
            "line": name,
            "cnn_mean": float(a.mean()),
            "ref_mean": float(b.mean()),
            "sum_ratio": float(a.sum() / b.sum()) if b.sum() > 0 else np.nan,
            "pearson": float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan,
            "median_ratio": float(np.median(a[big] / b[big])) if big.any() else np.nan,
            "cnn_lt1_frac": float((a < 1).mean()),
            "ref_lt1_frac": float((b < 1).mean()),
        })  # fmt: skip
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'line':6} {'CNN mean':>9} {'ref mean':>9} {'sum ratio':>9} {'r':>6} "
          f"{'med ratio':>9} {'CNN<1':>6} {'ref<1':>6}")  # fmt: skip
    for r in sorted(rows, key=lambda r: -r["ref_mean"]):
        print(f"{r['line']:6} {r['cnn_mean']:9.2f} {r['ref_mean']:9.2f} {r['sum_ratio']:9.3f} "
              f"{r['pearson']:6.3f} {r['median_ratio']:9.3f} {r['cnn_lt1_frac']:6.1%} "
              f"{r['ref_lt1_frac']:6.1%}")  # fmt: skip

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [n for n in SHOW if n in common]
    ncol = 4
    nrow = -(-len(show) // ncol)
    h, w_ = cnn.shape[:2]
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 4.2, nrow * 4.2 * h / (2 * w_) + 0.6))
    for ax, name in zip(axes.ravel(), show, strict=False):
        j = common.index(name)
        vmax = max(np.percentile(ref[..., j], 99.5), np.percentile(cnn[..., j], 99.5), 1)
        ax.imshow(np.concatenate([cnn[..., j], ref[..., j]], axis=1), cmap="gray", vmin=0,
                  vmax=vmax, interpolation="nearest")  # fmt: skip
        ax.set_title(f"{name}: CNN | reference (0-{vmax:.0f})", fontsize=8)
        ax.axis("off")
    for ax in axes.ravel()[len(show) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.out / "maps.png", dpi=110)

    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 3, nrow * 3))
    for ax, name in zip(axes.ravel(), show, strict=False):
        j = common.index(name)
        a, b = cnn[..., j].ravel(), ref[..., j].ravel()
        hi = max(np.percentile(b, 99.9), np.percentile(a, 99.9), 1)
        ax.hexbin(b, a, gridsize=80, extent=(0, hi, 0, hi), bins="log", cmap="viridis")
        ax.plot([0, hi], [0, hi], "w-", lw=0.6)
        ax.set_title(name, fontsize=8)
        ax.set_xlabel("reference", fontsize=7)
        ax.set_ylabel("CNN", fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes.ravel()[len(show) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.out / "scatter.png", dpi=110)
    print(f"saved {args.out}/compare.csv, maps.png, scatter.png")


if __name__ == "__main__":
    main()
