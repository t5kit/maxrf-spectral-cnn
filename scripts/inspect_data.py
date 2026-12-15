"""Step 1: print the structure of a synthetic Zenodo file and plot a few spectra.

Usage:
    uv run python scripts/inspect_data.py data/raw/Rh231_gypsum_sr_1024.h5 [--out results/step1]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from maxrf_spectral_cnn.data import iter_synthetic, read_info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/step1"))
    p.add_argument("--n-plot", type=int, default=6)
    args = p.parse_args()

    info = read_info(args.path)
    print(f"file: {info.path.name}")
    print(f"spectra: {info.n_spectra}, channels: {info.n_channels}")
    de = np.diff(info.energy)
    print(f"energy: {info.energy[0]:.4f} .. {info.energy[-1]:.4f} keV, step {de.mean():.5f} keV")
    series = [n for n in info.line_names if n.split("-")[1] in ("K", "L", "M")]
    print(
        f"label columns: {len(info.columns)} ({len(info.line_names)} lines/series, "
        f"{len(series)} series, meta: {[c for c in info.columns if c not in info.line_names]})"
    )
    print("series:", " ".join(sorted(series)))
    print("reflayer elements:", " ".join(sorted(info.reflayer_elements)))

    # Statistics in one streamed pass.
    all_cols = info.columns
    tot, nonzero = [], np.zeros(len(all_cols))
    first = None
    for x, y in iter_synthetic(info.path, chunk_size=4096, label_names=all_cols, dtype=np.float64):
        if first is None:
            first = (x[: args.n_plot].copy(), y[: args.n_plot].copy())
        tot.append(x.sum(1))
        nonzero += (y > 0).sum(0)
    tot = np.concatenate(tot)
    print(
        f"counts per spectrum: min {tot.min():.3g}, median {np.median(tot):.3g}, "
        f"max {tot.max():.3g}"
    )
    frac = nonzero / info.n_spectra
    top = [i for i in np.argsort(-frac) if all_cols[i] in series][:25]
    print("fraction of spectra with a non-zero label (series, top 25):")
    print("  " + ", ".join(f"{all_cols[i]} {frac[i]:.2f}" for i in top))

    # Plot a few spectra with their strongest series.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.out.mkdir(parents=True, exist_ok=True)
    xs, ys = first
    s_idx = [all_cols.index(s) for s in series]
    fig, axes = plt.subplots(len(xs), 1, figsize=(10, 2.2 * len(xs)), sharex=True)
    for ax, x, y in zip(np.atleast_1d(axes), xs, ys, strict=True):
        ax.semilogy(info.energy, np.maximum(x, 1), lw=0.7)
        top = sorted(s_idx, key=lambda i: -y[i])[:4]
        txt = ", ".join(f"{all_cols[i]} {y[i]:.2g}" for i in top if y[i] > 0)
        th = y[all_cols.index("thickness")] if "thickness" in all_cols else float("nan")
        ax.set_title(f"layer {th:.0f} μm | {txt}", fontsize=8, loc="left")
        ax.set_ylabel("counts")
    np.atleast_1d(axes)[-1].set_xlabel("energy (keV)")
    fig.tight_layout()
    png = args.out / f"{info.path.stem}_spectra.png"
    fig.savefig(png, dpi=120)
    print(f"saved {png}")


if __name__ == "__main__":
    main()
