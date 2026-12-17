"""Step 5: our own PyMca fit of a crop, compared with the CNN and the file's reference maps.

The reference maps of the scan files were made by the authors with their own fit
configuration, which is not published. This script fits a crop again with PyMca and a
configuration we build from what is known (energy axis of the file, Si detector, Rh tube),
to get a third, independent answer for the weak, overlapping lines.

Configuration (our assumptions, written to ``pymca.cfg`` in the output folder):
- peaks: the element families of the file's reference names (e.g. Pb-L -> Pb L)
- calibration from the file's energy axis ``x``, refined (zero, gain, noise, Fano) by a
  non-linear fit of the crop's sum spectrum (saved as ``sum_fit.png``: check it)
- SNIP background, Gaussian peaks, Si escape peaks, no attenuators, no pile-up
- excitation: one energy (``--excitation``, default 28 keV); only the relative line
  intensities within a family depend on it
- fit range ``--emin`` to ``--emax`` keV

Then the fast linear fit of PyMca (the batch fit used for MA-XRF maps) gives the net
counts of each family in every pixel of the crop. Timings of the linear fit and of a
full non-linear fit per pixel (on ``--time-pixels`` pixels) go to ``timing.json``.

Usage:
    uv run python scripts/pymca_crop.py --scan data/raw/Vergine_1024.h5 \
        --maps results/step4/Vergine/maps.h5 --rows 110 210 --cols 200 300 \
        --out results/step5/Vergine_crop
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from maxrf_spectral_cnn.infer import read_scan_info
from maxrf_spectral_cnn.lines import SERIES_S2
from maxrf_spectral_cnn.pymca import (
    Setup,
    fast_fit,
    make_config,
    read_config,
    refine_on_sum,
    time_full_fit,
)

SHOW = ["Pb-L", "Hg-L", "Au-L", "Fe-K", "Mn-K", "Zn-K", "Cu-K", "Bi-L", "Co-K", "Ca-K", "S-K"]


def plot_sum_fit(result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e = result["energy"]
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})  # fmt: skip
    a0.semilogy(e, result["ydata"], "k-", lw=0.6, label="sum spectrum")
    a0.semilogy(e, result["yfit"], "r-", lw=0.6, label="PyMca fit")
    a0.semilogy(e, np.maximum(result["continuum"], 1), "b-", lw=0.6, label="background")
    a0.legend(fontsize=8)
    a0.set_ylabel("counts")
    a1.plot(e, (result["ydata"] - result["yfit"]) / np.sqrt(np.maximum(result["ydata"], 1)),
            "k-", lw=0.5)  # fmt: skip
    a1.set_ylabel("residual / sigma")
    a1.set_xlabel("energy (keV)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scan", type=Path, required=True)
    p.add_argument("--maps", type=Path, required=True, help="CNN maps of the whole scan")
    p.add_argument("--rows", type=int, nargs=2, required=True, metavar=("START", "STOP"))
    p.add_argument("--cols", type=int, nargs=2, required=True, metavar=("START", "STOP"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--emin", type=float, default=1.0)
    p.add_argument("--emax", type=float, default=28.0)
    p.add_argument("--excitation", type=float, default=28.0)
    p.add_argument("--time-pixels", type=int, default=30)
    g = p.add_argument_group("configuration (default: the simple one)")
    g.add_argument("--cfg", help="use this PyMca .cfg file as is (e.g. the authors')")
    g.add_argument("--all-peaks", action="store_true", help="add all series of table S2")
    g.add_argument("--matrix", help="thick sample matrix formula, e.g. Pb3C2O8H2")
    g.add_argument("--tube-kv", type=float, help="Rh tube spectrum (needs --matrix)")
    g.add_argument("--air-cm", type=float, default=0.0)
    g.add_argument("--be-um", type=float, default=0.0, help="detector Be window")
    g.add_argument("--si-mm", type=float, default=0.0, help="detector crystal thickness")
    g.add_argument("--pileup", action="store_true")
    g.add_argument("--tails", action="store_true")
    args = p.parse_args()
    (r0, r1), (c0, c1) = args.rows, args.cols
    args.out.mkdir(parents=True, exist_ok=True)

    info = read_scan_info(args.scan)
    with h5py.File(args.scan, "r") as f:
        cube = f["data"][r0:r1, c0:c1].astype(np.float64)
        ref_all = f["labels"][r0:r1, c0:c1].astype(np.float32)
    with h5py.File(args.maps, "r") as f:
        cnn_all = f["maps"][r0:r1, c0:c1]
        cnn_lines = [str(s) for s in f.attrs["lines"]]
    print(f"crop rows {r0}:{r1} cols {c0}:{c1}: {cube.shape[0] * cube.shape[1]} pixels, "
          f"median {np.median(cube.sum(-1)):.0f} counts per pixel")  # fmt: skip

    if args.cfg:
        cfg = read_config(args.cfg)
    else:
        names = list(info.reference_names)
        if args.all_peaks:
            names = list(dict.fromkeys([*names, *SERIES_S2]))
        setup = Setup(
            matrix=args.matrix,
            tube_kv=args.tube_kv,
            air_cm=args.air_cm,
            be_window_um=args.be_um,
            si_detector_mm=args.si_mm,
            pileup=args.pileup,
            tails=args.tails,
            excitation_kev=40.0 if args.matrix and not args.tube_kv else None,
        )
        cfg = make_config(info.energy, names, args.emin, args.emax, args.excitation, setup)
        cfg, sum_result = refine_on_sum(cfg, cube.sum((0, 1)))
        plot_sum_fit(sum_result, args.out / "sum_fit.png")
    from PyMca5.PyMcaIO import ConfigDict

    cd = ConfigDict.ConfigDict()
    cd.update(cfg)
    cd.write(str(args.out / "pymca.cfg"))

    ours, dt_fast = fast_fit(cfg, cube)
    n_pix = cube.shape[0] * cube.shape[1]
    rng = np.random.default_rng(0)
    sample = cube.reshape(-1, cube.shape[-1])[rng.choice(n_pix, args.time_pixels, False)]
    per_px = time_full_fit(cfg, sample)
    timing = {"pixels": n_pix, "fast_linear_fit_s": dt_fast,
              "fast_linear_fit_spectra_per_s": n_pix / dt_fast,
              "full_fit_s_per_spectrum": per_px, "full_fit_spectra_per_s": 1 / per_px,
              "full_fit_pixels_timed": args.time_pixels}  # fmt: skip
    (args.out / "timing.json").write_text(json.dumps(timing, indent=1) + "\n")
    print(f"PyMca fast linear fit: {n_pix / dt_fast:.0f} spectra/s; "
          f"full fit: {per_px * 1000:.0f} ms per spectrum")  # fmt: skip

    names = [n for n in info.reference_names if n in ours and n in cnn_lines]
    rows = []
    for n in names:
        cnn = cnn_all[..., cnn_lines.index(n)].ravel()
        ref = ref_all[..., info.reference_names.index(n)].ravel()
        our = ours[n].ravel()
        corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else np.nan  # noqa: E731
        quiet = cnn < 1
        rows.append({"line": n, "cnn_mean": float(cnn.mean()), "ref_mean": float(ref.mean()),
                     "ours_mean": float(our.mean()),
                     "ref_mean_cnn0": float(ref[quiet].mean()) if quiet.any() else np.nan,
                     "ours_mean_cnn0": float(our[quiet].mean()) if quiet.any() else np.nan,
                     "r_ours_ref": corr(our, ref),
                     "r_cnn_ours": corr(cnn, our), "r_cnn_ref": corr(cnn, ref),
                     "cnn_lt1": float((cnn < 1).mean()), "ref_lt1": float((ref < 1).mean()),
                     "ours_lt1": float((our < 1).mean())})  # fmt: skip
    with open(args.out / "compare3.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("ref0 / our0: mean where the CNN gives < 1 count")
    head = ["CNN", "ref", "ours", "ref0", "our0", "r(our,ref)", "r(cnn,our)", "r(cnn,ref)",
            "CNN<1", "ref<1", "our<1"]  # fmt: skip
    keys = ["cnn_mean", "ref_mean", "ours_mean", "ref_mean_cnn0", "ours_mean_cnn0",
            "r_ours_ref", "r_cnn_ours", "r_cnn_ref", "cnn_lt1", "ref_lt1", "ours_lt1"]  # fmt: skip
    fmts = ["8.2f"] * 5 + ["10.3f"] * 3 + ["6.1%"] * 3
    widths = [8] * 5 + [10] * 3 + [6] * 3
    print(f"{'line':6} " + " ".join(f"{h:>{w}}" for h, w in zip(head, widths, strict=True)))
    for r in sorted(rows, key=lambda r: -r["ref_mean"]):
        print(
            f"{r['line']:6} " + " ".join(format(r[k], f) for k, f in zip(keys, fmts, strict=True))
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [n for n in SHOW if n in names]
    fig, axes = plt.subplots(len(show), 3, figsize=(7.5, 2.5 * len(show)), squeeze=False)
    for i, n in enumerate(show):
        imgs = [cnn_all[..., cnn_lines.index(n)], ref_all[..., info.reference_names.index(n)],
                ours[n]]  # fmt: skip
        vmax = max(max(np.percentile(m, 99.5) for m in imgs), 1)
        for ax, img, t in zip(axes[i], imgs, ("CNN", "reference", "our PyMca"), strict=True):
            ax.imshow(img, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_title(f"{n} {t} (0-{vmax:.0f})", fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.out / "maps3.png", dpi=110)

    fig, axes = plt.subplots(2, len(show), figsize=(2.4 * len(show), 5), squeeze=False)
    for k, n in enumerate(show):
        our = ours[n].ravel()
        pairs = ((ref_all[..., info.reference_names.index(n)].ravel(), "reference"),
                 (cnn_all[..., cnn_lines.index(n)].ravel(), "CNN"))  # fmt: skip
        for i, (y, lab) in enumerate(pairs):
            ax = axes[i, k]
            hi = max(np.percentile(our, 99.9), np.percentile(y, 99.9), 1)
            lo = min(np.percentile(our, 0.1), 0)
            ax.hexbin(our, y, gridsize=40, extent=(lo, hi, lo, hi), bins="log", cmap="viridis")
            ax.plot([lo, hi], [lo, hi], "w-", lw=0.6)
            ax.set_title(n, fontsize=8)
            ax.set_xlabel("our PyMca", fontsize=7)
            ax.set_ylabel(lab, fontsize=7)
            ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(args.out / "scatter3.png", dpi=110)
    print(
        f"saved {args.out}: pymca.cfg, sum_fit.png, timing.json, compare3.csv, maps3.png, "
        "scatter3.png"
    )


if __name__ == "__main__":
    main()
