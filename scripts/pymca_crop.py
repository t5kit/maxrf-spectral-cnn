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
import copy
import csv
import json
import time
from pathlib import Path

import h5py
import numpy as np

from maxrf_spectral_cnn.infer import read_scan_info

SHOW = ["Pb-L", "Hg-L", "Au-L", "Fe-K", "Mn-K", "Zn-K", "Cu-K", "Bi-L", "Co-K", "Ca-K", "S-K"]


def family(name: str) -> tuple[str, str] | None:
    """'Pb-L' -> ('Pb', 'L'); None for names that are not an element family."""
    el, _, fam = name.partition("-")
    return (el, fam) if fam in ("K", "L", "M") and el.isalpha() else None


def make_config(energy: np.ndarray, names: list[str], emin: float, emax: float,
                excitation: float) -> dict:  # fmt: skip
    from PyMca5.PyMcaPhysics.xrf import ClassMcaTheory

    cfg = ClassMcaTheory.McaTheory().getConfiguration()
    peaks: dict[str, list[str]] = {}
    for n in names:
        f = family(n)
        if f:
            peaks.setdefault(f[0], []).append(f[1])
    cfg["peaks"] = {el: fams if len(fams) > 1 else fams[0] for el, fams in peaks.items()}
    gain = float(energy[1] - energy[0])
    zero = float(energy[0])
    cfg["detector"].update(zero=zero, gain=gain, noise=0.08, fano=0.114, detele="Si",
                           deltazero=0.05, deltagain=0.0005)  # fmt: skip
    chan = lambda e: int(round((e - zero) / gain))  # noqa: E731
    cfg["fit"].update(
        xmin=chan(emin), xmax=chan(emax), energy=[excitation], energyweight=[1.0],
        energyflag=[1], energyscatter=[0], scatterflag=0, hypermetflag=1, escapeflag=1,
        sumflag=0, stripflag=1, stripalgorithm=1, snipwidth=20, fitweight=1, maxiter=20,
        linearfitflag=0, continuum=0,
    )  # fmt: skip
    return cfg


def refine_on_sum(cfg: dict, ysum: np.ndarray, out: Path) -> dict:
    """Non-linear fit of the sum spectrum; returns cfg with zero/gain/noise/fano updated."""
    from PyMca5.PyMcaPhysics.xrf import ClassMcaTheory

    m = ClassMcaTheory.McaTheory()
    m.setConfiguration(cfg)
    x = np.arange(len(ysum), dtype=np.float64)
    m.setData(x=x, y=ysum, xmin=cfg["fit"]["xmin"], xmax=cfg["fit"]["xmax"])
    m.estimate()
    fitresult, result = m.startfit(digest=1)
    new = copy.deepcopy(cfg)
    for key, par in (("zero", "Zero"), ("gain", "Gain"), ("noise", "Noise"), ("fano", "Fano")):
        new["detector"][key] = float(m.fittedpar[m.PARAMETERS.index(par)])
    print("sum-spectrum fit: chisq {:.2f}; zero {:.4f} gain {:.5f} noise {:.4f} fano {:.3f}"
          .format(result["chisq"], *(new["detector"][k] for k in
                                     ("zero", "gain", "noise", "fano"))))  # fmt: skip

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
    fig.savefig(out / "sum_fit.png", dpi=110)
    return new


def fast_fit(cfg: dict, cube: np.ndarray) -> tuple[dict[str, np.ndarray], float]:
    """PyMca fast linear fit of every pixel; maps per family ('Pb-L': (h, w)), seconds."""
    from PyMca5.PyMcaPhysics.xrf.FastXRFLinearFit import FastXRFLinearFit

    fit = FastXRFLinearFit()
    fit.setFitConfiguration(cfg)
    t0 = time.perf_counter()
    buf = fit.fitMultipleSpectra(y=cube, weight=0, refit=True, save=False)
    dt = time.perf_counter() - t0
    params = np.asarray(buf["parameters"])
    out = {}
    for label, img in zip(buf.labels("parameters"), params, strict=True):
        el, _, fam = str(label).partition(" ")
        if fam in ("K", "L", "M"):
            out[f"{el}-{fam}"] = np.asarray(img, dtype=np.float32)
    return out, dt


def time_full_fit(cfg: dict, spectra: np.ndarray) -> float:
    """Seconds per spectrum of a full non-linear PyMca fit (the classical per-pixel fit)."""
    from PyMca5.PyMcaPhysics.xrf import ClassMcaTheory

    m = ClassMcaTheory.McaTheory()
    m.setConfiguration(cfg)
    x = np.arange(spectra.shape[1], dtype=np.float64)
    t0 = time.perf_counter()
    for y in spectra:
        m.setData(x=x, y=y, xmin=cfg["fit"]["xmin"], xmax=cfg["fit"]["xmax"])
        m.estimate()
        m.startfit(digest=0)
    return (time.perf_counter() - t0) / len(spectra)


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

    cfg = make_config(info.energy, list(info.reference_names), args.emin, args.emax,
                      args.excitation)  # fmt: skip
    cfg = refine_on_sum(cfg, cube.sum((0, 1)), args.out)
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
        rows.append({"line": n, "cnn_mean": float(cnn.mean()), "ref_mean": float(ref.mean()),
                     "ours_mean": float(our.mean()), "r_ours_ref": corr(our, ref),
                     "r_cnn_ours": corr(cnn, our), "r_cnn_ref": corr(cnn, ref),
                     "cnn_lt1": float((cnn < 1).mean()), "ref_lt1": float((ref < 1).mean()),
                     "ours_lt1": float((our < 1).mean())})  # fmt: skip
    with open(args.out / "compare3.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'line':6} {'CNN':>8} {'ref':>8} {'ours':>8} {'r(our,ref)':>10} {'r(cnn,our)':>10} "
          f"{'r(cnn,ref)':>10} {'CNN<1':>6} {'ref<1':>6} {'our<1':>6}")  # fmt: skip
    for r in sorted(rows, key=lambda r: -r["ref_mean"]):
        print(f"{r['line']:6} {r['cnn_mean']:8.2f} {r['ref_mean']:8.2f} {r['ours_mean']:8.2f} "
              f"{r['r_ours_ref']:10.3f} {r['r_cnn_ours']:10.3f} {r['r_cnn_ref']:10.3f} "
              f"{r['cnn_lt1']:6.1%} {r['ref_lt1']:6.1%} {r['ours_lt1']:6.1%}")  # fmt: skip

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
