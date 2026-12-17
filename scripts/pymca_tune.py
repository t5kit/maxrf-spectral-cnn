"""Which PyMca configuration is fair? Score configurations on synthetic spectra.

Synthetic spectra have exact labels, so every PyMca configuration (``pymca.Setup``) can be
scored against the truth, and against the CNN on the same noisy spectra. The spectra
are scaled and Poisson-noised like the scans (``--scale``, default 0.04: about 1,000
counts per spectrum, like ``Vergine_1024.h5``). The peaks are the families of the
reference maps of a scan file (``--names-from``), as the authors' fit would have them;
with ``--all-peaks``, every series of the synthetic model (a fit that knows all the
elements that can be present, e.g. As-K under Pb-Lα).

Per line and configuration:
- sum_ratio: sum of predictions / sum of true counts
- r: correlation with the truth
- absent_mean: mean prediction where the line is absent (true < 1): false positives
- rel_err_median: median |pred - true| / true where true >= 20 counts

Usage:
    uv run python scripts/pymca_tune.py --data data/raw/Rh231_lead_white_1_1024.h5 \
        --names-from data/raw/Vergine_1024.h5 --ckpt results/step3/phase3.pt \
        --out results/step5/tune
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from maxrf_spectral_cnn.augment import scale_and_noise
from maxrf_spectral_cnn.data import load_synthetic, read_info
from maxrf_spectral_cnn.infer import load_model, read_scan_info
from maxrf_spectral_cnn.lines import SERIES_S2
from maxrf_spectral_cnn.pymca import Setup, fast_fit, make_config, read_config, refine_on_sum

LEAD_WHITE = "Pb3C2O8H2"  # hydrocerussite, the preparation layer of the synthetic model
ATT = {"air_cm": 1.0, "be_window_um": 12.0, "si_detector_mm": 0.5}
FULL = {"matrix": LEAD_WHITE, "tube_kv": 50, "pileup": True, "tails": True, **ATT}
VARIANTS = {
    "simple": Setup(),
    "+matrix": Setup(matrix=LEAD_WHITE, excitation_kev=40.0),
    "+attenuators": Setup(matrix=LEAD_WHITE, excitation_kev=40.0, **ATT),
    "+tube 50 kV": Setup(matrix=LEAD_WHITE, tube_kv=50, **ATT),
    "+pile-up": Setup(matrix=LEAD_WHITE, tube_kv=50, pileup=True, **ATT),
    "+tails": Setup(**FULL),
    "+split Pb/Hg L": Setup(**FULL, split_l=("Pb", "Hg")),
    "simple, split": Setup(split_l=("Pb", "Hg")),
}
SHOW = ["Pb-L", "Hg-L", "Au-L", "Bi-L", "Fe-K", "Mn-K", "Co-K", "Zn-K", "Cu-K", "S-K"]


def score(name: str, pred: dict[str, np.ndarray], true: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for line, t in true.items():
        if line not in pred:
            continue
        p = pred[line]
        absent, big = t < 1, t >= 20
        rows.append({
            "config": name, "line": line, "true_mean": float(t.mean()),
            "sum_ratio": float(p.sum() / t.sum()) if t.sum() > 0 else np.nan,
            "r": float(np.corrcoef(p, t)[0, 1]) if p.std() > 0 and t.std() > 0 else np.nan,
            "absent_mean": float(p[absent].mean()) if absent.any() else np.nan,
            "rel_err_median": float(np.median(np.abs(p[big] - t[big]) / t[big]))
            if big.any() else np.nan,
        })  # fmt: skip
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="one synthetic HDF5 file")
    p.add_argument("--names-from", required=True, help="scan file: peaks of its reference")
    p.add_argument("--ckpt", help="CNN checkpoint, scored on the same spectra")
    p.add_argument("--cfg", nargs="*", default=[], help="extra PyMca .cfg files to score")
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--scale", type=float, default=0.04)
    p.add_argument("--only", nargs="*", help="run only these configurations")
    p.add_argument("--all-peaks", action="store_true",
                   help="peaks: all 38 series of table S2 (every element of the synthetic "
                        "model), instead of the scan's reference names")  # fmt: skip
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    names = list(read_scan_info(args.names_from).reference_names)
    if args.all_peaks:
        names = list(dict.fromkeys([*names, *SERIES_S2]))
    info = read_info(args.data)
    lines = [n for n in names if n in info.line_names]
    x, y = load_synthetic(args.data, [*lines, "time"])
    rng = np.random.default_rng(0)
    keep = np.sort(rng.choice(len(x), min(args.n, len(x)), replace=False))
    x, y = torch.from_numpy(x[keep]).double(), torch.from_numpy(y[keep]).double()
    g = torch.Generator().manual_seed(1)
    s = torch.full((len(x),), args.scale, dtype=torch.float64)
    xn, t = scale_and_noise(x, y[:, :-1], s, base=y[:, -1], generator=g)
    spectra, t = xn.numpy(), t.numpy()
    true = {n: t[:, j] for j, n in enumerate(lines)}
    print(f"{len(spectra)} spectra, median {np.median(spectra.sum(1)):.0f} counts; "
          f"{len(lines)} lines with labels")  # fmt: skip

    energy = read_scan_info(args.names_from).energy
    rows = []
    if args.ckpt:
        model, out_lines, _ = load_model(args.ckpt, "cpu")
        with torch.no_grad():
            pr = model(torch.from_numpy(spectra).float()).numpy()
        rows += score("CNN", {n: pr[:, out_lines.index(n)] for n in lines if n in out_lines},
                      true)  # fmt: skip
    configs = {k: v for k, v in VARIANTS.items() if not args.only or k in args.only}
    cube = spectra[None]  # PyMca wants (rows, cols, channels)
    for name, setup in [*configs.items(), *((Path(c).name, c) for c in args.cfg)]:
        print(f"--- {name}")
        try:
            if isinstance(setup, str):
                cfg = read_config(setup)
            else:
                cfg = make_config(energy, names, 1.0, 28.0, 28.0, setup)
                cfg, _ = refine_on_sum(cfg, spectra.sum(0))
            maps, _ = fast_fit(cfg, cube)
        except Exception as e:  # report and go on with the next configuration
            print(f"failed: {type(e).__name__}: {e}")
            continue
        rows += score(name, {k: v[0] for k, v in maps.items()}, true)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "tune.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    configs_done = list(dict.fromkeys(r["config"] for r in rows))
    for metric, fmt in (("sum_ratio", "{:7.2f}"), ("absent_mean", "{:7.2f}"), ("r", "{:7.3f}")):
        print(f"\n{metric}")
        show = [n for n in SHOW if n in lines]
        print(f"{'config':14} " + " ".join(f"{n:>7}" for n in show))
        for c in configs_done:
            vals = {r["line"]: r[metric] for r in rows if r["config"] == c}
            print(f"{c:14} " + " ".join(fmt.format(vals.get(n, np.nan)) for n in show))
    print(f"\nsaved {args.out / 'tune.csv'}")


if __name__ == "__main__":
    main()
