"""Step 3 check: error per line on the held-out synthetic spectra (exact labels).

The validation spectra are the same as in training (same files, val_frac and seed, read
from the checkpoint). Each is evaluated at fixed scale factors with fixed Poisson noise.

Per line and scale factor:
- mae: mean absolute error, in counts
- rel_err_median: median |pred - true| / true over spectra with true >= 10 counts
- fp_rate: among spectra where the line is absent (true == 0), the fraction with pred > 1
- absent_mean_pred: mean prediction where the line is absent

Detection limit (detect.csv), to check low-count scans such as the Raphael panels: per
line, scale factor and bin of true counts, the fraction of spectra where the line is
"found" (pred >= half of true). The summary prints, per line, the lowest bin from which
at least 90% are found. The median total counts per spectrum at each scale factor are
printed so the scale can be matched to a scan (e.g. --scales 0.02 0.04 0.1).

Usage:
    uv run python scripts/eval_synthetic.py --ckpt results/step3/phase3.pt \
        --data data/raw/Rh231_*.h5 --out results/step3/eval
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from maxrf_spectral_cnn.augment import scale_and_noise
from maxrf_spectral_cnn.data import load_split
from maxrf_spectral_cnn.lines import display_name
from maxrf_spectral_cnn.model import SpectralCNN
from maxrf_spectral_cnn.train import LABEL_COLUMNS, pick_device

DETECT_BINS = (2, 5, 10, 20, 40, 80, 160, 320)
DETECT_LINES = ["Hg-L", "Au-L", "Zn-K", "Mn-K", "Fe-K", "K-K", "Co-K", "Bi-L", "Ba-L", "Cr-K"]
PLOT_LINES = ["Pb-L", "Hg-L", "Fe-K", "Mn-K", "Cu-K", "Ca-K", "Au-L", "S-K", "Pb-L3", "Fe-KL"]


def detection_rows(scale, lines, t, pr, bins=DETECT_BINS):
    """Fraction of spectra with pred >= true / 2, per line and bin of true counts."""
    rows = []
    for j, name in enumerate(lines):
        for lo, hi in zip(bins[:-1], bins[1:], strict=True):
            m = (t[:, j] >= lo) & (t[:, j] < hi)
            if m.sum() < 20:
                continue
            found = pr[m, j] >= 0.5 * t[m, j]
            rows.append({"scale": scale, "line": name, "true_lo": lo, "true_hi": hi,
                         "n": int(m.sum()), "found": float(found.mean()),
                         "median_ratio": float(np.median(pr[m, j] / t[m, j]))})  # fmt: skip
    return rows


def detection_limit(rows, scale, line, level=0.9):
    """Lowest true-count bin from which every bin has found >= level (nan if none)."""
    r = sorted((x for x in rows if x["scale"] == scale and x["line"] == line),
               key=lambda x: x["true_lo"])  # fmt: skip
    for i, x in enumerate(r):
        if all(y["found"] >= level for y in r[i:]):
            return x["true_lo"]
    return np.nan


@torch.no_grad()
def predict(model, x, batch=4096):
    return torch.cat([model(x[a : a + batch]) for a in range(0, len(x), batch)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--out", type=Path, default=Path("results/step3/eval"))
    p.add_argument("--scales", nargs="+", type=float, default=[0.1, 1.0, 10.0, 100.0])
    p.add_argument("--max-spectra", type=int, default=40_000)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    dev = pick_device(args.device)
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    cfg, lines = ck["config"], ck["output_lines"]
    model = SpectralCNN(n_out=len(lines), extra_relu=cfg["extra_relu"]).to(dev)
    model.load_state_dict(ck["model"])
    model.softplus = "phase3" in args.ckpt.name or ck["step"] > sum(cfg["phase_steps"][:2])
    model.eval()
    print(f"checkpoint step {ck['step']}, softplus {model.softplus}, device {dev}")

    x, y = load_split(args.data, LABEL_COLUMNS, cfg["val_frac"], cfg["seed"], with_train=False)[
        "val"
    ]
    if len(x) > args.max_spectra:
        keep = np.sort(np.random.default_rng(0).permutation(len(x))[: args.max_spectra])
        x, y = x[keep], y[keep]
    x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
    print(f"validation spectra: {len(x)}")

    args.out.mkdir(parents=True, exist_ok=True)
    rows, det_rows, keep_for_plot = [], [], {}
    for scale in args.scales:
        g = torch.Generator(device=dev).manual_seed(int(scale * 1000))
        s = torch.full((len(x),), scale, device=dev)
        xn, t = scale_and_noise(x, y[:, :-1], s, base=y[:, -1], generator=g)
        pr = predict(model, xn)
        total = xn.sum(1).median().item()
        print(f"scale {scale:g}: median total counts per spectrum {total:.0f}")
        t, pr = t.cpu().numpy(), pr.cpu().numpy()
        det_rows += detection_rows(scale, lines, t, pr)
        keep_for_plot[scale] = (t, pr)
        for j, name in enumerate(lines):
            tj, pj = t[:, j], pr[:, j]
            absent, big = tj == 0, tj >= 10
            rel = np.abs(pj - tj)[big] / tj[big]
            rows.append({
                "scale": scale,
                "line": name,
                "mean_true": float(tj.mean()),
                "mae": float(np.abs(pj - tj).mean()),
                "rel_err_median": float(np.median(rel)) if big.any() else np.nan,
                "n_absent": int(absent.sum()),
                "fp_rate": float((pj[absent] > 1).mean()) if absent.any() else np.nan,
                "absent_mean_pred": float(pj[absent].mean()) if absent.any() else np.nan,
            })  # fmt: skip
    with open(args.out / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    with open(args.out / "detect.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(det_rows[0]))
        w.writeheader()
        w.writerows(det_rows)

    print("\ndetection limit (true counts from which >= 90% are found, pred >= true / 2)")
    names = [n for n in DETECT_LINES if n in lines]
    print(f"{'scale':>6} " + " ".join(f"{n:>6}" for n in names))
    for scale in args.scales:
        lim = [detection_limit(det_rows, scale, n) for n in names]
        print(f"{scale:6g} " + " ".join(f"{v:6g}" for v in lim))
    print()

    head = ("scale", "rel err (median of lines)", "FP rate (median)", "FP max (line)")
    print(f"{head[0]:>6} {head[1]:>26} {head[2]:>17} {head[3]:>22}")
    for scale in args.scales:
        r = [row for row in rows if row["scale"] == scale]
        rel = np.nanmedian([row["rel_err_median"] for row in r])
        fps = [(row["fp_rate"], row["line"]) for row in r if not np.isnan(row["fp_rate"])]
        worst = max(fps)
        print(f"{scale:6g} {rel:26.3%} {np.median([f for f, _ in fps]):17.3%} "
              f"{worst[0]:12.2%} ({worst[1]})")  # fmt: skip

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in PLOT_LINES if n in lines]
    fig, axes = plt.subplots(
        len(args.scales),
        len(names),
        figsize=(2.2 * len(names), 2.2 * len(args.scales)),
        squeeze=False,
    )
    for i, scale in enumerate(args.scales):
        t, pr = keep_for_plot[scale]
        for k, name in enumerate(names):
            ax = axes[i, k]
            j = lines.index(name)
            ax.scatter(t[:, j] + 0.1, np.maximum(pr[:, j], 0) + 0.1, s=1, alpha=0.3, lw=0)
            hi = max(t[:, j].max(), 1) * 1.5
            ax.plot([0.1, hi], [0.1, hi], "k-", lw=0.5)
            ax.set(xscale="log", yscale="log", xlim=(0.08, hi), ylim=(0.08, hi))
            ax.tick_params(labelsize=6)
            if i == 0:
                ax.set_title(display_name(name), fontsize=8)
            if k == 0:
                ax.set_ylabel(f"scale {scale:g}\npred + 0.1", fontsize=7)
            if i == len(args.scales) - 1:
                ax.set_xlabel("true + 0.1", fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out / "scatter.png", dpi=110)
    print(f"saved metrics.csv, detect.csv and scatter.png in {args.out}")


if __name__ == "__main__":
    main()
