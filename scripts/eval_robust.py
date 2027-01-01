"""How much do the results change when the detector differs a little from the simulated one?

Two tests, for one or more models:

1. Held-out synthetic spectra (exact labels), distorted with ``augment.distort`` (energy
   offset, gain, extra peak width) before the scale factor and Poisson noise. Per model,
   condition and line: median relative error (spectra with >= 10 true counts) and ratio of
   the summed prediction to the summed truth; and the false-positive rate over all lines
   (prediction > 1 count where the line is absent).
2. Optional, a crop of a painting scan (``--scan``): the spectra are distorted in the same
   way and each model's line sums are compared with its own sums on the original spectra
   (no ground truth: this shows stability only), and, on the original spectra, with the
   reference maps in the file.

Usage:
    uv run python scripts/eval_robust.py --model base=results/step3/phase3.pt \
        --model robust=results/robust/R1/phase3.pt --data data/raw/Rh231_*.h5 \
        --scan data/raw/Vergine_1024.h5 --out results/robust/eval
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from maxrf_spectral_cnn.augment import distort, scale_and_noise
from maxrf_spectral_cnn.data import load_split
from maxrf_spectral_cnn.infer import load_model
from maxrf_spectral_cnn.train import LABEL_COLUMNS, pick_device

LINES = ["Pb-L", "Fe-K", "Cu-K", "Ca-K", "Zn-K", "Hg-L", "K-K", "Mn-K", "Ti-K", "Pb-M"]
#: name: (offset eV, gain, extra FWHM eV)
CONDITIONS = {
    "clean": (0, 1.0, 0),
    "offset -30": (-30, 1.0, 0),
    "offset -15": (-15, 1.0, 0),
    "offset +15": (15, 1.0, 0),
    "offset +30": (30, 1.0, 0),
    "gain 0.995": (0, 0.995, 0),
    "gain 1.005": (0, 1.005, 0),
    "fwhm +30": (0, 1.0, 30),
    "fwhm +60": (0, 1.0, 60),
}


def apply(x: torch.Tensor, cond: tuple[float, float, float]) -> torch.Tensor:
    off, gain, fw = cond
    if off == 0 and gain == 1 and fw == 0:
        return x
    n = len(x)
    full = x.new_ones(n)
    return distort(x, full * off / 1000, full * gain, full * fw / 1000)


@torch.no_grad()
def predict(model, x: torch.Tensor, batch: int = 4096) -> torch.Tensor:
    return torch.cat([model(x[a : a + batch]) for a in range(0, len(x), batch)])


def synthetic(models: dict, data: list[str], scales: list[float], n_max: int, dev) -> list[dict]:
    x, y = load_split(data, LABEL_COLUMNS, 0.05, 0, with_train=False)["val"]
    if len(x) > n_max:
        keep = np.sort(np.random.default_rng(0).permutation(len(x))[:n_max])
        x, y = x[keep], y[keep]
    x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
    rows = []
    for scale in scales:
        for cname, cond in CONDITIONS.items():
            g = torch.Generator(device=dev).manual_seed(int(scale * 1000) + 7)
            s = torch.full((len(x),), scale, device=dev)
            xn, t = scale_and_noise(apply(x, cond), y[:, :-1], s, base=y[:, -1], generator=g)
            t = t.cpu().numpy()
            for mname, (model, lines) in models.items():
                pr = predict(model, xn).cpu().numpy()
                absent = t == 0
                fp = float((pr[absent] > 1).mean())
                for name in LINES:
                    j = lines.index(name)
                    big = t[:, j] >= 10
                    rel = np.abs(pr[big, j] - t[big, j]) / t[big, j]
                    rows.append({
                        "test": "synthetic", "scale": scale, "condition": cname,
                        "model": mname, "line": name,
                        "rel_err_median": float(np.median(rel)) if big.any() else np.nan,
                        "sum_ratio": float(pr[:, j].sum() / max(t[:, j].sum(), 1e-9)),
                        "fp_rate_all_lines": fp,
                    })  # fmt: skip
            print(f"scale {scale:g} {cname} done", flush=True)
    return rows


def scan_test(models: dict, scan: Path, crop: tuple[slice, slice], dev) -> list[dict]:
    import h5py

    with h5py.File(scan, "r") as f:
        x = f["data"][crop[0], crop[1]].astype(np.float32).reshape(-1, f["data"].shape[2])
        ref = f["labels"][crop[0], crop[1]].reshape(len(x), -1)
        ref_names = [str(s) for s in f.attrs["labels"]]
    x = torch.from_numpy(x).to(dev)
    rows = []
    base = {m: predict(model, x).cpu().numpy() for m, (model, _) in models.items()}
    for mname, (_, lines) in models.items():
        for name in LINES:
            if name in ref_names:
                a, b = base[mname][:, lines.index(name)], ref[:, ref_names.index(name)]
                r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
                rows.append({"test": "scan_vs_reference", "model": mname, "line": name,
                             "condition": "clean", "pearson": r,
                             "sum_ratio": float(a.sum() / max(b.sum(), 1e-9))})  # fmt: skip
    for cname, cond in CONDITIONS.items():
        if cname == "clean":
            continue
        xd = apply(x, cond)
        for mname, (model, lines) in models.items():
            pr = predict(model, xd).cpu().numpy()
            for name in LINES:
                j = lines.index(name)
                rows.append({"test": "scan_stability", "model": mname, "line": name,
                             "condition": cname,
                             "sum_ratio": float(pr[:, j].sum() / max(base[mname][:, j].sum(),
                                                                     1e-9))})  # fmt: skip
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", action="append", required=True, help="name=path (repeat)")
    p.add_argument("--data", nargs="*", default=[], help="synthetic files (test 1)")
    p.add_argument("--scales", nargs="+", type=float, default=[0.1, 1.0])
    p.add_argument("--max-spectra", type=int, default=20_000)
    p.add_argument("--scan", type=Path, help="painting scan with reference maps (test 2)")
    p.add_argument("--crop", nargs=4, type=int, default=[110, 210, 200, 300],
                   metavar=("R0", "R1", "C0", "C1"))  # fmt: skip
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    dev = pick_device(a.device)
    models = {}
    for spec in a.model:
        name, _, path = spec.partition("=")
        model, lines, _ = load_model(path, dev)
        models[name] = (model, lines)
    rows = []
    if a.data:
        rows += synthetic(models, a.data, a.scales, a.max_spectra, dev)
    if a.scan:
        r0, r1, c0, c1 = a.crop
        rows += scan_test(models, a.scan, (slice(r0, r1), slice(c0, c1)), dev)
    a.out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                  if k in rows[0] else 99)  # fmt: skip
    with open(a.out / "robust.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summarise(rows, list(models))
    print(f"saved {a.out / 'robust.csv'}")


def summarise(rows: list[dict], names: list[str]) -> None:
    syn = [r for r in rows if r["test"] == "synthetic"]
    for scale in sorted({r["scale"] for r in syn}):
        print(f"\n== synthetic, scale {scale:g}: median rel. error over {len(LINES)} lines "
              f"(median of per-line medians) | false-positive rate")  # fmt: skip
        for c in CONDITIONS:
            cells = []
            for m in names:
                rr = [r for r in syn if r["scale"] == scale and r["condition"] == c
                      and r["model"] == m]  # fmt: skip
                if rr:
                    cells.append(f"{m} {np.nanmedian([r['rel_err_median'] for r in rr]):6.1%} "
                                 f"{rr[0]['fp_rate_all_lines']:5.1%}")  # fmt: skip
            print(f"  {c:11} " + "   ".join(cells))
    stab = [r for r in rows if r["test"] == "scan_stability"]
    if stab:
        print("\n== scan crop: line sum / own sum on the original spectra (1.00 = stable)")
        show = ["Pb-L", "Fe-K", "Ca-K", "Zn-K", "Hg-L", "Mn-K"]
        for c in CONDITIONS:
            if c == "clean":
                continue
            for m in names:
                rr = {r["line"]: r["sum_ratio"] for r in stab if r["condition"] == c
                      and r["model"] == m}  # fmt: skip
                print(f"  {c:11} {m:8} " + " ".join(f"{n} {rr[n]:.2f}" for n in show))
        ref = [r for r in rows if r["test"] == "scan_vs_reference"]
        print("\n== scan crop, original spectra vs reference maps: r / sum ratio")
        for m in names:
            print(f"  {m:8} " + " ".join(f"{r['line']} {r['pearson']:.3f}/{r['sum_ratio']:.2f}"
                                         for r in ref if r["model"] == m))  # fmt: skip


if __name__ == "__main__":
    main()
