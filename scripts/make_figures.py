"""Figures of the README (docs/images/), made from our own results.

- banner.png (1280 x 640, also the GitHub social preview): false-colour composite of the
  CNN maps of `Vergine` (red = Hg-L, green = Cu-K, blue = Pb-L) with the project name
- maps.png: `Vergine`, CNN against the reference (PyMca) maps for four lines
- speed.png: spectra per second of the CNN and of PyMca (results/step6/bench.csv)

The scans are the authors' data (Zenodo 12583799, CC BY 4.0); the maps are our results.

Usage:
    uv run python scripts/make_figures.py --maps results/step4/Vergine/maps.h5 \
        --scan data/raw/Vergine_1024.h5 --bench results/step6/bench.csv --out docs/images
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from maxrf_spectral_cnn.infer import read_reference  # noqa: E402

TEXT, TEXT2 = "#191919", "#666666"
CNN_COLOR, PYMCA_COLOR = "#257de0", "#f47230"  # categorical slots 1 and 2
DARK = "#111418"


def _norm(a: np.ndarray, hi_pct: float = 99.5) -> np.ndarray:
    hi = np.percentile(a, hi_pct)
    return np.clip(a / hi, 0, 1) if hi > 0 else np.zeros_like(a)


def banner(maps: np.ndarray, lines: list[str], out: Path) -> None:
    rgb = np.stack([_norm(maps[..., lines.index(n)]) for n in ("Hg-L", "Cu-K", "Pb-L")], -1)
    rgb[..., 2] *= 0.75  # keep lead white from washing out the other two
    rgb = np.clip(rgb**0.8, 0, 1)
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=DARK)
    ax = fig.add_axes((0.03, 0.08, 0.52, 0.84))
    ax.imshow(rgb, interpolation="lanczos", aspect="equal")
    ax.set_axis_off()
    x0 = 0.59
    fig.text(x0, 0.70, "maxrf-spectral-cnn", color="white", fontsize=30, weight="bold")
    fig.text(x0, 0.61, "Elemental maps of MA-XRF scans", color="#d0d4da", fontsize=19)
    fig.text(x0, 0.555, "with a 1D convolutional network", color="#d0d4da", fontsize=19)
    for i, s in enumerate([
        "PyTorch · CUDA · Apple Silicon (MPS) · CPU",
        "A whole painting scan in about 10 s on a GPU",
        "Compared with PyMca on nine painting scans",
    ]):  # fmt: skip
        fig.text(x0, 0.42 - i * 0.065, s, color="#9aa3ad", fontsize=14)
    fig.text(x0, 0.12, "Unofficial implementation of Preisler et al.,\n"
             "Sci. Adv. 2024 (doi:10.1126/sciadv.adp6234)", color="#7d8690",
             fontsize=11, linespacing=1.5)  # fmt: skip
    credit = ("CNN maps of Vergine_1024.h5 (data: Preisler et al., Zenodo 12583799, CC BY 4.0). "
              "Red Hg-L, green Cu-K, blue Pb-L.")  # fmt: skip
    fig.text(0.03, 0.03, credit, color="#6b737c", fontsize=9)
    fig.savefig(out, facecolor=DARK)
    plt.close(fig)


def maps_figure(maps: np.ndarray, lines: list[str], scan: Path, out: Path) -> None:
    show = ["Pb-L", "Cu-K", "Hg-L", "Au-L"]
    ref = read_reference(scan, show)
    fig, axes = plt.subplots(2, len(show), figsize=(3.4 * len(show), 5.0), dpi=110)
    for k, name in enumerate(show):
        cnn = maps[..., lines.index(name)]
        r = ref[..., k]
        hi = np.percentile(np.concatenate([cnn.ravel(), r.ravel()]), 99.5)
        for row, (img, who) in enumerate([(cnn, "CNN"), (r, "Reference (PyMca)")]):
            ax = axes[row, k]
            ax.imshow(img, cmap="gray", vmin=0, vmax=hi, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if row == 0:
                ax.set_title(f"{name}  (0–{hi:.0f} counts)", fontsize=10, color=TEXT)
            if k == 0:
                ax.set_ylabel(who, fontsize=10, color=TEXT)
    fig.suptitle("Vergine_1024.h5: same colour scale in each column", fontsize=11,
                 color=TEXT2, y=0.995)  # fmt: skip
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def speed_figure(bench: Path, out: Path) -> None:
    rows = list(csv.DictReader(open(bench)))
    label = {
        ("CNN", "mps"): "CNN, Apple Silicon GPU (MPS)",
        ("CNN", "cuda (Tesla T4, Colab)"): "CNN, NVIDIA T4 (free Colab)",
        ("CNN", "cpu", "MatmulCNN"): "CNN, Apple Silicon CPU",
        ("CNN", "cpu", "SpectralCNN"): "CNN, Apple Silicon CPU (PyTorch Conv1d)",
        ("PyMca fast linear fit", "cpu"): "PyMca fast linear fit, 1 process",
        ("PyMca full fit per pixel", "cpu"): "PyMca full fit per pixel, 1 process",
    }
    items = []
    for r in rows:
        kind = "MatmulCNN" if "MatmulCNN" in r["note"] else "SpectralCNN"
        key = (r["method"], r["device"], kind) if r["device"] == "cpu" and r["method"] == "CNN" \
            else (r["method"], r["device"])  # fmt: skip
        if key in label:
            items.append((label[key], float(r["spectra_per_s"]), r["method"] == "CNN"))
    items.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=110)
    y = np.arange(len(items))
    ax.barh(y, [v for _, v, _ in items], height=0.6,
            color=[CNN_COLOR if c else PYMCA_COLOR for *_, c in items])  # fmt: skip
    ax.set_xscale("log")
    ax.set_yticks(y, [n for n, _, _ in items], fontsize=9, color=TEXT)
    for yi, (_, v, _) in zip(y, items, strict=True):
        ax.text(v * 1.15, yi, f"{v:,.0f}" if v >= 10 else f"{v:.1f}", va="center",
                fontsize=9, color=TEXT)  # fmt: skip
    ax.set_xlim(1, 3e5)
    ax.set_xlabel("Spectra per second (log scale), Vergine_1024.h5", fontsize=9, color=TEXT2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c8c8c8")
    ax.tick_params(axis="x", colors=TEXT2, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--scan", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("docs/images"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with h5py.File(a.maps, "r") as f:
        maps = f["maps"][()]
        lines = [str(s) for s in f.attrs["lines"]]
    banner(maps, lines, a.out / "banner.png")
    maps_figure(maps, lines, a.scan, a.out / "maps.png")
    speed_figure(a.bench, a.out / "speed.png")
    print(f"saved banner.png, maps.png, speed.png in {a.out}")


if __name__ == "__main__":
    main()
