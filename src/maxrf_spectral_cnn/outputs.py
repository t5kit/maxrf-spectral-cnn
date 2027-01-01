"""Files written by the ``maxrf-maps`` command.

Numbers (every output line):
- ``maps.npy``: all maps, (rows, cols, lines), float32; names in ``lines.txt``
- ``tiff/<line>.tif``: one 32-bit float TIFF per line (ImageJ / Fiji, PyMca, QGIS)
- ``summary.csv``: one row per line (tier, mean, percentiles, share of pixels > 1 count)

Pictures:
- ``png/<line>.png``: lines of the "reliable" tier that are present in the scan
- ``png_check/<line>.png``: lines of the "check" tier, marked in the title
- ``overview.png``: the reliable maps side by side; ``rgb.png``: three lines as R, G, B

Values are net counts of each line (peak areas), not concentrations.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .lines import display_name, tier

#: A map is drawn when its 99th percentile reaches this many counts.
PRESENT_P99 = 2.0
#: Top of the colour scale: this percentile of the map (the brightest pixels saturate).
SCALE_PERCENTILE = 99.5
FOOTER = "maxrf-spectral-cnn (unofficial) · net counts, not concentrations"


def file_name(line: str) -> str:
    return line.replace("/", "_")


def line_stats(m: np.ndarray) -> dict:
    flat = m.ravel()
    p50, p99, p995 = np.percentile(flat, [50, 99, SCALE_PERCENTILE])
    return {
        "mean": float(flat.mean()),
        "median": float(p50),
        "p99": float(p99),
        "p99_5": float(p995),
        "max": float(flat.max()),
        "frac_gt_1": float((flat > 1).mean()),
    }


def write_numbers(out: Path, maps: np.ndarray, lines: list[str]) -> list[dict]:
    import tifffile

    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "maps.npy", maps)
    (out / "lines.txt").write_text("\n".join(lines) + "\n")
    (out / "tiff").mkdir(exist_ok=True)
    rows = []
    for j, name in enumerate(lines):
        m = np.ascontiguousarray(maps[..., j])
        tifffile.imwrite(out / "tiff" / f"{file_name(name)}.tif", m, imagej=True,
                         metadata={"Label": f"{name} net counts"})  # fmt: skip
        st = line_stats(m)
        rows.append({"line": name, "tier": tier(name), "present": st["p99"] >= PRESENT_P99, **st})
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    return rows


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def draw_map(path: Path, m: np.ndarray, title: str, cmap: str = "gray") -> None:
    """One map with a colour bar in counts; at least one screen pixel per map pixel."""
    plt = _plt()
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    rows, cols = m.shape
    vmax = max(float(np.percentile(m, SCALE_PERCENTILE)), 1.0)
    img_w = 6.0
    img_h = float(np.clip(img_w * rows / cols, 1.5, 12.0))
    dpi = max(110, int(np.ceil(cols / img_w)))
    fig, ax = plt.subplots(figsize=(img_w + 1.2, img_h + 0.7), dpi=dpi)
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_axis_off()
    ax.set_title(title, fontsize=11, loc="left")
    cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.1)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(f"net counts (0 to {SCALE_PERCENTILE}th percentile)", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    ax.text(0, -0.02, FOOTER, transform=ax.transAxes, fontsize=6, color="0.4", va="top")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def draw_overview(path: Path, maps: np.ndarray, lines: list[str], show: list[str],
                  cmap: str = "gray") -> None:  # fmt: skip
    if not show:
        return
    plt = _plt()
    rows, cols = maps.shape[:2]
    ncol = min(4, len(show))
    nrow = -(-len(show) // ncol)
    w = 3.6
    h = w * rows / cols
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * w, nrow * (h + 0.35) + 0.3),
                             squeeze=False)  # fmt: skip
    for ax, name in zip(axes.ravel(), show, strict=False):
        m = maps[..., lines.index(name)]
        vmax = max(float(np.percentile(m, SCALE_PERCENTILE)), 1.0)
        ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(f"{display_name(name)}  (0-{vmax:.0f} counts)", fontsize=8, loc="left")
        ax.set_axis_off()
    for ax in axes.ravel()[len(show) :]:
        ax.set_axis_off()
    fig.text(0.01, 0.005, FOOTER, fontsize=6, color="0.4")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def rgb_image(maps: np.ndarray, lines: list[str], three: list[str]) -> np.ndarray:
    """R, G, B = three lines, each scaled 0 to its 99.5th percentile."""
    rgb = np.zeros((*maps.shape[:2], 3), np.float32)
    for k, name in enumerate(three):
        m = maps[..., lines.index(name)]
        rgb[..., k] = np.clip(m / max(float(np.percentile(m, SCALE_PERCENTILE)), 1.0), 0, 1)
    return rgb


def draw_rgb(path: Path, maps: np.ndarray, lines: list[str], three: list[str]) -> None:
    plt = _plt()
    rows, cols = maps.shape[:2]
    w = 7.0
    fig = plt.figure(figsize=(w, w * rows / cols + 0.7), dpi=max(110, int(np.ceil(cols / w))))
    ax = fig.add_axes((0.01, 0.07, 0.98, 0.86))
    ax.imshow(rgb_image(maps, lines, three), interpolation="nearest")
    ax.set_axis_off()
    colours = ("#ff4040", "#40d040", "#4080ff")
    x = 0.01
    for name, c in zip(three, colours, strict=True):
        fig.text(x, 0.955, f"■ {display_name(name)}", color=c, fontsize=10, weight="bold")
        x += 0.03 + 0.018 * len(display_name(name))
    fig.text(0.01, 0.015, FOOTER, fontsize=6, color="0.4")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def write_pictures(
    out: Path,
    maps: np.ndarray,
    lines: list[str],
    stats: list[dict],
    cmap: str = "gray",
    only: list[str] | None = None,
    rgb: list[str] | None = None,
) -> dict[str, list[str]]:
    """PNGs; returns the lines drawn per folder. ``only``: draw these lines, any tier."""
    present = {s["line"] for s in stats if s["present"]}
    drawn: dict[str, list[str]] = {"png": [], "png_check": []}
    if only:
        sel = [(n, "png") for n in only]
    else:
        sel = [(n, "png" if tier(n) == "reliable" else "png_check") for n in lines
               if tier(n) in ("reliable", "check") and n in present]  # fmt: skip
    for name, folder in sel:
        (out / folder).mkdir(parents=True, exist_ok=True)
        title = display_name(name)
        if tier(name) == "check":
            title += "  [check: weak values tend to be low]"
        elif tier(name) == "unverified":
            title += "  [not validated]"
        draw_map(out / folder / f"{file_name(name)}.png", maps[..., lines.index(name)], title,
                 cmap)  # fmt: skip
        drawn[folder].append(name)
    draw_overview(out / "overview.png", maps, lines, drawn["png"], cmap)
    if rgb is None:  # the three strongest reliable lines present
        by_mean = sorted((s for s in stats if s["line"] in drawn["png"]), key=lambda s: -s["mean"])
        rgb = [s["line"] for s in by_mean[:3]]
    if len(rgb) == 3:
        draw_rgb(out / "rgb.png", maps, lines, rgb)
        drawn["rgb"] = rgb
    return drawn
