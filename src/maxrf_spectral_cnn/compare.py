"""CNN maps against the results of a deconvolution (PyMca), side by side.

Reference maps can come from:

- a PyMca batch fit saved as images: a folder of ``.tif`` / ``.edf`` files, one per peak
  family, named ``<root>_Pb_L.tif`` etc. (uncertainty images ``s(...)`` are skipped)
- a PyMca ``.csv`` of the fit images (columns ``row``, ``column``, then one per peak)
- a PyMca HDF5 result file: the 2D datasets of the ``parameters`` groups
- a scan of the Zenodo record: its ``labels`` dataset (the authors' maps)

Names are matched to ours: ``Pb_L`` / ``Pb L`` / ``Pb-L`` -> ``Pb-L``; ``Ka`` / ``Kb`` ->
``KL`` / ``KM``.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import h5py
import numpy as np

from .lines import display_name

_NAME = re.compile(r"(?:^|[_\s-])([A-Z][a-z]?)[_\s-](K|L|M|Ka|Kb|KL|KM|L1|L2|L3|M\d?)$")


def normalise(label: str) -> str | None:
    """PyMca peak label -> our column name, or None (not a peak family)."""
    if label.startswith("s(") or label.lower().startswith("sigma"):
        return None
    m = _NAME.search(label.strip())
    if not m:
        return None
    el, fam = m.groups()
    fam = {"Ka": "KL", "Kb": "KM"}.get(fam, fam)
    return f"{el}-{fam}"


def read_edf(path: Path) -> np.ndarray:
    """A single-image EDF file (ESRF data format)."""
    raw = path.read_bytes()
    end = raw.index(b"}") + 1
    while raw[end : end + 1] in (b"\n", b"\r"):
        end += 1
    head = dict(
        (k.strip(), v.strip())
        for k, _, v in (f.partition("=") for f in raw[1:end].decode("latin-1").split(";"))
        if v
    )
    types = {"FloatValue": "f4", "Float": "f4", "DoubleValue": "f8", "Double": "f8",
             "SignedInteger": "i4", "UnsignedInteger": "u4", "SignedShort": "i2",
             "UnsignedShort": "u2", "SignedLong": "i4", "UnsignedLong": "u4"}  # fmt: skip
    order = "<" if head.get("ByteOrder", "LowByteFirst") == "LowByteFirst" else ">"
    dt = np.dtype(order + types[head.get("DataType", "FloatValue")])
    d1, d2 = int(head["Dim_1"]), int(head["Dim_2"])
    size = d1 * d2 * dt.itemsize
    start = end if len(raw) - end >= size else len(raw) - size
    return np.frombuffer(raw[start : start + size], dt).reshape(d2, d1).astype(np.float32)


def read_reference_maps(path: str | Path) -> dict[str, np.ndarray]:
    """Reference maps by our line names, from any of the formats above."""
    path = Path(path)
    out: dict[str, np.ndarray] = {}
    if path.is_dir():
        import tifffile

        for f in sorted(path.iterdir()):
            name = normalise(f.stem)
            if name is None or name in out:
                continue
            if f.suffix.lower() in (".tif", ".tiff"):
                out[name] = np.asarray(tifffile.imread(f), np.float32).squeeze()
            elif f.suffix.lower() == ".edf":
                out[name] = read_edf(f)
    elif path.suffix.lower() == ".csv":
        with open(path, newline="") as f:
            sample = f.read(4096)
            f.seek(0)
            sep = ";" if sample.count(";") > sample.count(",") else ","
            rd = csv.reader(f, delimiter=sep)
            header = [h.strip().strip('"') for h in next(rd)]
            data = np.array([[float(v) for v in r] for r in rd if r], np.float64)
        ri, ci = header.index("row"), header.index("column")
        rr, cc = data[:, ri].astype(int), data[:, ci].astype(int)
        shape = (rr.max() + 1, cc.max() + 1)
        for j, h in enumerate(header):
            name = normalise(h)
            if name is None or j in (ri, ci):
                continue
            m = np.zeros(shape, np.float32)
            m[rr, cc] = data[:, j]
            out[name] = m
    else:
        with h5py.File(path, "r") as f:
            if "labels" in f and "labels" in f.attrs:  # Zenodo scan: the authors' maps
                names = [str(s) for s in f.attrs["labels"]]
                ref = f["labels"][()]
                for j, n in enumerate(names):
                    out[n] = ref[..., j].astype(np.float32)
            else:

                def visit(name: str, obj) -> None:
                    parent = name.rsplit("/", 2)
                    if (isinstance(obj, h5py.Dataset) and obj.ndim == 2 and len(parent) >= 2
                            and parent[-2] == "parameters"):  # fmt: skip
                        n = normalise(parent[-1])
                        if n is not None and n not in out:
                            out[n] = obj[()].astype(np.float32)

                f.visititems(visit)
    if not out:
        raise ValueError(f"{path}: no reference maps found (PyMca images, CSV or HDF5)")
    return out


def compare(maps: np.ndarray, lines: list[str], ref: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for name in lines:
        if name not in ref:
            continue
        b = ref[name]
        if b.shape != maps.shape[:2]:
            if b.T.shape == maps.shape[:2]:
                b = b.T
            else:
                raise ValueError(f"{name}: reference map {b.shape}, CNN maps {maps.shape[:2]}")
        a = maps[..., lines.index(name)].ravel()
        b = b.ravel()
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
    return rows


def write_comparison(out: Path, maps: np.ndarray, lines: list[str], ref: dict[str, np.ndarray],
                     show: list[str]) -> list[dict]:  # fmt: skip
    """compare.csv, maps side by side (same scale) and per-pixel scatter plots."""
    from .outputs import FOOTER, SCALE_PERCENTILE, _plt

    rows = compare(maps, lines, ref)
    if not rows:
        raise ValueError("no line in common with the reference maps")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    common = [r["line"] for r in rows]
    show = [n for n in show if n in common] or common[:8]
    plt = _plt()
    h, w_ = maps.shape[:2]
    for name in show:
        a = maps[..., lines.index(name)]
        b = ref[name] if ref[name].shape == a.shape else ref[name].T
        vmax = max(np.percentile(a, SCALE_PERCENTILE), np.percentile(b, SCALE_PERCENTILE), 1)
        ratios = [1, 1, min(h / w_, 1.5)]  # the scatter plot is square
        fig, axes = plt.subplots(1, 3, figsize=(12, 12 * h / w_ / sum(ratios) + 1.0),
                                 gridspec_kw={"width_ratios": ratios})  # fmt: skip
        for ax, m, t in ((axes[0], a, "CNN"), (axes[1], b, "reference (PyMca)")):
            ax.imshow(m, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_title(f"{display_name(name)}: {t}", fontsize=9, loc="left")
            ax.set_axis_off()
        hi = max(np.percentile(b, 99.9), np.percentile(a, 99.9), 1)
        axes[2].hexbin(b.ravel(), a.ravel(), gridsize=60, extent=(0, hi, 0, hi), bins="log",
                       cmap="viridis", mincnt=1)  # fmt: skip
        axes[2].plot([0, hi], [0, hi], "k-", lw=0.6)
        axes[2].set_xlabel("reference (counts)", fontsize=8)
        axes[2].set_ylabel("CNN (counts)", fontsize=8)
        axes[2].set_aspect("equal")
        axes[2].tick_params(labelsize=7)
        r = next(r for r in rows if r["line"] == name)
        axes[2].set_title(f"r = {r['pearson']:.3f}, sum ratio {r['sum_ratio']:.2f}", fontsize=8)
        fig.text(0.01, 0.01, f"same grey scale: 0 to {vmax:.0f} counts · {FOOTER}", fontsize=6,
                 color="0.4")  # fmt: skip
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(out / f"{name.replace('/', '_')}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    return rows
