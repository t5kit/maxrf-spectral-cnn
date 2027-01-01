"""Small sample scan for the Colab demo: a Zenodo scan summed over k x k pixels.

Keeps the file layout of the Zenodo scans (``data``, ``x``, ``labels`` with the line names
in the attributes), so ``maxrf-maps SAMPLE --compare SAMPLE`` compares with the authors'
reference maps. Summing k x k pixels multiplies the counts by k^2 (the Vergine scan: about
1,200 counts per spectrum, about 19,000 after 4 x 4).

Usage:
    uv run python scripts/make_sample.py data/raw/Vergine_1024.h5 \
        results/sample/vergine_sample_4x4.h5 --k 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--k", type=int, default=4, help="pixels summed per side")
    a = p.parse_args()
    k = a.k
    with h5py.File(a.src, "r") as f:
        r, c, n = f["data"].shape
        rows, cols = r // k, c // k
        data = np.zeros((rows, cols, n), np.float32)
        for i in range(rows):  # one row of blocks at a time: never the whole cube
            blk = f["data"][i * k : (i + 1) * k, : cols * k]
            data[i] = blk.reshape(k, cols, k, n).sum((0, 2))
        lab = f["labels"][: rows * k, : cols * k]
        lab = lab.reshape(rows, k, cols, k, -1).sum((1, 3)).astype(np.float32)
        x, names = f["x"][()], f.attrs["labels"]
    a.dst.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(a.dst, "w") as g:
        g.create_dataset("data", data=data, compression="gzip", compression_opts=9,
                         shuffle=True, chunks=(1, cols, n))  # fmt: skip
        g.create_dataset("labels", data=lab, compression="gzip", shuffle=True)
        g.create_dataset("x", data=x)
        g.attrs["labels"] = names
        g.attrs["source"] = (
            f"{a.src.name} of Zenodo record 12583799 (Z. Preisler, R. Andolina, A. Busacca, "
            f"C. Caliri, C. Miliani, F. P. Romano; CC BY 4.0), summed over {k} x {k} pixels; "
            "'labels' are the authors' reference maps summed the same way"
        )
    print(f"{a.dst}: {rows} x {cols} pixels, {data.sum(2).mean():.0f} counts per spectrum, "
          f"{a.dst.stat().st_size / 1e6:.1f} MB")  # fmt: skip


if __name__ == "__main__":
    main()
