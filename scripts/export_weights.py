"""Release files of the trained weights (no optimizer, no paths, float16 FC 1).

Checks that the float16 file gives the same maps as the checkpoint on a crop of a scan,
and prints the SHA-256 to put in ``weights.RELEASES``.

Usage:
    uv run python scripts/export_weights.py --ckpt results/step3/phase3.pt --name base \
        --out results/release/maxrf-cnn-base-v1.pt --scan data/raw/Vergine_1024.h5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from maxrf_spectral_cnn.infer import load_model
from maxrf_spectral_cnn.scanio import open_scan
from maxrf_spectral_cnn.weights import export, sha256


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scan", type=Path, help="scan to compare the two files on (a crop)")
    p.add_argument("--full", action="store_true", help="keep FC 1 in float32")
    a = p.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(export(ck, a.name, half=not a.full), a.out)
    print(f"{a.out}: {a.out.stat().st_size / 1e6:.1f} MB, sha256 {sha256(a.out)}")
    if a.scan:
        scan = open_scan(a.scan)
        r0 = scan.shape[0] // 2
        x = torch.from_numpy(scan.read_rows(r0, r0 + 40).reshape(-1, scan.shape[2]))
        m32, lines, _ = load_model(a.ckpt, "cpu")
        m16, _, _ = load_model(a.out, "cpu")
        y32, y16 = m32(x).numpy(), m16(x).numpy()
        d = np.abs(y16 - y32)
        rel = d.sum(0) / np.maximum(np.abs(y32).sum(0), 1e-9)
        worst = np.argsort(-rel)[:5]
        print(f"{len(x)} spectra: max abs diff {d.max():.3g} counts; "
              f"largest relative diff of the line sums: "
              + ", ".join(f"{lines[i]} {rel[i]:.2e}" for i in worst))  # fmt: skip


if __name__ == "__main__":
    main()
