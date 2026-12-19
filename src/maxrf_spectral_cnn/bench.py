"""Speed of the elemental maps: CNN on CPU / MPS / CUDA against PyMca (step 6).

For each device the CNN runs over the whole scan with the streamed inference of
``infer.py`` (reading the HDF5 file included), after a warm-up. ``model_only`` is the
speed on spectra already in memory, to separate computing from reading.

PyMca (optional, ``--pymca-rows/--pymca-cols``): on a crop of the same scan,
- fast linear fit (the batch fit used for MA-XRF maps, configuration refined once on the
  crop's sum spectrum; the refinement is not timed)
- full non-linear fit, one pixel at a time (the classical per-pixel deconvolution), timed
  on ``--pymca-full-pixels`` pixels

Rows from other machines (e.g. a Colab GPU) can be added with ``--add`` and the
``*_timing.json`` written by ``infer.py``.

The table (``bench.csv``) gives spectra per second and the time for the whole scan and
for one million spectra.

Usage:
    python -m maxrf_spectral_cnn.bench --ckpt results/step3/phase3.pt \
        --scan data/raw/Vergine_1024.h5 --devices cpu mps \
        --pymca-rows 110 210 --pymca-cols 200 300 --out results/step6
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from .infer import device_name, load_model, predict_cube, read_scan_info


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def model_only(model, dev: torch.device, n_channels: int, batch_size: int,
               n: int = 65536) -> float:  # fmt: skip
    """Spectra per second of the network alone (input already on the device)."""
    x = torch.rand(n, n_channels, device=dev) * 10
    model(x[:batch_size])
    _sync(dev)
    t0 = time.perf_counter()
    for a in range(0, n, batch_size):
        model(x[a : a + batch_size])
    _sync(dev)
    return n / (time.perf_counter() - t0)


def bench_cnn(ckpt: str, scan: str, device: str, batch_size: int) -> dict:
    """``device``: cpu, mps, cuda, or cpu-conv1d (CPU with PyTorch Conv1d, not MatmulCNN)."""
    conv1d = device == "cpu-conv1d"
    dev = torch.device("cpu" if conv1d else device)
    model, _, _ = load_model(ckpt, dev, matmul=not conv1d)
    info = read_scan_info(scan)
    model(torch.zeros(8, info.shape[2], device=dev))  # warm-up
    _, timing = predict_cube(model, scan, dev, batch_size)
    return {
        "method": "CNN",
        "device": device_name(dev),
        "spectra_per_s": timing["spectra_per_s"],
        "model_only_spectra_per_s": model_only(model, dev, info.shape[2], batch_size),
        "read_wait_s": timing["read_wait_s"],
        "n_spectra": timing["n_spectra"],
        "note": f"whole scan, batch {batch_size}, threads {torch.get_num_threads()}, "
        f"{type(model).__name__}",
    }


def bench_pymca(scan: str, rows: tuple[int, int], cols: tuple[int, int],
                full_pixels: int) -> list[dict]:  # fmt: skip
    from .pymca import fast_fit, make_config, refine_on_sum, time_full_fit

    info = read_scan_info(scan)
    with h5py.File(scan, "r") as f:
        cube = f["data"][rows[0] : rows[1], cols[0] : cols[1]].astype(np.float64)
    n = cube.shape[0] * cube.shape[1]
    cfg = make_config(info.energy, list(info.reference_names), 1.0, 28.0, 28.0)
    cfg, _ = refine_on_sum(cfg, cube.sum((0, 1)))
    _, dt = fast_fit(cfg, cube)
    sample = cube.reshape(-1, cube.shape[-1])
    sample = sample[np.random.default_rng(0).choice(n, min(full_pixels, n), replace=False)]
    per = time_full_fit(cfg, sample)
    crop = f"crop {rows[0]}:{rows[1]} x {cols[0]}:{cols[1]}"
    return [
        {"method": "PyMca fast linear fit", "device": "cpu", "spectra_per_s": n / dt,
         "n_spectra": n, "note": f"{crop}, 1 process"},
        {"method": "PyMca full fit per pixel", "device": "cpu", "spectra_per_s": 1 / per,
         "n_spectra": len(sample), "note": f"{crop}, {len(sample)} pixels, 1 process"},
    ]  # fmt: skip


def row_from_timing_json(path: Path) -> dict:
    t = json.loads(Path(path).read_text())
    return {"method": "CNN", "device": t.get("device", "?"),
            "spectra_per_s": t["spectra_per_s"], "read_wait_s": t.get("read_wait_s"),
            "n_spectra": t["n_spectra"], "note": f"from {Path(path).name}"}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--scan", required=True)
    p.add_argument(
        "--devices",
        nargs="+",
        default=["cpu"],
        help="cpu, mps, cuda; cpu-conv1d = CPU with PyTorch Conv1d",
    )
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--pymca-rows", type=int, nargs=2)
    p.add_argument("--pymca-cols", type=int, nargs=2)
    p.add_argument("--pymca-full-pixels", type=int, default=50)
    p.add_argument("--add", nargs="*", default=[], help="timing JSON files from infer.py")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)

    info = read_scan_info(a.scan)
    n_scan = info.shape[0] * info.shape[1]
    rows = []
    for d in a.devices:
        print(f"CNN on {d} ...", flush=True)
        rows.append(bench_cnn(a.ckpt, a.scan, d, a.batch_size))
    rows += [row_from_timing_json(Path(j)) for j in a.add]
    if a.pymca_rows and a.pymca_cols:
        print("PyMca ...", flush=True)
        rows += bench_pymca(a.scan, tuple(a.pymca_rows), tuple(a.pymca_cols),
                            a.pymca_full_pixels)  # fmt: skip
    for r in rows:
        r["scan_s"] = n_scan / r["spectra_per_s"]
        r["per_million_s"] = 1e6 / r["spectra_per_s"]

    a.out.mkdir(parents=True, exist_ok=True)
    fields = ["method", "device", "spectra_per_s", "model_only_spectra_per_s", "scan_s",
              "per_million_s", "read_wait_s", "n_spectra", "note"]  # fmt: skip
    with open(a.out / "bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (a.out / "machine.json").write_text(json.dumps({
        "platform": platform.platform(), "processor": platform.processor(),
        "torch": torch.__version__, "scan": info.path.name, "scan_spectra": n_scan,
    }, indent=1) + "\n")  # fmt: skip

    def fmt_t(s: float) -> str:
        return f"{s:.0f} s" if s < 120 else f"{s / 60:.0f} min" if s < 7200 else f"{s / 3600:.1f} h"

    print(f"\n{info.path.name}: {n_scan} spectra")
    print(f"{'method':26} {'device':22} {'spectra/s':>10} {'scan':>8} {'1 M spectra':>11}")
    for r in rows:
        print(f"{r['method']:26} {r['device']:22} {r['spectra_per_s']:10.0f} "
              f"{fmt_t(r['scan_s']):>8} {fmt_t(r['per_million_s']):>11}")  # fmt: skip
    print(f"saved {a.out / 'bench.csv'}")


if __name__ == "__main__":
    main()
