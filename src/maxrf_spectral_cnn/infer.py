"""Batched, streamed inference over a whole MA-XRF cube: elemental maps.

Scan files of the Zenodo record (``Eterno*``, ``Vergine*``, ``Schiele``):

- ``data``: spectra, shape (rows, cols, 1024), float64, not chunked
- ``labels``: reference maps of the authors (deconvolution), shape (rows, cols, n_ref)
- ``x``: energy axis (same as the synthetic files); attribute ``labels``: reference names

The cube is read a block of rows at a time in a background thread while the device
computes the previous block, so reading and computing overlap. The whole cube is never in
memory; only the maps (rows x cols x 59, float32) are.

Usage:
    python -m maxrf_spectral_cnn.infer --ckpt phase3.pt --scan data/raw/Vergine_1024.h5 \
        --out results/step4/Vergine_maps.h5
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

from .model import MatmulCNN, SpectralCNN
from .scanio import Scan, open_scan
from .train import pick_device
from .weights import FORMAT, load_file


@dataclass(frozen=True)
class ScanInfo:
    path: Path
    shape: tuple[int, int, int]  # rows, cols, channels
    energy: np.ndarray
    reference_names: tuple[str, ...]


def read_scan_info(path: str | Path) -> ScanInfo:
    path = Path(path)
    with h5py.File(path, "r") as f:
        shape = f["data"].shape
        if len(shape) != 3:
            raise ValueError(f"{path}: expected data (rows, cols, channels), got {shape}")
        energy = f["x"][()] if "x" in f else np.arange(shape[2], dtype=np.float64)
        names = tuple(str(s) for s in f.attrs.get("labels", ()))
    return ScanInfo(path, shape, energy, names)


def read_reference(path: str | Path, names: list[str]) -> np.ndarray:
    """Reference maps (rows, cols, len(names)) of the authors, float32."""
    info = read_scan_info(path)
    idx = [info.reference_names.index(n) for n in names]
    with h5py.File(path, "r") as f:
        ref = f["labels"][()]  # small: rows x cols x ~33
    return ref[..., idx].astype(np.float32)


def load_model(ckpt_path: str | Path, device: torch.device | str = "cpu", matmul: bool = True):
    """Model from a release file or a training checkpoint (see ``weights``).

    Softplus is on for release files and for checkpoints from phase 3. On the CPU the
    network is computed with matrix products (``MatmulCNN``, same results, much faster
    than ``Conv1d`` on Apple Silicon) unless ``matmul=False``.
    """
    device = torch.device(device)
    ck = load_file(ckpt_path, device)
    lines = ck["output_lines"]
    if ck.get("format") == FORMAT:
        extra_relu, softplus = ck["extra_relu"], ck["softplus"]
    else:
        cfg = ck["config"]
        extra_relu, softplus = cfg["extra_relu"], ck["step"] > sum(cfg["phase_steps"][:2])
    model = SpectralCNN(n_out=len(lines), extra_relu=extra_relu)
    model.load_state_dict(ck["model"])
    model.softplus = softplus
    if matmul and device.type == "cpu":
        model = MatmulCNN(model)
    return model.to(device).eval(), list(lines), ck


def _step(ck: dict) -> int:
    return int(ck["training"]["steps"]) if "training" in ck else int(ck["step"])


def _reader(scan: Scan, rows_per_block: int, q: queue.Queue) -> None:
    try:
        for r in range(0, scan.shape[0], rows_per_block):
            q.put((r, scan.read_rows(r, min(r + rows_per_block, scan.shape[0]))))
        q.put(None)
    except BaseException as e:  # hand the error to the consumer
        q.put(e)


@torch.no_grad()
def predict_cube(
    model: torch.nn.Module,
    scan: Scan | str | Path,
    device: torch.device | str,
    batch_size: int = 8192,
    rows_per_block: int | None = None,
    rebin: np.ndarray | None = None,
    progress=None,
) -> tuple[np.ndarray, dict]:
    """Maps (rows, cols, n_out) for a whole scan, and timings.

    ``scan``: a ``scanio.Scan`` or the path of a file in the Zenodo layout. ``rebin``: a
    matrix (channels, 1024) that puts the spectra on the training axis
    (``calib.rebin_matrix``); None if they already are. ``progress(done_rows, rows)`` is
    called after each block.

    Timings: ``read_wait_s`` = time spent waiting for the reader (0 when reading is
    faster than computing), ``total_s``, ``spectra_per_s``.
    """
    device = torch.device(device)
    if not isinstance(scan, Scan):
        scan = open_scan(scan)
    rows, cols, ch = scan.shape
    if rows_per_block is None:  # about 64 MB of float64 per block
        rows_per_block = max(1, (64 << 20) // (cols * ch * 8))
    n_out = model.n_out
    maps = np.empty((rows, cols, n_out), dtype=np.float32)
    r_mat = None if rebin is None else torch.from_numpy(np.asarray(rebin, np.float32)).to(device)

    q: queue.Queue = queue.Queue(maxsize=2)
    th = threading.Thread(target=_reader, args=(scan, rows_per_block, q), daemon=True)
    t0 = time.perf_counter()
    th.start()
    wait = 0.0
    while True:
        tw = time.perf_counter()
        item = q.get()
        wait += time.perf_counter() - tw
        if item is None:
            break
        if isinstance(item, BaseException):
            raise item
        r, block = item
        x = torch.from_numpy(block.reshape(-1, ch)).to(device, non_blocking=True)
        if r_mat is not None:
            x = x @ r_mat
        out = torch.cat([model(x[a : a + batch_size]) for a in range(0, len(x), batch_size)])
        maps[r : r + block.shape[0]] = out.cpu().numpy().reshape(block.shape[0], cols, n_out)
        if progress is not None:
            progress(r + block.shape[0], rows)
    th.join()
    total = time.perf_counter() - t0
    timing = {
        "n_spectra": rows * cols,
        "total_s": total,
        "read_wait_s": wait,
        "spectra_per_s": rows * cols / total,
        "device": str(device),
        "batch_size": batch_size,
    }
    return maps, timing


def save_maps(path: str | Path, maps: np.ndarray, lines: list[str], meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("maps", data=maps, chunks=(min(64, maps.shape[0]), *maps.shape[1:]))
        f.attrs.create("lines", lines, dtype=h5py.string_dtype())
        for k, v in meta.items():
            f.attrs[k] = v


def device_name(dev: torch.device | str) -> str:
    """Readable name of the device, e.g. "cuda (Tesla T4)", for the speed table."""
    dev = torch.device(dev)
    if dev.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(dev)})"
    return dev.type


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Elemental maps of a whole scan with the CNN.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--scan", required=True)
    p.add_argument("--out", required=True, help="output HDF5 with the maps")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument(
        "--conv1d",
        action="store_true",
        help="on the CPU, use PyTorch Conv1d instead of matrix products (slower)",
    )
    a = p.parse_args(argv)

    dev = pick_device(a.device)
    model, lines, ck = load_model(a.ckpt, dev, matmul=not a.conv1d)
    info = read_scan_info(a.scan)
    print(f"{info.path.name}: {info.shape[0]} x {info.shape[1]} pixels, device {dev}, "
          f"checkpoint step {_step(ck)}, softplus {model.softplus}", flush=True)  # fmt: skip
    # Warm-up (CUDA/MPS kernels) so the timing is the steady state.
    model(torch.zeros(8, info.shape[2], device=dev))
    maps, timing = predict_cube(model, a.scan, dev, a.batch_size)
    print(f"{timing['n_spectra']} spectra in {timing['total_s']:.1f} s "
          f"({timing['spectra_per_s']:.0f} spectra/s; "
          f"waiting for disk {timing['read_wait_s']:.1f} s)")  # fmt: skip
    meta = {**timing, "scan": info.path.name, "ckpt_step": _step(ck), "device": device_name(dev)}
    save_maps(a.out, maps, lines, meta)
    # Timing also as a small text file next to the maps (kept with the other results).
    timing_path = Path(a.out).with_name(Path(a.out).stem + "_timing.json")
    timing_path.write_text(json.dumps(meta, indent=1) + "\n")
    print(f"saved {a.out} and {timing_path.name}")


if __name__ == "__main__":
    main()
