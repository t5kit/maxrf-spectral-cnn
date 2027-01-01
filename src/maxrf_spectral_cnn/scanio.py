"""Readers for MA-XRF scans: a cube of spectra (rows, cols, channels) read a block of rows
at a time, and its energy axis.

Supported now:

- HDF5 (``.h5``, ``.hdf5``, ``.nxs``): one 3D dataset. Default: ``data`` (the Zenodo
  files), or the only 3D dataset of the file. The channel axis is the last one by default
  (``channel_axis=0`` for (channels, rows, cols)). Energy axis: a 1D dataset (``x`` in the
  Zenodo files; keV, or eV if its values go above 100), or a calibration.
- NumPy (``.npy``): a 3D array, read through a memory map.

A calibration ``(a, b, c)`` in keV (PyMca convention: E = a + b * ch + c * ch**2) can be
given for any file and replaces the axis stored in the file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from .calib import energy_from_calibration


class ScanError(ValueError):
    """The file cannot be read as a scan; the message says what to change."""


@dataclass
class Scan:
    path: Path
    shape: tuple[int, int, int]  # rows, cols, channels
    energy: np.ndarray | None  # keV per channel, None if the file has no axis
    energy_source: str  # where the axis comes from, for the report
    _reader: object = field(repr=False, default=None)

    @property
    def n_pixels(self) -> int:
        return self.shape[0] * self.shape[1]

    def read_rows(self, start: int, stop: int) -> np.ndarray:
        """Spectra of rows start:stop, float32, shape (stop - start, cols, channels)."""
        x = self._reader(start, stop)  # type: ignore[misc]
        return x if x.flags.writeable else x.copy()  # torch warns on read-only arrays


def open_scan(
    path: str | Path,
    dataset: str | None = None,
    channel_axis: int = -1,
    energy_dataset: str | None = None,
    calibration: tuple[float, ...] | None = None,
) -> Scan:
    path = Path(path)
    if not path.exists():
        raise ScanError(f"{path}: file not found")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        scan = _open_npy(path, channel_axis)
    elif suffix in (".h5", ".hdf5", ".hdf", ".nxs", ".nx5") or h5py.is_hdf5(path):
        scan = _open_hdf5(path, dataset, channel_axis, energy_dataset)
    else:
        raise ScanError(
            f"{path.name}: format not supported yet (supported: HDF5, .npy). "
            "Export the scan from your software as HDF5 or as a NumPy array."
        )
    if calibration is not None:
        a, b, *c = calibration
        scan.energy = energy_from_calibration(scan.shape[2], a, b, c[0] if c else 0.0)
        scan.energy_source = f"calibration a={a} b={b} c={c[0] if c else 0.0} keV"
    return scan


def _axis_order(ndim_shape: tuple[int, ...], channel_axis: int) -> tuple[int, int, int]:
    if channel_axis in (-1, 2):
        return ndim_shape[0], ndim_shape[1], ndim_shape[2]
    if channel_axis == 0:
        return ndim_shape[1], ndim_shape[2], ndim_shape[0]
    raise ScanError("channel axis must be 0 (channels first) or -1 (channels last)")


def _open_npy(path: Path, channel_axis: int) -> Scan:
    arr = np.load(path, mmap_mode="r")
    if arr.ndim != 3:
        raise ScanError(f"{path.name}: expected a 3D array (rows, cols, channels), got {arr.shape}")
    shape = _axis_order(arr.shape, channel_axis)

    def read(a: int, b: int) -> np.ndarray:
        block = arr[a:b] if channel_axis != 0 else np.moveaxis(arr[:, a:b], 0, -1)
        return np.ascontiguousarray(block, dtype=np.float32)

    return Scan(path, shape, None, "none", read)


def _find_3d(f: h5py.File) -> list[str]:
    found: list[str] = []
    f.visititems(
        lambda n, o: found.append(n) if isinstance(o, h5py.Dataset) and o.ndim == 3 else None
    )
    return found


def _open_hdf5(path: Path, dataset: str | None, channel_axis: int, energy_ds: str | None) -> Scan:
    with h5py.File(path, "r") as f:
        if dataset is None:
            if "data" in f and isinstance(f["data"], h5py.Dataset) and f["data"].ndim == 3:
                dataset = "data"
            else:
                cands = _find_3d(f)
                if len(cands) != 1:
                    raise ScanError(
                        f"{path.name}: cannot tell which dataset holds the spectra "
                        f"(3D datasets: {cands or 'none'}). Give it with --dataset."
                    )
                dataset = cands[0]
        if dataset not in f:
            raise ScanError(f"{path.name}: no dataset {dataset!r}")
        ds = f[dataset]
        if ds.ndim != 3:
            raise ScanError(f"{path.name}:{dataset} is {ds.shape}, expected 3D (rows, cols, ch)")
        shape = _axis_order(ds.shape, channel_axis)
        energy, source = None, "none"
        name = energy_ds or ("x" if "x" in f else None)
        if name is not None:
            if name not in f:
                raise ScanError(f"{path.name}: no energy dataset {name!r}")
            e = np.asarray(f[name][()], dtype=np.float64).ravel()
            if len(e) != shape[2]:
                if energy_ds is not None:
                    raise ScanError(
                        f"{path.name}: energy axis {name!r} has {len(e)} values, "
                        f"the spectra {shape[2]} channels"
                    )
            else:
                if e.max() > 100:  # eV
                    e = e / 1000
                energy, source = e, f"dataset {name!r}"

    def read(a: int, b: int) -> np.ndarray:
        with h5py.File(path, "r") as f:
            d = f[dataset]
            block = d[a:b] if channel_axis != 0 else np.moveaxis(d[:, a:b], 0, -1)
        return np.ascontiguousarray(block, dtype=np.float32)

    return Scan(path, shape, energy, source, read)


@dataclass(frozen=True)
class Sample:
    """Statistics of a sample of rows, for the checks before inference."""

    sum_spectrum: np.ndarray  # raw channels, summed over the sampled pixels
    n_pixels: int
    totals: np.ndarray  # total counts of each sampled pixel
    min_value: float
    non_integer_frac: float  # share of values that are not whole numbers


def sample_rows(scan: Scan, max_rows: int = 64) -> Sample:
    """Up to ``max_rows`` evenly spaced rows of the scan."""
    rows = scan.shape[0]
    idx = np.unique(np.linspace(0, rows - 1, min(rows, max_rows)).round().astype(int))
    total = np.zeros(scan.shape[2])
    totals, mins, nonint, n_val = [], [], 0, 0
    for r in idx:
        block = scan.read_rows(int(r), int(r) + 1).reshape(-1, scan.shape[2])
        total += block.sum(0, dtype=np.float64)
        totals.append(block.sum(1, dtype=np.float64))
        mins.append(float(block.min()))
        nonint += int(np.count_nonzero(np.abs(block - np.round(block)) > 1e-3))
        n_val += block.size
    tt = np.concatenate(totals)
    return Sample(total, len(tt), tt, min(mins), nonint / max(n_val, 1))
