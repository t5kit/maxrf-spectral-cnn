"""Readers for MA-XRF scans: a cube of spectra (rows, cols, channels) read a block of rows
at a time, and its energy axis.

Supported now:

- HDF5 (``.h5``, ``.hdf5``, ``.nxs``): one 3D dataset. Default: ``data`` (the Zenodo
  files), or the only 3D dataset of the file. The channel axis is the last one by default
  (``channel_axis=0`` for (channels, rows, cols)). Energy axis: a 1D dataset (``x`` in the
  Zenodo files; keV, or eV if its values go above 100), or a calibration.
- NumPy (``.npy``): a 3D array, read through a memory map.
- Lispix RPL/RAW (``.rpl`` text header + ``.raw`` binary, e.g. exported by Bruker
  software): read through a memory map; ``record-by vector`` (spectrum by spectrum) or
  ``image`` (channel by channel). Energy axis from ``depth-origin`` / ``depth-scale``, or
  ``ev-per-chan`` (offset 0 assumed: give ``--calib`` if the checks stop).
- EDF (ESRF data format, PyMca): a folder of EDF files with one row of the map each
  (pixels x channels), one file with one such image per row, or one 3D image. Channels
  along ``Dim_1`` by default (``channel_axis=0`` for channels along ``Dim_2``). Energy axis
  from the PyMca keys ``MCA a`` / ``MCA b`` / ``MCA c`` if present.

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
    elif path.is_dir() or suffix == ".edf":
        scan = _open_edf(path, channel_axis)
    elif suffix in (".rpl", ".raw"):
        scan = _open_rpl(path)
    elif suffix in (".h5", ".hdf5", ".hdf", ".nxs", ".nx5") or h5py.is_hdf5(path):
        scan = _open_hdf5(path, dataset, channel_axis, energy_dataset)
    else:
        raise ScanError(
            f"{path.name}: format not supported (supported: HDF5, .npy, Lispix .rpl/.raw, "
            "EDF). Export the scan from your software in one of these formats."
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


# Lispix RPL/RAW -------------------------------------------------------------------------

_RPL_TYPES = {("signed", 1): "i1", ("signed", 2): "i2", ("signed", 4): "i4",
              ("signed", 8): "i8", ("unsigned", 1): "u1", ("unsigned", 2): "u2",
              ("unsigned", 4): "u4", ("unsigned", 8): "u8", ("float", 4): "f4",
              ("float", 8): "f8"}  # fmt: skip


def read_rpl_header(path: Path) -> dict[str, str]:
    """Keys of a Lispix .rpl file (lower case), one ``key value`` pair per line."""
    head = {}
    for line in path.read_text(encoding="latin-1").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and not parts[0].startswith(("(", ";")):
            head[parts[0].lower()] = parts[1].strip()
    return head


def _sibling(path: Path, suffix: str) -> Path | None:
    for cand in (path.with_suffix(suffix), path.with_suffix(suffix.upper())):
        if cand.exists():
            return cand
    return None


def _open_rpl(path: Path) -> Scan:
    rpl = path if path.suffix.lower() == ".rpl" else _sibling(path, ".rpl")
    if rpl is None:
        raise ScanError(f"{path.name}: the .rpl header next to the .raw file is missing")
    raw = _sibling(rpl, ".raw")
    if raw is None:
        raise ScanError(f"{rpl.name}: the .raw data file next to it is missing")
    h = read_rpl_header(rpl)
    try:
        w, hgt, depth = int(h["width"]), int(h["height"]), int(h["depth"])
        offset, length = int(h.get("offset", 0)), int(h["data-length"])
        kind = h.get("data-type", "unsigned").lower()
        dt = np.dtype(_RPL_TYPES[(kind, length)])
    except (KeyError, ValueError) as e:
        raise ScanError(f"{rpl.name}: header incomplete or not understood ({e})") from e
    if h.get("byte-order", "").lower() == "big-endian":
        dt = dt.newbyteorder(">")
    record = h.get("record-by", "vector").lower()
    if record == "dont-care":
        record = "vector" if depth > 1 else "image"
    need = offset + w * hgt * depth * dt.itemsize
    if raw.stat().st_size < need:
        raise ScanError(f"{raw.name}: {raw.stat().st_size} bytes, the header needs {need}")
    if record == "vector":
        arr = np.memmap(raw, dt, "r", offset, (hgt, w, depth))
    elif record == "image":
        arr = np.memmap(raw, dt, "r", offset, (depth, hgt, w))
    else:
        raise ScanError(f"{rpl.name}: record-by {record!r} not understood")

    def read(a: int, b: int) -> np.ndarray:
        block = arr[a:b] if record == "vector" else np.moveaxis(arr[:, a:b], 0, -1)
        return np.ascontiguousarray(block, dtype=np.float32)

    energy, source = None, "none"
    ch = np.arange(depth, dtype=np.float64)
    units = h.get("depth-units", "").lower()
    if "depth-scale" in h and units in ("ev", "kev"):
        k = 1000.0 if units == "ev" else 1.0
        origin = float(h.get("depth-origin", 0))
        energy = (origin + float(h["depth-scale"]) * ch) / k
        source = f"rpl depth-origin {origin} depth-scale {h['depth-scale']} {units}"
    elif "ev-per-chan" in h:
        energy = float(h["ev-per-chan"]) * ch / 1000
        source = f"rpl ev-per-chan {h['ev-per-chan']} (offset 0 assumed)"
    return Scan(rpl, (hgt, w, depth), energy, source, read)


# EDF --------------------------------------------------------------------------------------

_EDF_TYPES = {"floatvalue": "f4", "float": "f4", "doublevalue": "f8", "double": "f8",
              "signedinteger": "i4", "unsignedinteger": "u4", "signedshort": "i2",
              "unsignedshort": "u2", "signedlong": "i4", "unsignedlong": "u4",
              "signedbyte": "i1", "unsignedbyte": "u1", "signed64": "i8",
              "unsigned64": "u8"}  # fmt: skip


@dataclass(frozen=True)
class _EdfBlock:
    path: Path
    offset: int  # bytes
    shape: tuple[int, ...]  # numpy order: (Dim_3,) Dim_2, Dim_1
    dtype: np.dtype
    head: dict


def edf_blocks(path: Path) -> list[_EdfBlock]:
    """Header of every image of an EDF file (an EDF file may hold several)."""
    blocks = []
    size = path.stat().st_size
    with open(path, "rb") as f:
        pos = 0
        while pos < size:
            f.seek(pos)
            chunk = f.read(65536)
            start = chunk.find(b"{")
            if start < 0:
                break
            end = chunk.find(b"}", start)
            if end < 0:
                raise ScanError(f"{path.name}: EDF header not closed")
            data_at = end + 1
            while chunk[data_at : data_at + 1] in (b"\n", b"\r"):
                data_at += 1
            head = {}
            for item in chunk[start + 1 : end].decode("latin-1").split(";"):
                k, _, v = item.partition("=")
                if v.strip():
                    head[k.strip()] = v.strip()
            try:
                dims = [int(head[f"Dim_{i}"]) for i in (1, 2, 3) if f"Dim_{i}" in head]
                kind = _EDF_TYPES[head.get("DataType", "FloatValue").lower()]
            except (KeyError, ValueError) as e:
                raise ScanError(f"{path.name}: EDF header not understood ({e})") from e
            order = ">" if head.get("ByteOrder", "LowByteFirst") == "HighByteFirst" else "<"
            dt = np.dtype(order + kind)
            n_bytes = int(head.get("Size", int(np.prod(dims)) * dt.itemsize))
            blocks.append(_EdfBlock(path, pos + data_at, tuple(dims[::-1]), dt, head))
            pos += data_at + n_bytes
    if not blocks:
        raise ScanError(f"{path.name}: not an EDF file")
    return blocks


def _natural_key(p: Path) -> list:
    import re

    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def _open_edf(path: Path, channel_axis: int) -> Scan:
    if path.is_dir():
        files = sorted((f for f in path.iterdir() if f.suffix.lower() == ".edf"), key=_natural_key)
        if not files:
            raise ScanError(f"{path}: no .edf files in this folder")
        blocks = [b for f in files for b in edf_blocks(f)]
    else:
        blocks = edf_blocks(path)
    first = blocks[0]
    if len(blocks) == 1 and len(first.shape) == 3:  # one 3D image: (rows, cols, channels)
        rows, cols, ch = first.shape

        def block_rows(a: int, b: int) -> np.ndarray:
            m = np.memmap(first.path, first.dtype, "r", first.offset, first.shape)
            return m[a:b]

    elif all(len(b.shape) == 2 and b.shape == first.shape for b in blocks):
        if len(blocks) == 1:
            raise ScanError(
                f"{path.name}: one 2D image only. For a scan saved as one EDF file per row, "
                "give the folder that holds the files."
            )
        rows = len(blocks)
        cols, ch = first.shape if channel_axis != 0 else first.shape[::-1]

        def block_rows(a: int, b: int) -> np.ndarray:
            out = []
            for blk in blocks[a:b]:
                m = np.memmap(blk.path, blk.dtype, "r", blk.offset, blk.shape)
                out.append(m if channel_axis != 0 else m.T)
            return np.stack(out)

    else:
        shapes = sorted({b.shape for b in blocks})
        raise ScanError(f"{path.name}: EDF images of different shapes {shapes[:4]}")

    def read(a: int, b: int) -> np.ndarray:
        return np.ascontiguousarray(block_rows(a, b), dtype=np.float32)

    energy, source = None, "none"
    h = first.head
    if "MCA a" in h and "MCA b" in h:
        a0, b0, c0 = float(h["MCA a"]), float(h["MCA b"]), float(h.get("MCA c", 0))
        energy = energy_from_calibration(ch, a0, b0, c0)
        source = f"EDF header MCA a={a0} b={b0} c={c0} keV"
    return Scan(path, (rows, cols, ch), energy, source, read)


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
