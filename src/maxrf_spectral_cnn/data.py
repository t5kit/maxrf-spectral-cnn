"""Readers for the HDF5 files of the Zenodo record 12583799.

Layout of the synthetic files (``Rh231_*_1024.h5``), as found in the data:

- ``data``: spectra, shape ``(1, n_spectra, 1024)``, float64
- ``labels``: XMI-MSIM net counts, shape ``(1, n_spectra, n_columns)``, float64
- ``x``: energy of each bin in keV, shape ``(1024,)`` (bin centres, 0 to 30 keV)
- attribute ``labels``: the name of each label column, e.g. ``"Pb-L"``, ``"Pb-L3"``,
  ``"Fe-KL"``. A series (``Pb-L``) is the sum of its sub-lines (``Pb-L1`` + ``Pb-L2`` +
  ``Pb-L3``). Two columns are not lines: ``thickness`` (pictorial layer, μm) and
  ``time`` (live time, s).
- attribute ``reflayer_elements``: elements that can appear in the pictorial layer

The files are read in slices, never as a whole.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

#: Label columns that are simulation parameters, not emission lines.
META_COLUMNS = ("thickness", "time")


def _as_2d(ds: h5py.Dataset) -> tuple[int, int]:
    """Shape (n_rows, n_columns) of a dataset stored as (1, n, c) or (n, c)."""
    if ds.ndim == 3 and ds.shape[0] == 1:
        return ds.shape[1], ds.shape[2]
    if ds.ndim == 2:
        return ds.shape
    raise ValueError(f"unexpected shape {ds.shape} for {ds.name}")


def _read_rows(ds: h5py.Dataset, start: int, stop: int, cols=slice(None)) -> np.ndarray:
    if ds.ndim == 3:
        return ds[0, start:stop, cols]
    return ds[start:stop, cols]


@dataclass(frozen=True)
class SyntheticInfo:
    """Metadata of a synthetic file (no spectra loaded)."""

    path: Path
    n_spectra: int
    n_channels: int
    energy: np.ndarray  # keV, one value per channel
    columns: tuple[str, ...]  # all label columns, in file order
    reflayer_elements: tuple[str, ...]

    @property
    def line_names(self) -> tuple[str, ...]:
        """Label columns that are emission lines or series."""
        return tuple(c for c in self.columns if c not in META_COLUMNS)


def read_info(path: str | Path) -> SyntheticInfo:
    path = Path(path)
    with h5py.File(path, "r") as f:
        n, c = _as_2d(f["data"])
        n_lab, n_col = _as_2d(f["labels"])
        if n_lab != n:
            raise ValueError(f"{path}: {n} spectra but {n_lab} label rows")
        columns = tuple(str(s) for s in f.attrs["labels"])
        if len(columns) != n_col:
            raise ValueError(f"{path}: {n_col} label columns but {len(columns)} names")
        energy = np.asarray(f["x"][()], dtype=np.float64) if "x" in f else np.arange(c)
        refl = tuple(str(s) for s in f.attrs.get("reflayer_elements", ()))
    return SyntheticInfo(path, n, c, energy, columns, refl)


def column_indices(info: SyntheticInfo, names: Sequence[str]) -> np.ndarray:
    """Indices of the label columns ``names`` (KeyError on an unknown name)."""
    lookup = {c: i for i, c in enumerate(info.columns)}
    missing = [n for n in names if n not in lookup]
    if missing:
        raise KeyError(f"label columns not in {info.path.name}: {missing}")
    return np.array([lookup[n] for n in names], dtype=np.int64)


def iter_synthetic(
    path: str | Path,
    chunk_size: int = 4096,
    label_names: Sequence[str] | None = None,
    start: int = 0,
    stop: int | None = None,
    dtype=np.float32,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield ``(spectra, labels)`` in chunks of rows ``start:stop``.

    ``spectra`` has shape ``(k, n_channels)``. ``labels`` has shape ``(k, len(label_names))``
    in the order of ``label_names`` (default: all line columns, without ``thickness`` and
    ``time``).
    """
    info = read_info(path)
    names = info.line_names if label_names is None else tuple(label_names)
    idx = column_indices(info, names)
    stop = info.n_spectra if stop is None else min(stop, info.n_spectra)
    with h5py.File(info.path, "r") as f:
        ds_x, ds_y = f["data"], f["labels"]
        for a in range(start, stop, chunk_size):
            b = min(a + chunk_size, stop)
            x = _read_rows(ds_x, a, b).astype(dtype, copy=False)
            # Read all columns (one contiguous read), then select in the requested order.
            y = _read_rows(ds_y, a, b)[:, idx].astype(dtype, copy=False)
            yield x, y


def load_synthetic(
    path: str | Path,
    label_names: Sequence[str],
    chunk_size: int = 8192,
    dtype=np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a whole synthetic file into memory as ``(spectra, labels)`` in ``dtype``.

    For training only: the synthetic files are small enough (at most ~5 GB as float64,
    half as float32). Read in chunks so the float64 copy never exists in full.
    """
    info = read_info(path)
    x = np.empty((info.n_spectra, info.n_channels), dtype=dtype)
    y = np.empty((info.n_spectra, len(label_names)), dtype=dtype)
    a = 0
    for xs, ys in iter_synthetic(path, chunk_size, label_names, dtype=dtype):
        x[a : a + len(xs)], y[a : a + len(ys)] = xs, ys
        a += len(xs)
    return x, y


def split_indices(n: int, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed random split of ``range(n)`` into sorted (train, validation) indices."""
    perm = np.random.default_rng(seed).permutation(n)
    n_val = int(round(n * val_frac))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def _file_seed(path: Path, seed: int) -> int:
    """Seed of the split of one file: depends on the file name, not on the file order."""
    return seed + zlib.crc32(path.name.encode())


def load_split(
    paths: Sequence[str | Path],
    label_names: Sequence[str],
    val_frac: float,
    seed: int,
    with_train: bool = True,
    chunk_size: int = 8192,
    dtype=np.float32,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Read several synthetic files into ``{"train": (x, y), "val": (x, y)}``.

    Each file is split with :func:`split_indices` (seed from the file name), so the
    validation spectra stay the same whatever files are added. The output arrays are
    allocated once and filled chunk by chunk: peak memory stays close to their size.
    """
    infos = [read_info(p) for p in paths]
    splits = [split_indices(i.n_spectra, val_frac, _file_seed(i.path, seed)) for i in infos]
    parts = ["train", "val"] if with_train else ["val"]
    sizes = {
        "train": sum(len(tr) for tr, _ in splits),
        "val": sum(len(va) for _, va in splits),
    }
    n_ch = {i.n_channels for i in infos}
    if len(n_ch) != 1:
        raise ValueError(f"files have different channel counts: {n_ch}")
    (c,) = n_ch
    out = {
        k: (np.empty((sizes[k], c), dtype), np.empty((sizes[k], len(label_names)), dtype))
        for k in parts
    }
    fill = dict.fromkeys(parts, 0)
    for info, (_, va) in zip(infos, splits, strict=True):
        is_val = np.zeros(info.n_spectra, dtype=bool)
        is_val[va] = True
        a = 0
        for xs, ys in iter_synthetic(info.path, chunk_size, label_names, dtype=dtype):
            m = is_val[a : a + len(xs)]
            a += len(xs)
            for k, sel in (("train", ~m), ("val", m)):
                if k not in out:
                    continue
                n = int(sel.sum())
                out[k][0][fill[k] : fill[k] + n] = xs[sel]
                out[k][1][fill[k] : fill[k] + n] = ys[sel]
                fill[k] += n
    return out
