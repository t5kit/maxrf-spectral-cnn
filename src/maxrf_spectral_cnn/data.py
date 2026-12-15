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
    # h5py fancy indexing needs increasing indices: read sorted, then reorder.
    order = np.argsort(idx)
    sorted_idx = idx[order]
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    with h5py.File(info.path, "r") as f:
        ds_x, ds_y = f["data"], f["labels"]
        for a in range(start, stop, chunk_size):
            b = min(a + chunk_size, stop)
            x = _read_rows(ds_x, a, b).astype(dtype, copy=False)
            y = _read_rows(ds_y, a, b)  # all columns: one contiguous read, then select
            y = y[:, sorted_idx][:, inverse].astype(dtype, copy=False)
            yield x, y
