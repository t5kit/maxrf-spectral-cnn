"""Peak positions and widths for ``calib.REFERENCE_PEAKS``.

Fits the reference peaks on the sum spectrum of each file (every 40th row of a scan; the
first 200,000 spectra of a synthetic file) and prints centre (keV), FWHM (eV) and
significance. ``X`` marks a peak that was not found.

Usage:
    uv run python scripts/calib_reference.py data/raw/Vergine_1024.h5 \
        data/raw/EternoA_1024.h5 data/raw/Rh231_gypsum_sr_1024.h5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from maxrf_spectral_cnn.calib import measure_peaks, rebin_matrix


def sum_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        d, x = f["data"], f["x"][()]
        if d.ndim == 3 and d.shape[0] == 1:  # synthetic: (1, n_spectra, channels)
            return d[0, :200_000].sum(0), x
        s = np.zeros(d.shape[-1])
        for r in range(0, d.shape[0], 40):
            s += d[r].sum(0)
        return s, x


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    a = p.parse_args()
    for path in a.files:
        s, x = sum_spectrum(path)
        peaks = measure_peaks(s @ rebin_matrix(x))
        print(f"{path.name:28}", " | ".join(
            f"{q.name} {q.centre:.4f} {q.fwhm * 1000:.0f}{'' if q.found else ' X'}" for q in peaks
        ))  # fmt: skip


if __name__ == "__main__":
    main()
