"""Step 1 of the paper: multiply each spectrum by a scale factor, then add Poisson noise.

The synthetic spectra have no noise and are simulated for a live time of 1000 s (label
column ``time``). We first bring them to counts per second (``base = time``), then multiply
spectrum and labels by the same scale factor, drawn per spectrum in [0.05, 100]. Poisson
noise is applied to the spectrum only: the labels stay the expected net counts.
"""

from __future__ import annotations

import math

import torch

SCALE_RANGE = (0.05, 100.0)


def sample_scale(
    n: int,
    low: float = SCALE_RANGE[0],
    high: float = SCALE_RANGE[1],
    dist: str = "loguniform",
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """``n`` scale factors in [low, high]; log-uniform (default) or uniform."""
    u = torch.rand(n, generator=generator, device=device)
    if dist == "loguniform":
        return torch.exp(math.log(low) + u * (math.log(high) - math.log(low)))
    if dist == "uniform":
        return low + u * (high - low)
    raise ValueError(f"unknown distribution {dist!r}")


def scale_and_noise(
    spectra: torch.Tensor,
    labels: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor | float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(noisy spectra, labels)`` for spectra of shape (batch, channels).

    Both are divided by ``base`` (e.g. the live time, to get counts per second) and
    multiplied by ``scale`` (one value per spectrum). The spectra then get Poisson noise.
    """
    factor = (scale / base).reshape(-1, 1)
    mean = spectra * factor
    return torch.poisson(mean.clamp_min(0), generator=generator), labels * factor


# --- Detector variation (our experiment, not in the paper) ------------------------------
#
# The synthetic spectra are all simulated for one detector: one energy calibration and one
# resolution. A real scan can be recorded with a slightly different calibration (peaks a
# few tens of eV off) or resolution. ``distort`` simulates that on the noise-free spectra,
# before step 1; the labels (net counts) do not change, so the network learns to give the
# same counts for a slightly shifted or broader peak.

#: Resolution of the training detector (FWHM at Fe Kα, keV), the base of the extra width.
BASE_FWHM_KEV = 0.145
BIN_KEV = 30.0 / 1024


def distort(
    spectra: torch.Tensor,
    offset_kev: torch.Tensor,
    gain: torch.Tensor,
    extra_fwhm_kev: torch.Tensor,
    kernel: int = 31,
) -> torch.Tensor:
    """Spectra (batch, channels) as recorded by a detector whose axis reads
    ``E' = gain * E + offset`` and whose peaks are wider (FWHM at Fe Kα increased by
    ``extra_fwhm_kev``, added as a Gaussian blur). One value per spectrum for each.

    Counts are moved, not created: the total inside 0-30 keV is kept (up to what moves
    across the ends of the axis).
    """
    b, n = spectra.shape
    dev = spectra.device
    # Recalibration: counts of bin j = counts of true energies in
    # [(e_j - offset) / gain, (e_j+1 - offset) / gain]; linear inside a bin.
    # float64: float32 sums lose counts on big spectra. MPS has no float64: use the CPU.
    cdev = torch.device("cpu") if dev.type == "mps" else dev
    cum = spectra.to(cdev).double().cumsum(1)
    cum = torch.cat([cum.new_zeros(b, 1), cum], 1)  # (b, n + 1)
    edges = torch.arange(n + 1, device=cdev, dtype=torch.float64) * BIN_KEV
    off, g = offset_kev.to(cdev).double()[:, None], gain.to(cdev).double()[:, None]
    pos = ((edges[None] - off) / g) / BIN_KEV  # in bins
    pos = pos.clamp(0, n)
    i0 = pos.floor().long().clamp(max=n - 1)
    frac = pos - i0
    c0 = cum.gather(1, i0)
    c1 = cum.gather(1, i0 + 1)
    out = (c0 + frac * (c1 - c0)).diff(dim=1).to(dev, spectra.dtype)
    # Extra width: Gaussian blur with sigma = sqrt((F + dF)^2 - F^2) / 2.3548.
    f0 = BASE_FWHM_KEV
    sigma = torch.sqrt(((f0 + extra_fwhm_kev) ** 2 - f0**2).clamp_min(0)) / 2.3548 / BIN_KEV
    k = torch.arange(kernel, device=dev, dtype=spectra.dtype) - kernel // 2
    w = torch.exp(-0.5 * (k[None] / sigma.clamp_min(1e-3)[:, None]) ** 2)
    w = w / w.sum(1, keepdim=True)  # sigma -> 0 gives a delta
    out = torch.nn.functional.conv1d(out[None], w[:, None], padding=kernel // 2, groups=b)[0]
    return out.clamp_min(0)


def sample_distortion(
    n: int,
    offset_ev: float,
    gain: float,
    fwhm_ev: float,
    frac: float = 1.0,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per spectrum: offset uniform in ±offset_ev, gain uniform in 1 ± gain, extra FWHM
    uniform in [0, fwhm_ev]; a share ``1 - frac`` of the spectra is left as it is."""

    def u(lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, generator=generator, device=device)

    keep = (torch.rand(n, generator=generator, device=device) < frac).float()
    off = u(-offset_ev, offset_ev) / 1000 * keep
    g = 1 + u(-gain, gain) * keep
    fw = u(0, fwhm_ev) / 1000 * keep
    return off, g, fw
