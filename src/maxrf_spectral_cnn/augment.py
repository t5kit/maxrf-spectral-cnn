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
