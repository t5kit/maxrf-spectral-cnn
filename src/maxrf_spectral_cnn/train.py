"""Training (phases in ``model.set_phase``). For now: the loss of the paper.

The training loop is added in plan step 3.
"""

from __future__ import annotations

import torch


def scaled_l1_loss(pred: torch.Tensor, target: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """L1 loss divided by the scale factor of each spectrum: mean over lines, then over batch.

    Without the division, spectra with a large scale factor (more counts, larger absolute
    errors) would dominate the loss.
    """
    per_spectrum = (pred - target).abs().mean(dim=1)
    return (per_spectrum / scale).mean()
