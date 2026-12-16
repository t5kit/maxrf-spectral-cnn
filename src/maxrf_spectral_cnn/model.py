"""The 1D CNN of the paper (Materials and Methods, steps 2-10).

Step 1 (scale factor and Poisson noise) is in ``augment.py``.

No layer has a bias, and there is no normalization, so before the optional Softplus the
network is positively homogeneous: ``net(c * x) == c * net(x)`` for ``c > 0``. Counts
scale with the input, as the paper requires.

Choices where the paper is unclear (see CLAUDE.md, section 2):
- conv 2-4 use kernel 5 (padding 2 is given, kernel size is not)
- conv 4 uses stride 1 (the text says 2, but the output 192 x 128 needs 1)
- no activation after conv 4, conv 5 and FC 1 by default (``extra_relu=True`` adds ReLU)
"""

from __future__ import annotations

import torch
from torch import nn

from .lines import OUTPUT_LINES


class SpectralCNN(nn.Module):
    def __init__(
        self,
        n_out: int = len(OUTPUT_LINES),
        n_channels: int = 1024,
        extra_relu: bool = False,
        softplus: bool = False,
    ) -> None:
        super().__init__()
        if n_channels % 32:
            raise ValueError("n_channels must be a multiple of 32")
        self.n_channels = n_channels
        self.extra_relu = extra_relu
        self.softplus = softplus

        # Step 2: conv 24, kernel 5, padding 2 -> 24 x 1024; max-pool 2 + ReLU -> 24 x 512
        self.conv1 = nn.Conv1d(1, 24, kernel_size=5, padding=2, bias=False)
        # Steps 3-4: conv 48, padding 2 -> 48 x 512; ReLU + max-pool 2 -> 48 x 256
        self.conv2 = nn.Conv1d(24, 48, kernel_size=5, padding=2, bias=False)
        # Steps 5-6: conv 96, padding 2 -> 96 x 256; ReLU + max-pool 2 -> 96 x 128
        self.conv3 = nn.Conv1d(48, 96, kernel_size=5, padding=2, bias=False)
        # Step 7: conv 192 -> 192 x 128 (stride 1, our choice)
        self.conv4 = nn.Conv1d(96, 192, kernel_size=5, padding=2, bias=False)
        # Step 8: conv 192, kernel 4, stride 4 (replaces pooling and ReLU) -> 192 x 32
        self.conv5 = nn.Conv1d(192, 192, kernel_size=4, stride=4, bias=False)
        n_flat = 192 * (n_channels // 32)  # 6144 for 1024 channels
        # Step 9: flatten -> 6144; FC 6144 -> 6144 (frozen in training phase 1)
        self.fc1 = nn.Linear(n_flat, n_flat, bias=False)
        # Step 10: FC -> outputs
        self.fc2 = nn.Linear(n_flat, n_out, bias=False)

        self.pool = nn.MaxPool1d(2)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: spectra of shape (batch, n_channels) or (batch, 1, n_channels)."""
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.relu(self.pool(self.conv1(x)))  # step 2
        x = self.pool(self.relu(self.conv2(x)))  # steps 3-4
        x = self.pool(self.relu(self.conv3(x)))  # steps 5-6
        x = self.conv4(x)  # step 7
        if self.extra_relu:
            x = self.relu(x)
        x = self.conv5(x)  # step 8
        if self.extra_relu:
            x = self.relu(x)
        x = self.fc1(x.flatten(1))  # step 9
        if self.extra_relu:
            x = self.relu(x)
        x = self.fc2(x)  # step 10
        if self.softplus:  # appended after the two training phases
            x = nn.functional.softplus(x)
        return x


def set_phase(model: SpectralCNN, phase: int) -> None:
    """Training phases of the paper.

    1: FC 1 frozen at its initial value; conv blocks and FC 2 are trained.
    2: everything trained.
    3: as 2, with the Softplus output.
    """
    if phase not in (1, 2, 3):
        raise ValueError(f"unknown phase {phase}")
    for p in model.parameters():
        p.requires_grad_(True)
    model.fc1.weight.requires_grad_(phase != 1)
    model.softplus = phase == 3
