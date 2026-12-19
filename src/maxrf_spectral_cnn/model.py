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

    @property
    def n_out(self) -> int:
        return self.fc2.out_features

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


class MatmulCNN(nn.Module):
    """The same trained network, computed with matrix products (for inference on the CPU).

    PyTorch's ``Conv1d`` is slow on some CPUs (e.g. Apple Silicon builds without oneDNN).
    Here the activations are kept as (batch, length, channels) and each convolution is one
    matrix product of the input patches with the reshaped kernel, so the work goes to the
    BLAS library (Accelerate on macOS). Same weights and same steps as ``SpectralCNN``;
    results agree to float32 rounding. Inference only (no training).
    """

    def __init__(self, model: SpectralCNN, chunk: int = 1024) -> None:
        super().__init__()
        self.n_channels = model.n_channels
        self.extra_relu = model.extra_relu
        self.softplus = model.softplus
        self.chunk = chunk  # spectra per product: keeps the patch matrices ~0.25 GB
        for i, conv in enumerate((model.conv1, model.conv2, model.conv3, model.conv4), 1):
            self.register_buffer(f"w{i}", self._kernel(conv))
        self.register_buffer("w5", self._kernel(model.conv5))
        # FC 1 reads the flattened (channels, length) output of conv 5; ours is
        # (length, channels): reorder its input columns once.
        c5, n = model.conv5.out_channels, model.n_channels // 32
        fc1 = model.fc1.weight.detach().reshape(-1, c5, n).permute(0, 2, 1)
        self.register_buffer("fc1", fc1.reshape(fc1.shape[0], -1).t().contiguous())
        self.register_buffer("fc2", model.fc2.weight.detach().t().contiguous())

    @property
    def n_out(self) -> int:
        return self.fc2.shape[1]

    @staticmethod
    def _kernel(conv: nn.Conv1d) -> torch.Tensor:
        """(out, in, k) -> (k * in, out), rows in the order of the patches below."""
        w = conv.weight.detach()
        return w.permute(2, 1, 0).reshape(-1, w.shape[0]).contiguous()

    @staticmethod
    def _conv5(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Kernel 5, padding 2, stride 1, on (batch, length, channels)."""
        b, n, c = x.shape
        xp = nn.functional.pad(x, (0, 0, 2, 2))
        patches = torch.cat([xp[:, j : j + n] for j in range(5)], dim=2)
        return patches.reshape(b * n, 5 * c).matmul(w).reshape(b, n, -1)

    @staticmethod
    def _pool(x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        return x.reshape(b, n // 2, 2, c).amax(2)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(2)  # (batch, length, 1 channel)
        x = self._pool(self._conv5(x, self.w1)).relu()  # step 2
        x = self._pool(self._conv5(x, self.w2).relu())  # steps 3-4
        x = self._pool(self._conv5(x, self.w3).relu())  # steps 5-6
        x = self._conv5(x, self.w4)  # step 7
        if self.extra_relu:
            x = x.relu()
        b, n, c = x.shape  # step 8: kernel 4, stride 4 = product of blocks of 4
        x = x.reshape(b * n // 4, 4 * c).matmul(self.w5).reshape(b, -1)
        if self.extra_relu:
            x = x.relu()
        x = x.matmul(self.fc1)  # step 9
        if self.extra_relu:
            x = x.relu()
        x = x.matmul(self.fc2)  # step 10
        return nn.functional.softplus(x) if self.softplus else x

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: spectra of shape (batch, n_channels) or (batch, 1, n_channels)."""
        if x.dim() == 3:
            x = x.squeeze(1)
        return torch.cat([self._forward(x[a : a + self.chunk])
                          for a in range(0, len(x), self.chunk)])  # fmt: skip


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
