from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn


class ResBlock1D(nn.Module):
    """Two-layer residual block with 32 filters (paper Section 4.2).

    Each convolutional block consists of two layers of 32 filters.
    Each layer applies first the convolutions, then a batch normalization,
    and finally a rectifier layer. At the end of the convolutional block,
    a skip connection adds the output of the final rectifier layer to the
    input of the convolutional block.
    """

    def __init__(self, channels: int = 32, kernel_size: int = 3, dropout: float = 0.0) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.act1 = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(x)
        y = self.bn1(y)
        y = self.act1(y)
        y = self.dropout(y)
        y = self.conv2(y)
        y = self.bn2(y)
        y = y + x  # skip connection
        y = self.act2(y)
        return y


class SpeckDistinguisher(nn.Module):
    """Residual CNN distinguisher for SPECK32/64 (paper Section 4.2).

    Architecture:
    - Input: (batch, 4, 16) bit matrix (4 words x 16 bits)
    - Initial bit-sliced convolution: Conv1d(4->32, k=1), BN, ReLU -> (32, 16)
    - Residual tower: N blocks of 32-channel Conv1d(k=3), skip connections
    - Prediction head:
        Flatten -> Dense(512->64) -> BN -> ReLU
        -> Dense(64->64) -> ReLU (no BN)
        -> Dense(64->1) -> Sigmoid

    Paper recommends 10 blocks for 5-6 rounds, 1 block for 7-8 rounds.
    """

    def __init__(
        self,
        in_channels: int = 4,
        channels: int = 32,
        blocks: int = 10,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.in_width = 16  # always 16 bits per word for SPECK32/64

        # Initial bit-sliced convolution (paper: width-1 conv, 32 output channels)
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )

        # Residual tower
        self.body = nn.Sequential(
            *[ResBlock1D(channels=channels, kernel_size=kernel_size, dropout=dropout)
              for _ in range(blocks)]
        )

        # After residual tower: (batch, 32, 16) -> flatten to (batch, 512)
        flat_size = channels * self.in_width  # 32 * 16 = 512

        # Prediction head built from named layers so forward_logits can reuse them
        # without fragile Sequential indexing.
        self.hid_fc1 = nn.Linear(flat_size, 64)   # 512 -> 64
        self.hid_bn = nn.BatchNorm1d(64)
        self.hid_act = nn.ReLU(inplace=True)
        self.hid_fc2 = nn.Linear(64, 64)          # 64 -> 64
        self.hid_act2 = nn.ReLU(inplace=True)
        self.out_fc = nn.Linear(64, 1)             # 64 -> 1

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 3:
            raise ValueError(f"x must have shape (batch, channels, width), got {x.shape}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, got {x.shape[1]}")

    def _head_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Head forward pass up to (but excluding) the final sigmoid.

        Returns raw Linear output (logits) for score combination in key recovery.
        """
        flat = x.reshape(x.shape[0], -1)
        h = self.hid_fc1(flat)
        h = self.hid_bn(h)
        h = self.hid_act(h)
        h = self.hid_fc2(h)
        h = self.hid_act2(h)
        return self.out_fc(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, 4, 16) input features

        Returns:
            (batch,) sigmoid probabilities in [0, 1]
        """
        self._validate_input(x)
        x = self.stem(x)
        x = self.body(x)
        logits = self._head_logits(x)
        return torch.sigmoid(logits).squeeze(-1)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits (pre-sigmoid) for score combination in key recovery."""
        self._validate_input(x)
        x = self.stem(x)
        x = self.body(x)
        return self._head_logits(x).squeeze(-1)


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the SPECK neural distinguisher.

    Paper defaults: in_channels=4, channels=32, blocks=10 (5-6r) or 1 (7-8r),
    kernel_size=3.
    """
    in_channels: int = 4
    channels: int = 32
    blocks: int = 10
    kernel_size: int = 3
    dropout: float = 0.0

    def build(self) -> nn.Module:
        return SpeckDistinguisher(
            in_channels=self.in_channels,
            channels=self.channels,
            blocks=self.blocks,
            kernel_size=self.kernel_size,
            dropout=self.dropout,
        )


def load_checkpoint(path: str, device: Optional[torch.device] = None) -> dict:
    map_location = device if device is not None else "cpu"
    return torch.load(path, map_location=map_location)
