"""Crypto-aware neural distinguisher for SPECK32/64.

EDUCATIONAL ONLY — NOT FOR PRODUCTION USE.

Extends the ResNet1D architecture with cryptanalysis-specific features:
1. Explicit XOR difference channels (ΔL, ΔR) as additional input
2. Mixed kernel sizes for multi-scale bit interaction modeling
3. Optional squeeze-and-excitation (SE) blocks for channel attention

The key insight: a human cryptanalyst would compute C₀⊕C₁ first.
We give the network this signal explicitly, letting it learn from a
stronger starting representation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn


# ---- SE Block (channel attention) ----

class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation for 1D convolutions.

    Global average pool → Dense → ReLU → Dense → Sigmoid → channel-wise scale.
    """
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        s = self.fc(x.mean(dim=-1)).view(b, c, 1)
        return x * s


# ---- Residual Blocks ----

class ResBlock1D(nn.Module):
    """Standard residual block (same as baseline)."""
    def __init__(self, channels: int = 32, kernel_size: int = 3, dropout: float = 0.0,
                 use_se: bool = False):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.act1 = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.se = SEBlock1D(channels) if use_se else nn.Identity()
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(x)
        y = self.bn1(y)
        y = self.act1(y)
        y = self.drop(y)
        y = self.conv2(y)
        y = self.bn2(y)
        y = self.se(y)
        y = y + x
        y = self.act2(y)
        return y


# ---- Multi-Kernel Stem ----

class MultiKernelStem(nn.Module):
    """Multi-scale stem: parallel convolutions with different kernel sizes.

    k=1: per-bit (word-internal bit transformations)
    k=3: local context (neighboring bits in the same word)
    Outputs are concatenated and projected to uniform channel count.
    """
    def __init__(self, in_channels: int, out_channels: int = 32):
        super().__init__()
        c_per_path = out_channels // 2  # split across two kernel sizes

        self.path1 = nn.Sequential(
            nn.Conv1d(in_channels, c_per_path, kernel_size=1, bias=False),
            nn.BatchNorm1d(c_per_path),
            nn.ReLU(inplace=True),
        )
        self.path3 = nn.Sequential(
            nn.Conv1d(in_channels, c_per_path, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(c_per_path),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p1 = self.path1(x)  # (B, c_per_path, 16)
        p3 = self.path3(x)  # (B, c_per_path, 16)
        return torch.cat([p1, p3], dim=1)  # (B, out_channels, 16)


# ---- Crypto-Aware Distinguisher ----

class CryptoSpeckDistinguisher(nn.Module):
    """Crypto-aware neural distinguisher for SPECK32/64.

    Architecture:
    - Input: (batch, 6, 16) = 4 ciphertext words + 2 XOR difference channels
    - Multi-kernel stem: parallel k=1 and k=3 convs → (batch, 32, 16)
    - Residual tower: N ResBlock1D blocks with optional SE attention
    - Prediction head: same as baseline

    The 6 input channels are:
      ch0-1: C₀_L, C₀_R (ciphertext 0)
      ch2-3: C₁_L, C₁_R (ciphertext 1)
      ch4:   ΔL = C₀_L ⊕ C₁_L (XOR difference, left)
      ch5:   ΔR = C₀_R ⊕ C₁_R (XOR difference, right)
    """

    def __init__(
        self,
        in_channels: int = 6,
        channels: int = 32,
        blocks: int = 1,
        kernel_size: int = 3,
        dropout: float = 0.0,
        use_se: bool = True,
        multi_kernel_stem: bool = True,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.in_width = 16
        self.use_multi_kernel = multi_kernel_stem

        if multi_kernel_stem:
            self.stem = MultiKernelStem(in_channels=in_channels, out_channels=channels)
        else:
            self.stem = nn.Sequential(
                nn.Conv1d(in_channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(channels),
                nn.ReLU(inplace=True),
            )

        self.body = nn.Sequential(*[
            ResBlock1D(channels=channels, kernel_size=kernel_size,
                       dropout=dropout, use_se=use_se)
            for _ in range(blocks)
        ])

        flat_size = channels * self.in_width
        self.hid_fc1 = nn.Linear(flat_size, 64)
        self.hid_bn = nn.BatchNorm1d(64)
        self.hid_act = nn.ReLU(inplace=True)
        self.hid_fc2 = nn.Linear(64, 64)
        self.hid_act2 = nn.ReLU(inplace=True)
        self.out_fc = nn.Linear(64, 1)

    def _head_logits(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(x.shape[0], -1)
        h = self.hid_fc1(flat)
        h = self.hid_bn(h)
        h = self.hid_act(h)
        h = self.hid_fc2(h)
        h = self.hid_act2(h)
        return self.out_fc(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.body(x)
        logits = self._head_logits(x)
        return torch.sigmoid(logits).squeeze(-1)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.body(x)
        return self._head_logits(x).squeeze(-1)


# ---- Crypto-aware feature encoding ----

def cipherpair_to_crypto_features(c0: torch.Tensor, c1: torch.Tensor) -> torch.Tensor:
    """Encode ciphertext pair with explicit XOR difference channels.

    Args:
        c0, c1: ciphertext words, shape (n, 2, 16) in bit-matrix format.

    Returns:
        (n, 6, 16) float32 features with extra XOR diff channels.
    """
    # Input is already in bit-matrix format: (n, 4, 16) where
    # ch0=C0_L, ch1=C0_R, ch2=C1_L, ch3=C1_R
    # We compute:
    # ch4 = C0_L ⊕ C1_L (ΔL)
    # ch5 = C0_R ⊕ C1_R (ΔR)
    delta_L = torch.logical_xor(
        c0[:, 0:1, :].to(torch.bool),
        c0[:, 2:3, :].to(torch.bool),
    ).to(torch.float32)
    delta_R = torch.logical_xor(
        c0[:, 1:2, :].to(torch.bool),
        c0[:, 3:4, :].to(torch.bool),
    ).to(torch.float32)
    return torch.cat([c0, delta_L, delta_R], dim=1)


@dataclass(frozen=True)
class CryptoModelConfig:
    """Configuration for crypto-aware distinguisher."""
    in_channels: int = 6
    channels: int = 32
    blocks: int = 1
    kernel_size: int = 3
    dropout: float = 0.0
    use_se: bool = True
    multi_kernel_stem: bool = True

    def build(self) -> nn.Module:
        return CryptoSpeckDistinguisher(
            in_channels=self.in_channels,
            channels=self.channels,
            blocks=self.blocks,
            kernel_size=self.kernel_size,
            dropout=self.dropout,
            use_se=self.use_se,
            multi_kernel_stem=self.multi_kernel_stem,
        )


def load_checkpoint(path: str, device: Optional[torch.device] = None) -> dict:
    map_location = device if device is not None else "cpu"
    return torch.load(path, map_location=map_location)
