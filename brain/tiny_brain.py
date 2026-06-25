"""
TinyBrain — CPU-only smoke-test stand-in for DoomBrain.


The action heads keep the SAME output sizes as the real brain — the env action
space and the rollout buffer depend on them — only the internal widths shrink
and the sequence core is a GRU instead of Mamba (the CUDA-only mamba_ssm
kernels never load on the local CPU machine; the windowed orchestrator —
resets, memory reads/writes, PPO threading — is identical for both cores).

This file exists so `python train.py --tiny` verifies the pipeline end-to-end
in seconds on CPU. Do not improve accuracy here — the goal is shape/flow parity
for behavioural regression testing, not learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from brain.actions import AIM_BINS
from brain.doom_brain import DoomBrain


# Miniature token width shared by the core, the readout fusion, and every
# head. Must be divisible by 8 so the 5 action + 3 reward embedding segments
# concatenate to exactly TINY_D_MODEL (see DoomBrain._frame_tokens).
TINY_D_MODEL = 64
TINY_MEM_TOKENS = 4


class _TinyConvEncoder(nn.Module):
    """3-layer conv trunk pooled to a 2x2 grid -> 4 spatial tokens/frame, plus
    the dual saliency output (parity with ImpalaCNN — same (grid, saliency)
    contract so the smoke test exercises the real aim flow)."""

    def __init__(self, n_aim_bins: int = AIM_BINS, saliency_hidden: int = 8):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 8,  kernel_size=5, stride=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.out_channels = 32
        self.grid_hw = (2, 2)
        self.n_aim_bins = n_aim_bins
        self.sal_conv = nn.Conv1d(32, saliency_hidden, kernel_size=3, padding=1)
        self.sal_out = nn.Conv1d(saliency_hidden, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        grid = self.body(x)                           # (N, 32, 2, 2)
        col = grid.mean(dim=2)                         # (N, 32, gw)
        h = F.relu(self.sal_conv(col))                 # (N, hidden, gw)
        h = F.interpolate(h, size=self.n_aim_bins, mode="linear", align_corners=False)
        saliency_logits = self.sal_out(h).squeeze(1)   # (N, n_aim_bins)
        return grid, saliency_logits


class TinyBrain(DoomBrain):
    """DoomBrain with tiny internals, a 3-layer conv encoder and a GRU core.

    Subclassing keeps every code path identical — tokenisation, windowing,
    memory reads/writes, heads, distributions — so the smoke test exercises
    the real flow; only the widths and the core implementation shrink. Head
    output sizes are unchanged by construction.
    """

    def __init__(self, cfg: Config):
        super().__init__(
            cfg,
            d_model=TINY_D_MODEL,
            core_type="gru",
            n_mem=TINY_MEM_TOKENS,
            encoder=_TinyConvEncoder(),
        )
