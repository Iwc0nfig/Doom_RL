import torch
import torch.nn as nn
import torch.nn.functional as F

from brain.actions import AIM_BINS


# ======================================================================
# IMPALA CNN encoder (Espeholt et al. 2018) — single-stream, dual output.
#
# A 5x5 stride-2 stem halves the frame up front, then four ConvSequences
# with channels (16, 32, 32, 64) — the canonical IMPALA depth (16, 32, 32)
# plus one halve-resolution/double-channels stage. The brain turns each
# output cell into a sequence token and the core's cost is linear in
# tokens per frame, so the extra stage (4x5 grid instead of 8x10) cuts
# core compute ~4x while running at negligible CNN cost. The stem keeps
# the residual stack at 1/4 the spatial area and doubles every unit's
# receptive field in input pixels. No normalization (canonical).
#
# forward() returns TWO things:
#   1. the spatial feature grid -> the brain's Mamba/GRU tokens (unchanged).
#   2. a 1-D horizontal saliency logit list (length AIM_BINS) — "what is
#      important across the frame width" — which the brain fuses with the
#      sequence-core context to drive the DETERMINISTIC aim turn. The branch
#      collapses height, runs a 1-D conv over width, and interpolates the
#      coarse grid width up to the fine aim resolution before a final conv.
# ======================================================================


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv0 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(x)
        x = self.conv0(x)
        x = F.relu(x)
        x = self.conv1(x)
        return x + residual


class ConvSequence(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.res0 = ResidualBlock(out_channels)
        self.res1 = ResidualBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        x = self.res0(x)
        x = self.res1(x)
        return x


class ImpalaCNN(nn.Module):
    """Single-stream IMPALA CNN encoder.

    A 5x5 stride-2 stem halves H and W, then channels (16, 32, 32, 64)
    where each ConvSequence halves H and W again via its stride-2 maxpool,
    so a 120x160 frame becomes a 64x4x5 feature grid. The grid is returned
    spatially intact; `out_channels` / `grid_hw` describe its shape.
    """

    _CHANNELS: tuple[int, ...] = (16, 32, 32, 64)
    _STEM_CHANNELS: int = 16

    def __init__(
        self,
        frame_h: int,
        frame_w: int,
        in_channels: int = 1,
        n_aim_bins: int = AIM_BINS,
        saliency_hidden: int = 32,
    ):
        super().__init__()
        self.n_aim_bins = n_aim_bins
        # Strided stem: halves H,W before the residual stack so the heavy
        # ConvSequences run at 1/4 the area, and doubles every downstream
        # unit's receptive field in input pixels. 5x5 adds mild low-pass
        # smoothing against stride-2 aliasing.
        self.stem = nn.Conv2d(
            in_channels, self._STEM_CHANNELS, kernel_size=5, stride=2, padding=2
        )

        seqs: list[nn.Module] = []
        c_in = self._STEM_CHANNELS
        for c_out in self._CHANNELS:
            seqs.append(ConvSequence(c_in, c_out))
            c_in = c_out
        self.conv_sequences = nn.Sequential(*seqs)

        # Stem: Conv2d(k=5, s=2, p=2) maps n -> (n - 1) // 2 + 1.
        h_out = (frame_h - 1) // 2 + 1
        w_out = (frame_w - 1) // 2 + 1
        # Each ConvSequence's stride-2 maxpool (k=3, pad=1) maps n -> (n+1)//2.
        for _ in self._CHANNELS:
            h_out = (h_out + 1) // 2
            w_out = (w_out + 1) // 2
        self.out_channels = c_in
        self.grid_hw = (h_out, w_out)

        # Saliency branch: collapse the grid height, a 1-D conv over width,
        # interpolate the coarse grid width up to the fine aim resolution, then
        # a final 1-D conv to the per-position logit. Cheap relative to the trunk.
        self.sal_conv = nn.Conv1d(c_in, saliency_hidden, kernel_size=3, padding=1)
        self.sal_out = nn.Conv1d(saliency_hidden, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.stem(x))
        x = self.conv_sequences(x)
        grid = F.relu(x)                              # (N, C, gh, gw)

        col = grid.mean(dim=2)                        # (N, C, gw) — collapse height
        h = F.relu(self.sal_conv(col))                # (N, hidden, gw)
        h = F.interpolate(h, size=self.n_aim_bins, mode="linear", align_corners=False)
        saliency_logits = self.sal_out(h).squeeze(1)  # (N, n_aim_bins)
        return grid, saliency_logits
