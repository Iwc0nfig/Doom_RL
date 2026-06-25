import torch
import torch.nn as nn
import torch.nn.functional as F
from brain.actions import AIM_BINS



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
    

    _CHANNELS: tuple[int, ...] = (32, 48, 48,64)
    _STEM_CHANNELS: int = 16

    def __init__(
        self,
        frame_h: int,
        frame_w: int,
        in_channels: int = 1,
        n_aim_bins: int = AIM_BINS,
        saliency_hidden: int = 64,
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
        

        self.base = nn.Sequential(
            ConvSequence(self._STEM_CHANNELS, self._CHANNELS[0]),
            ConvSequence(self._CHANNELS[0], self._CHANNELS[1]),
            ConvSequence(self._CHANNELS[1], self._CHANNELS[2]),
        )

        self.to_tokens = nn.Conv2d(self._CHANNELS[2], self._CHANNELS[-1], kernel_size=3,stride=2,padding=1)


        # Stem: Conv2d(k=5, s=2, p=2) maps n -> (n - 1) // 2 + 1.
        h_out = (frame_h - 1) // 2 + 1
        w_out = (frame_w - 1) // 2 + 1
        # Each ConvSequence's stride-2 maxpool (k=3, pad=1) maps n -> (n+1)//2.
        for _ in self._CHANNELS:
            h_out = (h_out + 1) // 2
            w_out = (w_out + 1) // 2
        self.out_channels = self._CHANNELS[-1]
        self.grid_hw = (h_out, w_out)

        # Saliency branch: collapse the grid height, a 1-D conv over width,
        # interpolate the coarse grid width up to the fine aim resolution, then
        # a final 1-D conv to the per-position logit. Cheap relative to the trunk.
        self.sal_conv = nn.Conv1d(self._CHANNELS[2], saliency_hidden, kernel_size=3, padding=1)
        self.sal_out = nn.Conv1d(saliency_hidden, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.stem(x))
        base = self.base(x)
        base = F.relu(base)                              # (N, C, gh, gw)
        grid = self.to_tokens(base)
        

        col = base.mean(dim=2)                        # (N, C, gw) — collapse height
        h = F.relu(self.sal_conv(col))                # (N, hidden, gw)
        h = F.interpolate(h, size=self.n_aim_bins, mode="linear", align_corners=False)
        saliency_logits = self.sal_out(h).squeeze(1)  # (N, n_aim_bins)
        return grid, saliency_logits



# if __name__ == "__main__":
#     # Quick test: check that the output shape is as expected.
#     model = ImpalaCNN(frame_h=120, frame_w=160)
#     x = torch.randn(2, 1, 120, 160)
#     grid, saliency_logits = model(x)
#     print("grid shape:", grid.shape)  # Expected: (2, 32, 15, 20)
#     print("saliency logits shape:", saliency_logits.shape)  # Expected: (2, 31)
#     print(model.grid_hw)