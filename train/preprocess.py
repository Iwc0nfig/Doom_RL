"""
V4 Preprocessing — trivially simple compared to v2.

No frame stacking. No fovea cropping. No periphery masking. No rolling buffers.

Just: receive 120x160 grayscale, normalise to [0,1] and convert to the target dtype.
The full frame is fed to the single-stream ImpalaCNN.
"""

import torch
import numpy as np


class BatchPreprocessor:
    def __init__(self, device, n_envs, screen_h=120, screen_w=160, dtype=torch.bfloat16):
        self.device = device
        self.n_envs = n_envs
        self.screen_h = screen_h
        self.screen_w = screen_w
        self.dtype = dtype

        # Pre-allocate pinned memory buffer for zero-copy CPU->GPU transfer
        self._pinned = torch.zeros(
            n_envs, screen_h, screen_w, 1,
            dtype=torch.uint8,
            pin_memory=torch.cuda.is_available(),
        )

    def __call__(self, observations: list[np.ndarray]) -> torch.Tensor:
        """
        Convert N raw frames to a GPU tensor.

        Args:
            observations: list of N numpy arrays (H, W, 1) uint8

        Returns:
            frames: (N, 1, H, W) float tensor on GPU, normalised to [0, 1]
        """
        for i, obs in enumerate(observations):
            self._pinned[i] = torch.from_numpy(obs)

        # Async transfer to GPU, then normalise
        frames = self._pinned.to(self.device, non_blocking=True)
        frames = frames.permute(0, 3, 1, 2).to(self.dtype) / 255.0

        return frames
