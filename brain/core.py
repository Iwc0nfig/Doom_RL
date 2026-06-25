"""
Swappable sequence cores for the windowed orchestrator (brain/doom_brain.py).

Both cores expose the same three-method contract over (B, L, D) token
sequences, so the orchestrator (window resets, memory reads/writes, PPO
threading) is core-agnostic:

    forward(x)        fresh-state scan — the training path. Every window
                      forward starts from zero state (memory tokens are
                      prepended to the sequence), so no initial-state
                      plumbing is needed here.
    step(x, state)    carried-state scan — the rollout path. Processes a
                      frame's worth of tokens continuing from `state` and
                      returns the updated state.
    zero_state(batch, device)
                      a fresh per-env state (window boundaries reset to it).

GRUCore is pure PyTorch and is the core for TinyBrain / local CPU testing.
Mamba2Core wraps the CUDA `mamba_ssm` kernels and is constructed only on the
GPU server — the import lives inside its __init__ so local machines never
touch it.
"""

import torch
import torch.nn as nn


class GRUCore(nn.Module):
    """Plain GRU over the token sequence. State = hidden (n_layers, B, D)."""

    def __init__(self, d_model: int, n_layers: int = 1):
        super().__init__()
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return out

    def step(
        self, x: torch.Tensor, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out, h = self.gru(x.to(state.dtype), state)
        return out, h

    def zero_state(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(
            self.gru.num_layers, batch, self.gru.hidden_size,
            device=device, dtype=torch.float32,
        )


class RMSNorm(nn.Module):
    """Minimal RMSNorm (fp32 reduction) — avoids depending on torch>=2.4
    nn.RMSNorm or mamba_ssm's Triton norm for the residual-stream norms."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class Mamba2Core(nn.Module):
    """Pre-norm residual stack of Mamba-2 blocks (CUDA `mamba_ssm` kernels).

    State = list of per-layer (conv_state (B, conv_dim, d_conv-1) channel-last,
    ssm_state (B, nheads, headdim, d_state) fp32) tuples.

    `step` is a chunked prefill: per layer, ONE fused pass over the whole
    token chunk (in_proj GEMM -> causal_conv1d with initial state -> SSD
    chunk scan with initial state -> gated norm -> out_proj). The sequential
    dependency is across time, not layers, so each layer scans the chunk in
    a single kernel and only the small per-layer states thread between
    calls — token-by-token Mamba2.step would cost hundreds of kernel
    launches per env step and dominates rollout time. Training uses
    `forward` exclusively (fresh state per window), the kernels'
    best-supported mode.
    """

    def __init__(self, d_model: int, n_layers: int, d_state: int, headdim: int):
        super().__init__()
        # Server-only dependencies: imported here so CPU machines (which use
        # GRUCore) never require the CUDA-only packages.
        from causal_conv1d import causal_conv1d_fn
        from mamba_ssm import Mamba2
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

        self._conv_fn = causal_conv1d_fn
        self._scan_fn = mamba_chunk_scan_combined

        self.layers = nn.ModuleList(
            Mamba2(d_model=d_model, d_state=d_state, headdim=headdim)
            for _ in range(n_layers)
        )
        # _prefill recomposes Mamba2.forward from the layer's submodules; pin
        # the default-config assumptions it relies on so any mamba_ssm config
        # drift fails loudly here instead of silently miscomputing.
        for layer in self.layers:
            assert layer.d_ssm == layer.d_inner, "d_ssm != d_inner unsupported"
            assert layer.rmsnorm and not layer.D_has_hdim, (
                "non-default rmsnorm/D_has_hdim unsupported"
            )
            assert layer.in_proj.out_features == (
                2 * layer.d_ssm + 2 * layer.ngroups * layer.d_state + layer.nheads
            ), "in_proj carries extra MLP channels (d_mlp > 0) — unsupported"

        self.norms = nn.ModuleList(RMSNorm(d_model) for _ in range(n_layers))
        self.norm_f = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer, norm in zip(self.layers, self.norms):
            x = x + layer(norm(x))
        return self.norm_f(x)

    def _prefill(
        self,
        layer,
        x: torch.Tensor,            # (B, L, D)
        conv_state: torch.Tensor,   # (B, conv_dim, d_conv-1)
        ssm_state: torch.Tensor,    # (B, nheads, headdim, d_state) fp32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One Mamba-2 block over a token chunk, continuing from and
        returning the carried (conv, ssm) states. Mirrors Mamba2.forward's
        non-fused path with initial/final state passing."""
        b, l, _ = x.shape
        zxbcdt = layer.in_proj(x)
        z, xBC, dt = torch.split(
            zxbcdt,
            [layer.d_ssm, layer.d_ssm + 2 * layer.ngroups * layer.d_state, layer.nheads],
            dim=-1,
        )
        # The conv kernel only supports carried initial/final states in
        # channel-last layout: (B, D, L) shape with stride(1) == 1, i.e.
        # (B, L, D) memory viewed through a transpose. Materialize (B, L, D)
        # first, then transpose — .transpose().contiguous() would produce the
        # layout the kernel rejects.
        xBC, conv_state = self._conv_fn(
            xBC.contiguous().transpose(1, 2),
            layer.conv1d.weight.squeeze(1),
            bias=layer.conv1d.bias,
            initial_states=conv_state,
            return_final_states=True,
            activation=layer.activation,
        )
        xBC = xBC.transpose(1, 2)
        xs, B, C = torch.split(
            xBC,
            [layer.d_ssm, layer.ngroups * layer.d_state, layer.ngroups * layer.d_state],
            dim=-1,
        )
        y, ssm_state = self._scan_fn(
            xs.view(b, l, layer.nheads, layer.headdim),
            dt,
            -torch.exp(layer.A_log.float()),
            B.view(b, l, layer.ngroups, layer.d_state),
            C.view(b, l, layer.ngroups, layer.d_state),
            chunk_size=layer.chunk_size,
            D=layer.D,
            dt_bias=layer.dt_bias,
            dt_softplus=True,
            dt_limit=layer.dt_limit,
            initial_states=ssm_state,
            return_final_states=True,
        )
        y = layer.norm(y.flatten(-2), z)
        return layer.out_proj(y), conv_state, ssm_state

    def step(
        self, x: torch.Tensor, state: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        # The conv kernel requires conv_state.dtype == its input dtype, and
        # under autocast in_proj emits the autocast dtype while zero_state
        # allocates fp32 — align once per call. ssm_state stays fp32: the
        # scan kernel handles the state dtype independently and returns
        # fp32 final states.
        device_type = x.device.type
        dtype = (
            torch.get_autocast_dtype(device_type)
            if torch.is_autocast_enabled(device_type)
            else x.dtype
        )
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            conv_state, ssm_state = state[i]
            y, conv_state, ssm_state = self._prefill(
                layer, norm(x), conv_state.to(dtype), ssm_state
            )
            state[i] = (conv_state, ssm_state)
            x = x + y
        return self.norm_f(x), state

    def zero_state(self, batch: int, device) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [
            (
                # Channel-last like the states the conv kernel returns: the
                # kernel requires initial_states.stride(1) == 1.
                torch.zeros(
                    batch, layer.d_conv - 1, layer.conv1d.weight.shape[0],
                    device=device, dtype=torch.float32,
                ).transpose(1, 2),
                torch.zeros(
                    batch, layer.nheads, layer.headdim, layer.d_state,
                    device=device, dtype=torch.float32,
                ),
            )
            for layer in self.layers
        ]
