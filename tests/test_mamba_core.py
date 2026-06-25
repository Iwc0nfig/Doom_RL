"""
Mamba2Core parity tests — SERVER ONLY (CUDA + mamba_ssm), auto-skipped on the
local CPU machine.

The training path only ever uses fresh-state forward() (its best-supported
kernel mode); the rollout path threads carried state token-by-token through
Mamba2.step. These tests pin the contract between the two: stepping over
arbitrary splits of a sequence must reproduce the single forward over the
concatenation, both in plain fp32 and under bf16 autocast (the exact
configuration act() runs in, including the fp32-allocated state caches).

Run on the server:  python -m pytest tests/test_mamba_core.py -q
"""

import pytest
import torch

cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Mamba2Core needs CUDA kernels"
)

# Real-model dimensions (config.py defaults).
D_MODEL, N_LAYERS, D_STATE, HEADDIM = 256, 4, 64, 64
BATCH = 2
# Rollout-shaped splits: window start (18 mem + 21 frame tokens), plain
# frames, then the write queries — mirrors act()'s call pattern with the
# 4x5-grid encoder (20 spatial cells + 1 readout per frame).
SPLITS = (39, 21, 21, 18)


def _make_core_and_input(seed: int = 0):
    pytest.importorskip("mamba_ssm")
    from brain.core import Mamba2Core

    torch.manual_seed(seed)
    core = Mamba2Core(D_MODEL, N_LAYERS, D_STATE, HEADDIM).cuda().eval()
    x = torch.randn(BATCH, sum(SPLITS), D_MODEL, device="cuda")
    return core, x


def _step_over_splits(core, x):
    state = core.zero_state(BATCH, x.device)
    outs, t0 = [], 0
    for length in SPLITS:
        out, state = core.step(x[:, t0 : t0 + length], state)
        outs.append(out)
        t0 += length
    return torch.cat(outs, dim=1)


@cuda_required
def test_step_matches_forward_fp32():
    core, x = _make_core_and_input()
    with torch.no_grad():
        ref = core(x)
        out = _step_over_splits(core, x)
    torch.testing.assert_close(out, ref, atol=2e-3, rtol=2e-3)


@cuda_required
def test_step_matches_forward_bf16_autocast():
    """The exact rollout configuration: fp32 weights + fp32-allocated state
    caches under bf16 autocast (this is the path that needs the conv-state
    dtype alignment in Mamba2Core.step)."""
    core, x = _make_core_and_input(seed=1)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref = core(x)
        out = _step_over_splits(core, x)
    torch.testing.assert_close(
        out.float(), ref.float(), atol=1e-1, rtol=1e-1
    )
