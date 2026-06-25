"""
Combat reward shaping.

All combat reward shaping is computed OUTSIDE the env (the env always returns
reward 0) as vectorised post-processing on batched game variables. Waves are
strictly lockstep — every env plays a fixed-length episode in perfect
synchrony — so per-step events form clean (L, n) matrices and each channel is a
single vectorised pass with no per-env Python loop.

There is no episode-outcome term. Three dense channels are summed downstream into
the advantages/returns (one shared value head):
- kills: +kill_reward per kill, decayed backward at the kill lambda (primary,
  long-horizon signal).
- damage taken: -damage/damage_norm per step (100 HP -> -1), decayed backward
  at a tighter damage lambda so the penalty stays local to the hit.
- damage dealt: +damage/damage_norm per step at lambda 0 (no backward spreading)
  — a dense immediate bonus that raises positive-reward density without competing
  with the kill channel's credit assignment.
All are produced by event_return, which is generic over the sign of its input.
"""

import numpy as np


def event_return(step_events, decay):
    """Backward-discounted event credit, vectorised over envs.

    G[t] = step_events[t] + decay * G[t+1], with G[L] = 0. An event of value v
    at step k therefore adds v*decay^(k-t) to every earlier step t<=k and 0 to
    steps after k — a local bump that decays into the steps leading up to it.
    Works for positive (kill) or negative (damage penalty) inputs alike.

    step_events: (L, n) per-step event values. Generic over trailing dims, so a
    1-D (L,) input also works. Returns the same shape as float32.
    """
    step_events = np.asarray(step_events, dtype=np.float32)
    out = np.empty_like(step_events)
    g = np.zeros(step_events.shape[1:], dtype=np.float32)
    for t in range(step_events.shape[0] - 1, -1, -1):
        g = step_events[t] + decay * g
        out[t] = g
    return out
