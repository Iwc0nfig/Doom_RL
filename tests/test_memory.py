"""
Memory-orchestrator correctness tests (CPU, TinyBrain/GRUCore).

These pin the three properties PPO correctness rests on:

1. Recomputation determinism — evaluate() replaying an episode in TBPTT
   chunks from initial_memory() reproduces the rollout-time log-probs,
   values, and memory trajectory exactly (fp32 CPU). This is the linchpin:
   old_logp in the buffer comes from act(), the ratio denominator at epoch 0
   must match.
2. Window isolation — with the write gate forced to retain, perturbing
   window k's frames leaves window k+1's outputs untouched: the core state
   really resets at the boundary and memory is the only cross-window channel.
3. End-to-end gradients — the PPO loss reaches every CNN parameter (the
   encoder trains through the core) and the memory write path
   (mem_init / write_queries / write_gate) inside a two-window chunk.
"""

import torch
import torch.nn.functional as F

from config import Config
from brain.actions import ACTION_COL_SIZES, NUM_ACTION_COLS
from brain.tiny_brain import TinyBrain

FRAME_H, FRAME_W = 32, 32   # tiny encoder pools adaptively; small = fast


def _tiny_cfg() -> Config:
    cfg = Config()
    cfg.n_envs = 2
    cfg.n_episodes = 2
    cfg.window_steps = 8
    cfg.bptt_horizon = 16
    cfg.episode_steps = 32
    cfg.step_budget = cfg.episode_steps * cfg.n_episodes
    cfg.validate()
    return cfg


def _make_brain(cfg: Config, seed: int = 0) -> TinyBrain:
    torch.manual_seed(seed)
    return TinyBrain(cfg)


def _synthetic_episode(cfg: Config, batch: int, seed: int = 1):
    """Random frames/rewards shaped exactly like one lockstep episode."""
    g = torch.Generator().manual_seed(seed)
    t = cfg.episode_steps
    frames = torch.rand(t, batch, 1, FRAME_H, FRAME_W, generator=g)
    rewards = torch.randn(t, batch, generator=g)
    return frames, rewards


def test_recompute_matches_rollout():
    cfg = _tiny_cfg()
    brain = _make_brain(cfg)
    batch = cfg.n_envs
    frames, rewards = _synthetic_episode(cfg, batch)

    # --- rollout pass, mirroring Trainer._collect_wave ---
    state = brain.initial_state(batch, "cpu")
    prev_action = torch.zeros(batch, NUM_ACTION_COLS, dtype=torch.int64)
    prev_reward = torch.zeros(batch)
    roll_logp, roll_value, roll_actions = [], [], []
    mem_at_chunk = {}  # memory entering each TBPTT chunk
    for t in range(cfg.episode_steps):
        if t % cfg.bptt_horizon == 0:
            mem_at_chunk[t] = state.mem.clone()
        actions, logp, value, state = brain.act(
            frames[t], prev_action, prev_reward, state
        )
        roll_logp.append(logp)
        roll_value.append(value)
        roll_actions.append(actions)
        prev_action = actions
        prev_reward = rewards[t]

    roll_logp = torch.stack(roll_logp)
    roll_value = torch.stack(roll_value)
    actions = torch.stack(roll_actions)                       # (T, B, NUM_ACTION_COLS)
    prev_actions = torch.cat([torch.zeros_like(actions[:1]), actions[:-1]])
    prev_rewards = torch.cat([torch.zeros_like(rewards[:1]), rewards[:-1]])

    # --- training pass, mirroring ppo_update's chunk walk ---
    mem = brain.initial_memory(batch, "cpu")
    ev_logp, ev_value = [], []
    with torch.no_grad():
        for t0 in range(0, cfg.episode_steps, cfg.bptt_horizon):
            t1 = t0 + cfg.bptt_horizon
            torch.testing.assert_close(
                mem, mem_at_chunk[t0], atol=1e-5, rtol=0,
                msg=f"memory entering chunk at t={t0} diverged from rollout",
            )
            logp, _, values, mem, _ = brain.evaluate(
                frames[t0:t1], prev_actions[t0:t1], prev_rewards[t0:t1],
                actions[t0:t1], mem,
            )
            ev_logp.append(logp)
            ev_value.append(values)

    torch.testing.assert_close(torch.cat(ev_logp), roll_logp, atol=1e-4, rtol=0)
    torch.testing.assert_close(torch.cat(ev_value), roll_value, atol=1e-4, rtol=0)


def test_window_isolation_with_retain_gate():
    cfg = _tiny_cfg()
    batch = cfg.n_envs
    w = cfg.window_steps
    chunk = cfg.bptt_horizon
    g = torch.Generator().manual_seed(2)
    frames = torch.rand(chunk, batch, 1, FRAME_H, FRAME_W, generator=g)
    prev_actions = torch.zeros(chunk, batch, NUM_ACTION_COLS, dtype=torch.int64)
    prev_rewards = torch.zeros(chunk, batch)
    actions = torch.stack(
        [torch.randint(0, k, (chunk, batch), generator=g) for k in ACTION_COL_SIZES],
        dim=-1,
    )
    perturbed = frames.clone()
    perturbed[:w] = torch.rand(w, batch, 1, FRAME_H, FRAME_W, generator=g)

    def run(brain):
        with torch.no_grad():
            return brain.evaluate(
                frames, prev_actions, prev_rewards, actions,
                brain.initial_memory(batch, "cpu"),
            ), brain.evaluate(
                perturbed, prev_actions, prev_rewards, actions,
                brain.initial_memory(batch, "cpu"),
            )

    # Gate forced to retain: window 0's write cannot reach window 1, and the
    # core state resets at the boundary — window 1 must be bit-identical.
    brain = _make_brain(cfg)
    with torch.no_grad():
        brain.write_gate.weight.zero_()
        brain.write_gate.bias.fill_(-100.0)
    (base, _, base_v, _, _), (pert, _, pert_v, _, _) = run(brain)
    assert not torch.equal(base[:w], pert[:w]), "perturbation had no effect at all"
    torch.testing.assert_close(base[w:], pert[w:], atol=0, rtol=0)
    torch.testing.assert_close(base_v[w:], pert_v[w:], atol=0, rtol=0)

    # Positive control — normal gate: the write carries the perturbation into
    # window 1, so its outputs must differ (memory is a live channel).
    brain = _make_brain(cfg)
    (base, _, _, _, _), (pert, _, _, _, _) = run(brain)
    assert not torch.equal(base[w:], pert[w:]), (
        "window 1 ignored the memory write — the cross-window channel is dead"
    )


def test_gradients_reach_cnn_and_write_path():
    cfg = _tiny_cfg()
    brain = _make_brain(cfg)
    batch = cfg.n_envs
    chunk = cfg.bptt_horizon
    g = torch.Generator().manual_seed(3)
    frames = torch.rand(chunk, batch, 1, FRAME_H, FRAME_W, generator=g)
    prev_actions = torch.zeros(chunk, batch, NUM_ACTION_COLS, dtype=torch.int64)
    prev_rewards = torch.randn(chunk, batch, generator=g)
    actions = torch.stack(
        [torch.randint(0, k, (chunk, batch), generator=g) for k in ACTION_COL_SIZES],
        dim=-1,
    )

    logp, entropy, values, mem, aim_logp = brain.evaluate(
        frames, prev_actions, prev_rewards, actions,
        brain.initial_memory(batch, "cpu"),
    )
    loss = logp.mean() + F.mse_loss(values, torch.zeros_like(values)) \
        + entropy.sum(-1).mean() + aim_logp.mean()
    loss.backward()

    for name, param in brain.named_parameters():
        if name.startswith("visual."):
            assert param.grad is not None and param.grad.abs().sum() > 0, (
                f"CNN parameter {name} got no gradient — encoder not trained "
                f"end-to-end through the core"
            )
    for name in ("mem_init", "write_queries", "write_gate.weight", "write_gate.bias"):
        param = dict(brain.named_parameters())[name]
        assert param.grad is not None and param.grad.abs().sum() > 0, (
            f"memory parameter {name} got no gradient — the chunk-internal "
            f"write is not attached"
        )
