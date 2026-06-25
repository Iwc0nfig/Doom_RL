"""
Classic clipped-surrogate PPO over episode-aligned TBPTT chunks.

Minibatch = cfg.mini_batch_size complete, equal-length episodes (lockstep
waves guarantee equal length). Each minibatch is stacked time-major
(L, B, ...) and walked in bptt_horizon chunks (= two memory windows): the
memory tokens carry (detached) from chunk to chunk — the chunk-internal
write keeps its gradient, realising the one-window lookback — each chunk
backward() accumulates gradients weighted by its share of the episode, and
the optimizer steps once per minibatch. VRAM is therefore bounded by one
chunk's activations.

Frames travel as uint8 and are normalised to [0, 1] fp32 on the device per
chunk. On CUDA the forward runs under bfloat16 autocast; the brain's
numerical contract returns log-probs / entropies / values in fp32, so the
ratio, losses, and KL diagnostics are exact regardless.

Advantages are normalised per minibatch (mini_batch_size * episode_steps
samples — plenty for stable statistics).
"""

import numpy as np
import torch
import torch.nn.functional as F

from config import Config
from brain.actions import MODE_ENGAGE_MIN, MODE_IDX
from train.buffer import Episode, RolloutBuffer


def _stack(episodes: list[Episode], attr: str) -> torch.Tensor:
    """Stack one field of a minibatch time-major: (L, B, ...)."""
    return torch.stack([getattr(ep, attr) for ep in episodes], dim=1)


def ppo_update(
    brain: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    cfg: Config,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    """One full PPO update over every completed episode in the buffer.

    Returns averaged diagnostics (policy/value loss, entropy, approx KL,
    clip fraction, grad norm).
    """
    brain.train()
    use_amp = device.type == "cuda"
    horizon = cfg.bptt_horizon
    clip = cfg.clip_range

    totals = {
        "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
        "aim_loss": 0.0, "engage_rate": 0.0,
        "approx_kl": 0.0, "clip_frac": 0.0, "grad_norm": 0.0,
        "adv_std": 0.0,  # TEMP diagnostic: raw advantage spread (pre-norm)
    }
    n_chunks_seen = 0
    n_minibatches = 0

    for episodes in buffer.iter_minibatches(cfg.mini_batch_size, cfg.n_epochs, rng):
        lengths = {ep.length for ep in episodes}
        if len(lengths) != 1:
            raise ValueError(f"PPO minibatch with unequal episode lengths: {sorted(lengths)}")
        length = lengths.pop()
        if length % horizon != 0:
            raise ValueError(
                f"episode length {length} is not a multiple of bptt_horizon {horizon}"
            )
        batch = len(episodes)

        # Non-frame fields are small — move whole episodes to device once.
        prev_actions = _stack(episodes, "prev_actions").to(device)   # (L, B, 5)
        prev_rewards = _stack(episodes, "prev_rewards").to(device)   # (L, B)
        actions = _stack(episodes, "actions").to(device)             # (L, B, 5)
        old_logp = _stack(episodes, "old_logp").to(device)           # (L, B)
        returns = _stack(episodes, "returns").to(device)             # (L, B)
        adv = _stack(episodes, "advantages").to(device)              # (L, B)
        totals["adv_std"] += float(adv.std())  # TEMP diagnostic (pre-norm)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        mem = brain.initial_memory(batch, device)
        optimizer.zero_grad(set_to_none=True)

        for t0 in range(0, length, horizon):
            t1 = t0 + horizon
            # Frames are the heavy field: stack/copy only one chunk at a time.
            frames = (
                torch.stack([ep.frames[t0:t1] for ep in episodes], dim=1)
                .to(device, non_blocking=True)
                .to(torch.float32)
                .div_(255.0)
            )                                                        # (T, B, 1, H, W)

            with torch.autocast(device.type, dtype=cfg.amp_dtype, enabled=use_amp):
                logp, entropy, values, mem, aim_logp = brain.evaluate(
                    frames,
                    prev_actions[t0:t1],
                    prev_rewards[t0:t1],
                    actions[t0:t1],
                    mem,
                )
            mem = mem.detach()  # truncate BPTT at the chunk boundary

            logratio = logp - old_logp[t0:t1]
            ratio = logratio.exp()
            a = adv[t0:t1]
            policy_loss = torch.max(
                -a * ratio,
                -a * torch.clamp(ratio, 1.0 - clip, 1.0 + clip),
            ).mean()
            value_loss = F.mse_loss(values, returns[t0:t1])
            entropy_bonus = entropy.sum(-1).mean()  # SUMMED explored-head entropy

            # Deterministic aim is trained off-policy by advantage-weighted CE
            # (self-imitation), restricted to the steps the agent actually
            # engaged (mode = aim_hold or aim_fire): push probability toward the
            # taken aim bin scaled by the (kill-driven) advantage. No clip, no
            # entropy — aim is not explored.
            engage_mask = (actions[t0:t1][..., MODE_IDX] >= MODE_ENGAGE_MIN).float()
            aim_loss = (
                -(a * engage_mask * aim_logp).sum() / engage_mask.sum().clamp(min=1.0)
            )

            loss = (
                policy_loss
                + cfg.vf_coef * value_loss
                - cfg.ent_coef * entropy_bonus
                + cfg.aim_coef * aim_loss
            )
            # Scale so the accumulated minibatch gradient is the mean over
            # all L*B timesteps, not the sum of per-chunk means.
            (loss * (horizon / length)).backward()

            with torch.no_grad():
                totals["policy_loss"] += policy_loss.item()
                totals["value_loss"] += value_loss.item()
                totals["entropy"] += entropy_bonus.item()
                totals["aim_loss"] += aim_loss.item()
                totals["engage_rate"] += engage_mask.mean().item()
                totals["approx_kl"] += ((ratio - 1.0) - logratio).mean().item()
                totals["clip_frac"] += ((ratio - 1.0).abs() > clip).float().mean().item()
            n_chunks_seen += 1

        grad_norm = torch.nn.utils.clip_grad_norm_(
            brain.parameters(), cfg.max_grad_norm
        )
        optimizer.step()
        totals["grad_norm"] += float(grad_norm)
        n_minibatches += 1

    metrics = {
        k: v / n_chunks_seen for k, v in totals.items()
        if k not in ("grad_norm", "adv_std")
    }
    # grad_norm and the TEMP adv_std diagnostic are per-minibatch, not per-chunk.
    metrics["grad_norm"] = totals["grad_norm"] / max(n_minibatches, 1)
    metrics["adv_std"] = totals["adv_std"] / max(n_minibatches, 1)
    return metrics
