"""
Episode-aligned rollout storage for recurrent PPO.

In-flight steps accumulate per env as raw uint8 frames and python scalars
(appends only — no per-step tensor work). When an episode finishes it is
materialised ONCE: frames stay uint8 (normalised to [0, 1] on the GPU per
TBPTT chunk during the update — 4x less CPU RAM than fp32), GAE over the
whole episode, prev-action/-reward derived by shifting.

All envs run fixed-length episodes in lockstep, so one wave of n_envs
episodes completes per PPO update and every update boundary is an episode
boundary: the GRU always starts from a zero hidden state, episodes never
span updates, and behaviour log-probs are never stale.

GAE bootstrap: the episode end is a true terminal (AlphaZero-style win/loss
outcome), so finish_episode is called with truncated=False — no value
bootstrap (next_value = 0) and the terminal +1/-1 is the exact return. A
death mid-episode is just a respawn, not a value boundary.
"""

from dataclasses import dataclass

import numpy as np
import torch

from config import Config
from brain.actions import NUM_ACTION_COLS


@dataclass(frozen=True)
class EpisodeStats:
    ep_return: float
    length: int
    kills: int
    truncated: bool


@dataclass
class Episode:
    """One completed episode, CPU tensors, time-major."""
    frames: torch.Tensor        # (L, 1, H, W) uint8 — normalised on GPU per chunk
    actions: torch.Tensor       # (L, NUM_ACTION_COLS) int64 — explored heads + aim col
    prev_actions: torch.Tensor  # (L, NUM_ACTION_COLS) int64, row 0 = zeros
    prev_rewards: torch.Tensor  # (L,) float32, row 0 = zero
    old_logp: torch.Tensor      # (L,) float32 — behaviour policy log-prob
    advantages: torch.Tensor    # (L,) float32 — raw GAE (normalised later)
    returns: torch.Tensor       # (L,) float32 — advantages + values
    length: int


class _EnvAccumulator:
    """Per-env in-flight episode: cheap appends only."""

    __slots__ = ("frames", "actions", "logps", "values", "rewards", "kills")

    def __init__(self):
        self.reset()

    def reset(self):
        self.frames: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.logps: list[float] = []
        self.values: list[float] = []
        self.rewards: list[float] = []
        self.kills: int = 0


class RolloutBuffer:
    def __init__(self, cfg: Config, n_envs: int):
        self.cfg = cfg
        self._accs = [_EnvAccumulator() for _ in range(n_envs)]
        self._completed: list[Episode] = []
        self._completed_steps = 0

    # ------------------------------------------------------------------
    # Rollout side
    # ------------------------------------------------------------------

    def add(
        self,
        env_idx: int,
        frame_u8: np.ndarray,   # (H, W, 1) uint8 — the obs the action saw
        action: np.ndarray,     # (NUM_ACTION_COLS,) int — explored heads + aim col
        logp: float,
        value: float,
        reward: float,
        kills: int,
    ):
        acc = self._accs[env_idx]
        acc.frames.append(frame_u8)
        acc.actions.append(action)
        acc.logps.append(logp)
        acc.values.append(value)
        acc.rewards.append(reward)
        acc.kills += kills

    def finish_episode(
        self, env_idx: int, truncated: bool, event_returns: np.ndarray
    ) -> EpisodeStats:
        """Materialise the env's in-flight episode and queue it for PPO."""
        acc = self._accs[env_idx]
        length = len(acc.frames)
        if length == 0:
            raise ValueError(f"finish_episode on empty accumulator (env {env_idx})")

        rewards = np.asarray(acc.rewards, dtype=np.float32)
        values = np.asarray(acc.values, dtype=np.float32)

        cfg = self.cfg
        advantages = np.empty(length, dtype=np.float32)
        next_value = values[-1] if truncated else 0.0
        last_adv = 0.0
        for t in range(length - 1, -1, -1):
            delta = rewards[t] + cfg.gamma * next_value - values[t]
            last_adv = delta + cfg.gamma * last_adv
            advantages[t] = last_adv
            next_value = values[t]

        # Fold in the dense per-kill event return. Adding it here (before
        # adv_t/returns are built) carries it into BOTH advantages and returns
        # = adv_t + values, so the shared value head learns the combined return
        # and advantage = returns - values stays consistent.
        advantages += event_returns

        frames = (
            torch.from_numpy(np.stack(acc.frames))   # (L, H, W, 1) uint8
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        actions = torch.from_numpy(
            np.stack(acc.actions).astype(np.int64, copy=False)
        )
        prev_actions = torch.zeros_like(actions)
        prev_actions[1:] = actions[:-1]
        prev_rewards = torch.zeros(length, dtype=torch.float32)
        prev_rewards[1:] = torch.from_numpy(rewards[:-1])
        adv_t = torch.from_numpy(advantages)

        self._completed.append(Episode(
            frames=frames,
            actions=actions,
            prev_actions=prev_actions,
            prev_rewards=prev_rewards,
            old_logp=torch.from_numpy(np.asarray(acc.logps, dtype=np.float32)),
            advantages=adv_t,
            returns=adv_t + torch.from_numpy(values),
            length=length,
        ))
        self._completed_steps += length

        stats = EpisodeStats(
            ep_return=float(rewards.sum()),
            length=length,
            kills=acc.kills,
            truncated=truncated,
        )
        acc.reset()
        return stats

    # ------------------------------------------------------------------
    # Training side
    # ------------------------------------------------------------------

    @property
    def completed_steps(self) -> int:
        return self._completed_steps

    @property
    def num_completed(self) -> int:
        return len(self._completed)

    def iter_minibatches(
        self,
        mini_batch_size: int,
        n_epochs: int,
        rng: np.random.Generator,
    ):
        """Yield lists of Episodes: shuffled each epoch, mini_batch_size per
        optimizer step (the last minibatch of an epoch may be smaller)."""
        n = len(self._completed)
        indices = np.arange(n)
        for _ in range(n_epochs):
            rng.shuffle(indices)
            for start in range(0, n, mini_batch_size):
                yield [self._completed[j] for j in indices[start:start + mini_batch_size]]

    def clear_completed(self):
        """Drop trained episodes after the PPO update."""
        self._completed.clear()
        self._completed_steps = 0
