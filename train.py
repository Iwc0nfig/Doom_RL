"""
V4 Training Entry Point.

Usage:
    python train.py                     # start combat training at the first curriculum stage
    python train.py --resume            # resume combat training from checkpoint
    python train.py --n_envs 16         # override env count
"""

import argparse
import torch

from config import Config
from train.trainer import Trainer
from brain import TinyBrain


def main():
    parser = argparse.ArgumentParser(description="Doom V4 — Windowed Mamba Agent")
    parser.add_argument("--resume", action="store_true", help="Resume combat training from checkpoint")
    parser.add_argument("--n_envs", type=int, default=None, help="Number of parallel envs")
    parser.add_argument("--visual_lr", type=float, default=None, help="Visual encoder LR")
    parser.add_argument("--temporal_lr", type=float, default=None, help="Temporal backbone LR")
    parser.add_argument("--step_budget", type=int, default=None, help="Steps per PPO update")
    parser.add_argument("--total_timesteps", type=int, default=None, help="Total training steps")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--server", action="store_true", help="Training on server or not")
    parser.add_argument(
        "--tiny", action="store_true",
        help="Use TinyBrain (CPU-only smoke test). Shrinks n_envs / step_budget / "
             "total_timesteps so an LLM can verify a full episode in seconds.",
    )
    args = parser.parse_args()

    cfg = Config()

    if args.tiny:
        # Smoke test: confirm the pipeline runs end-to-end (lockstep wave ->
        # PPO update -> buffer clear, twice) in seconds on CPU. Accuracy is
        # irrelevant. Geometry shrinks but keeps the invariants: episode_steps
        # is a multiple of bptt_horizon = 2 * window_steps, step_budget =
        # n_episodes * episode_steps, n_episodes a multiple of n_envs.
        # 32-step episodes = 4 memory windows. Self-play needs a real match, so
        # the smallest valid match is 2 players (1 host + 1 join) = 1 match =
        # n_envs 2; both slots are learners, so one wave = 2 episodes = one
        # update. Distinct port base avoids clashing with manual smoke runs.
        cfg.players_per_match = 2
        cfg.n_matches = 1
        cfg.n_envs = 2
        cfg.n_episodes = 2
        cfg.mp_port_base = 6029
        # Pure mirror self-play: both slots are learners (no in-rollout
        # opponents), so the smoke exercises all-slots training + the per-bot
        # temperature ramp. The pool still seeds an ancestor for validation.
        cfg.n_snapshot_slots_per_match = 0
        cfg.snapshot_save_interval_updates = 1   # save a snapshot every update
        # Isolated pool so the smoke test's TinyBrain snapshots never land in the
        # real run's pool (mixing architectures crashes eval's load_state_dict).
        cfg.pool_dir = "./outs/pool_tiny/"
        # Run the 1-vs-(P-1) min-K/D validation probe every update on a tiny match.
        cfg.eval_interval_updates = 1
        cfg.eval_n_matches = 1
        cfg.eval_steps = 16
        cfg.eval_port_base = 7029
        cfg.val_n_opponents = 1
        cfg.window_steps = 8
        cfg.bptt_horizon = 16
        cfg.episode_steps = 32
        cfg.step_budget = 64
        cfg.mini_batch_size = 1
        cfg.n_epochs = 1
        cfg.total_timesteps = 128
        # TinyBrain supplies its own width/core; this only satisfies validate().
        cfg.d_model = 64


    # Apply CLI overrides
    if args.n_envs is not None:
        cfg.n_envs = args.n_envs
    if args.visual_lr is not None:
        cfg.visual_lr = args.visual_lr
    if args.temporal_lr is not None:
        cfg.temporal_lr = args.temporal_lr
    if args.step_budget is not None:
        cfg.step_budget = args.step_budget
    if args.total_timesteps is not None:
        cfg.total_timesteps = args.total_timesteps
    if args.seed is not None:
        cfg.seed = args.seed

    # Seed everything
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    brain_cls = TinyBrain if args.tiny else None
    trainer = Trainer(cfg, resume=args.resume, server=args.server, brain_cls=brain_cls)
    trainer.train()


if __name__ == "__main__":
    main()
