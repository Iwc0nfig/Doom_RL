"""
Rollout throughput probe — measures the real DoomArena.step cost so the match
count can be right-sized to the machine's cores.

The dominant rollout cost is ViZDoom's networked per-tic sync (~16 ms/tic),
NOT Python/IPC: collapsing the per-tic barrier was profiled at 1.00x while
procs <= cores. Per-step wall time stays flat while total processes
(matches * players) <= cores (latency-bound regime), then degrades once cores
saturate. Sweep --matches upward on the target machine and watch
player-steps/s: pick the largest match count before that figure stops rising.

No brain is in the loop, so only env/engine/IPC cost is measured.

Run (from project root, doom env):
    python scripts/profile_rollout.py --matches 1 --players 8 --steps 40
"""

import argparse
import os
import sys
import time
from functools import partial

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from brain.actions import NUM_VIZDOOM_BUTTONS
from enviroment.env import make_player_env
from enviroment.arena import DoomArena


def _build_arena(cfg, port_base, skill):
    ppm = cfg.players_per_match
    factories = [
        partial(make_player_env, cfg, i // ppm, i % ppm, (i % ppm) == 0,
                port_base + (i // ppm), ppm, skill)
        for i in range(cfg.n_envs)
    ]
    return DoomArena(factories, frame_skip=cfg.frame_skip,
                     obs_shape=(cfg.frame_h, cfg.frame_w, 1))


def _random_actions(rng, n):
    """Valid action rows: binary buttons + a turn delta in the 7th slot
    (TURN_LEFT_RIGHT_DELTA), matching enviroment/env.py's button layout."""
    a = rng.integers(0, 2, size=(n, NUM_VIZDOOM_BUTTONS)).astype(np.int32)
    a[:, 6] = rng.integers(-10, 11, size=n)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=1)
    ap.add_argument("--players", type=int, default=8)
    ap.add_argument("--steps", type=int, default=40, help="timed agent steps per round")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--map", type=str, default="map23")
    ap.add_argument("--port-base", type=int, default=8029)
    args = ap.parse_args()

    cfg = Config()
    cfg.players_per_match = args.players
    cfg.n_matches = args.matches
    cfg.n_envs = args.players * args.matches

    arena = _build_arena(cfg, args.port_base, skill=1)
    rng = np.random.default_rng(0)
    try:
        arena.call("set_maps", [args.map])
        arena.reset(seed=42)
        for _ in range(args.warmup):                       # warm the engines
            arena.step(_random_actions(rng, cfg.n_envs))

        total = 0.0
        last_obs = None
        for r in range(args.rounds):
            t0 = time.perf_counter()
            for _ in range(args.steps):
                last_obs = arena.step(_random_actions(rng, cfg.n_envs))[0]
            dt = time.perf_counter() - t0
            total += dt
            print(f"round {r}: {dt / args.steps * 1e3:7.2f} ms/step")

        n = args.rounds * args.steps
        ms = total / n * 1e3
        steps_s = 1e3 / ms
        print(f"\n--- {cfg.n_matches} match x {cfg.players_per_match} players = "
              f"{cfg.n_envs} procs, frame_skip {cfg.frame_skip}, cpu {os.cpu_count()} ---")
        print(f"{ms:7.2f} ms/step | {steps_s:6.1f} agent-steps/s | "
              f"{steps_s * cfg.n_envs:7.1f} player-steps/s")
        exp_shape = (cfg.n_envs, cfg.frame_h, cfg.frame_w, 1)
        print(f"obs shape {last_obs.shape} expected {exp_shape} | mean {last_obs.mean():.2f}")
    finally:
        arena.close()


if __name__ == "__main__":
    main()
