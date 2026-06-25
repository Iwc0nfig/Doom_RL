"""
Phase 1 validation — drive 8 real DoomEnv instances through one multiplayer
episode (throwaway). Unlike tests/mp_smoke.py (which talks to ViZDoom directly),
this exercises the rewritten enviroment/env.py: its multiplayer _build_game,
_start_episode_safely reset, FRAGCOUNT-delta kill counting, DEATHCOUNT/DAMAGE
deltas, and the on-death safe-respawn warp.

Each of N processes owns one DoomEnv (slot 0 = host, rest join), calls reset(),
then steps episode_steps times with random actions. The trainer drives these via
DoomArena (process-based orchestration); here independent process loops are
enough to prove the env's reset/step contract works in a live networked match.

PASS = every player resets, completes the full step budget (truncates by step
count), returns (120,160,1) uint8 obs and the three info deltas, with no errors.
Frags/deaths/damage are reported; a frag is a bonus given random play.

Run:
    python tests/env_mp_test.py                  # 8 players, 256 steps
    python tests/env_mp_test.py --players 4 --steps 128 --port 5050
"""

import argparse
import multiprocessing as mp
import os
import sys

import numpy as np

# Make the project root importable when run as `python tests/env_mp_test.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config            # noqa: E402
from enviroment.env import DoomEnv   # noqa: E402


def _worker(slot: int, is_host: bool, port: int, n_players: int, steps: int,
            doom_map: str, result_q: mp.Queue) -> None:
    res = {
        "slot": slot, "is_host": is_host, "reset_ok": False, "steps": 0,
        "obs_shape": None, "obs_dtype": None, "kills": 0, "deaths": 0,
        "damage": 0, "full_budget": False, "error": None,
    }
    env = None
    try:
        cfg = Config()
        cfg.episode_steps = steps
        env = DoomEnv(
            cfg, match_id=0, slot_idx=slot, is_host=is_host, port=port,
            players_per_match=n_players, connect_timeout=8000,
            skill=1, frame_skip=cfg.frame_skip,
        )
        env.set_maps([doom_map])

        obs, info = env.reset()
        res["reset_ok"] = True
        res["obs_shape"] = tuple(obs.shape)
        res["obs_dtype"] = str(obs.dtype)

        rng = np.random.default_rng(2000 + slot)
        for t in range(steps):
            action = rng.integers(0, 2, size=8).tolist()
            action[0] = int(rng.random() < 0.5)  # ATTACK bias for possible frags
            action[2] = int(rng.random() < 0.7)  # MOVE_FORWARD bias
            action[7] = 1                         # SPEED on
            obs, reward, terminated, truncated, info = env.step(action)
            res["steps"] = t + 1
            res["kills"] += int(info["kills_this_step"])
            res["deaths"] += int(info["deaths_this_step"])
            res["damage"] += int(info["damage_taken_this_step"])
            if truncated:
                break
        res["full_budget"] = res["steps"] >= steps
    except Exception as exc:  # noqa: BLE001 — report any failure verbatim
        import traceback
        res["error"] = f"{type(exc).__name__}: {exc}"
        res["tb"] = traceback.format_exc()
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        result_q.put(res)


def main() -> int:
    ap = argparse.ArgumentParser(description="DoomEnv multiplayer episode test")
    ap.add_argument("--players", type=int, default=8)
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--port", type=int, default=5029)
    ap.add_argument("--map", type=str, default="map01")
    args = ap.parse_args()

    ctx = mp.get_context("spawn")
    result_q: mp.Queue = ctx.Queue()
    procs = []
    for slot in range(args.players):
        p = ctx.Process(
            target=_worker,
            args=(slot, slot == 0, args.port, args.players, args.steps,
                  args.map, result_q),
            daemon=True,
        )
        procs.append(p)

    procs[0].start()           # host first so the server is listening
    for p in procs[1:]:
        p.start()

    results = [result_q.get() for _ in procs]
    for p in procs:
        p.join(timeout=10)

    results.sort(key=lambda r: r["slot"])
    print("\n=== DoomEnv multiplayer episode results ===")
    for r in results:
        role = "host" if r["is_host"] else "join"
        print(
            f"  slot {r['slot']:>2} [{role}] reset={r['reset_ok']!s:>5} "
            f"steps={r['steps']:>4} obs={r['obs_shape']} {r['obs_dtype']} "
            f"kills={r['kills']:>3} deaths={r['deaths']:>3} dmg={r['damage']:>4} "
            f"err={r['error']}"
        )
        if r["error"] is not None and "tb" in r:
            print(r["tb"])

    no_errors = all(r["error"] is None for r in results)
    all_reset = all(r["reset_ok"] for r in results)
    all_full = all(r["full_budget"] for r in results)
    good_obs = all(
        r["obs_shape"] == (120, 160, 1) and r["obs_dtype"] == "uint8"
        for r in results
    )
    any_frag = any(r["kills"] > 0 for r in results)

    print("\n--- checks ---")
    print(f"  no worker errors:            {no_errors}")
    print(f"  all reset:                   {all_reset}")
    print(f"  all completed {args.steps} steps:   {all_full}")
    print(f"  obs (120,160,1) uint8:       {good_obs}")
    print(f"  frag observed (bonus):       {any_frag}")

    ok = no_errors and all_reset and all_full and good_obs
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
