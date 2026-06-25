"""
Phase 0 — ViZDoom networked-multiplayer de-risking smoke test (throwaway).

Self-play in Doom requires REAL networked multiplayer: one `-host N` process
plus N-1 `-join` processes, all in the same match. This is the single biggest
risk in the self-play rework, so this script proves it in isolation BEFORE the
trainer depends on it. No trainer, no brain, no GPU — CPU only.

What it checks (one match, default 8 players):
  1. Handshake     — all N players complete `game.init()` (the host blocks until
                     every join connects), proving connection + port handling.
  2. Tic-sync      — every player advances the same number of tics without a
                     hang or crash (multiplayer PLAYER mode blocks make_action
                     until all players submit an action each tic, so reaching
                     the target tic count in every process IS the sync proof).
  3. Respawn       — with sv_forcerespawn the engine revives dead players inside
                     the episode; each worker reports it saw itself alive again
                     after dying.
  4. Scoring       — FRAGCOUNT / DEATHCOUNT are readable per player. With random
                     play an actual frag is unlikely in a short run, so a frag
                     is reported as a bonus, not required to pass.

Run:
    python tests/mp_smoke.py                 # 8 players, 600 tics
    python tests/mp_smoke.py --players 4 --tics 400 --port 5040

Game build mirrors enviroment/env.py (dwango5.wad, deathmatch.cfg, GRAY8
160x120, same button set) so this exercises the real assets, differing only in
the host/join multiplayer args that Phase 1 will fold into the env.
"""

import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import vizdoom as vzd

# Mirror env.py: project root is the parent of this tests/ dir.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Same 8 buttons and order as env.py / brain.actions.
_BUTTONS = [
    vzd.Button.ATTACK,
    vzd.Button.USE,
    vzd.Button.MOVE_FORWARD,
    vzd.Button.MOVE_BACKWARD,
    vzd.Button.MOVE_LEFT,
    vzd.Button.MOVE_RIGHT,
    vzd.Button.TURN_LEFT_RIGHT_DELTA,
    vzd.Button.SPEED,
]
_NUM_BUTTONS = len(_BUTTONS)


def _build_game(*, is_host: bool, port: int, n_players: int,
                connect_timeout: int, doom_map: str,
                episode_timeout_tics: int) -> vzd.DoomGame:
    """Build one player's DoomGame with multiplayer host/join args.

    Host opens a server expecting `n_players` and never sees -nomonsters cut the
    match short; joins dial into 127.0.0.1:port. Everything else matches env.py's
    fixed-duration deathmatch setup.
    """
    game = vzd.DoomGame()
    game.load_config(vzd.scenarios_path + "/deathmatch.cfg")
    game.set_doom_scenario_path(os.path.join(_PROJECT_ROOT, "dwango5.wad"))
    game.set_doom_map(doom_map)
    game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
    game.set_screen_format(vzd.ScreenFormat.GRAY8)
    game.set_available_buttons(_BUTTONS)
    game.set_available_game_variables([
        vzd.GameVariable.HEALTH,
        vzd.GameVariable.FRAGCOUNT,
        vzd.GameVariable.DEATHCOUNT,
    ])
    # Explicit timeout so the match lasts the whole run; deathmatch.cfg's default
    # would otherwise end the episode early and desync the per-player tic counts.
    game.set_episode_timeout(episode_timeout_tics)

    if is_host:
        game.add_game_args(
            f"-host {n_players} -port {port} -deathmatch "
            f"+viz_connect_timeout {connect_timeout} "
            "+timelimit 0 +sv_noexit 1 +sv_forcerespawn 1 "
            "+sv_respawnprotect 1 +viz_respawn_delay 0 +sv_cheats 1"
        )
    else:
        game.add_game_args(
            f"-join 127.0.0.1:{port} "
            f"+viz_connect_timeout {connect_timeout}"
        )
    # Distinct in-match name per player (handy when reading logs).
    game.add_game_args(f"+name P{port}_{'host' if is_host else 'join'}")

    game.set_mode(vzd.Mode.PLAYER)
    game.set_window_visible(False)
    game.set_sound_enabled(False)
    game.set_console_enabled(False)
    return game


def _player_worker(slot_idx: int, is_host: bool, port: int, n_players: int,
                   n_tics: int, connect_timeout: int, doom_map: str,
                   result_q: mp.Queue) -> None:
    """One networked player: connect, then step in lockstep with biased-random
    actions, respawning on death. Reports a result dict on the queue."""
    res = {
        "slot": slot_idx, "is_host": is_host, "connected": False,
        "tics": 0, "max_frags": 0, "deaths": 0, "saw_respawn": False,
        "world_time": 0, "error": None,
    }
    game = None
    try:
        game = _build_game(
            is_host=is_host, port=port, n_players=n_players,
            connect_timeout=connect_timeout, doom_map=doom_map,
            # Generous headroom: dead/respawn frames make world-tics advance
            # faster than make_action calls accumulate, so the timeout must sit
            # well above n_tics for all n_tics calls to complete in one episode.
            episode_timeout_tics=n_tics * 8 + 500,
        )
        game.init()
        res["connected"] = True

        rng = np.random.default_rng(1000 + slot_idx)
        was_dead = False
        for _ in range(n_tics):
            if game.is_episode_finished():
                # With episode_timeout set above the run length this should not
                # fire; if it does, record where we stopped.
                break

            # Multiplayer PLAYER mode advances a tic only when EVERY player
            # submits an action, so a dead player must still make_action this
            # tic — respawn first, then act (no `continue`, or peers stall).
            if game.is_player_dead():
                was_dead = True
                game.respawn_player()
            elif was_dead:
                # Alive again the tic after a death => forced-respawn works.
                res["saw_respawn"] = True
                was_dead = False

            # Bias toward forward + attack so frags are at least possible.
            action = [0.0] * _NUM_BUTTONS
            action[0] = float(rng.random() < 0.5)          # ATTACK
            action[2] = float(rng.random() < 0.7)          # MOVE_FORWARD
            action[6] = float(rng.integers(-10, 11))       # TURN delta (deg/tic)
            action[7] = 1.0                                # SPEED
            game.make_action(action, 1)
            res["tics"] += 1

            res["max_frags"] = max(
                res["max_frags"],
                int(game.get_game_variable(vzd.GameVariable.FRAGCOUNT)),
            )
            res["deaths"] = int(game.get_game_variable(vzd.GameVariable.DEATHCOUNT))

        # Shared world tic at the end: if the processes are truly in one
        # synchronized match this should be near-identical across all players.
        if not game.is_episode_finished():
            res["world_time"] = int(game.get_episode_time())
    except Exception as exc:  # noqa: BLE001 — smoke test reports any failure verbatim
        res["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if game is not None:
            try:
                game.close()
            except Exception:
                pass
        result_q.put(res)


def main() -> int:
    ap = argparse.ArgumentParser(description="ViZDoom multiplayer smoke test")
    ap.add_argument("--players", type=int, default=8)
    ap.add_argument("--tics", type=int, default=600)
    ap.add_argument("--port", type=int, default=5029)
    ap.add_argument("--map", type=str, default="map01")
    ap.add_argument("--connect-timeout", type=int, default=8000)
    args = ap.parse_args()

    ctx = mp.get_context("spawn")  # Windows-safe; each child imports vizdoom fresh
    result_q: mp.Queue = ctx.Queue()
    procs = []
    for slot in range(args.players):
        p = ctx.Process(
            target=_player_worker,
            args=(slot, slot == 0, args.port, args.players, args.tics,
                  args.connect_timeout, args.map, result_q),
            daemon=True,
        )
        procs.append(p)

    # Host first so the server socket is listening before joins dial in; the
    # connect timeout covers the rest of the ordering.
    procs[0].start()
    for p in procs[1:]:
        p.start()

    results = [result_q.get() for _ in procs]
    for p in procs:
        p.join(timeout=10)

    results.sort(key=lambda r: r["slot"])
    print("\n=== ViZDoom multiplayer smoke results ===")
    for r in results:
        role = "host" if r["is_host"] else "join"
        print(
            f"  slot {r['slot']:>2} [{role}] connected={r['connected']!s:>5} "
            f"tics={r['tics']:>4} world_t={r['world_time']:>5} "
            f"frags={r['max_frags']:>3} deaths={r['deaths']:>3} "
            f"respawned={r['saw_respawn']!s:>5} err={r['error']}"
        )

    all_connected = all(r["connected"] for r in results)
    target = args.tics
    no_errors = all(r["error"] is None for r in results)
    # Every player must complete the full make_action budget in one episode.
    reached_full = all(r["tics"] >= target for r in results)
    # Shared-timeline proof: all players should report a near-identical world
    # tic at the end (one synchronized match, not 8 free-running games).
    world_times = [r["world_time"] for r in results]
    world_spread = max(world_times) - min(world_times) if world_times else 0
    any_respawn = any(r["saw_respawn"] for r in results)
    any_frag = any(r["max_frags"] > 0 for r in results)

    print("\n--- checks ---")
    print(f"  handshake (all connected):     {all_connected}")
    print(f"  no worker errors:              {no_errors}")
    print(f"  all completed {target} actions:   {reached_full}")
    print(f"  respawn observed:              {any_respawn}")
    print(f"  frag observed (bonus):         {any_frag}")
    # Diagnostic only: spread of the shared world tick across players. Small =
    # the processes share one synchronized timeline; large = they free-run.
    print(f"  [diag] world-tick spread:      {world_spread} "
          f"(min={min(world_times) if world_times else 0}, "
          f"max={max(world_times) if world_times else 0})")

    ok = all_connected and no_errors and reached_full
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
