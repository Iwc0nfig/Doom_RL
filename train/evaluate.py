"""
Validation probe — 1-vs-(P-1) self-play vs past snapshots, min-K/D gate.

Periodically (no training) the current policy plays no-train free-for-all matches
against PAST versions of itself sampled from the snapshot pool. In each match
`eval_n_current_per_match` slots run the current policy ("new") and the rest run
one sampled past snapshot ("old"); both sample near-greedily at eval_temperature.
We track the NEW bot's kills and deaths separately and report its kill/death
ratio against each opponent. The curriculum advances when the MINIMUM K/D across
the sampled opponents clears val_kd_threshold — taking the min over several past
versions (not just the latest) resists non-transitive strategy cycling/forgetting.

A fresh DoomArena is built on a distinct port range and torn down afterwards, so
validation never collides with the training arena.
"""

import numpy as np
import torch
from functools import partial

from brain.actions import NUM_ACTION_COLS, heads_to_buttons
from enviroment.env import make_player_env
from enviroment.arena import DoomArena
from train.preprocess import BatchPreprocessor


def _select_opponents(pool, n: int, rng) -> list[int]:
    """Up to n distinct snapshot ids to validate against: always the most recent
    (did we beat our latest self?) plus older ones sampled without replacement
    (did we forget how to beat them?)."""
    ids = pool.ids()
    if not ids:
        return []
    most_recent = max(ids)
    others = [i for i in ids if i != most_recent]
    k = min(n - 1, len(others))
    extra = [int(x) for x in rng.choice(others, size=k, replace=False)] if k > 0 else []
    return [most_recent] + extra


@torch.no_grad()
def run_eval(current_brain, pool, cfg, device, *, maps, skill, seed=0):
    """Returns {"min_kd", "per_opponent_kd", "new_kills", "new_deaths"} for the
    current policy's NEW bot across the sampled past-snapshot opponents."""
    P = cfg.players_per_match
    n_cur = cfg.eval_n_current_per_match
    if not 0 < n_cur < P:
        raise ValueError(
            f"eval_n_current_per_match {n_cur} must be in (0, players_per_match={P})"
        )
    n_matches = cfg.eval_n_matches
    n_slots = n_matches * P

    rng = np.random.default_rng(seed)
    # Cap opponents to the match count so every selected opponent faces >=1 match
    # (an opponent with no matches would yield a degenerate 0 K/D).
    opp_ids = _select_opponents(pool, min(cfg.val_n_opponents, n_matches), rng)
    if not opp_ids:
        raise RuntimeError("run_eval called with an empty snapshot pool")
    n_opp = len(opp_ids)

    # Per match: first n_cur slots = current (new), rest = that match's opponent.
    match_opp = [opp_ids[j % n_opp] for j in range(n_matches)]
    current_slots, opp_slots_by_id = [], {}
    for s in range(n_slots):
        j, within = s // P, s % P
        if within < n_cur:
            current_slots.append(s)
        else:
            opp_slots_by_id.setdefault(match_opp[j], []).append(s)

    factories = [
        partial(make_player_env, cfg, s // P, s % P, (s % P) == 0,
                cfg.eval_port_base + (s // P), P, skill)
        for s in range(n_slots)
    ]
    arena = DoomArena(factories, frame_skip=cfg.frame_skip,
                      obs_shape=(cfg.frame_h, cfg.frame_w, 1))
    arena.call("set_maps", maps)

    def _group(brain, slots):
        idx = torch.as_tensor(slots, dtype=torch.long, device=device)
        return {
            "slots": slots, "idx": idx, "brain": brain,
            "temp": torch.full((len(slots),), cfg.eval_temperature,
                               dtype=torch.float32, device=device),
            "state": brain.initial_state(len(slots), device),
            "prev_action": torch.zeros(len(slots), NUM_ACTION_COLS, dtype=torch.int64, device=device),
            "prev_reward": torch.zeros(len(slots), dtype=torch.float32, device=device),
        }

    groups = [_group(current_brain, current_slots)]
    for sid, slots in opp_slots_by_id.items():
        groups.append(_group(pool.get_brain(sid), slots))

    pre = BatchPreprocessor(device, n_slots, cfg.frame_h, cfg.frame_w, dtype=torch.float32)
    kills = np.zeros(n_slots, dtype=np.int64)
    deaths = np.zeros(n_slots, dtype=np.int64)

    try:
        obs, _ = arena.reset()
        for _ in range(cfg.eval_steps):
            frames = pre(obs)
            actions = torch.zeros(n_slots, NUM_ACTION_COLS, dtype=torch.int64, device=device)
            for g in groups:
                a, _, _, g["state"] = g["brain"].act(
                    frames.index_select(0, g["idx"]),
                    g["prev_action"], g["prev_reward"], g["state"],
                    temperature=g["temp"],
                )
                actions.index_copy_(0, g["idx"], a)
                g["prev_action"] = a
            buttons = heads_to_buttons(actions.cpu().numpy(), cfg.frame_skip)
            obs, _, _, _, infos = arena.step(buttons)
            step_kills = np.asarray(infos["kills_this_step"], dtype=np.int64)
            step_deaths = np.asarray(infos["deaths_this_step"], dtype=np.int64)
            step_damage = np.asarray(infos["damage_taken_this_step"], dtype=np.float32)
            kills += step_kills
            deaths += step_deaths
            immediate = step_kills.astype(np.float32) * cfg.kill_reward - step_damage / cfg.damage_norm
            for g in groups:
                g["prev_reward"] = torch.as_tensor(
                    immediate[g["slots"]], dtype=torch.float32, device=device
                )
    finally:
        arena.close()

    # The NEW bot's K/D vs each opponent: aggregate the current slots in the
    # matches that faced that opponent. deaths == 0 -> K/D = kills (not inf).
    per_opponent_kd = {}
    for oid in opp_ids:
        match_ids = [j for j in range(n_matches) if match_opp[j] == oid]
        cur_slots = [s for s in current_slots if (s // P) in match_ids]
        k = int(kills[cur_slots].sum())
        d = int(deaths[cur_slots].sum())
        per_opponent_kd[oid] = float(k) / d if d > 0 else float(k)

    return {
        "min_kd": min(per_opponent_kd.values()),
        "per_opponent_kd": per_opponent_kd,
        "new_kills": int(kills[current_slots].sum()),
        "new_deaths": int(deaths[current_slots].sum()),
    }
