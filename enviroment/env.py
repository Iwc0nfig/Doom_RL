"""
ViZDoom self-play Deathmatch environment wrapper (v4 — multiplayer).

Each DoomEnv instance controls ONE player in a networked free-for-all match.
One slot is the host (`-host N`), the rest join it (`-join 127.0.0.1:port`);
all N players fight in the same match. There are NO scripted bots — opponents
are other policy-driven players (the trainer runs inference for every slot).

Fixed-duration deathmatch: every episode lasts exactly cfg.episode_steps agent
actions. Player death NEVER ends the episode — the engine force-respawns
(viz_respawn_delay 0) and the step reports deaths_this_step so the external
shaper can apply the death penalty. The episode ends only when the wrapper's
step counter reaches episode_steps (truncated=True).

The engine episode_timeout is a GENEROUS backstop, never the real end: in
multiplayer the per-process loops free-run with world-tick drift (the fastest
player accumulates world tics faster than make_action calls), so the timeout is
sized well above the fastest player's worst case. Per-step alignment across the
match comes from the trainer's DoomArena process barrier, not the engine.

Returns raw uint8 grayscale frames. ALL reward shaping is computed externally in
the trainer's rollout loop — the env sets ViZDoom's kill_reward, death_penalty
and living_reward to zero and always returns reward 0. Kills are deathmatch
FRAGCOUNT deltas (frags vs other players).

observation_space: (120, 160, 1) uint8
action_space: MultiBinary(8) — one bit per VIZDOOM_BUTTON
"""

import os
import numpy as np
import vizdoom as vzd
import gymnasium as gym
from gymnasium import spaces

from config import Config
from brain.actions import NUM_VIZDOOM_BUTTONS
from enviroment.spawn_manager import get_spawn_manager


class DoomEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        config: Config,
        *,
        match_id: int = 0,
        slot_idx: int = 0,
        is_host: bool = True,
        port: int = 5029,
        players_per_match: int = 8,
        connect_timeout: int = 8000,
        skill: int = 1,
        frame_skip: int = 4,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.config = config
        self.skill = skill
        self.frame_skip = frame_skip
        self.render_mode = render_mode
        self.screen_h = config.frame_h
        self.screen_w = config.frame_w

        # Multiplayer match identity. The host opens the server expecting
        # players_per_match connections; joins dial 127.0.0.1:port.
        self.match_id = int(match_id)
        self.slot_idx = int(slot_idx)
        self.is_host = bool(is_host)
        self.port = int(port)
        self.players_per_match = int(players_per_match)
        self.connect_timeout = int(connect_timeout)

        self.available_maps: list[str] = []
        self.episode_steps = config.episode_steps
        self._step_count = 0
        self._prev_deaths = 0
        self._prev_damage_taken = 0
        self._prev_damage_given = 0
        self._prev_frags = 0
        # Position at the start of the current step (= end of the previous one),
        # used to warp a death respawn away from the killer.
        self._last_x = 0.0
        self._last_y = 0.0

        
        self.spawn_manager = get_spawn_manager(
            distance_frac=config.spawn_min_distance_frac,
        )
        self._current_map: str = "MAP01"
        self._spawn_rng = np.random.default_rng()

        self._episode_start_tics = 10
        self._initialized = False

        self.game = self._build_game(skill)

        self.action_space = spaces.MultiBinary(NUM_VIZDOOM_BUTTONS)
        self.observation_space = spaces.Box(
            low=0, high=255,
            shape=(self.screen_h, self.screen_w, 1),
            dtype=np.uint8,
        )

    # ------------------------------------------------------------------
    # Game setup
    # ------------------------------------------------------------------

    def _build_game(self, skill: int) -> vzd.DoomGame:
        game = vzd.DoomGame()
        game.load_config(vzd.scenarios_path + "/deathmatch.cfg")
        _project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        game.set_doom_scenario_path(os.path.join(_project_root, "dwango5.wad"))
        game.set_doom_skill(skill)
        game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        game.set_screen_format(vzd.ScreenFormat.GRAY8)
        game.set_available_buttons([
            vzd.Button.ATTACK,
            vzd.Button.USE,
            vzd.Button.MOVE_FORWARD,
            vzd.Button.MOVE_BACKWARD,
            vzd.Button.MOVE_LEFT,
            vzd.Button.MOVE_RIGHT,
            vzd.Button.TURN_LEFT_RIGHT_DELTA,
            vzd.Button.SPEED,
        ])
        # Multiplayer host/join args. Self-play has no scripted monsters/bots;
        # opponents are real networked players. sv_noexit keeps dwango5 level
        # exits from ending the episode early; sv_forcerespawn + viz_respawn_delay
        # 0 revive a dead player on the next tic so death costs only a few
        # dead-cam frames inside one fixed-length episode. sv_cheats enables the
        # death-respawn `warp` (kept per design).
        common = (
            "-deathmatch +timelimit 0 +sv_noexit 1 "
            "+sv_forcerespawn 1 +sv_respawnprotect 1 "
            "+viz_respawn_delay 0 +sv_cheats 1 "
            f"+viz_connect_timeout {self.connect_timeout}"
        )
        if self.is_host:
            game.add_game_args(
                f"-host {self.players_per_match} -port {self.port} {common}"
            )
        else:
            game.add_game_args(
                f"-join 127.0.0.1:{self.port} {common}"
            )
        # Distinct in-match name per slot (visible in logs / FRAGCOUNT tables).
        game.add_game_args(f"+name M{self.match_id}P{self.slot_idx}")

        game.set_available_game_variables([
            vzd.GameVariable.HEALTH,         # [0]
            vzd.GameVariable.AMMO2,          # [1]
            vzd.GameVariable.FRAGCOUNT,      # [2] frags vs players -> kill signal
            vzd.GameVariable.DAMAGECOUNT,    # [3]
            vzd.GameVariable.HITCOUNT,       # [4]
            vzd.GameVariable.POSITION_X,     # [5] for death-respawn placement
            vzd.GameVariable.POSITION_Y,     # [6]
            vzd.GameVariable.DEATHCOUNT,     # [7] death edge detection
            vzd.GameVariable.DAMAGE_TAKEN,   # [8] damage-taken delta for the penalty
        ])
        game.set_episode_start_time(self._episode_start_tics)
        # Effectively infinite: a self-play match runs as ONE continuous engine
        # episode for the whole run. new_episode() is a multiplayer sync barrier
        # that deadlocks when called mid-match under world-tick drift, so we
        # start the episode once (at synced connect) and never restart it; the
        # wrapper's step counter carves fixed-length training windows out of the
        # continuous match. ~1e9 tics is years of gameplay at 35 tics/s.
        game.set_episode_timeout(self.config.total_timesteps)

        # All reward shaping is external — zero out engine rewards
        game.set_kill_reward(0.0)
        game.set_death_penalty(0.0)
        game.set_living_reward(0.0)
        game.set_item_reward(0.0)

        game.set_window_visible(False)
        game.set_sound_enabled(False)
        game.set_render_hud(False)
        game.set_render_crosshair(False)
        game.set_render_weapon(True)
        # Cosmetic passes the policy does not need are OFF for rollout speed:
        # decals/particles/effects-sprites/corpses are per-frame render cost with
        # no bearing on the grayscale obs the brain consumes. (Disabling them
        # changes the observation distribution, so land this before a fresh run.)
        game.set_render_decals(False)
        game.set_render_particles(False)
        game.set_render_effects_sprites(False)
        game.set_render_messages(False)
        game.set_render_corpses(False)
        game.set_depth_buffer_enabled(False)
        # Labels buffer OFF: the obs path reads only screen_buffer, so rendering
        # the segmentation pass was pure overhead.
        game.set_labels_buffer_enabled(False)
        game.set_automap_buffer_enabled(False)
        game.set_mode(vzd.Mode.PLAYER)
        # NOTE: game.init() is deferred to _ensure_init() (first reset). init()
        # binds the host port and blocks until all joins connect; calling it here
        # could deadlock inspection/testing of this env. Configuration above
        # needs no live process.
        return game

    def _ensure_init(self):
        """Launch the ViZDoom process on first use. Deferred from __init__ so the
        match host (which blocks until joins connect) never blocks inspection or
        testing of the env."""
        if not self._initialized:
            self.game.init()
            self._initialized = True

    def set_maps(self, maps: list[str]):
        """Update map rotation pool."""
        self.available_maps = list(maps)

    # ------------------------------------------------------------------
    # Gymnasium interface
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # First reset: pick the match map (BEFORE init — multiplayer can't switch
        # maps without new_episode, which we never call, so the map is fixed for
        # the match's life), launch+connect, and baseline the counters. The match
        # auto-starts on init(); new_episode() is never called (it deadlocks
        # mid-match under world-tick drift). Crucially, reset does NO ticking:
        # all advance happens in the trainer's rollout loop, which orchestrates
        # make_action calls across all players synchronously. A per-worker warmup
        # loop here would let one player finish and leave while a peer
        # spins waiting for it (the deadlock seen in development).
        if not self._initialized:
            if self.available_maps:
                # Seed by match_id only: all slots of a match agree on one map
                # for the whole match, with no cross-process coordination. ONLY
                # the host sets the map — in multiplayer the host dictates it and
                # joins inherit it; a join calling set_doom_map before -join
                # breaks its connection handshake (host then spins in init
                # forever). Joins still compute _current_map for the warp lookup.
                map_rng = np.random.default_rng(self.match_id * 1_000_003)
                idx = int(map_rng.integers(len(self.available_maps)))
                self._current_map = self.available_maps[idx].upper()
                if self.is_host:
                    self.game.set_doom_map(self._current_map)
            self._ensure_init()
            self._prev_deaths = int(
                self.game.get_game_variable(vzd.GameVariable.DEATHCOUNT)
            )
            self._prev_damage_taken = int(
                self.game.get_game_variable(vzd.GameVariable.DAMAGE_TAKEN)
            )
            self._prev_damage_given = int(
                self.game.get_game_variable(vzd.GameVariable.DAMAGECOUNT)
            )
            self._prev_frags = int(
                self.game.get_game_variable(vzd.GameVariable.FRAGCOUNT)
            )

        self._step_count = 0
        state = self.game.get_state()
        if state is None:
            obs = np.zeros((self.screen_h, self.screen_w, 1), dtype=np.uint8)
        else:
            obs = state.screen_buffer[:, :, np.newaxis]

        self._last_x = float(self.game.get_game_variable(vzd.GameVariable.POSITION_X))
        self._last_y = float(self.game.get_game_variable(vzd.GameVariable.POSITION_Y))

        return obs, {
            "skill": self.skill,
        }

    def tic(self, action):
        """Advance EXACTLY one engine tic with `action`.

        The arena calls this for every player in lockstep, frame_skip times per
        agent step. One-tic-at-a-time is the load-bearing part: a multi-tic
        make_action lets the host advance the server several tics and return
        while a join is still waiting for it, which deadlocks the match. One tic
        per barrier keeps every player on the same server tic."""
        self.game.set_action(list(action))
        self.game.advance_action(1)

    def finish_step(self):
        """Close out one agent step (after its frame_skip tics): compute the
        event deltas, handle the death respawn, and return the gym 5-tuple."""
        self._step_count += 1

        # Death edge via DEATHCOUNT delta — robust to the instant respawn
        # (is_player_dead can already be False again by the end of the tics).
        death_total = int(self.game.get_game_variable(vzd.GameVariable.DEATHCOUNT))
        deaths = death_total - self._prev_deaths
        self._prev_deaths = death_total

        # Damage-taken edge via DAMAGE_TAKEN delta — same monotonic-counter
        # pattern as deaths, so it survives the instant respawn.
        damage_total = int(self.game.get_game_variable(vzd.GameVariable.DAMAGE_TAKEN))
        damage_taken = damage_total - self._prev_damage_taken
        self._prev_damage_taken = damage_total

        # Damage DEALT edge via DAMAGECOUNT delta (same monotonic-counter pattern).
        # Clamped at 0 in case the counter resets on respawn, so it never emits a
        # spurious negative reward.
        damage_given_total = int(self.game.get_game_variable(vzd.GameVariable.DAMAGECOUNT))
        damage_given = max(0, damage_given_total - self._prev_damage_given)
        self._prev_damage_given = damage_given_total

        # Kills = frags vs other players. FRAGCOUNT rises on a frag and falls on
        # a suicide; the suicide is already penalised via DEATHCOUNT, so only the
        # positive delta counts as a kill.
        frag_total = int(self.game.get_game_variable(vzd.GameVariable.FRAGCOUNT))
        kills = max(0, frag_total - self._prev_frags)
        self._prev_frags = frag_total

        # On death the engine (sv_forcerespawn 1 + viz_respawn_delay 0) revives
        # the player on the next tic, at a random deathmatch start possibly next
        # to its killer. We deliberately do NOT call respawn_player() to force it
        # here: that call advances the engine internally, and since only the dead
        # worker would issue it — outside the arena's all-worker per-tic barrier —
        # it blocks on a server tic the peers never co-advance and deadlocks the
        # match (the 'finish' timeout). Letting sv_forcerespawn revive on the next
        # *synchronized* tic keeps revival in lockstep. We still queue a warp to a
        # SpawnManager spot far from where it died (self._last_*, the start-of-step
        # position); it executes best-effort on that next tic.
        if deaths > 0 and not self.game.is_episode_finished():
            sx, sy = self.spawn_manager.respawn_agent(
                self._current_map, (self._last_x, self._last_y), self._spawn_rng
            )
            self.game.send_game_command(f"warp {sx:.1f} {sy:.1f}")

        # Position after this step = start-of-step position for the next warp.
        self._last_x = float(self.game.get_game_variable(vzd.GameVariable.POSITION_X))
        self._last_y = float(self.game.get_game_variable(vzd.GameVariable.POSITION_Y))

        truncated = (
            self._step_count >= self.episode_steps
            or self.game.is_episode_finished()
        )
        if truncated:
            obs = np.zeros((self.screen_h, self.screen_w, 1), dtype=np.uint8)
        else:
            state = self.game.get_state()
            if state is None:
                obs = np.zeros((self.screen_h, self.screen_w, 1), dtype=np.uint8)
            else:
                obs = state.screen_buffer[:, :, np.newaxis]

        info = {
            "deaths_this_step": deaths,
            "kills_this_step": kills,
            "damage_taken_this_step": damage_taken,
            "damage_given_this_step": damage_given,
        }
        # Raw reward is always 0 — shaping is external; death never terminates.
        return obs, 0.0, False, truncated, info

    def step(self, action):
        """Single-caller convenience: frame_skip tics then finish. The arena does
        NOT use this — it drives tic()/finish_step() across all players so no host
        runs ahead. Safe for single-player or free-running multiplayer tests."""
        for _ in range(self.frame_skip):
            self.tic(action)
        return self.finish_step()

    def render(self):
        if self.render_mode == "rgb_array":
            state = self.game.get_state()
            if state is not None:
                return state.screen_buffer
        return None

    def close(self):
        if self._initialized:
            self.game.close()
            self._initialized = False


def make_player_env(cfg, match_id, slot_in_match, is_host, port, players_per_match, skill):
    """Module-level factory for one match player (picklable for the 'spawn'
    start method). Shared by the trainer's rollout arena and the eval arena."""
    return DoomEnv(
        cfg, match_id=match_id, slot_idx=slot_in_match, is_host=is_host,
        port=port, players_per_match=players_per_match,
        connect_timeout=cfg.viz_connect_timeout, skill=skill,
        frame_skip=cfg.frame_skip,
    )
