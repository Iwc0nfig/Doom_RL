"""
Trainer — lockstep deathmatch PPO.

All n_envs run fixed-length episodes (cfg.episode_steps) in perfect lockstep
inside a DoomArena (process-based, one worker per player). One PPO update
collects cfg.n_episodes episodes = cfg.n_episodes / cfg.n_envs lockstep waves
= exactly cfg.step_budget steps, so update boundaries are always episode
boundaries.

Reward shaping lives here (the env always returns reward 0). Three dense
channels: kills (+kill_reward per kill), damage taken (-damage/damage_norm),
and damage dealt (immediate). Each channel has its own backward decay, summed
into advantages/returns.

Self-play: every n_envs slots are players_per_match networked free-for-all
matches (slot 0 hosts, the rest join). In pure mirror self-play every slot runs
the current policy, so one brain.act drives all slots and every episode is
trainable. Frozen-snapshot opponents (excluded from the buffer) can be added
later as a validation tool.

Curriculum: map progression only. Stage advancement is gated on min K/D vs
sampled snapshots. Map pools are pushed to all workers at stage boundaries.
"""

import os
import time
from collections import deque
from functools import partial

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from config import Config, Stage
from brain import DoomBrain
from brain.actions import NUM_ACTION_COLS, heads_to_buttons
from cuda_optim import setup_cuda_optimizations, setup_cuda_optimizations_for_server
from enviroment.env import DoomEnv, make_player_env
from enviroment.arena import DoomArena
from train.evaluate import run_eval
from train.buffer import RolloutBuffer
from train.optim import make_optimizer
from train.ppo import ppo_update
from train.preprocess import BatchPreprocessor
from train.rewards import event_return
from train.snapshot_pool import SnapshotPool


class Trainer:
    def __init__(
        self,
        cfg: Config,
        resume: bool = False,
        server: bool = False,
        brain_cls: type | None = None,
    ):
        self.cfg = cfg
        device_str = (
            setup_cuda_optimizations_for_server() if server
            else setup_cuda_optimizations()
        )
        self.device = torch.device(device_str)
        self.amp = self.device.type == "cuda"

        cfg.validate()
        self.waves_per_update = cfg.n_episodes // cfg.n_envs

        # Self-play slot layout: in every match the LAST n_snapshot_slots_per_match
        # slots are frozen-snapshot opponents (sampled from the pool each wave),
        # the rest are learners (current policy). Only learner slots are trained
        # on. Slot ordering is match-major (slot i -> match i//P).
        ppm = cfg.players_per_match
        n_snap = cfg.n_snapshot_slots_per_match
        if not 0 <= n_snap < ppm:
            raise ValueError(
                f"n_snapshot_slots_per_match {n_snap} must be in [0, "
                f"players_per_match={ppm})"
            )
        self.learner_slots, self.snapshot_slots = [], []
        for i in range(cfg.n_envs):
            (self.snapshot_slots if i % ppm >= ppm - n_snap
             else self.learner_slots).append(i)
        self.n_learners = len(self.learner_slots)
        self.n_snapshots = len(self.snapshot_slots)
        # Frames per PPO update: total env frames simulated this update (all
        # slots), used for global_step / SPS; the buffer only holds learner data.
        self._frames_per_update = cfg.n_envs * cfg.episode_steps * self.waves_per_update

        brain_cls = brain_cls if brain_cls is not None else DoomBrain
        self.brain = brain_cls(cfg).to(self.device)
        if self.device.type == "cuda":
            # In-place compile keeps parameter names and checkpoint keys
            # intact (no "_orig_mod." prefix), so checkpoints stay
            # interchangeable with uncompiled runs. Only the CNN trunk is
            # compiled: the Mamba core already runs fused Triton kernels, and
            # its stepwise rollout path threads Python state with varying
            # token counts (graph breaks). Expect one-off compile latency on
            # the first rollout and first update (one graph per input shape).
            self.brain.visual.compile()
            print("[Trainer] torch.compile enabled on the visual encoder")
        n_params = sum(p.numel() for p in self.brain.parameters())
        print(f"[Trainer] {brain_cls.__name__}: {n_params / 1e6:.2f}M params "
              f"on {self.device}")

        self.optimizer = make_optimizer(
            self.brain, cfg.visual_lr, cfg.temporal_lr, cfg.weight_decay
        )
        # Buffer holds only learner episodes; the preprocessor handles all slots
        # (learner + snapshot) since every slot needs a frame for inference.
        self.buffer = RolloutBuffer(cfg, self.n_learners)
        self.pre = BatchPreprocessor(
            self.device, cfg.n_envs, cfg.frame_h, cfg.frame_w,
            dtype=torch.float32,
        )
        self.rng = np.random.default_rng(cfg.seed)

        # Snapshot pool — past versions of the policy used as VALIDATION
        # opponents (training is pure mirror self-play, so the pool is not an
        # in-rollout opponent source). Seed it with the initial weights (id 0) so
        # the first validation has an opponent; it keeps saving on the cadence in
        # train() regardless of n_snapshots.
        self.pool = SnapshotPool(cfg, brain_cls, self.device, seed=cfg.seed,
                                 ref_state=self.brain.state_dict())
        self.pool.discover()
        if len(self.pool) == 0:
            self.pool.save(self.brain, 0)

        # Fixed Doom skill for self-play (no monsters in deathmatch; skill only
        # affects the SpawnManager death-respawn distance fraction).
        self.skill = 1

        # Curriculum state — map progression only. Stage advancement is gated on
        # the validation min-K/D vs sampled past snapshots. The (kills, deaths)
        # window is kept for the logged training k/d.
        self.stage_idx = 0
        self.kd_window: deque[tuple[int, int]] = deque(maxlen=cfg.curriculum_window)
        self._episodes_since_check = 0

        self.global_step = 0
        self.update_idx = 0
        self._next_ckpt = cfg.checkpoint_freq

        os.makedirs(cfg.checkpoint_dir, exist_ok=True)
        os.makedirs(cfg.model_dir, exist_ok=True)
        self.writer = SummaryWriter(cfg.tensorboard_log)

        if resume:
            self._load_checkpoint()

        print(f"[Self-play] {cfg.n_matches} matches x {cfg.players_per_match} "
              f"players = {self.n_learners} learners + {self.n_snapshots} "
              f"snapshot opponents")
        self._learner_idx_t = torch.as_tensor(
            self.learner_slots, dtype=torch.long, device=self.device
        )
        # Per-bot rollout exploration temperature: a geometric ramp across each
        # match's players (slot 0 greediest -> last slot most exploratory), tiled
        # over all matches. Applied to the learner group's act() so the stored
        # behavior log-prob matches the tempered sampling and PPO's ratio is exact.
        ppm = cfg.players_per_match
        ramp = cfg.explore_temp_min * (
            cfg.explore_temp_max / cfg.explore_temp_min
        ) ** ((np.arange(cfg.n_envs) % ppm) / ppm)
        self.explore_temps = torch.as_tensor(
            ramp, dtype=torch.float32, device=self.device
        )

        # DoomArena runs each player's DoomEnv in a worker PROCESS and fans
        # actions out / collects with timeouts (Sample-Factory-style match
        # orchestration). One player per AsyncVectorEnv worker, by contrast,
        # deadlocks on the host/join sync.
        self.envs = self._build_arena()
        self._apply_stage()
        self._first_reset = True

    def _build_arena(self) -> DoomArena:
        cfg = self.cfg
        ppm = cfg.players_per_match
        factories = [
            partial(make_player_env, cfg, i // ppm, i % ppm, (i % ppm) == 0,
                    cfg.mp_port_base + (i // ppm), ppm, self.skill)
            for i in range(cfg.n_envs)
        ]
        return DoomArena(factories, frame_skip=cfg.frame_skip,
                         obs_shape=(cfg.frame_h, cfg.frame_w, 1))

    # ------------------------------------------------------------------
    # Curriculum
    # ------------------------------------------------------------------

    def _stage(self) -> Stage:
        return self.cfg.curriculum_stages[self.stage_idx]

    def _apply_stage(self):
        """Push the current stage's map pool to every env worker."""
        stage = self._stage()
        self.envs.call("set_maps", stage.maps)
        print(f"[Curriculum] {stage.name} | maps {stage.maps}")

    def _get_kills(self):
        return sum(k for k, _ in self.kd_window)
    
    def _get_deaths(self):
        return sum(d for _, d in self.kd_window)

    def _window_kd(self) -> float:
        """Aggregate kill/death ratio over the window. Zero deaths with any
        kills counts as passing (inf); zero kills as 0."""
        total_kills = self._get_kills()
        total_deaths = self._get_deaths()
        if total_deaths == 0:
            return float("inf") if total_kills > 0 else 0.0
        return total_kills / total_deaths


    def _run_eval(self):
        """Validation probe: play no-train 1-vs-(P-1) matches of the current
        policy vs sampled PAST snapshots, log the new bot's K/D per opponent, and
        advance the curriculum stage when the MINIMUM K/D clears the threshold."""
        cfg = self.cfg
        res = run_eval(
            self.brain, self.pool, cfg, self.device,
            maps=self._stage().maps, skill=self.skill,
            seed=cfg.seed + self.update_idx,
        )
        min_kd = res["min_kd"]

        w = self.writer
        w.add_scalar("eval/min_kd", min_kd, self.global_step)
        w.add_scalar("eval/new_kills", res["new_kills"], self.global_step)
        w.add_scalar("eval/new_deaths", res["new_deaths"], self.global_step)
        w.add_scalar("eval/pool_size", len(self.pool), self.global_step)
        per_opp = " ".join(
            f"{oid}:{kd:.2f}" for oid, kd in res["per_opponent_kd"].items()
        )
        print(f"[Eval] step {self.global_step:,} | min K/D {min_kd:.2f} | "
              f"per-opp [{per_opp}] | pool {len(self.pool)}")

        if (min_kd > cfg.val_kd_threshold
                and self.stage_idx + 1 < len(cfg.curriculum_stages)):
            self._advance_stage()

    def _advance_stage(self):
        """Advance to the next map stage. The match map is fixed for a match's
        life (no mid-match new_episode), so a new map pool means rebuilding the
        arena."""
        self.stage_idx += 1
        print(f"[Curriculum] advancing to stage {self.stage_idx} "
              f"({self._stage().name}) — rebuilding arena for the new maps")
        self.envs.close()
        self.envs = self._build_arena()
        self._first_reset = True
        self._apply_stage()

    # ------------------------------------------------------------------
    # Rollout
    # ------------------------------------------------------------------

    def _make_groups(self) -> list[dict]:
        """Partition the wave's env slots by the policy that drives them: one
        learner group (current brain, trained) plus a group per distinct sampled
        snapshot id (frozen opponents, not trained). Snapshot ids are resampled
        every wave."""
        groups = [{
            "slots": self.learner_slots,
            "idx": self._learner_idx_t,
            "brain": self.brain,
            "is_learner": True,
        }]
        if self.n_snapshots > 0:
            by_id: dict[int, list[int]] = {}
            for slot, sid in zip(self.snapshot_slots, self.pool.sample(self.n_snapshots)):
                by_id.setdefault(sid, []).append(slot)
            for sid, slots in by_id.items():
                groups.append({
                    "slots": slots,
                    "idx": torch.as_tensor(slots, dtype=torch.long, device=self.device),
                    "brain": self.pool.get_brain(sid),
                    "is_learner": False,
                })
        return groups

    def _collect_wave(self) -> list:
        """Run one lockstep wave: every player slot plays one fixed-length
        episode. Learner slots run the current policy and are stored for PPO;
        snapshot slots are frozen opponents (excluded from the buffer). Returns
        the learner slots' EpisodeStats."""
        cfg = self.cfg
        n = cfg.n_envs
        nl = self.n_learners

        obs, _ = self.envs.reset(seed=cfg.seed if self._first_reset else None)
        self._first_reset = False

        groups = self._make_groups()
        for g in groups:
            m = len(g["slots"])
            g["state"] = g["brain"].initial_state(m, self.device)
            g["prev_action"] = torch.zeros(m, NUM_ACTION_COLS, dtype=torch.int64, device=self.device)
            g["prev_reward"] = torch.zeros(m, dtype=torch.float32, device=self.device)

        wave_kills = np.zeros(nl, dtype=np.int64)
        wave_deaths = np.zeros(nl, dtype=np.int64)
        wave_damage = np.zeros(nl, dtype=np.int64)
        wave_damage_given = np.zeros(nl, dtype=np.int64)
        step_kills = np.empty((cfg.episode_steps, nl), dtype=np.int64)
        step_damage = np.empty((cfg.episode_steps, nl), dtype=np.int64)
        
        last_t = cfg.episode_steps - 1

        for t in range(cfg.episode_steps):
            frames = self.pre(obs)                       # (n, 1, H, W)
            actions = torch.zeros(n, NUM_ACTION_COLS, dtype=torch.int64, device=self.device)
            learner_logp = learner_value = None
            with torch.autocast(self.device.type, dtype=cfg.amp_dtype, enabled=self.amp):
                for g in groups:
                    temp = self.explore_temps[g["idx"]] if g["is_learner"] else None
                    a, logp, value, g["state"] = g["brain"].act(
                        frames.index_select(0, g["idx"]),
                        g["prev_action"], g["prev_reward"], g["state"],
                        temperature=temp,
                    )
                    actions.index_copy_(0, g["idx"], a)
                    g["prev_action"] = a
                    if g["is_learner"]:
                        learner_logp = logp.cpu().numpy()
                        learner_value = value.cpu().numpy()

            actions_np = actions.cpu().numpy()
            buttons = heads_to_buttons(actions_np, cfg.frame_skip)
            next_obs, _, terms, truncs, infos = self.envs.step(buttons)

            if terms.any() or truncs.any() != (t == last_t) or (t == last_t and not truncs.all()):
                raise RuntimeError(
                    f"Lockstep broken at wave step {t}: terminated={terms}, "
                    f"truncated={truncs} — an env ended off-schedule."
                )

            kills = np.asarray(infos["kills_this_step"], dtype=np.int64)
            deaths = np.asarray(infos["deaths_this_step"], dtype=np.int64)
            damage = np.asarray(infos["damage_taken_this_step"], dtype=np.int64)
            damage_given = np.asarray(infos["damage_given_this_step"], dtype=np.int64)

            # Learner slices feed the buffer / stats; snapshot slots are ignored.
            lk, ld, ldmg ,ldg = kills[self.learner_slots], deaths[self.learner_slots], damage[self.learner_slots], damage_given[self.learner_slots]
            wave_kills += lk
            wave_deaths += ld
            wave_damage += ldmg
            wave_damage_given += ldg
            step_kills[t] = lk
            step_damage[t] = ldmg


            # Per-step buffer reward stays 0 (dense kill/damage credit is folded
            # into advantages/returns in finish_episode). Only learner slots are
            # stored — snapshot trajectories are off-policy for PPO.
            for j, slot in enumerate(self.learner_slots):
                self.buffer.add(
                    j, obs[slot], actions_np[slot],
                    float(learner_logp[j]), float(learner_value[j]),
                    0.0, int(kills[slot]),
                )

            # Feed each policy its own immediate event reward so its recurrent
            # state sees what that player just earned/lost.
            immediate = (
                kills.astype(np.float32) * cfg.kill_reward
                - damage.astype(np.float32) / cfg.damage_norm
            )
            for g in groups:
                g["prev_reward"] = torch.as_tensor(
                    immediate[g["slots"]], dtype=torch.float32, device=self.device
                )
            obs = next_obs

        # Two dense channels over the (L, nl) learner wave, each with its own
        # backward decay, summed into advantages/returns: kills (+kill_reward,
        # slower) and damage taken (-damage/damage_norm, tighter so it stays local).
        kill_returns = event_return(
            step_kills * cfg.kill_reward, cfg.gamma * cfg.event_gae_lambda
        )
        damage_returns = event_return(
            -step_damage / cfg.damage_norm, cfg.gamma * cfg.damage_taken_gae_lambda
        )
        #we don't have gae_lamda for damage given, so we just use the immediate reward
        event_returns = kill_returns + damage_returns + wave_damage_given
        stats = [
            self.buffer.finish_episode(
                j, truncated=False, event_returns=event_returns[:, j]
            )
            for j in range(nl)
        ]
        self.kd_window.extend(
            (s.kills, int(d)) for s, d in zip(stats, wave_deaths)
        )
        self._episodes_since_check += nl
        self._wave_deaths = wave_deaths
        self._wave_damage = wave_damage
        self._wave_damage_given = wave_damage_given
        return stats

    # ------------------------------------------------------------------
    # Train loop
    # ------------------------------------------------------------------

    def train(self):
        cfg = self.cfg
        try:
            while self.global_step < cfg.total_timesteps:
                t0 = time.time()
                stats = []
                wave_deaths = []
                wave_damage = []
                wave_damage_given = []
                for _ in range(self.waves_per_update):
                    stats.extend(self._collect_wave())
                    wave_deaths.append(self._wave_deaths)
                    wave_damage.append(self._wave_damage)
                    wave_damage_given.append(self._wave_damage_given)
                self._wave_deaths = np.concatenate(wave_deaths)
                self._wave_damage = np.concatenate(wave_damage)
                self._wave_damage_given = np.concatenate(wave_damage_given)
                t_rollout = time.time() - t0

                expected = self.n_learners * cfg.episode_steps * self.waves_per_update
                assert self.buffer.completed_steps == expected, (
                    f"update produced {self.buffer.completed_steps} learner steps, "
                    f"expected {expected}"
                )

                t1 = time.time()
                metrics = ppo_update(
                    self.brain, self.optimizer, self.buffer,
                    cfg, self.device, self.rng,
                )
                t_update = time.time() - t1
                self.buffer.clear_completed()

                self.global_step += self._frames_per_update
                self.update_idx += 1
                self._log(stats, metrics, t_rollout, t_update)

                if self.update_idx % cfg.eval_interval_updates == 0:
                    self._run_eval()

                # Freeze a snapshot into the pool on cadence — it supplies the
                # validation phase's past-version opponents. Saved AFTER the eval
                # above so a validation always faces a genuinely older policy.
                if self.update_idx % cfg.snapshot_save_interval_updates == 0:
                    self.pool.save(self.brain, self.global_step)

                if self.global_step >= self._next_ckpt:
                    self._save_checkpoint()
                    self._next_ckpt += cfg.checkpoint_freq

            self._save_checkpoint(final=True)
        finally:
            self.envs.close()
            self.writer.close()

    # ------------------------------------------------------------------
    # Logging / checkpointing
    # ------------------------------------------------------------------

    def _log(self, stats: list, metrics: dict, t_rollout: float, t_update: float):
        step = self.global_step
        cfg = self.cfg
        kills_arr = np.array([s.kills for s in stats], dtype=np.float32)
        # Net dense reward per episode (mean): +kill_reward per kill, -damage/norm.
        ep_return = float(np.mean(
            kills_arr * cfg.kill_reward - self._wave_damage / cfg.damage_norm
        ))
        # Training cares about COLLECTIVE play: totals summed over ALL learner
        # agents this update. Pure mirror is a closed ~zero-sum population, so
        # total kills ~= total deaths — these read as engagement volume, not
        # skill; the skill read is the validation min-K/D ([Eval] line).
        total_kills = float(kills_arr.sum())
        total_deaths = float(self._wave_deaths.sum())
        total_damage = float(self._wave_damage.sum())
        total_damage_given = float(self._wave_damage_given.sum())
        sps = self._frames_per_update / max(t_rollout + t_update, 1e-9)

        w = self.writer
        w.add_scalar("charts/episode_return", ep_return, step)
        w.add_scalar("charts/kills_total", total_kills, step)
        w.add_scalar("charts/deaths_total", total_deaths, step)
        w.add_scalar("charts/damage_total", total_damage, step)
        w.add_scalar("charts/SPS", sps, step)
        for key, val in metrics.items():
            w.add_scalar(f"losses/{key}", val, step)
        w.add_scalar("curriculum/stage", self.stage_idx, step)
        if self.kd_window:
            window_kd = self._window_kd()
            if np.isfinite(window_kd):
                w.add_scalar("curriculum/window_kd", window_kd, step)
            

        # Totals are summed over all learner agents (collective training play);
        # no k/d here — mirror play pins it ~1.0 (skill read is the validation
        # min-K/D, [Eval] line). approx_kl also reflects the deliberate
        # behavior<->target temperature gap (rollout samples tempered, evaluate()
        # scores at T=1), so it is not a pure "policy moved" signal.
        print(f"[{step:>12,}] update {self.update_idx} | "
              f"kills {total_kills:.0f} | deaths {total_deaths:.0f} | dmg_ {total_damage:.0f} | dmg_given {total_damage_given:.0f} | "
              f"kl {metrics['approx_kl']:.4f} | "
              f"ent {metrics['entropy']:.2f} | sps {sps:,.0f} "
              f"(rollout {t_rollout:.1f}s, update {t_update:.1f}s)")

    def _ckpt_path(self) -> str:
        return os.path.join(self.cfg.checkpoint_dir, "ckpt_latest.pt")

    def _save_checkpoint(self, final: bool = False):
        payload = {
            "brain": self.brain.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "update_idx": self.update_idx,
            "stage_idx": self.stage_idx,
            "kd_window": list(self.kd_window),
            "episodes_since_check": self._episodes_since_check,
        }
        torch.save(payload, self._ckpt_path())
        if final:
            torch.save(
                self.brain.state_dict(),
                os.path.join(self.cfg.model_dir, "doom_brain_final.pt"),
            )
        print(f"[Checkpoint] saved at step {self.global_step:,}")

    def _load_checkpoint(self):
        path = self._ckpt_path()
        if not os.path.exists(path):
            raise FileNotFoundError(f"--resume given but no checkpoint at {path}")
        payload = torch.load(path, map_location=self.device, weights_only=True)
        self.brain.load_state_dict(payload["brain"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.global_step = payload["global_step"]
        self.update_idx = payload["update_idx"]
        self.stage_idx = payload["stage_idx"]
        # Older checkpoints stored a kills-only window — start fresh then.
        self.kd_window.extend(
            (int(k), int(d)) for k, d in payload.get("kd_window", [])
        )
        self._episodes_since_check = payload["episodes_since_check"]
        self._next_ckpt = (
            self.global_step // self.cfg.checkpoint_freq + 1
        ) * self.cfg.checkpoint_freq
        print(f"[Checkpoint] resumed from step {self.global_step:,} "
              f"(stage {self.stage_idx})")
