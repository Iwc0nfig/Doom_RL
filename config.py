from dataclasses import dataclass, field
import torch


@dataclass
class Stage:
    name: str
    maps: list[str]
    
@dataclass
class Config:
    # --- Environment ---
    env_id: str = "VizdoomDeathmatch-v4"
    frame_h: int = 120
    frame_w: int = 160
    frame_skip: int = 4

    # --- Episode geometry (fixed-duration deathmatch) ---
    # Each training window lasts EXACTLY this many agent actions, carved out of
    # the continuous self-play match; death force-respawns the player and never
    # ends the window, so all slots stay in lockstep. Must be a multiple of
    # bptt_horizon. The wrapper's step counter — not the engine timeout — ends
    # the window.
    episode_steps: int = 4096
    # --- Spawn placement (SpawnManager) ---
    # Fraction of the map diagonal used as the minimum distance between a player
    # and its death-respawn spot (warped away from the killer). SpawnManager
    # falls back to the farthest available area when nothing satisfies it.
    spawn_min_distance_frac: float = 0.15

    d_model: int = 256           # token width; must be divisible by 8 (fusion)
    core_type: str = "mamba"     # "mamba" (CUDA server) | "gru" (CPU tests)
    n_mamba_layers: int = 3
    mamba_d_state: int = 64
    mamba_headdim: int = 64
    n_memory_tokens: int = 18
    window_steps: int = 128      # frames per window: 128 * 4 tics / 35 ~= 14.6 s
    # TBPTT chunk length, in env steps. MUST equal 2 * window_steps: the memory
    # write at the chunk-internal window boundary stays attached (one-window
    # gradient lookback trains the write path); writes at chunk edges detach.
    bptt_horizon: int = 256



    # --- Self-play multiplayer ---
    # Each match is a networked free-for-all of players_per_match real players
    # (1 host + the rest joins). n_envs MUST equal players_per_match * n_matches:
    # every env slot is one player, every group of players_per_match consecutive
    # slots is one match. Match m hosts on port mp_port_base + m.
    players_per_match: int = 8
    n_matches: int = 1
    mp_port_base: int = 5029
    viz_connect_timeout: int = 8000

    # --- Snapshot pool (validation opponents) ---
    # Training is pure mirror self-play — every match slot runs the current
    # policy and is trained on, so no slots are spent on opponents
    # (n_snapshot_slots_per_match = 0). The pool exists purely to supply the
    # validation phase with PAST versions of the policy to play against.
    n_snapshot_slots_per_match: int = 0
    pool_dir: str = "./outs/pool/"
    pool_size_limit: int = 20          # ancestor + most recent (limit-1)
    snapshot_save_interval_updates: int = 20

    # --- Per-bot exploration temperature (training rollout) ---
    # In-rollout behavioral diversity over the single shared policy: the
    # players_per_match bots of a match sample their explored action heads on a
    # geometric temperature ramp across the match,
    #   T_i = explore_temp_min * (explore_temp_max/explore_temp_min)**(i/players_per_match)
    # so slot 0 is greediest (quality) and the last slot most exploratory. The
    # sampled action's behavior log-prob is stored for PPO; evaluate() optimizes
    # the temperature-1 target, so the importance ratio stays correct.
    explore_temp_min: float = 1.0
    explore_temp_max: float = 1.25

    # --- Validation (1-vs-(P-1) min-K/D probe) ---
    # Every eval_interval_updates, run no-train FFA matches with
    # eval_n_current_per_match slot(s) on the current policy (new) and the rest
    # on a sampled PAST snapshot (old), both near-greedy at eval_temperature.
    # Opponents = val_n_opponents snapshots (most recent + older); the curriculum
    # advances when the new bot's MINIMUM K/D across those opponents clears
    # val_kd_threshold. Min-over-past resists non-transitive strategy cycling.
    eval_interval_updates: int = 20
    eval_n_matches: int = 8
    eval_steps: int = 512
    eval_port_base: int = 7029         # distinct from mp_port_base (training)
    eval_n_current_per_match: int = 1  # new-policy slots per match; rest are old
    val_n_opponents: int = 3           # distinct past snapshots faced
    eval_temperature: float = 0.5      # near-greedy sampling for new and old bots
    val_kd_threshold: float = 1.5      # advance when the min new-bot K/D exceeds this

    # --- Training ---
    n_envs: int = 8
    n_episodes: int = 8
    # Env steps per PPO update = n_episodes * episode_steps, collected as
    # n_episodes / n_envs lockstep waves (each wave = n_envs full episodes).
    # Every update boundary is an episode boundary; frames are stored on CPU
    # as uint8, so this is VRAM-free to scale.
    step_budget: int = episode_steps * n_episodes
    mini_batch_size: int = 32   # episodes per optimizer step
    n_epochs: int = 4
    amp_dtype: torch.dtype = torch.bfloat16 # compute dtype: temporal state + autocast
    total_timesteps: int = 100_000_000

    # --- Optimisation ---
    # End-to-end PPO: the CNN trains from the RL gradient (it backprops through
    # the sequence core via the spatial tokens). It rides its own param group at
    # the lower visual_lr (pixel encoders are LR-sensitive under PPO); the core,
    # token/memory parameters, heads, value, embeddings and reward projection
    # use the higher temporal_lr. Both live in the single PPO optimizer
    # (train/optim.py).
    visual_lr: float = 3e-4    # CNN encoder
    temporal_lr: float = 3e-4  # core + tokens/memory + heads + value + embeddings
    weight_decay: float = 5e-5
    max_grad_norm: float = 1.0
    clip_range: float = 0.2

    
    gamma: float = 1.0
    event_gae_lambda: float = 0.99
    
    kill_reward: float = 1.0
    # Damage taken: -damage_taken/damage_norm per step, decayed tighter at
    # damage_taken_gae_lambda. 100 HP of damage (one death's worth) sums to -1.
    damage_taken_gae_lambda: float = 0.8
    damage_norm: float = 150
    # Damage dealt: +damage_given/damage_norm per step. lambda 0 (no backward
    # spreading) makes it a dense IMMEDIATE positive bonus — kills stay the
    # primary signal carried over the horizon by event_gae_lambda; this only
    # raises positive-reward density without altering that credit assignment.
    damage_given_gae_lambda: float = 0.0



    vf_coef: float = 0.5
    ent_coef: float = 0.001   # entropy bonus weight; applied to the SUMMED explored-head entropy
    # Deterministic-aim self-imitation weight. Aim is not explored: it is trained
    # by advantage-weighted cross-entropy toward the taken bin on engage steps
    # (train/ppo.py). Scales that aim CE term in the total loss.
    aim_coef: float = 1.0
    # Uniform-mixture floor on every categorical head: p' = (1-ε)·softmax + ε/K.
    # Caps |log p'| at log(K/ε) so the PPO importance ratio is bounded at the
    # source and can never overflow. Consumed in brain/doom_brain._head_dist.
    action_prob_floor: float = 0.01



    # --- Map curriculum ---
    # Rolling window of per-window (kills, deaths) kept only for the logged k/d
    # chart; stage advancement is driven by win-rate vs the Frozen Ancestor
    # (see eval config), not by k/d. Each stage is just a map pool; advancing
    # rebuilds the match arena on the new maps (map is fixed per match life).
    # Map order is danger-sorted (easy → hard) by scripts/score_map_danger.py.
    curriculum_window: int = 64
    curriculum_stages: list[Stage] = field(default_factory=lambda: [
        Stage(
            name="Tier 0.0 - Aim Training",
            maps=["map02"],
        ),
        Stage(
            name="Tier 0.5 - Easiest",
            maps=["map23"],
        ),
        Stage(
            name="Tier 0.75 - Easy",
            maps=["map05"],
        ),
        Stage(
            name="Tier 1.0 - Easy",
            maps=["map18"],
        ),
        Stage(
            name="Tier 1.0 Advanced",
            maps=["map23", "map05", "map18"],
        ),
        Stage(
            name="Tier 1.5 - Arena",
            maps=["map22", "map08"],
        ),
        Stage(
            name="Tier 2 - Extended",
            maps=["map23", "map05", "map18", "map22", "map08"],
        ),
        Stage(
            name="Tier 2.5 - Arena Hard",
            maps=["map14", "map15"],
        ),
        Stage(
            name="Tier 3 - Complex",
            maps=["map09", "map24", "map20", "map01", "map11", "map16"],
        ),
        Stage(
            name="Tier 3.5 - Arena Peak",
            maps=["map12", "map04"],

        ),
        Stage(
            name="Tier 4 - City",
            maps=["map03", "map07", "map10", "map21", "map06",
                  "map19", "map02", "map13", "map17"],
        ),
    ])

    @property
    def map_pool(self) -> list[str]:
        return [m for stage in self.curriculum_stages for m in stage.maps]

    def validate(self):
        """Check the window/chunk geometry invariants.

        Called from Trainer.__init__ (not __post_init__) because train.py
        --tiny mutates the dataclass after construction.
        """
        if self.d_model % 8 != 0:
            raise ValueError(
                f"d_model must be divisible by 8 (readout embedding segment "
                f"size = d_model // 8), got {self.d_model}"
            )
        if self.episode_steps % self.window_steps != 0:
            raise ValueError(
                f"episode_steps {self.episode_steps} must be a multiple of "
                f"window_steps {self.window_steps}"
            )
        if self.bptt_horizon != 2 * self.window_steps:
            raise ValueError(
                f"bptt_horizon {self.bptt_horizon} must equal 2 * window_steps "
                f"({2 * self.window_steps}): one chunk = two windows, so the "
                f"chunk-internal memory write keeps its gradient (one-window "
                f"lookback) while chunk-edge writes detach"
            )
        if self.episode_steps % self.bptt_horizon != 0:
            raise ValueError(
                f"episode_steps {self.episode_steps} must be a multiple of "
                f"bptt_horizon {self.bptt_horizon}"
            )
        if self.n_episodes % self.n_envs != 0:
            raise ValueError(
                f"n_episodes {self.n_episodes} must be a multiple of n_envs "
                f"{self.n_envs} so each PPO update is a whole number of "
                f"lockstep waves"
            )
        if self.step_budget != self.episode_steps * self.n_episodes:
            raise ValueError(
                f"step_budget {self.step_budget} must equal episode_steps * "
                f"n_episodes ({self.episode_steps * self.n_episodes})"
            )
        if self.n_envs != self.players_per_match * self.n_matches:
            raise ValueError(
                f"n_envs {self.n_envs} must equal players_per_match * n_matches "
                f"({self.players_per_match * self.n_matches}): every env slot is "
                f"one player in a self-play match"
            )

    # --- Visual: single-stream IMPALA CNN ---
    use_cnn_encoder: bool = True

    # --- Paths ---
    tensorboard_log: str = "./logs/ppo_tensorboard/"
    checkpoint_freq: int = 1_000_000
    checkpoint_dir: str = "./outs/checkpoints/"
    model_dir: str = "./outs/models/"
    maps_dir: str = "./maps/"

    seed: int = 42
