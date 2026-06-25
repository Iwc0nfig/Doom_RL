# 🔫 Doom RL — a Mamba agent that learns Deathmatch from pixels

Hey 👋 This is an agent that learns to play **ViZDoom Deathmatch** straight from raw
pixels, with no scripted bots to fight — it only ever plays against **copies of itself**
(mirror self-play). The whole thing is built around a **Mamba (SSM) sequence core**
instead of the usual LSTM/transformer recurrence, plus a small bank of **per-episode
memory tokens** so the agent can carry information across time.

It's a personal research project where I wanted to see how far I could push a clean,
production-style PPO pipeline with a state-space backbone in a hard, partially-observed,
multiplayer environment.

---

## ✨ What's interesting here

- **Mamba2 sequence core** (`mamba_ssm` CUDA kernels) as the temporal backbone, with a
  swappable **GRU core** for CPU testing — same 3-method contract, so the rest of the
  brain doesn't care which one is running.
- **Windowed recurrence + memory tokens.** Time is cut into fixed windows; the core
  scans each window from a *zero* state, and the only thing crossing window boundaries is
  a bank of `M` learned memory tokens that get **read** (prepended) and **rewritten**
  with a gated residual update at every boundary. Memory + gate run in fp32 so they stay
  stable across a whole episode.
- **Pure mirror self-play.** Every slot in a networked free-for-all match runs the
  *current* policy and is trained on — no slot is wasted on a frozen opponent. Past
  snapshots are kept only to **validate** against (a 1-vs-(P-1) min-K/D probe).
- **IMPALA CNN encoder**, trained end-to-end from the RL gradient (it backprops through
  the sequence core), on its own lower LR because pixel encoders are touchy under PPO.
- **Split action space:** the policy *explores* movement / strafe / nav-turn / mode /
  misc via sampled categorical heads, while **aim is deterministic** — argmax over
  saliency-fused turn logits, trained by advantage-weighted cross-entropy instead of
  being sampled. By construction, firing is only possible while the fine aim turn is in
  control (you can't fire while coarse-navigating).
- **Event-based reward shaping** done entirely outside the engine: kills, damage dealt,
  and damage taken each get their own GAE-λ so credit assignment is tuned per signal.
- **Map curriculum** that advances easy → hard based on validation win-rate against past
  selves, not raw K/D (min-over-past resists strategy cycling).
- **TBPTT** training: a chunk is exactly two windows, so the chunk-internal memory write
  keeps its gradient (one-window lookback) while chunk-edge writes detach.

---

## 🧠 Architecture at a glance

```
raw frame (120x160x1, uint8)
        │
   IMPALA CNN  ──► spatial tokens (+2D pos emb)  ──┐
        │                                          ├──►  Mamba2 / GRU core  ──► action heads + value
        └──► 1D aim saliency logits                │            ▲
                                                   │       memory tokens (read/write)
   READOUT token (prev actions + prev reward) ─────┘
```

- The **READOUT** token carries previous-action embeddings and a reward projection in;
  its core output drives the explored action heads and the value head.
- Head count is decoupled from `d_model` via a learned fusion projection.
- All distributions, log-probs, entropies and values are computed in **fp32** with a
  uniform-mixture floor on every head, so PPO importance ratios can never overflow.

---

## 📦 Setup

I run everything in a conda env called `doom_ssm` (Python 3.12, CUDA 12.8, PyTorch 2.11).
The key pieces are `mamba-ssm`, `causal-conv1d`, `vizdoom`, `gymnasium` and a CUDA build
of `torch`.

```bash
# create the env from the spec
conda env create -f environment.yml
conda activate doom_ssm
```

> ⚠️ The **Mamba core needs a CUDA GPU** — the `mamba_ssm` kernels are GPU-only. For
> local / CPU work, the code falls back to the GRU core and a tiny test brain (see below).

---

## 🚀 Running

```bash
# start training at the first curriculum stage
python train.py

# resume from the latest checkpoint
python train.py --resume

# train on the GPU server
python train.py --server

# override stuff on the fly
python train.py --n_envs 16 --total_timesteps 100000000 --seed 42
```

### CPU smoke test 🧪

There's a `TinyBrain` (GRU-based, CPU-only) whose whole job is to verify the pipeline
runs end-to-end — env → rollout → PPO update → buffer clear — in **seconds**, with zero
GPU. Accuracy is irrelevant; it's a shape/flow check.

```bash
python train.py --tiny
```

If that reaches a PPO update without crashing, the plumbing is sound.

---

## 🗂️ Project layout

```
brain/           the agent: CNN encoder, Mamba/GRU cores, memory, action heads
  doom_brain.py    windowed orchestrator (act / evaluate paths, memory read+write)
  core.py          swappable Mamba2Core (GPU) and GRUCore (CPU)
  cnn_encoder.py   IMPALA CNN
  actions.py       explored heads + deterministic aim → 8 ViZDoom buttons
  tiny_brain.py    CPU smoke-test brain

enviroment/      ViZDoom self-play deathmatch wrapper, arena, spawn manager
train/           PPO update, rollout buffer, reward shaping, trainer loop,
                 evaluation, snapshot pool, optimizer
config.py        single source of truth for every hyperparameter + invariants
train.py         entry point
tests/           shape/flow tests for the core, memory, and multiprocessing
```

---

## 🔧 Key hyperparameters

Everything lives in [`config.py`](config.py) and the geometry invariants are checked at
startup (`Config.validate`). A few of the load-bearing ones:

| Knob | Default | What it does |
|---|---|---|
| `d_model` | 256 | token width (must be divisible by 8) |
| `core_type` | `mamba` | `mamba` on GPU, `gru` for CPU/tests |
| `n_memory_tokens` | 18 | per-episode memory bank size |
| `window_steps` | 128 | frames per memory window (~14.6s of play) |
| `bptt_horizon` | 256 | TBPTT chunk = exactly 2 windows |
| `players_per_match` | 8 | self-play free-for-all size |
| `episode_steps` | 4096 | fixed window of agent actions per episode |

---

## 📚 Why I built it

I'm into the more abstract side of AI, and Deathmatch is a brutal little testbed:
partial observability, long horizons, non-transitive strategies, and an opponent that's
always exactly as good as you are. State-space models are a clean fit for the long
temporal structure, and self-play means the difficulty curve generates itself. Mostly I
wanted to build the whole RL stack the *right* way — efficient, scoped, and verifiable —
rather than something that just barely works.

---

If you have questions or ideas, feel free to open an issue. 🙂
