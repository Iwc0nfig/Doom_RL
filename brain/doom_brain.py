"""
DoomBrain — windowed sequence-core orchestrator with per-episode memory tokens.

Per frame the CNN grid becomes spatial tokens (one per cell, projected to
d_model + learned 2-D position embedding) plus one READOUT token that carries
the prev-action embeddings and prev-reward projection in, and whose core
output feeds the explored action heads and the value head. The readout fusion
concatenates one embedding per action column (the NUM_HEADS explored heads plus
the prev-aim column) and a reward projection, then a Linear projects the
concatenation to d_model — so the head count is decoupled from d_model.

Aim is NOT explored. The CNN's second output, a 1-D horizontal saliency logit
list, is fused with a projection of the readout's core output to form the aim
turn logits; act() takes their argmax (deterministic), and PPO trains them by
advantage-weighted cross-entropy on the steps where the agent engaged (see
train/ppo.py), not by sampling. The explored heads (move/strafe/nav_turn/
mode/misc) keep the usual sampled policy-gradient treatment.

Time is segmented into windows of cfg.window_steps frames. The sequence core
(GRUCore on CPU/tests, Mamba2Core on the CUDA server — see brain/core.py)
scans each window from a ZERO state, so the only channel across windows is a
bank of M memory tokens: prepended to the window's token sequence (read), and
rewritten at its end by feeding M learned write queries through the core and
applying a gated residual update mem' = g*write + (1-g)*mem (write path).
Memory tokens, the gate, and the update run in fp32 — the residual
accumulates over a whole episode.

Two paths share every module:
    act()       one env step for the rollout actor (no_grad; caller wraps in
                autocast on CUDA). Carries RolloutState; performs the memory
                write + state reset at every window boundary.
    evaluate()  a (T, B) TBPTT chunk = exactly two windows for the PPO update.
                The chunk-internal memory write stays attached (one-window
                gradient lookback trains the write path); the caller detaches
                the returned memory at the chunk boundary.

Numerical contract: head distributions, log-probs, entropies and values are
always fp32 regardless of autocast — _head_dist upcasts logits before the
softmax and applies the uniform-mixture floor p' = (1-eps)*softmax + eps/K
(cfg.action_prob_floor), which bounds |log p'| at log(K/eps) so PPO
importance ratios cannot overflow.
"""

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch.distributions import Categorical

from config import Config
from brain.actions import (
    ACTION_COL_SIZES, AIM_COL, HEAD_SIZES,
)
from brain.test_cnn_encoder import ImpalaCNN
from brain.core import GRUCore, Mamba2Core


@dataclass
class RolloutState:
    """Recurrent state threaded through act(). Envs run in lockstep, so a
    single step counter serves the whole batch."""

    core_state: Any                 # sequence-core state (see brain/core.py)
    mem: torch.Tensor               # (B, M, d) fp32 memory tokens
    step_in_window: int


class DoomBrain(nn.Module):
    def __init__(
        self,
        cfg: Config,
        *,
        d_model: int | None = None,
        core_type: str | None = None,
        n_mem: int | None = None,
        encoder: nn.Module | None = None,
    ):
        super().__init__()
        d = d_model if d_model is not None else cfg.d_model
        if d % 8 != 0:
            raise ValueError(
                f"d_model must be divisible by 8 (readout embedding segment "
                f"size = d_model // 8), got {d}"
            )
        self.d_model = d
        self.n_mem = n_mem if n_mem is not None else cfg.n_memory_tokens
        self.window_steps = cfg.window_steps
        self.prob_floor = float(cfg.action_prob_floor)

        # Attribute MUST be named `visual` — train/optim.py routes parameters
        # whose name starts with "visual." onto the lower visual_lr band.
        self.visual = encoder if encoder is not None else ImpalaCNN(
            cfg.frame_h, cfg.frame_w, in_channels=1,
        )
        grid_h, grid_w = self.visual.grid_hw
        self.n_vis = grid_h * grid_w
        self.tokens_per_frame = self.n_vis + 1  # spatial cells + readout
        self.vis_proj = nn.Linear(self.visual.out_channels, d)
        self.pos_emb = nn.Parameter(torch.randn(self.n_vis, d) * 0.02)

        # Readout fusion: one embedding per action column (the explored heads
        # plus the prev-aim column) and a reward projection, concatenated and
        # projected to d_model. The Linear decouples the column count from
        # d_model (the old recipe required exactly 5 heads + 3 reward = 8 segs).
        seg = d // 8
        self.act_embeds = nn.ModuleList(
            nn.Embedding(k, seg) for k in ACTION_COL_SIZES
        )
        self.rew_proj = nn.Linear(1, 3 * seg)
        fusion_in = len(ACTION_COL_SIZES) * seg + 3 * seg
        self.readout_proj = nn.Linear(fusion_in, d)
        self.readout_base = nn.Parameter(torch.randn(d) * 0.02)

        self.mem_init = nn.Parameter(torch.randn(self.n_mem, d) * 0.02)
        self.write_queries = nn.Parameter(torch.randn(self.n_mem, d) * 0.02)
        self.write_gate = nn.Linear(2 * d, d)
        # Retain-leaning gate at init (g ~= 0.27): keeping memory is the
        # default, overwriting must be learned.
        nn.init.constant_(self.write_gate.bias, -1.0)

        core = core_type if core_type is not None else cfg.core_type
        if core == "gru":
            self.core = GRUCore(d)
        elif core == "mamba":
            self.core = Mamba2Core(
                d, cfg.n_mamba_layers, cfg.mamba_d_state, cfg.mamba_headdim
            )
        else:
            raise ValueError(f"unknown core_type {core!r} (expected 'mamba' or 'gru')")

        self.heads = nn.ModuleList(nn.Linear(d, k) for k in HEAD_SIZES)
        self.value_head = nn.Linear(d, 1)

        # Deterministic aim head: the readout's core output is projected to the
        # aim-bin logits and fused with the CNN saliency list (see _fuse_aim).
        self.n_aim_bins = self.visual.n_aim_bins
        self.aim_proj = nn.Linear(d, self.n_aim_bins)

    # ------------------------------------------------------------------
    # Shared pieces
    # ------------------------------------------------------------------

    def initial_memory(self, batch_size: int, device) -> torch.Tensor:
        """Learned per-episode memory init, (B, M, d) fp32, ATTACHED — chunk 0
        of the PPO update trains mem_init through its window-0 reads."""
        return (
            self.mem_init.unsqueeze(0)
            .expand(batch_size, -1, -1)
            .to(device=device, dtype=torch.float32)
        )

    def initial_state(self, batch_size: int, device) -> RolloutState:
        """Episode-start rollout state: zero core state, learned memory."""
        return RolloutState(
            core_state=self.core.zero_state(batch_size, device),
            mem=self.initial_memory(batch_size, device).detach(),
            step_in_window=0,
        )

    def _frame_tokens(
        self,
        frames: torch.Tensor,       # (N, 1, H, W)
        prev_action: torch.Tensor,  # (N, NUM_ACTION_COLS) int64
        prev_reward: torch.Tensor,  # (N,)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode frames into (tokens, saliency):
        tokens = (N, tokens_per_frame, d) spatial cell tokens (projection +
        position embedding) followed by the readout token; saliency =
        (N, n_aim_bins) horizontal aim-importance logits from the CNN."""
        grid, saliency = self.visual(frames)            # (N, C, gh, gw), (N, bins)
        cells = grid.flatten(2).transpose(1, 2)         # (N, n_vis, C)
        vis = self.vis_proj(cells) + self.pos_emb       # (N, n_vis, d)

        parts = [emb(prev_action[..., i]) for i, emb in enumerate(self.act_embeds)]
        parts.append(self.rew_proj(prev_reward.unsqueeze(-1).to(vis.dtype)))
        readout = self.readout_base + self.readout_proj(torch.cat(parts, dim=-1))
        tokens = torch.cat([vis, readout.unsqueeze(1).to(vis.dtype)], dim=1)
        return tokens, saliency

    def _mem_update(self, mem: torch.Tensor, write: torch.Tensor) -> torch.Tensor:
        """Gated residual write, fp32 island: the residual accumulates over
        every window of the episode, so it is kept out of autocast."""
        with torch.autocast(device_type=mem.device.type, enabled=False):
            write = write.float()
            g = torch.sigmoid(self.write_gate(torch.cat([write, mem], dim=-1)))
            return g * write + (1.0 - g) * mem

    def _head_dist(self, logits: torch.Tensor, num_actions: int,
                   temperature: torch.Tensor | float = 1.0) -> Categorical:
        """Categorical with the uniform-mixture probability floor, in fp32.

        `temperature` (a scalar or a per-row (N, 1) tensor) scales the logits
        before the softmax: >1 flattens the distribution (more exploratory
        sampling), <1 sharpens it (greedier). The default 1.0 is the unmodified
        policy used everywhere except the per-bot rollout temperature ramp."""
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        probs = (1.0 - self.prob_floor) * probs + self.prob_floor / num_actions
        return Categorical(probs=probs)

    def _dists(self, core_out: torch.Tensor,
               temperature: torch.Tensor | float = 1.0) -> list[Categorical]:
        """The explored (sampled) heads — aim is handled separately."""
        return [
            self._head_dist(head(core_out), k, temperature)
            for head, k in zip(self.heads, HEAD_SIZES)
        ]

    def _fuse_aim(self, saliency: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        """Combine the CNN saliency logits with the core-derived aim projection
        into the aim-bin logits. Additive: both gradients flow, simplest to
        train. (This is the single fusion knob — swap for a gated form here.)"""
        return saliency + self.aim_proj(feat)

    def _aim_dist(self, saliency: torch.Tensor, feat: torch.Tensor) -> Categorical:
        """Deterministic aim's distribution (used for argmax at rollout and for
        the advantage-weighted CE log-prob at update), with the standard
        probability floor."""
        return self._head_dist(self._fuse_aim(saliency, feat), self.n_aim_bins)

    # ------------------------------------------------------------------
    # Rollout path
    # ------------------------------------------------------------------

    @torch.no_grad()
    def act(
        self,
        frames: torch.Tensor,       # (N, 1, H, W)
        prev_action: torch.Tensor,  # (N, NUM_ACTION_COLS) int64
        prev_reward: torch.Tensor,  # (N,)
        state: RolloutState,
        temperature: torch.Tensor | None = None,  # (N,) per-bot, None -> 1.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, RolloutState]:
        """One step. Returns (actions (N, NUM_ACTION_COLS) i64, joint logp over
        the explored heads (N) f32, value (N) f32, new RolloutState). The last
        action column is the DETERMINISTIC aim bin (argmax) and is excluded from
        the joint log-prob.

        `temperature` scales each bot's explored-head logits before sampling, so
        the returned logp is the BEHAVIOR log-prob under the tempered policy —
        exactly what PPO needs as `old_logp` for the importance ratio (evaluate()
        re-scores at temperature 1, the optimized target). Aim is unaffected."""
        n = frames.shape[0]
        temp = 1.0 if temperature is None else temperature.view(n, 1)
        tokens, saliency = self._frame_tokens(frames, prev_action, prev_reward)
        if state.step_in_window == 0:
            # Window start: the core reads the memory bank first.
            tokens = torch.cat([state.mem.to(tokens.dtype), tokens], dim=1)
        out, core_state = self.core.step(tokens, state.core_state)
        feat = out[:, -1]  # readout token output

        dists = self._dists(feat, temp)
        explored = torch.stack([d.sample() for d in dists], dim=-1)
        logp = torch.stack(
            [d.log_prob(explored[..., i]) for i, d in enumerate(dists)], dim=-1
        ).sum(-1)
        # Aim is deterministic: argmax of the saliency-fused aim logits.
        aim = self._aim_dist(saliency, feat).probs.argmax(-1)
        actions = torch.cat([explored, aim.unsqueeze(-1)], dim=-1)
        value = self.value_head(feat).float().squeeze(-1)

        mem = state.mem
        step = state.step_in_window + 1
        if step == self.window_steps:
            # Window boundary: write memory through the core, then reset the
            # core state — memory is the only channel into the next window.
            queries = self.write_queries.unsqueeze(0).expand(n, -1, -1)
            write, core_state = self.core.step(
                queries.to(out.dtype), core_state
            )
            mem = self._mem_update(mem, write)
            core_state = self.core.zero_state(n, frames.device)
            step = 0
        return actions, logp, value, RolloutState(core_state, mem, step)

    # ------------------------------------------------------------------
    # Training path (TBPTT chunk = two windows)
    # ------------------------------------------------------------------

    def evaluate(
        self,
        frames: torch.Tensor,       # (T, B, 1, H, W)
        prev_action: torch.Tensor,  # (T, B, NUM_ACTION_COLS) int64
        prev_reward: torch.Tensor,  # (T, B)
        actions: torch.Tensor,      # (T, B, NUM_ACTION_COLS) int64
        mem0: torch.Tensor,         # (B, M, d) fp32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-evaluate a chunk under the current policy. Returns
        (explored joint logp (T,B) f32, per-explored-head entropy (T,B,NUM_HEADS)
        f32, values (T,B) f32, memory after the chunk (B,M,d) f32, aim log-prob
        of the taken aim bin (T,B) f32). Aim is excluded from logp/entropy — PPO
        trains it by advantage-weighted CE using aim_logp.

        Each window is one fresh-state core forward over
        [memory | frame tokens | write queries]; the gated write between the
        chunk's windows stays attached. The caller detaches the returned
        memory, which realises the one-window-lookback gradient policy.
        """
        t, b = frames.shape[:2]
        w = self.window_steps
        if t % w != 0:
            raise ValueError(f"chunk length {t} is not a multiple of window_steps {w}")
        p = self.tokens_per_frame
        m = self.n_mem

        tokens, saliency = self._frame_tokens(
            frames.flatten(0, 1),
            prev_action.flatten(0, 1),
            prev_reward.flatten(0, 1),
        )
        tokens = tokens.view(t, b, p, self.d_model)
        saliency = saliency.view(t, b, self.n_aim_bins)

        queries = self.write_queries.unsqueeze(0).expand(b, -1, -1)
        readout_idx = m + torch.arange(w, device=frames.device) * p + (p - 1)

        mem = mem0
        feats = []
        for t0 in range(0, t, w):
            frame_seq = (
                tokens[t0 : t0 + w]
                .permute(1, 0, 2, 3)            # (B, W, P, d)
                .reshape(b, w * p, self.d_model)
            )
            seq = torch.cat(
                [mem.to(frame_seq.dtype), frame_seq, queries.to(frame_seq.dtype)],
                dim=1,
            )
            out = self.core(seq)                # (B, M + W*P + M, d)
            feats.append(out[:, readout_idx].transpose(0, 1))  # (W, B, d)
            mem = self._mem_update(mem, out[:, -m:])

        core_out = torch.cat(feats, dim=0)      # (T, B, d)
        dists = self._dists(core_out)
        logp = torch.stack(
            [d.log_prob(actions[..., i]) for i, d in enumerate(dists)], dim=-1
        ).sum(-1)
        entropy = torch.stack([d.entropy() for d in dists], dim=-1)
        values = self.value_head(core_out).float().squeeze(-1)
        aim_logp = self._aim_dist(saliency, core_out).log_prob(actions[..., AIM_COL])
        return logp, entropy, values, mem, aim_logp



