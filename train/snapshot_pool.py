"""
Snapshot pool of past policy versions — VALIDATION opponents.

Periodically the current policy's weights are frozen into the pool. Training
itself is pure mirror self-play (no pool slots in the rollout); the pool exists
so the validation probe can pit the current policy against PAST versions of
itself (1-vs-(P-1) FFA, min-K/D gate) — beating recent and older selves resists
strategy collapse/cycling.

Snapshot brains are loaded lazily and cached, run in eval()/no-grad in the main
process alongside the current brain (the arena only simulates). The FIRST
snapshot (step 0, saved at trainer init) is the oldest reference and is never
evicted.

Sampling is uniform over the pool for now; prioritized (win-rate-weighted)
selection is a later refinement.
"""

import os

import numpy as np
import torch


class SnapshotPool:
    def __init__(self, cfg, brain_cls, device, seed: int = 0, ref_state=None):
        self.cfg = cfg
        self.brain_cls = brain_cls
        self.device = device
        self.dir = cfg.pool_dir
        os.makedirs(self.dir, exist_ok=True)
        self.size_limit = int(cfg.pool_size_limit)
        self._ids: list[int] = []          # snapshot ids (global_step), [0] = ancestor
        self._cache: dict[int, object] = {}  # id -> frozen brain
        self._rng = np.random.default_rng(seed)
        # Architecture fingerprint of the CURRENT brain. discover() admits only
        # snapshots that match it, so a pool polluted by a --tiny smoke run or an
        # older config can never reach load_state_dict in eval (None = no check,
        # legacy behaviour).
        self._ref_sig = self._sig(ref_state) if ref_state is not None else None

    # ------------------------------------------------------------------
    @staticmethod
    def _sig(state) -> dict:
        """Architecture fingerprint: param name -> shape. Two brains are
        load_state_dict-compatible iff their signatures are equal."""
        return {k: tuple(v.shape) for k, v in state.items()}

    def _path(self, snap_id: int) -> str:
        return os.path.join(self.dir, f"snap_{snap_id}.pt")

    def save(self, brain, step: int):
        """Freeze the current brain weights into the pool under id `step`."""
        torch.save(brain.state_dict(), self._path(step))
        self._ids.append(int(step))
        self._evict()

    def _evict(self):
        # Keep the ancestor (oldest) plus the most recent (size_limit - 1).
        if len(self._ids) <= self.size_limit:
            return
        ancestor, rest = self._ids[0], self._ids[1:]
        keep_rest = rest[-(self.size_limit - 1):]
        for snap_id in rest[: len(rest) - len(keep_rest)]:
            self._cache.pop(snap_id, None)
            try:
                os.remove(self._path(snap_id))
            except OSError:
                pass
        self._ids = [ancestor] + keep_rest

    def discover(self):
        """Repopulate ids from existing snap_*.pt files (for --resume), sorted so
        the lowest step stays the ancestor at index 0. Snapshots whose
        architecture does not match the current brain (left over from a --tiny
        smoke run or an older config) are skipped, so an incompatible pool can
        never crash load_state_dict in eval."""
        found = []
        for name in os.listdir(self.dir):
            if name.startswith("snap_") and name.endswith(".pt"):
                try:
                    found.append(int(name[len("snap_"):-len(".pt")]))
                except ValueError:
                    pass
        if self._ref_sig is None:
            self._ids = sorted(found)
            return
        admitted, skipped = [], 0
        for snap_id in sorted(found):
            try:
                state = torch.load(self._path(snap_id), map_location="cpu", weights_only=True)
            except Exception:
                skipped += 1
                continue
            if self._sig(state) == self._ref_sig:
                admitted.append(snap_id)
            else:
                skipped += 1
        if skipped:
            print(f"[SnapshotPool] skipped {skipped} incompatible snapshot(s) in "
                  f"{self.dir} (architecture mismatch with the current brain)")
        self._ids = admitted

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._ids)

    @property
    def ancestor_id(self):
        return self._ids[0] if self._ids else None

    def ids(self) -> list[int]:
        return list(self._ids)

    def sample(self, n: int) -> list[int]:
        """Uniformly sample n snapshot ids (with replacement). Empty if no pool."""
        if not self._ids:
            return []
        return [int(x) for x in self._rng.choice(self._ids, size=n, replace=True)]

    def get_brain(self, snap_id: int):
        """Lazily load + cache a frozen, eval-mode brain for `snap_id`."""
        brain = self._cache.get(snap_id)
        if brain is None:
            brain = self.brain_cls(self.cfg).to(self.device)
            state = torch.load(self._path(snap_id), map_location=self.device, weights_only=True)
            brain.load_state_dict(state)
            brain.eval()
            for p in brain.parameters():
                p.requires_grad_(False)
            self._cache[snap_id] = brain
        return brain
