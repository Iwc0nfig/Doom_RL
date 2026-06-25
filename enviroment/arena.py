"""
Process-based self-play arena — Sample-Factory-style multi-match orchestration.

Self-play in ViZDoom is networked multiplayer (host + joins per match). The
robust way to drive it (per Sample Factory, the reference implementation) is to
run every player instance in its own worker and step them together with explicit
TIMEOUTS — never the one-player-per-AsyncVectorEnv-worker pattern, which stacks
AsyncVectorEnv's per-step barrier on ViZDoom's own per-tic network sync and
deadlocks.

Workers are PROCESSES, not threads: ViZDoom's init() releases the GIL (so a
match connects), but make_action does NOT reliably release it, so threaded
synchronous stepping deadlocks (host's make_action holds the GIL while waiting
for a join that can't run). Separate processes give true parallelism. The arena
fans the per-slot action out to every worker, then collects every result with a
timeout, so a desync raises instead of hanging forever.

Observations travel through a SHARED-MEMORY buffer, not the result queue: each
worker owns one (H, W, C) row and writes its frame in place, so per-step IPC is a
few control bytes per worker instead of a ~19 KB frame pickle (Sample Factory
exchanges shared-memory addresses, not data). The arena copies the stacked buffer
out once per step so the returned obs stays valid after the next step overwrites.

Slot ordering is flat and match-major: slots [m*P .. m*P+P-1] are the P players
of match m (slot m*P is the host). This is the same flat (M*P,) layout the
brain, buffer and reward shaper already expect.
"""

import multiprocessing as mp
import time
import traceback
from multiprocessing import shared_memory
from queue import Empty

import numpy as np


def _worker_loop(env_fn, task_q, result_q, shm_name, slot, obs_shape, num_envs):
    """Module-level so it is picklable for the Windows 'spawn' start method.

    The worker writes its observation into row `slot` of the shared-memory buffer
    `shm_name`; the result queue carries only small control tokens, never the
    frame."""
    # Windows defaults to a ~15.6 ms timer tick, which gates the ViZDoom netcode's
    # per-tic sync wait and dominates multiplayer step time (~16 ms/tic here vs
    # ~0.7 ms/tic single-player). Requesting 1 ms granularity lets networked tics
    # run at engine speed — measured ~3x faster rollout. No-op off Windows; the OS
    # restores the default tick when the worker process exits.
    import sys
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
    try:
        shm = shared_memory.SharedMemory(name=shm_name)
        obs_view = np.ndarray((num_envs, *obs_shape), dtype=np.uint8, buffer=shm.buf)
        env = env_fn()
    except Exception as exc:  # noqa: BLE001
        result_q.put(("error", f"{type(exc).__name__}: {exc}", traceback.format_exc()))
        return
    try:
        while True:
            task, data = task_q.get()
            if task == "tic":
                env.tic(data)
                result_q.put(("tic", None))
            elif task == "finish":
                obs, _, term, trunc, info = env.finish_step()
                obs_view[slot] = obs
                result_q.put(("finish", term, trunc, info))
            elif task == "reset":
                obs, info = env.reset(seed=data)
                obs_view[slot] = obs
                result_q.put(("reset", info))
            elif task == "call":
                method, args = data
                getattr(env, method)(*args)
                result_q.put(("call", None))
            elif task == "close":
                env.close()
                shm.close()
                result_q.put(("close", None))
                return
    except Exception as exc:  # noqa: BLE001 — surface any worker failure to the arena
        result_q.put(("error", f"{type(exc).__name__}: {exc}", traceback.format_exc()))


class DoomArena:
    """Drives M*P player processes as one synchronized vector of env slots.

    Mirrors the slice of the Gymnasium vector API the trainer uses: reset(),
    step(), call(), close(). step() returns infos as a dict of stacked arrays
    (like AsyncVectorEnv), so the reward shaper indexes infos["kills_this_step"]
    unchanged.
    """

    def __init__(self, env_fns, *, frame_skip: int, obs_shape, reset_timeout: float = 180.0,
                 step_timeout: float = 60.0):
        self.num_envs = len(env_fns)
        self.frame_skip = int(frame_skip)
        self._obs_shape = tuple(obs_shape)
        self._reset_timeout = reset_timeout
        self._step_timeout = step_timeout
        self._closed = False

        ctx = mp.get_context("spawn")
        # Shared-memory observation buffer: one (H, W, C) uint8 row per worker.
        # Workers write their frame in place; the arena reads the whole stacked
        # array without per-step frame pickling.
        nbytes = int(self.num_envs * np.prod(self._obs_shape))
        self._shm = shared_memory.SharedMemory(create=True, size=nbytes)
        self._obs = np.ndarray(
            (self.num_envs, *self._obs_shape), dtype=np.uint8, buffer=self._shm.buf
        )
        self._task_qs = []
        self._result_qs = []
        self._procs = []
        for slot, fn in enumerate(env_fns):
            tq, rq = ctx.Queue(), ctx.Queue()
            p = ctx.Process(
                target=_worker_loop,
                args=(fn, tq, rq, self._shm.name, slot, self._obs_shape, self.num_envs),
                daemon=True,
            )
            p.start()
            self._task_qs.append(tq)
            self._result_qs.append(rq)
            self._procs.append(p)

    def _collect(self, expected: str, timeout: float):
        # Poll every still-pending worker within ONE shared deadline rather than
        # blocking strictly in worker order. If a peer already failed (e.g. a
        # join that lost its connect race), its real traceback is sitting in its
        # own queue while the host blocks in init(); round-robin polling surfaces
        # that error in seconds instead of waiting the full timeout on worker 0
        # and reporting a generic "deadlock" that hides the true cause.
        n = len(self._result_qs)
        out = [None] * n  # worker-indexed: callers rely on slot i == worker i
        pending = set(range(n))
        deadline = time.monotonic() + timeout
        poll = 0.5  # per-queue wait cap so one hung worker can't starve the rest
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            for i in sorted(pending):
                wait = min(poll, deadline - time.monotonic())
                if wait <= 0:
                    break
                try:
                    res = self._result_qs[i].get(timeout=wait)
                except Empty:
                    continue
                if res[0] == "error":
                    self.close()
                    raise RuntimeError(f"arena worker {i} failed: {res[1]}\n{res[2]}")
                if res[0] != expected:
                    self.close()
                    raise RuntimeError(f"arena worker {i}: expected {expected!r}, got {res[0]!r}")
                out[i] = res
                pending.discard(i)
        if pending:
            self.close()
            raise RuntimeError(
                f"arena workers {sorted(pending)} timed out after {timeout}s "
                f"waiting for {expected!r} (still pending — multiplayer "
                f"desync/deadlock, or a peer failed without surfacing)"
            )
        return out

    def reset(self, seed=None):
        for i, tq in enumerate(self._task_qs):
            tq.put(("reset", None if seed is None else seed + i))
        res = self._collect("reset", self._reset_timeout)
        # Every worker has written its slot by the time its token arrives.
        obs = self._obs.copy()
        infos = [r[1] for r in res]
        return obs, infos

    def step(self, actions):
        # Advance one engine tic at a time across ALL players (frame_skip tics
        # per agent step). Per-tic barriers keep every player on the same server
        # tic — a multi-tic make_action per player lets the host run ahead and
        # deadlock the joins. The action row is held for every tic (frame skip).
        for _ in range(self.frame_skip):
            for i, tq in enumerate(self._task_qs):
                tq.put(("tic", actions[i]))
            self._collect("tic", self._step_timeout)
        for tq in self._task_qs:
            tq.put(("finish", None))
        res = self._collect("finish", self._step_timeout)

        # All slots written; copy out so the result survives the next step.
        obs = self._obs.copy()
        terms = np.array([bool(r[1]) for r in res], dtype=bool)
        truncs = np.array([bool(r[2]) for r in res], dtype=bool)
        # Stack per-env info dicts into a dict of arrays (AsyncVectorEnv shape).
        keys = res[0][3].keys()
        infos = {k: np.array([r[3][k] for r in res]) for k in keys}
        rewards = np.zeros(self.num_envs, dtype=np.float32)  # shaping is external
        return obs, rewards, terms, truncs, infos

    def call(self, method: str, *args):
        for tq in self._task_qs:
            tq.put(("call", (method, args)))
        self._collect("call", self._reset_timeout)

    def close(self):
        if self._closed:
            return
        self._closed = True
        for tq in self._task_qs:
            try:
                tq.put(("close", None))
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        try:
            self._shm.close()
            self._shm.unlink()
        except Exception:
            pass
