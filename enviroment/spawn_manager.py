import json
import os
from functools import lru_cache

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_AREAS_PATH = os.path.join(_PROJECT_ROOT, "map_spawn_areas.json")
DEFAULT_BOUNDS_PATH = os.path.join(_PROJECT_ROOT, "map_boundaries.json")


class SpawnManager:
    def __init__(
        self,
        areas_path: str = DEFAULT_AREAS_PATH,
        bounds_path: str = DEFAULT_BOUNDS_PATH,
        distance_frac: float = 0.4,
    ):
        with open(areas_path) as f:
            raw_areas = json.load(f)
        with open(bounds_path) as f:
            bounds = json.load(f)

        self.distance_frac = float(distance_frac)
        self._areas: dict[str, np.ndarray] = {}     # (N, 2) float32
        self._min_dist: dict[str, float] = {}

        for name, info in raw_areas.items():
            areas = info["areas"]
            if not areas:
                continue
            xy = np.array([(a["x"], a["y"]) for a in areas], dtype=np.float32)
            self._areas[name] = xy

            if name in bounds:
                bx = bounds[name]["x"]
                by = bounds[name]["y"]
                diag = float(np.hypot(bx[1] - bx[0], by[1] - by[0]))
            else:
                # Fallback: derive diag from the area cloud itself.
                diag = float(np.hypot(
                    xy[:, 0].max() - xy[:, 0].min(),
                    xy[:, 1].max() - xy[:, 1].min(),
                ))
            self._min_dist[name] = self.distance_frac * diag

    def has_map(self, map_name: str) -> bool:
        return map_name.upper() in self._areas

    def min_distance(self, map_name: str) -> float:
        return self._min_dist[map_name.upper()]

    def initial_spawns(
        self,
        map_name: str,
        num_bots: int,
        rng: np.random.Generator,
    ) -> tuple[tuple[float, float], list[tuple[float, float]]]:
        """
        Pick num_bots distinct bot areas, then place agent at the area whose
        minimum distance to any bot is >= X (fallback: argmax). Bots are placed
        first; if there are fewer than num_bots+1 areas, bots may share areas.
        """
        key = map_name.upper()
        xy = self._areas[key]
        x_min = self._min_dist[key]
        n = xy.shape[0]

        if n == 0:
            return (0.0, 0.0), []

        # 1. Bot picks: distinct if possible.
        if num_bots >= n:
            # Cover all areas, leaving one for the agent.
            agent_idx = int(rng.integers(0, n))
            bot_idx = [i for i in range(n) if i != agent_idx]
            # Pad by repeating random areas if num_bots > n - 1.
            while len(bot_idx) < num_bots:
                bot_idx.append(int(rng.integers(0, n)))
            bots_xy = xy[bot_idx]
            ax, ay = float(xy[agent_idx, 0]), float(xy[agent_idx, 1])
            return (ax, ay), [(float(p[0]), float(p[1])) for p in bots_xy]

        bot_idx = rng.choice(n, size=num_bots, replace=False)
        bots_xy = xy[bot_idx]

        # 2. Agent: score remaining areas by min distance to chosen bots.
        agent_mask = np.ones(n, dtype=bool)
        agent_mask[bot_idx] = False
        cand = np.nonzero(agent_mask)[0]
        cand_xy = xy[cand]                                     # (M, 2)
        # Distances from each candidate to each bot — small (M x num_bots).
        d = np.linalg.norm(
            cand_xy[:, None, :] - bots_xy[None, :, :], axis=-1
        )
        min_d = d.min(axis=1)                                  # (M,)
        ok = min_d >= x_min
        if ok.any():
            chosen = int(rng.choice(cand[ok]))
        else:
            chosen = int(cand[int(np.argmax(min_d))])

        ax, ay = float(xy[chosen, 0]), float(xy[chosen, 1])
        return (ax, ay), [(float(p[0]), float(p[1])) for p in bots_xy]

    def respawn_bot(
        self,
        map_name: str,
        agent_xy: tuple[float, float],
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        """
        Pick a single area whose distance to the agent is >= X.
        Fallback to the farthest area.
        """
        key = map_name.upper()
        xy = self._areas[key]
        x_min = self._min_dist[key]

        ax, ay = agent_xy
        d = np.linalg.norm(xy - np.array([ax, ay], dtype=np.float32), axis=1)
        ok = np.nonzero(d >= x_min)[0]
        if ok.size > 0:
            chosen = int(rng.choice(ok))
        else:
            chosen = int(np.argmax(d))
        return float(xy[chosen, 0]), float(xy[chosen, 1])

    def respawn_agent(
        self,
        map_name: str,
        avoid_xy: tuple[float, float],
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        """Pick a spot far from `avoid_xy` for the agent's death respawn — same
        farthest-from-a-point selection as respawn_bot, named for the agent call
        site (avoid = where the agent just died, i.e. near its killer)."""
        return self.respawn_bot(map_name, avoid_xy, rng)


@lru_cache(maxsize=1)
def get_spawn_manager(
    areas_path: str = DEFAULT_AREAS_PATH,
    bounds_path: str = DEFAULT_BOUNDS_PATH,
    distance_frac: float = 0.4,
) -> SpawnManager:
    """Process-wide cached SpawnManager — JSON parse happens once per process."""
    return SpawnManager(areas_path, bounds_path, distance_frac)
