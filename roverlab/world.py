"""Cluttered 2D worlds generated from a seed, with a ground-truth occupancy grid.

A world is a square room with a perimeter wall, randomly placed rectangular and round obstacles,
three moving obstacles that the lidar sees and the map does not, a start pose and a goal. The grid
is the ground truth: the map the rover builds is scored against it, and the reference path length
is a Dijkstra over it, so no number in this project is a claim about a world nobody measured.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from . import gridops

CELL_M = 0.05
SIZE_M = 10.0
ROVER_RADIUS_M = 0.22
WALL_M = 0.10


@dataclass
class Mover:
    """A moving obstacle: a disc that the lidar returns hits from and the map never contains."""

    x: float
    y: float
    r: float
    vx: float
    vy: float

    def advance(self, world, dt):
        nx, ny = self.x + self.vx * dt, self.y + self.vy * dt
        if world.clearance(nx, ny) <= self.r + 0.02:
            if world.clearance(self.x + self.vx * dt, self.y) > self.r + 0.02:
                self.vy = -self.vy
            elif world.clearance(self.x, self.y + self.vy * dt) > self.r + 0.02:
                self.vx = -self.vx
            else:
                self.vx, self.vy = -self.vx, -self.vy
            nx, ny = self.x + self.vx * dt, self.y + self.vy * dt
            if world.clearance(nx, ny) <= self.r + 0.02:
                return
        self.x, self.y = nx, ny


@dataclass
class World:
    grid: np.ndarray
    start: tuple
    goal: tuple
    cell_m: float
    size_m: float
    clutter: float
    seed: int
    movers: list = field(default_factory=list)
    dist: np.ndarray = None
    reference_m: float = float("nan")

    @property
    def n(self):
        return self.grid.shape[0]

    def to_cell(self, x, y):
        return (int(y / self.cell_m), int(x / self.cell_m))

    def centre(self, cell):
        return ((cell[1] + 0.5) * self.cell_m, (cell[0] + 0.5) * self.cell_m)

    def occupied(self, x, y):
        i, j = self.to_cell(x, y)
        if i < 0 or j < 0 or i >= self.n or j >= self.n:
            return True
        return bool(self.grid[i, j])

    def clearance(self, x, y):
        """Distance from a point to the nearest obstacle, in metres, saturated at 3 m."""
        i, j = self.to_cell(x, y)
        i = min(max(i, 0), self.n - 1)
        j = min(max(j, 0), self.n - 1)
        return float(self.dist[i, j])

    def hits_obstacle(self, x, y, r):
        return self.clearance(x, y) <= r

    def hits_mover(self, x, y, r):
        for m in self.movers:
            if math.hypot(x - m.x, y - m.y) <= r + m.r:
                return True
        return False


def _fill_box(grid, cx, cy, w, h, cell_m):
    n = grid.shape[0]
    i0 = max(0, int((cy - h / 2) / cell_m))
    i1 = min(n, int(math.ceil((cy + h / 2) / cell_m)))
    j0 = max(0, int((cx - w / 2) / cell_m))
    j1 = min(n, int(math.ceil((cx + w / 2) / cell_m)))
    if i1 > i0 and j1 > j0:
        grid[i0:i1, j0:j1] = True


def _fill_disc(grid, cx, cy, r, cell_m):
    n = grid.shape[0]
    i0 = max(0, int((cy - r) / cell_m))
    i1 = min(n - 1, int((cy + r) / cell_m) + 1)
    j0 = max(0, int((cx - r) / cell_m))
    j1 = min(n - 1, int((cx + r) / cell_m) + 1)
    if i1 < i0 or j1 < j0:
        return
    yy, xx = np.mgrid[i0:i1 + 1, j0:j1 + 1]
    ys = (yy + 0.5) * cell_m
    xs = (xx + 0.5) * cell_m
    grid[i0:i1 + 1, j0:j1 + 1] |= (ys - cy) ** 2 + (xs - cx) ** 2 <= r * r


def generate(seed, clutter=1.0, size_m=SIZE_M, cell_m=CELL_M, n_movers=3):
    """Build one world. Same seed, same world, on any machine."""
    rng = np.random.default_rng(seed)
    n = int(round(size_m / cell_m))
    grid = np.zeros((n, n), dtype=bool)
    wall = int(round(WALL_M / cell_m))
    grid[:wall, :] = grid[-wall:, :] = True
    grid[:, :wall] = grid[:, -wall:] = True

    lo, hi = WALL_M + 0.15, size_m - WALL_M - 0.15
    for _ in range(int(round(26 * clutter))):
        bw, bh = rng.uniform(0.25, 1.2), rng.uniform(0.25, 1.2)
        cx = rng.uniform(lo + bw / 2, hi - bw / 2)
        cy = rng.uniform(lo + bh / 2, hi - bh / 2)
        _fill_box(grid, cx, cy, bw, bh, cell_m)
    for _ in range(int(round(14 * clutter))):
        r = rng.uniform(0.10, 0.30)
        cx = rng.uniform(lo + r, hi - r)
        cy = rng.uniform(lo + r, hi - r)
        _fill_disc(grid, cx, cy, r, cell_m)

    dist = gridops.distance_to_occupied(grid, cell_m, 60)
    # a start or goal the body only just fits into is not a fair mission: require room to manoeuvre
    body_free = dist > (ROVER_RADIUS_M + 0.30)

    cells = np.argwhere(body_free)
    if len(cells) < 500:
        raise ValueError("world seed %d has almost no room to drive" % seed)
    comp = None
    for _ in range(40):
        c = tuple(int(v) for v in cells[rng.integers(len(cells))])
        cand = gridops.largest_component(body_free, c)
        if comp is None or cand.sum() > comp.sum():
            comp = cand
        if comp.sum() > 0.30 * body_free.sum():
            break
    comp_cells = np.argwhere(comp)
    reach = gridops.geodesic(comp, tuple(int(v) for v in comp_cells[rng.integers(len(comp_cells))]))
    start_cell = np.unravel_index(np.argmax(np.where(np.isfinite(reach), reach, -1.0)), reach.shape)
    g = gridops.geodesic(comp, (int(start_cell[0]), int(start_cell[1])))
    goal_cell = np.unravel_index(np.argmax(np.where(np.isfinite(g), g, -1.0)), g.shape)
    reference_m = float(g[goal_cell] * cell_m)
    if not (comp[start_cell] and comp[goal_cell]) or not np.isfinite(reference_m) or reference_m < 3.0:
        raise ValueError("world seed %d has no usable start/goal pair" % seed)

    sx, sy = (start_cell[1] + 0.5) * cell_m, (start_cell[0] + 0.5) * cell_m
    gx, gy = (goal_cell[1] + 0.5) * cell_m, (goal_cell[0] + 0.5) * cell_m
    heading = math.atan2(gy - sy, gx - sx)

    movers = []
    free_cells = np.argwhere(dist > 0.9)
    for _ in range(n_movers):
        for _attempt in range(200):
            c = tuple(int(v) for v in free_cells[rng.integers(len(free_cells))])
            mx, my = (c[1] + 0.5) * cell_m, (c[0] + 0.5) * cell_m
            r = float(rng.uniform(0.25, 0.45))
            # no mover starts near the start pose: a mover driving over a rover that has not moved
            # yet measures the spawn, not the navigation
            if math.hypot(mx - sx, my - sy) < 2.5 or dist[c] < r + 0.05:
                continue
            if any(math.hypot(mx - o.x, my - o.y) < r + o.r + 0.3 for o in movers):
                continue
            a = float(rng.uniform(-math.pi, math.pi))
            sp = float(rng.uniform(0.15, 0.35))
            movers.append(Mover(mx, my, r, sp * math.cos(a), sp * math.sin(a)))
            break

    return World(grid=grid, start=(sx, sy, heading), goal=(gx, gy), cell_m=cell_m,
                 size_m=size_m, clutter=clutter, seed=seed, movers=movers, dist=dist,
                 reference_m=reference_m)
