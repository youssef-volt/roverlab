"""Grid helpers: inflation, distance to obstacles, flood fill.

Everything here works on a boolean occupancy grid with a cell size in metres. The rover is a disc,
so every clearance test in this project is a distance to the nearest occupied cell centre, not a
lookup of the single cell a point happens to land in.
"""
import math
from collections import deque

import numpy as np


def distance_to_occupied(occ: np.ndarray, cell_m: float, max_cells: int = 60) -> np.ndarray:
    """Chamfer distance from every cell centre to the nearest occupied cell centre, in metres.

    Eight-neighbour min-plus relaxation. It is exact enough for clearance gates (diagonal steps
    cost sqrt(2) cells) and it stops at `max_cells`, which is why the far field saturates: nothing
    in this project asks how far a cell is from an obstacle once it is more than a few metres away.
    """
    occ = np.asarray(occ, dtype=bool)
    d = np.where(occ, 0.0, np.inf)
    diag = math.sqrt(2.0)
    offsets = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
               (1, 1, diag), (1, -1, diag), (-1, 1, diag), (-1, -1, diag))
    for _ in range(max_cells):
        before = d.copy()
        for di, dj, w in offsets:
            shifted = np.full_like(d, np.inf)
            src = d[max(0, di):d.shape[0] + min(0, di), max(0, dj):d.shape[1] + min(0, dj)]
            shifted[max(0, -di):d.shape[0] - max(0, di), max(0, -dj):d.shape[1] - max(0, dj)] = src
            d = np.minimum(d, shifted + w)
        if np.array_equal(before, d):
            break
    return d * cell_m


def inflate_free(occ: np.ndarray, radius_m: float, cell_m: float) -> np.ndarray:
    """Cells whose centre is at least `radius_m` from every occupied cell.

    This is what a disc of that radius can occupy: the growth is a disc, not a box, because a box
    makes a diagonal gap look passable when the body cannot fit through it.
    """
    return distance_to_occupied(occ, cell_m, int(math.ceil(radius_m / cell_m)) + 2) > radius_m


def geodesic(free: np.ndarray, start_cell) -> np.ndarray:
    """Shortest 8-connected distance in cells from `start_cell` over `free`, inf where unreachable."""
    n, m = free.shape
    dist = np.full((n, m), np.inf)
    si, sj = int(start_cell[0]), int(start_cell[1])
    if not free[si, sj]:
        return dist
    dist[si, sj] = 0.0
    dq = deque([(si, sj)])
    diag = math.sqrt(2.0)
    steps = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, diag), (1, -1, diag), (-1, 1, diag), (-1, -1, diag))
    while dq:
        i, j = dq.popleft()
        d0 = dist[i, j]
        for di, dj, w in steps:
            a, b = i + di, j + dj
            if 0 <= a < n and 0 <= b < m and free[a, b] and dist[a, b] > d0 + w:
                dist[a, b] = d0 + w
                dq.append((a, b))
    return dist


def largest_component(free: np.ndarray, seed_cell) -> np.ndarray:
    """Mask of the connected free region that contains `seed_cell`."""
    n, m = free.shape
    seen = np.zeros_like(free)
    si, sj = int(seed_cell[0]), int(seed_cell[1])
    if not free[si, sj]:
        return seen
    seen[si, sj] = True
    dq = deque([(si, sj)])
    while dq:
        i, j = dq.popleft()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                a, b = i + di, j + dj
                if 0 <= a < n and 0 <= b < m and free[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    dq.append((a, b))
    return seen
