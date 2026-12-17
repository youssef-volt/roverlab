"""Global planning on the built map, and local obstacle avoidance against the live scan."""
import heapq
import math

import numpy as np

from . import gridops
from .odometry import integrate, wrap

#: how far outside the body a planned path keeps, on top of the body radius
PLANNING_MARGIN_M = 0.06
#: the pose estimate's own error, which the map gate allows for but does not ignore
POSE_ERROR_M = 0.04

_SQ2 = math.sqrt(2.0)
_STEPS = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
          (1, 1, _SQ2), (1, -1, _SQ2), (-1, 1, _SQ2), (-1, -1, _SQ2))


def astar(free, start, goal):
    """Shortest 8-connected path over `free`, or None. Diagonal moves may not cut corners."""
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    n, m = free.shape
    if not (0 <= start[0] < n and 0 <= start[1] < m and 0 <= goal[0] < n and 0 <= goal[1] < m):
        return None
    if not (free[start] and free[goal]):
        return None

    def h(a):
        dx, dy = abs(a[0] - goal[0]), abs(a[1] - goal[1])
        return (dx + dy) + (_SQ2 - 2.0) * min(dx, dy)

    best = {start: 0.0}
    came = {}
    q = [(h(start), 0.0, start)]
    while q:
        _, g0, cur = heapq.heappop(q)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        if g0 > best.get(cur, float("inf")):
            continue
        for di, dj, w in _STEPS:
            nb = (cur[0] + di, cur[1] + dj)
            if not (0 <= nb[0] < n and 0 <= nb[1] < m) or not free[nb]:
                continue
            if di and dj and not (free[cur[0] + di, cur[1]] and free[cur[0], cur[1] + dj]):
                continue
            ng = g0 + w
            if ng < best.get(nb, float("inf")):
                best[nb] = ng
                came[nb] = cur
                heapq.heappush(q, (ng + h(nb), ng, nb))
    return None


def disc_mask(mask_shape, cell_m, x, y, radius_m):
    """A boolean disc of `radius_m` around (x, y), clipped to the grid."""
    n, m = mask_shape
    i0 = max(0, int((y - radius_m) / cell_m))
    i1 = min(n - 1, int((y + radius_m) / cell_m) + 1)
    j0 = max(0, int((x - radius_m) / cell_m))
    j1 = min(m - 1, int((x + radius_m) / cell_m) + 1)
    out = np.zeros(mask_shape, dtype=bool)
    if i1 < i0 or j1 < j0:
        return out
    yy, xx = np.mgrid[i0:i1 + 1, j0:j1 + 1]
    ys = (yy + 0.5) * cell_m
    xs = (xx + 0.5) * cell_m
    out[i0:i1 + 1, j0:j1 + 1] = (ys - y) ** 2 + (xs - x) ** 2 <= radius_m * radius_m
    return out


def plan_free_mask(occ, unknown, cell_m, robot_r, goal, rover):
    """Cells a path may use: clear of obstacles by the body radius, known, plus the two ends."""
    free = gridops.inflate_free(occ, robot_r + PLANNING_MARGIN_M, cell_m) & ~unknown
    free |= disc_mask(occ.shape, cell_m, goal[0], goal[1], robot_r + PLANNING_MARGIN_M)
    free |= disc_mask(occ.shape, cell_m, rover[0], rover[1], robot_r + PLANNING_MARGIN_M)
    return free


def frontier_target(free, unknown, cell_m, rover_cell, goal):
    """The reachable known-free cell next to the unknown that is cheapest to visit on the way."""
    grown = np.zeros_like(unknown)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            grown[max(0, di):unknown.shape[0] + min(0, di),
                  max(0, dj):unknown.shape[1] + min(0, dj)] |= \
                unknown[max(0, -di):unknown.shape[0] - max(0, di),
                        max(0, -dj):unknown.shape[1] - max(0, dj)]
    cand = free & grown
    if not cand.any():
        return None
    from_rover = gridops.geodesic(free, rover_cell)
    ii, jj = np.nonzero(cand)
    ys = (ii + 0.5) * cell_m
    xs = (jj + 0.5) * cell_m
    cost = from_rover[ii, jj] + 1.5 * np.hypot(xs - goal[0], ys - goal[1]) / cell_m
    cost = np.where(np.isfinite(cost), cost, np.inf)
    if not np.isfinite(cost).any():
        return None
    k = int(np.argmin(cost))
    return (int(ii[k]), int(jj[k]))


class LocalPlanner:
    """Sample arcs, throw away the ones that hit something, score the rest.

    An arc is rejected if any point on it comes closer than the body radius to a live scan return,
    or closer than the body radius minus the pose-error budget to a mapped obstacle. That second
    test is a distance to the nearest occupied cell, not a lookup of the cell the arc point lands
    in: a 0.22 m body on a 0.05 m map otherwise gets called clear 5 cm from a wall.
    """

    def __init__(self, v_max=0.8, robot_radius_m=0.22, dt=0.1, horizon_s=1.2, samples=8):
        self.v_max = float(v_max)
        self.robot_radius_m = float(robot_radius_m)
        self.dt = float(dt)
        self.horizon_s = float(horizon_s)
        self.samples = int(samples)
        self.v_samples = (0.0, 0.3, 0.55, self.v_max)
        self.w_samples = (-0.9, -0.45, 0.0, 0.45, 0.9)

    def arc_ok(self, pose, v, w, scan_pts, map_clear, cell_m):
        n = map_clear.shape[0]
        need_map = self.robot_radius_m - POSE_ERROR_M
        need_scan = self.robot_radius_m + 0.02
        clear = float("inf")
        t = self.horizon_s / self.samples
        for k in range(1, self.samples + 1):
            p = integrate(pose, v * t * k, w * t * k)
            i = min(max(int(p[1] / cell_m), 0), n - 1)
            j = min(max(int(p[0] / cell_m), 0), n - 1)
            cm = float(map_clear[i, j])
            if cm < need_map:
                return False, cm
            if len(scan_pts):
                d = np.hypot(scan_pts[:, 0] - p[0], scan_pts[:, 1] - p[1]).min()
                if d < need_scan:
                    return False, float(d)
                cm = min(cm, float(d))
            clear = min(clear, cm)
        return True, clear

    def choose(self, pose, carrot, scan_pts, map_clear, cell_m):
        """Return (v, w, blocked, clearance)."""
        best = None
        horizon = self.horizon_s
        # Creeping forward while turning beats turning on the spot: a differential drive that stops
        # to rotate oscillates between facing the carrot and facing away from it, and the missions
        # that exposed that behaviour spent two thirds of their budget doing it. So the arcs that
        # translate are tried first, and turning in place is the fallback when none of them is clear.
        for group in (self.v_samples[1:], (0.0,)):
            for v in group:
                for w in self.w_samples:
                    if v == 0.0 and w == 0.0:
                        continue
                    ok, clear = self.arc_ok(pose, v, w, scan_pts, map_clear, cell_m)
                    if not ok:
                        continue
                    end = integrate(pose, v * horizon, w * horizon)
                    ang = wrap(math.atan2(carrot[1] - end[1], carrot[0] - end[0]) - end[2])
                    score = (1.5 * math.cos(ang) + 0.6 * min(clear / 0.6, 1.0)
                             + 1.0 * (v / self.v_max) - 0.35 * abs(w)
                             - 0.5 * max(0.0, abs(ang) - 0.6))
                    if best is None or score > best[0]:
                        best = (score, v, w, clear)
            if best is not None:
                break
        if best is None:
            return 0.0, 0.0, True, 0.0
        return best[1], best[2], False, best[3]


def carrot_on_path(path, cell_m, pose, lookahead_m=0.9):
    """The point on the path about `lookahead_m` ahead of the rover, measured along the path."""
    if not path:
        return None
    pts = np.array([[(j + 0.5) * cell_m, (i + 0.5) * cell_m] for i, j in path])
    d = np.hypot(pts[:, 0] - pose[0], pts[:, 1] - pose[1])
    near = int(np.argmin(d))
    run = 0.0
    prev = pts[near]
    for k in range(near + 1, len(pts)):
        run += float(np.hypot(pts[k, 0] - prev[0], pts[k, 1] - prev[1]))
        prev = pts[k]
        if run >= lookahead_m:
            return (float(pts[k, 0]), float(pts[k, 1]))
    return (float(pts[-1, 0]), float(pts[-1, 1]))
