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


def optimistic_free(occ, cell_m, robot_r, goal, rover):
    """Cells a path may use when exploring: unknown space is assumed passable, obstacles are not.

    A strict plan only uses known-free cells, which is right for driving but leaves a rover with
    nothing to do when every known-free cell next to the unknown is inside the body-clearance band
    around an obstacle. That is exactly a rover standing in a pocket: it can see, and every frontier
    it can see is a wall. Planning optimistically through the unknown gives it a direction, and the
    local planner still refuses to drive into anything it can see.
    """
    free = gridops.inflate_free(occ, robot_r + PLANNING_MARGIN_M, cell_m)
    free |= disc_mask(occ.shape, cell_m, goal[0], goal[1], robot_r + PLANNING_MARGIN_M)
    free |= disc_mask(occ.shape, cell_m, rover[0], rover[1], robot_r + PLANNING_MARGIN_M)
    return free


def nearest_unknown(free, unknown, cell_m, rover_cell):
    """The unexplored cell that is cheapest to reach over `free`."""
    cand = unknown & free
    if not cand.any():
        return None
    d = gridops.geodesic(free, rover_cell)
    cost = np.where(cand, d, np.inf)
    if not np.isfinite(cost).any():
        return None
    k = np.unravel_index(int(np.argmin(cost)), cost.shape)
    return (int(k[0]), int(k[1]))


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
    """Steer at the carrot, and never let the body go where it does not fit.

    The command is pure pursuit: turn in proportion to the heading error, and slow down when the
    carrot is not ahead or when the turn is tight, because a differential drive at 0.8 m/s and
    1 rad/s drives a 0.8 m circle and makes no progress. The safety veto is separate: the arc the
    command describes is checked for 0.6 s against the live scan (no closer than the body radius to
    a return) and against the map (no closer than the body radius minus the pose-error budget to a
    mapped obstacle), and the speed is cut until it fits. If no speed fits, the rover turns toward
    the clearest direction instead of driving.

    The map test is a distance to the nearest occupied cell, not a lookup of the cell the arc point
    lands in: a 0.22 m body on a 0.05 m map otherwise gets called clear 5 cm from a wall.
    """

    def __init__(self, v_max=0.8, robot_radius_m=0.22, dt=0.1, commit_s=0.6, gains=(1.6, 0.35)):
        self.v_max = float(v_max)
        self.robot_radius_m = float(robot_radius_m)
        self.dt = float(dt)
        self.commit_s = float(commit_s)
        #: proportional gain on the heading error, and the tightest turning radius allowed, which
        #: is what stops a slow rover from orbiting its carrot instead of driving to it
        self.k_turn, self.min_turn_radius = gains
        self.w_max = 1.0
        #: heading error above which the rover aligns before it drives, in radians
        self.align_rad = 0.6
        self.w_samples = (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6, 0.9)

    def arc_ok(self, pose, v, w, scan_pts, map_clear, cell_m, horizon=None, movers=()):
        """Does the body stay clear along this arc for `horizon` seconds?"""
        n = map_clear.shape[0]
        need_map = self.robot_radius_m - POSE_ERROR_M
        need_scan = self.robot_radius_m + 0.01
        horizon = self.commit_s if horizon is None else horizon
        samples = max(3, int(round(horizon / 0.15)))
        clear = float("inf")
        t = horizon / samples
        for k in range(1, samples + 1):
            p = integrate(pose, v * t * k, w * t * k)
            i = min(max(int(p[1] / cell_m), 0), n - 1)
            j = min(max(int(p[0] / cell_m), 0), n - 1)
            cm = float(map_clear[i, j])
            if cm < need_map:
                return False, cm
            if len(scan_pts):
                d = float(np.hypot(scan_pts[:, 0] - p[0], scan_pts[:, 1] - p[1]).min())
                if d < need_scan:
                    return False, d
                cm = min(cm, d)
            for m in movers:
                # where the mover will be when the body gets there, not where it is now
                mx, my = m.predict(t * k)
                dm = math.hypot(p[0] - mx, p[1] - my) - m.r
                if dm < self.robot_radius_m + 0.03:
                    return False, dm
                cm = min(cm, dm)
            clear = min(clear, cm)
        return True, clear

    def choose(self, pose, carrot, scan_pts, map_clear, cell_m, movers=()):
        """Return (v, w, blocked, clearance)."""
        e = wrap(math.atan2(carrot[1] - pose[1], carrot[0] - pose[0]) - pose[2])
        if abs(e) > self.align_rad:
            # Align before driving. A disc that rotates on the spot does not sweep any new ground,
            # so a turn in place is safe exactly when the body is clear where it stands, while a
            # translating turn has to keep the whole arc clear and gets throttled to a crawl in
            # clutter. Aligning first is the difference between 0.12 m/s for a whole mission and
            # 0.8 m/s once the rover is pointed down the corridor.
            w = math.copysign(min(self.w_max, 2.0 * abs(e)), e)
            ok, clear = self.arc_ok(pose, 0.0, w, scan_pts, map_clear, cell_m, movers=movers)
            if ok:
                return 0.0, w, False, clear
        w_pref = max(-self.w_max, min(self.w_max, self.k_turn * e))
        v_pref = self.v_max * max(0.20, math.cos(e))
        v_pref = max(min(v_pref, self.v_max), self.min_turn_radius * abs(w_pref))
        for trial in (1.0, 0.8, 0.6, 0.45, 0.3):
            ok, clear = self.arc_ok(pose, v_pref * trial, w_pref, scan_pts, map_clear, cell_m,
                                    movers=movers)
            if ok:
                return v_pref * trial, w_pref, False, clear
        # The carrot is not reachable in a straight-ish line from here: find a heading that is,
        # preferring the one closest to where the carrot is, and creep along it.
        best = None
        for w in self.w_samples:
            for trial in (0.5, 0.3, 0.15):
                ok, clear = self.arc_ok(pose, self.v_max * trial, w, scan_pts, map_clear, cell_m,
                                        movers=movers)
                if not ok:
                    continue
                score = clear + 0.35 * math.cos(w - w_pref)
                if best is None or score > best[0]:
                    best = (score, self.v_max * trial, w, clear)
                break
        if best is not None:
            return best[1], best[2], False, best[3]
        # Backing out is the move that leaves a pocket. A rover in a slot with 0.3 m of room ahead
        # has nowhere to go forward, and turning on the spot for the rest of the mission is what
        # "blocked" looked like before this: 852 of 900 steps in one world.
        back = None
        for v in (-0.15, -0.25):
            for w in (-0.6, -0.3, 0.0, 0.3, 0.6):
                ok, clear = self.arc_ok(pose, v, w, scan_pts, map_clear, cell_m, movers=movers)
                if not ok:
                    continue
                score = clear + 0.2 * abs(v)
                if back is None or score > back[0]:
                    back = (score, v, w, clear)
        if back is not None:
            return back[1], back[2], False, back[3]
        # Nothing translates and nothing reverses. Rotating on the spot is always safe if the body
        # is clear where it stands, so turn toward the side with the most room and try again.
        side = 1.0 if e >= 0.0 else -1.0
        for w in (0.9 * side, 0.6 * side, 0.3 * side, -0.9 * side, -0.6 * side, -0.3 * side):
            ok, clear = self.arc_ok(pose, 0.0, w, scan_pts, map_clear, cell_m, movers=movers)
            if ok:
                return 0.0, w, True, clear
        return 0.0, 0.0, True, 0.0


def segment_clear(a, b, map_clear, cell_m, need_m, samples=8):
    """Is the straight line from a to b clear of mapped obstacles by `need_m` everywhere?"""
    n = map_clear.shape[0]
    for k in range(1, samples + 1):
        t = k / samples
        x = a[0] + t * (b[0] - a[0])
        y = a[1] + t * (b[1] - a[1])
        i = min(max(int(y / cell_m), 0), n - 1)
        j = min(max(int(x / cell_m), 0), n - 1)
        if map_clear[i, j] < need_m:
            return False
    return True


def path_blocked(path, map_clear, cell_m, need_m, from_index=0):
    """Is any remaining cell of this path now inside the body-clearance band of a mapped obstacle?"""
    n = map_clear.shape[0]
    for k in range(max(0, from_index), len(path), 2):
        i, j = path[k]
        i = min(max(int(i), 0), n - 1)
        j = min(max(int(j), 0), n - 1)
        if map_clear[i, j] < need_m:
            return True
    return False


def nearest_path_index(path, cell_m, pose):
    """Index of the path cell closest to the rover, so the path behind it can be ignored."""
    best, best_d = 0, float("inf")
    for k, (i, j) in enumerate(path):
        d = (j + 0.5) * cell_m - pose[0]
        e = (i + 0.5) * cell_m - pose[1]
        dd = d * d + e * e
        if dd < best_d:
            best, best_d = k, dd
    return best


def carrot_on_path(path, cell_m, pose, lookahead_m=0.9, map_clear=None, need_m=0.18,
                   min_m=0.30):
    """The point on the path about `lookahead_m` ahead of the rover, measured along the path."""
    if not path:
        return None
    pts = np.array([[(j + 0.5) * cell_m, (i + 0.5) * cell_m] for i, j in path])
    d = np.hypot(pts[:, 0] - pose[0], pts[:, 1] - pose[1])
    near = int(np.argmin(d))
    run = 0.0
    prev = pts[near]
    best = pts[near]
    for k in range(near + 1, len(pts)):
        run += float(np.hypot(pts[k, 0] - prev[0], pts[k, 1] - prev[1]))
        prev = pts[k]
        if run > lookahead_m:
            break
        cand = (float(pts[k, 0]), float(pts[k, 1]))
        # A carrot is only useful if the rover can drive at it: on a path that turns a corner the
        # point 0.9 m ahead is often behind the wall the path is going around, and aiming at it
        # pins the rover against that wall. So the carrot is the furthest path point, within the
        # lookahead, that the rover has a clear straight line to.
        if map_clear is not None and not segment_clear(pose, cand, map_clear, cell_m, need_m):
            break
        best = pts[k]
        if run >= max(min_m, lookahead_m * 0.5):
            pass
    return (float(best[0]), float(best[1]))
