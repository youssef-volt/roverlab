"""Classify the scan returns the map does not explain: a wall the rover just found, or something
that moves.

This module only answers the question "which of these returns belong to something that is moving,
and where is it going". It does not decide anything. The point of separating it is that a gate fed
by a bad classifier is worse than no gate at all: if a wall's returns are classified as a mover,
the wall leaves the static gate that was protecting the rover from it.

A wall cluster jitters by a few centimetres between scans, which is a third of a metre per second of
implied velocity, so velocity alone cannot tell a wall from a mover. What separates them is that a
mover keeps going in one direction over several steps.
"""
import math

import numpy as np

#: returns closer than this belong to the same cluster
CLUSTER_M = 0.25
#: the movers in these worlds are 0.25 to 0.45 m in radius, and a cluster that fits nothing in that
#: range is structure: a wall corner fits a huge circle, a speck fits a tiny one
MIN_RADIUS_M = 0.15
MAX_RADIUS_M = 0.55
#: fewer returns than this is not an obstacle worth tracking
MIN_POINTS = 4
#: a cluster spanning more than this angle of the view is structure, not a mover: a 0.35 m disc at
#: 2 m covers 0.35 rad, a wall covers most of the field of view
MAX_VIEW_RAD = 0.55
#: rejection counters, for the diagnostic that asks where recall is lost instead of guessing
REJECT = {"few": 0, "span": 0, "radius": 0, "age": 0, "speed": 0, "travel": 0, "straight": 0}
#: a cluster longer than this in either direction is a wall fragment, not a mover
MAX_CLUSTER_M = 2.00
#: a cluster this close to an existing track continues it
ASSOC_M = 0.55
#: nothing in these worlds moves faster than this
MAX_SPEED_MPS = 0.80
#: steps a cluster must survive before it is a candidate
MIN_AGE = 4
#: steps a track may go unseen before it is dropped
MAX_MISSED = 6
#: minimum speed, and minimum distance travelled from where the track was born
MIN_SPEED_MPS = 0.12
MIN_TRAVEL_M = 0.30
#: the track has to be going somewhere: this much of its travel must be along its own heading
MIN_STRAIGHTNESS = 0.75


class Track:
    __slots__ = ("x", "y", "r", "vx", "vy", "age", "missed", "bx", "by")

    def __init__(self, x, y, r):
        self.x, self.y, self.r = x, y, r
        self.bx, self.by = x, y
        self.vx, self.vy = 0.0, 0.0
        self.age = 1
        self.missed = 0

    def predict(self, dt):
        return (self.x + self.vx * dt, self.y + self.vy * dt)

    def speed(self):
        return math.hypot(self.vx, self.vy)

    def travel(self):
        return math.hypot(self.x - self.bx, self.y - self.by)

    def straightness(self):
        """How much of the distance travelled was along the track's own heading."""
        d = self.travel()
        if d < 1e-6:
            return 0.0
        ux, uy = (self.x - self.bx) / d, (self.y - self.by) / d
        v = self.speed()
        if v < 1e-6:
            return 0.0
        return (ux * self.vx + uy * self.vy) / v


class Tracker:
    def __init__(self):
        self.tracks = []

    def _cluster(self, pts, pose=None):
        """Single-linkage clustering of the returns, by distance.

        Merging neighbouring grid cells instead chained a mover to the wall behind it: two cells
        that touch are not two returns that belong together, and a mover merged into a wall covers
        the whole field of view and gets thrown away as structure.
        """
        n = len(pts)
        if n == 0:
            return []
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i in range(n):
            for j in range(i + 1, n):
                if abs(pts[i, 0] - pts[j, 0]) > CLUSTER_M and abs(pts[i, 1] - pts[j, 1]) > CLUSTER_M:
                    continue
                if math.hypot(pts[i, 0] - pts[j, 0], pts[i, 1] - pts[j, 1]) <= CLUSTER_M:
                    ra, rb = find(i), find(j)
                    if ra != rb:
                        parent[rb] = ra
        groups = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(pts[i])
        out = []
        for group in groups.values():
            arr = np.array(group)
            if len(arr) < MIN_POINTS:
                REJECT["few"] += 1
                continue
            fit = circle_fit(arr)
            if pose is not None:
                ang = np.arctan2(arr[:, 1] - pose[1], arr[:, 0] - pose[0])
                rel = np.angle(np.exp(1j * (ang - pose[2])))
                span = float(rel.max() - rel.min())
                # A disc covers more of the view the closer it is: 0.3 m at 0.7 m covers 0.9 rad, so
                # a fixed 0.55 rad gate threw away exactly the movers that were close enough to hit.
                # The gate now asks whether the span is wider than the fitted disc can explain.
                allowed = MAX_VIEW_RAD
                if fit is not None:
                    d = math.hypot(fit[0] - pose[0], fit[1] - pose[1])
                    if d > 1e-3:
                        expected = 2.0 * math.asin(min(0.95, fit[2] / d))
                        allowed = max(allowed, 2.0 * expected)
                if span > allowed:
                    REJECT["span"] += 1
                    continue
            if fit is not None:
                if not (MIN_RADIUS_M <= fit[2] <= MAX_RADIUS_M):
                    REJECT["radius"] += 1
                    continue
                out.append(fit)
            else:
                cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
                r = float(np.hypot(arr[:, 0] - cx, arr[:, 1] - cy).max()) + CLUSTER_M * 0.5
                if not (MIN_RADIUS_M <= r <= MAX_RADIUS_M):
                    continue
                out.append((cx, cy, r))
        return out

    def update(self, points, static_mask, dt, pose=None):
        """Feed one scan; `static_mask` marks the returns the map already explains."""
        dyn = points[~static_mask] if len(points) else points
        clusters = self._cluster(dyn, pose)
        used = set()
        for (cx, cy, r) in clusters:
            best = None
            for k, t in enumerate(self.tracks):
                if k in used:
                    continue
                d = math.hypot(cx - t.x, cy - t.y)
                if d < ASSOC_M and (best is None or d < best[0]):
                    best = (d, k)
            if best is None:
                self.tracks.append(Track(cx, cy, r))
                continue
            t = self.tracks[best[1]]
            vx, vy = (cx - t.x) / dt, (cy - t.y) / dt
            if math.hypot(vx, vy) <= MAX_SPEED_MPS:
                t.vx, t.vy = 0.6 * t.vx + 0.4 * vx, 0.6 * t.vy + 0.4 * vy
            t.x, t.y, t.r = cx, cy, max(r, 0.7 * t.r)
            t.age += 1
            t.missed = 0
            used.add(best[1])
        for k, t in enumerate(self.tracks):
            if k not in used:
                t.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= MAX_MISSED]
        return self.confirmed()

    def confirmed(self):
        out = []
        for t in self.tracks:
            if t.age < MIN_AGE:
                REJECT["age"] += 1
                continue
            if t.speed() <= MIN_SPEED_MPS:
                REJECT["speed"] += 1
                continue
            if t.travel() <= MIN_TRAVEL_M:
                REJECT["travel"] += 1
                continue
            if t.straightness() <= MIN_STRAIGHTNESS:
                REJECT["straight"] += 1
                continue
            out.append(t)
        return out

    def summary(self):
        return [{"x": round(t.x, 2), "y": round(t.y, 2), "r": round(t.r, 2),
                 "v": round(t.speed(), 2)} for t in self.confirmed()]


def circle_fit(pts):
    """Least-squares circle through a cluster of returns: (cx, cy, r) or None.

    The mean of the returns is not the centre of the thing: a disc seen from one side returns only
    its visible arc, so the mean sits on that arc, about a third of a metre off the true centre.
    Fitting a circle recovers the centre from the arc, which is what a prediction needs.
    """
    if len(pts) < 5:
        return None
    x, y = pts[:, 0], pts[:, 1]
    A = np.stack([x, y, np.ones_like(x)], axis=1)
    b = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = sol[0] / 2.0, sol[1] / 2.0
    r2 = sol[2] + cx * cx + cy * cy
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    if not (0.08 <= r <= 0.60):
        return None
    resid = float(np.abs(np.hypot(x - cx, y - cy) - r).mean())
    if resid > 0.06:
        return None
    return (float(cx), float(cy), float(r))


class StaticEvidence:
    """World points from scans at least `min_age` steps old, so a wall can be recognised as a wall.

    A mover at 0.35 m/s travels 3 cm in one control step, which is the range noise: two consecutive
    scans cannot tell it from a wall. After a second it has moved 35 cm and the wall has not, so a
    return that lands on something this rover saw a second ago, and that has not moved since, is a
    wall.
    """

    def __init__(self, min_age_steps=10, keep_steps=40, cell_m=0.08):
        self.min_age = int(min_age_steps)
        self.keep = int(keep_steps)
        self.cell_m = float(cell_m)
        self.points = []
        self.steps = []

    def add(self, pts, step):
        if len(pts):
            self.points.append(np.asarray(pts))
            self.steps.append(step)
        while self.steps and step - self.steps[0] > self.keep:
            self.points.pop(0)
            self.steps.pop(0)

    def is_static(self, pts, step):
        """Mask of returns that land on something seen at least `min_age` steps ago."""
        if len(pts) == 0:
            return np.zeros(0, dtype=bool)
        old = [p for p, s in zip(self.points, self.steps) if step - s >= self.min_age]
        if not old:
            return np.zeros(len(pts), dtype=bool)
        keys = set()
        for p in np.vstack(old):
            keys.add((int(p[0] / self.cell_m), int(p[1] / self.cell_m)))
        out = np.zeros(len(pts), dtype=bool)
        for i, p in enumerate(pts):
            kx, ky = int(p[0] / self.cell_m), int(p[1] / self.cell_m)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if (kx + dx, ky + dy) in keys:
                        out[i] = True
                        break
                if out[i]:
                    break
        return out
