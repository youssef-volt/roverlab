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
#: a cluster longer than this in either direction is a wall fragment, not a mover
MAX_CLUSTER_M = 2.00
#: a cluster this close to an existing track continues it
ASSOC_M = 0.55
#: nothing in these worlds moves faster than this
MAX_SPEED_MPS = 0.80
#: steps a cluster must survive before it is a candidate
MIN_AGE = 4
#: steps a track may go unseen before it is dropped
MAX_MISSED = 2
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

    def _cluster(self, pts):
        if len(pts) == 0:
            return []
        keys = np.floor(pts / CLUSTER_M).astype(np.int64)
        buckets = {}
        for (kx, ky), p in zip(keys, pts):
            buckets.setdefault((int(kx), int(ky)), []).append(p)
        seen, out = set(), []
        for key in buckets:
            if key in seen:
                continue
            group, stack = [], [key]
            seen.add(key)
            while stack:
                k = stack.pop()
                group.extend(buckets[k])
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        nb = (k[0] + dx, k[1] + dy)
                        if nb in buckets and nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
            arr = np.array(group)
            # A mover is a disc of at most 0.45 m radius. A chain of returns 1 m long is a wall the
            # rover has just discovered, and treating it as a mover is what took the wall out of the
            # static gate last time. Long clusters are dropped rather than tracked.
            w = float(arr[:, 0].max() - arr[:, 0].min())
            h = float(arr[:, 1].max() - arr[:, 1].min())
            if max(w, h) > MAX_CLUSTER_M:
                continue
            fit = circle_fit(arr)
            if fit is not None:
                out.append(fit)
            else:
                cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
                r = float(np.hypot(arr[:, 0] - cx, arr[:, 1] - cy).max()) + CLUSTER_M * 0.5
                out.append((cx, cy, min(max(r, 0.12), 0.60)))
        return out

    def update(self, points, static_mask, dt):
        """Feed one scan; `static_mask` marks the returns the map already explains."""
        dyn = points[~static_mask] if len(points) else points
        clusters = self._cluster(dyn)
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
        return [t for t in self.tracks
                if t.age >= MIN_AGE and t.speed() > MIN_SPEED_MPS
                and t.travel() > MIN_TRAVEL_M and t.straightness() > MIN_STRAIGHTNESS]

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
