"""A 2D lidar: ray casting on the ground-truth grid, with range noise and dropouts.

The scan is what the rover is allowed to know about the world. Range noise and dropouts are part
of the sensor model rather than a later ablation, and the moving obstacles appear in the scan but
never in the ground-truth grid the map is scored against.
"""
import math

import numpy as np


class Lidar:
    def __init__(self, beams=180, max_range_m=8.0, range_noise_m=0.02, dropout_p=0.02, seed=0):
        self.beams = int(beams)
        self.max_range_m = float(max_range_m)
        self.range_noise_m = float(range_noise_m)
        self.dropout_p = float(dropout_p)
        self.rng = np.random.default_rng(seed)
        self.angles = np.linspace(-math.pi, math.pi, self.beams, endpoint=False)

    def scan(self, world, pose, movers=()):
        """Return (ranges, valid) for one full rotation at `pose` = (x, y, heading)."""
        cell = world.cell_m
        step = 0.5 * cell
        n_steps = int(self.max_range_m / step)
        s = np.arange(1, n_steps + 1) * step
        a = self.angles + pose[2]
        dx, dy = np.cos(a), np.sin(a)
        px = pose[0] + s[None, :] * dx[:, None]
        py = pose[1] + s[None, :] * dy[:, None]
        ii = (py / cell).astype(np.int32)
        jj = (px / cell).astype(np.int32)
        np.clip(ii, 0, world.n - 1, out=ii)
        np.clip(jj, 0, world.n - 1, out=jj)
        occ = world.grid[ii, jj]
        hit = occ.any(axis=1)
        idx = np.where(hit, occ.argmax(axis=1), n_steps - 1)
        r = np.where(hit, s[idx], self.max_range_m)

        for m in movers:
            ox, oy = m.x - pose[0], m.y - pose[1]
            proj = dx * ox + dy * oy
            perp2 = ox * ox + oy * oy - proj * proj
            inside = (perp2 < m.r * m.r) & (proj > 0.0)
            if inside.any():
                t = proj - np.sqrt(np.maximum(m.r * m.r - perp2, 0.0))
                r = np.where(inside & (t > 0.0) & (t < r), t, r)

        valid = r < self.max_range_m - 1e-9
        r = np.where(valid, r + self.rng.normal(0.0, self.range_noise_m, r.shape), r)
        drop = valid & (self.rng.random(r.shape) < self.dropout_p)
        return np.where(drop, self.max_range_m, r), valid & ~drop

    def points(self, ranges, valid, pose):
        """Scan returns as world-frame points."""
        a = self.angles + pose[2]
        r = ranges[valid]
        return np.stack([pose[0] + r * np.cos(a[valid]), pose[1] + r * np.sin(a[valid])], axis=1)
