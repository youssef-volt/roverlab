"""Occupancy mapping in log odds: what the rover believes, from scans and its own poses.

Each beam says two things at once: the cells it passed through are probably free, and the cell it
stopped in is probably occupied. Log odds make those two pieces of evidence additive. The map is
built from the poses the rover believes it is at, so it is only as good as those poses, which is
why the map is scored against the ground truth rather than described.
"""
import numpy as np

#: log-odds added for a cell a beam passed through
FREE_DELTA = -0.40
#: log-odds added for the cell a beam stopped in
OCC_DELTA = 0.85
#: a cell is called occupied above this, free below -this, and unknown in between
P_OCC = 0.40
P_FREE = 0.40
LO_CLIP = 8.0


class OccupancyMap:
    def __init__(self, size_m, cell_m):
        self.n = int(round(size_m / cell_m))
        self.cell_m = float(cell_m)
        self.lo = np.zeros((self.n, self.n), dtype=np.float64)

    def clear(self):
        self.lo[:] = 0.0

    def update(self, pose, ranges, valid, angles, max_range_m=8.0):
        """Fold one scan in, taken at `pose` = (x, y, heading)."""
        cell = self.cell_m
        step = 0.5 * cell
        n_steps = int(round(max_range_m / step))
        s = np.arange(1, n_steps + 1) * step
        a = angles + pose[2]
        dx, dy = np.cos(a), np.sin(a)

        px = pose[0] + s[None, :] * dx[:, None]
        py = pose[1] + s[None, :] * dy[:, None]
        ii = (py / cell).astype(np.int32)
        jj = (px / cell).astype(np.int32)
        np.clip(ii, 0, self.n - 1, out=ii)
        np.clip(jj, 0, self.n - 1, out=jj)
        free = valid[:, None] & (s[None, :] < (ranges - 1.5 * cell)[:, None])
        flat_free = (ii * self.n + jj)[free]

        # The beam stopped somewhere inside the cell it hit, but its range is measured to the last
        # sample before that cell, so the endpoint is pushed half a cell further out. Without this
        # the occupied evidence lands in the free cell in front of every wall and the map marks the
        # wall itself as unknown, which shows up as an occupied recall near 0.1.
        rv = ranges[valid] + 0.5 * cell
        ei = ((pose[1] + rv * np.sin(a[valid])) / cell).astype(np.int32)
        ej = ((pose[0] + rv * np.cos(a[valid])) / cell).astype(np.int32)
        np.clip(ei, 0, self.n - 1, out=ei)
        np.clip(ej, 0, self.n - 1, out=ej)
        flat_occ = ei * self.n + ej

        delta = (np.bincount(flat_free, minlength=self.n * self.n) * FREE_DELTA
                 + np.bincount(flat_occ, minlength=self.n * self.n) * OCC_DELTA)
        self.lo += delta.reshape(self.n, self.n)
        np.clip(self.lo, -LO_CLIP, LO_CLIP, out=self.lo)

    def occupied_mask(self):
        return self.lo > P_OCC

    def known_free_mask(self):
        return self.lo < -P_FREE

    def seen_mask(self):
        return self.occupied_mask() | self.known_free_mask()

    def unknown_mask(self):
        return ~self.seen_mask()

    def agreement(self, truth):
        """The map against the ground-truth grid, over the cells the rover has an opinion about."""
        occ = self.occupied_mask()
        free = self.known_free_mask()
        seen = occ | free
        tp = int((occ & truth).sum())
        fp = int((occ & ~truth & seen).sum())
        fn = int((~occ & truth & seen).sum())
        free_ok = int((free & ~truth).sum())
        return {
            "occupied_precision": tp / max(tp + fp, 1),
            "occupied_recall": tp / max(tp + fn, 1),
            "occupied_iou": tp / max(tp + fp + fn, 1),
            "free_agreement": free_ok / max(int(free.sum()), 1),
            "seen_fraction": float(seen.sum()) / float(truth.size),
        }
