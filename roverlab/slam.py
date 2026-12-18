"""SLAM: scan-to-map matching, keyframes, loop closure, and a pose graph.

The front end is ICP of the current scan against the occupied cells of the map the rover has built,
started from where odometry says the rover is. The back end is a pose graph over keyframes: one
edge per interval of driving, measured by odometry alone, plus loop-closure edges accepted only
when the scan match is tight, has enough inliers, and does not imply an absurd jump. Optimising the
graph moves the keyframes; the map is then rebuilt from the keyframe scans at their corrected poses,
which is the only way the map gets the benefit of the loop closure.
"""
import math

import numpy as np

from . import mapping
from .odometry import integrate, wrap

KEYFRAME_M = 0.40
LOOP_RADIUS_M = 1.20
LOOP_MIN_GAP = 12
#: A closure has to be a tight match, not a plausible one. At 0.06 m RMS and 55% inliers the gate
#: accepted 12 closures in one 20 m mission and the pose graph believed them: the final pose error
#: went from 0.07 m to 0.63 m and the rover parked on a goal that was 0.65 m away. A false closure
#: is worse than no closure, because it moves every keyframe in the window.
LOOP_MAX_RMS_M = 0.035
LOOP_MIN_INLIERS = 0.75
LOOP_MAX_CORRECTION_M = 0.35
ICP_ITERS = 12
#: A correspondence further than this from its scan point is not a correspondence. At 0.35 m the
#: matcher pulled poses towards structure across the room: 11w1 drifted 0.99 m over 18 m and parked
#: 1.2 m from the goal believing it had arrived, and 10w1 wandered. At 0.12 m both arrive and the
#: final pose error drops to 0.06 and 0.04 m.
ICP_GATE_M = 0.12
#: How far around the predicted pose the matcher looks for map structure. At 1.6 m the window held
#: a median of 2 points on the missions that failed, so the matcher returned "no match" by
#: construction; the step limit, not the window, is what keeps this a local refinement.
MATCH_RADIUS_M = 4.0
ICP_MAX_STEP_M = 0.60


def transform(pts, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([pose[0] + c * pts[:, 0] - s * pts[:, 1],
                     pose[1] + s * pts[:, 0] + c * pts[:, 1]], axis=1)


def icp(src, dst, pose, iters=ICP_ITERS, gate=ICP_GATE_M):
    """Point-to-point ICP in SE(2). `src` is in the body frame, `dst` in the map frame.

    Returns (pose, rms, inlier_fraction). The step limit is what keeps this a local refinement
    rather than a search: a match that wants to move the rover half a metre is not a match.
    """
    pose = (float(pose[0]), float(pose[1]), float(pose[2]))
    rms, frac = float("inf"), 0.0
    if len(src) < 20 or len(dst) < 20:
        return pose, rms, frac
    for _ in range(iters):
        p = transform(src, pose)
        d2 = ((p[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(axis=1)
        d = np.sqrt(d2[np.arange(len(p)), j])
        keep = d < gate
        frac = float(keep.mean())
        if int(keep.sum()) < 20:
            return pose, float("inf"), frac
        a, b = src[keep], dst[j[keep]]
        abar, bbar = a.mean(axis=0), b.mean(axis=0)
        ac, bc = a - abar, b - bbar
        num = float((ac[:, 0] * bc[:, 1] - ac[:, 1] * bc[:, 0]).sum())
        den = float((ac[:, 0] * bc[:, 0] + ac[:, 1] * bc[:, 1]).sum())
        th = math.atan2(num, den)
        c, s = math.cos(th), math.sin(th)
        R = np.array([[c, -s], [s, c]])
        t = bbar - R @ abar
        new = (float(t[0]), float(t[1]), th)
        if math.hypot(new[0] - pose[0], new[1] - pose[1]) > ICP_MAX_STEP_M:
            break
        moved = math.hypot(new[0] - pose[0], new[1] - pose[1]) + abs(wrap(new[2] - pose[2]))
        pose = new
        rms = float(np.sqrt((d[keep] ** 2).mean()))
        if moved < 1e-4:
            break
    return pose, rms, frac


def relative(a, b):
    """The motion from pose a to pose b, as (dx, dy, dtheta) in a's frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return (c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2]))


def compose(a, d):
    """The pose reached from `a` by the relative motion `d`."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * d[0] - s * d[1], a[1] + s * d[0] + c * d[1], a[2] + d[2])


def optimise(poses, edges, iters=12, anchor_weight=1e6, huber_m=0.15):
    """Gauss-Newton on the pose graph. `edges` are (i, j, (dx, dy, dth), weight)."""
    x = np.array([[p[0], p[1], p[2]] for p in poses], dtype=float).reshape(-1)
    n = len(poses)
    for _ in range(iters):
        H = np.zeros((3 * n, 3 * n))
        b = np.zeros(3 * n)
        H[0:3, 0:3] += anchor_weight * np.eye(3)
        for (i, j, z, w) in edges:
            ti = x[3 * i:3 * i + 2]
            thi = x[3 * i + 2]
            tj = x[3 * j:3 * j + 2]
            thj = x[3 * j + 2]
            d = tj - ti
            c, s = math.cos(thi), math.sin(thi)
            dt = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
            dth = wrap(thj - thi)
            cz, sz = math.cos(z[2]), math.sin(z[2])
            A = np.array([[cz, sz], [-sz, cz]])
            et = A @ (dt - np.array([z[0], z[1]]))
            eth = wrap(dth - z[2])
            e = np.array([et[0], et[1], eth])
            r2 = float(e @ e)
            wr = w * (1.0 if r2 < huber_m ** 2 else huber_m / max(math.sqrt(r2), 1e-9))
            dR = np.array([[-s, c], [-c, -s]])
            dd_dti = -np.array([[c, s], [-s, c]])
            dd_dthi = dR @ d
            dd_dtj = np.array([[c, s], [-s, c]])
            J = np.zeros((3, 6))
            J[0:2, 0:2] = A @ dd_dti
            J[0:2, 2] = A @ dd_dthi
            J[0:2, 3:5] = A @ dd_dtj
            J[2, 2] = -1.0
            J[2, 5] = 1.0
            idx = [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
            H[np.ix_(idx, idx)] += wr * (J.T @ J)
            b[idx] += wr * (J.T @ e)
        H[0:3, 0:3] += 1e-6 * np.eye(3)
        try:
            step = np.linalg.solve(H + 1e-9 * np.eye(3 * n), -b)
        except np.linalg.LinAlgError:
            break
        x += step
        if float(np.abs(step).max()) < 1e-6:
            break
    return [(float(x[3 * k]), float(x[3 * k + 1]), float(x[3 * k + 2])) for k in range(n)]


class Slam:
    """Scan matching plus a pose graph. Feed it odometry and scans; ask it where the rover is."""

    def __init__(self, size_m, cell_m, lidar, robot_radius_m=0.22, local_on_rotate=False):
        self.map = mapping.OccupancyMap(size_m, cell_m)
        self.lidar = lidar
        self.cell_m = cell_m
        self.size_m = size_m
        self.robot_radius_m = robot_radius_m
        self.pose = (0.0, 0.0, 0.0)
        self.keyframes = []
        self.edges = []
        self.loop_closures = 0
        self.match_failures = 0
        #: one row per control step: (step, map points in the match window, rms, inlier fraction,
        #: accepted). Small, and it is what answers "why did the matcher fail" instead of guessing.
        self.match_log = []
        self.rebuilds = 0
        self.last_rms = float("nan")
        self.local_on_rotate = bool(local_on_rotate)

    def body_points(self, ranges, valid):
        a = self.lidar.angles[valid]
        r = ranges[valid]
        return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)

    def map_points(self, pose, radius=None):
        radius = MATCH_RADIUS_M if radius is None else radius
        mask = self.map.occupied_mask()
        cell = self.cell_m
        i0 = max(0, int((pose[1] - radius) / cell))
        i1 = min(self.map.n - 1, int((pose[1] + radius) / cell) + 1)
        j0 = max(0, int((pose[0] - radius) / cell))
        j1 = min(self.map.n - 1, int((pose[0] + radius) / cell) + 1)
        if i1 <= i0 or j1 <= j0:
            return np.zeros((0, 2))
        sub = mask[i0:i1 + 1, j0:j1 + 1]
        ii, jj = np.nonzero(sub)
        return np.stack([(jj + j0 + 0.5) * cell, (ii + i0 + 0.5) * cell], axis=1)

    def local_points(self, pose, keyframes=8, radius=2.0):
        """Scan points of the most recent keyframes, in the map frame.

        Matching against the whole map means matching against every pose error the map has
        accumulated, and that is what lets the estimate drift while the rover turns: the matcher
        finds structure across the room that agrees with the wrong pose. The last few keyframes are
        internally consistent, so they hold the pose where the global map does not.
        """
        pts = []
        for kf in self.keyframes[-keyframes:]:
            p = transform(self.body_points(kf["ranges"], kf["valid"]), kf["pose"])
            keep = np.hypot(p[:, 0] - pose[0], p[:, 1] - pose[1]) < radius
            if keep.any():
                pts.append(p[keep])
        if not pts:
            return np.zeros((0, 2))
        return np.vstack(pts)

    def initialise(self, pose, ranges, valid, step=0):
        self.pose = (float(pose[0]), float(pose[1]), float(pose[2]))
        self.odo_pose = self.pose
        self.keyframes = [{"pose": self.pose, "ranges": ranges.copy(), "valid": valid.copy(),
                           "odo": self.pose, "step": step}]
        self.map.update(self.pose, ranges, valid, self.lidar.angles, self.lidar.max_range_m)

    def step(self, odo_delta, ranges, valid, step):
        """Advance one control step. Returns the pose estimate after matching."""
        pred = integrate(self.pose, odo_delta[0], odo_delta[1])
        self.odo_pose = integrate(self.odo_pose, odo_delta[0], odo_delta[1])
        odo_pose = self.odo_pose
        src = self.body_points(ranges, valid)
        # Match against the recent keyframes only while the rover is turning on the spot. That is
        # where the global map misleads the matcher: with no translation to constrain the fit,
        # structure across the room that agrees with the wrong pose wins. While it is driving, the
        # global map is the better target and the pose is well constrained.
        if self.local_on_rotate and abs(odo_delta[0]) < 0.02:
            dst = self.local_points(pred)
        else:
            dst = self.map_points(pred)
        pose, rms, frac = icp(src, dst, pred)
        self.last_rms = rms
        ok = rms < 0.10 and frac > 0.40
        self.match_log.append((step, int(len(dst)), float(rms), float(frac), bool(ok)))
        if ok:
            self.pose = pose
        else:
            self.pose = pred
            self.match_failures += 1

        kf = self.keyframes[-1]
        if math.hypot(self.pose[0] - kf["pose"][0], self.pose[1] - kf["pose"][1]) > KEYFRAME_M:
            self.keyframes.append({"pose": self.pose, "ranges": ranges.copy(), "valid": valid.copy(),
                                   "odo": odo_pose, "step": step})
            self.edges.append((len(self.keyframes) - 2, len(self.keyframes) - 1,
                               relative(kf["odo"], odo_pose), 1.0))
            self._try_loop_closure(src)

        self.map.update(self.pose, ranges, valid, self.lidar.angles, self.lidar.max_range_m)
        return self.pose

    def _try_loop_closure(self, src):
        k = len(self.keyframes) - 1
        here = self.keyframes[k]["pose"]
        best = None
        for j in range(k - LOOP_MIN_GAP, -1, -1):
            cand = self.keyframes[j]["pose"]
            d = math.hypot(here[0] - cand[0], here[1] - cand[1])
            if d > LOOP_RADIUS_M:
                continue
            dst = transform(self.body_points(self.keyframes[j]["ranges"],
                                            self.keyframes[j]["valid"]), cand)
            pose, rms, frac = icp(src, dst, here)
            if rms > LOOP_MAX_RMS_M or frac < LOOP_MIN_INLIERS:
                continue
            if math.hypot(pose[0] - here[0], pose[1] - here[1]) > LOOP_MAX_CORRECTION_M:
                continue
            if best is None or rms < best[1]:
                best = (j, rms, pose)
        if best is None:
            return
        j, rms, pose = best
        self.keyframes[k]["pose"] = pose
        self.edges.append((j, k, relative(self.keyframes[j]["pose"], pose), 8.0))
        self.loop_closures += 1
        self._optimise_and_rebuild()

    def _optimise_and_rebuild(self):
        poses = [kf["pose"] for kf in self.keyframes]
        new = optimise(poses, self.edges)
        for kf, p in zip(self.keyframes, new):
            kf["pose"] = p
        self.pose = self.keyframes[-1]["pose"]
        self.map.clear()
        for kf in self.keyframes:
            self.map.update(kf["pose"], kf["ranges"], kf["valid"], self.lidar.angles,
                            self.lidar.max_range_m)
        self.rebuilds += 1
