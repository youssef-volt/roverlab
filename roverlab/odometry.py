"""Wheel odometry with the errors a real differential drive has.

The commanded motion is what the rover believes it drove. The error is systematic (a wheel-scale
error, so every metre is 3% long) plus a slow angular slip that walks, which is what makes dead
reckoning drift and what the scan matcher and the pose graph exist to correct.
"""
import math

import numpy as np


class Odometry:
    def __init__(self, seed=0, scale_error=0.03, slip_sigma_radps=0.004, noise_m=0.002):
        self.rng = np.random.default_rng(seed)
        self.scale_error = float(scale_error)
        self.slip_sigma = float(slip_sigma_radps)
        self.noise_m = float(noise_m)
        self.slip = 0.0

    def delta(self, v, w, dt):
        """The (distance, turn) the wheels report for a commanded (v, w) over dt."""
        self.slip = 0.9 * self.slip + self.rng.normal(0.0, self.slip_sigma)
        ds = v * (1.0 + self.scale_error) * dt + self.rng.normal(0.0, self.noise_m) * abs(v) * dt
        dth = w * dt + self.slip * dt
        return float(ds), float(dth)


def integrate(pose, ds, dth):
    """Move a pose by an arc of length ds and turn dth (exact for a constant-curvature arc)."""
    x, y, th = pose
    if abs(dth) < 1e-9:
        return (x + ds * math.cos(th), y + ds * math.sin(th), th)
    r = ds / dth
    return (x + r * (math.sin(th + dth) - math.sin(th)),
            y - r * (math.cos(th + dth) - math.cos(th)),
            th + dth)


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi
