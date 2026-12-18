"""Where the steps go: a per-mission breakdown of the commanded motion.

A mission that runs out of time loses it in one of a few ways, and guessing which one has been
wrong twice. This reads Result.cmd_log and prints the buckets, so the next change is aimed at the
bucket that is actually costing the steps.
"""
import argparse
import sys

import numpy as np

from roverlab import control


def breakdown(res, v_max):
    log = np.array([row[1:] for row in res.cmd_log], dtype=float)
    if not len(log):
        return None
    v = log[:, 0]
    moving = np.abs(v) >= 0.02
    return {
        "steps": int(len(log)),
        "align_pct": float(100 * (np.abs(v) < 0.02).mean()),
        "slow_pct": float(100 * (moving & (np.abs(v) < 0.5 * v_max)).mean()),
        "fast_pct": float(100 * (np.abs(v) >= 0.5 * v_max).mean()),
        "reverse_pct": float(100 * (v < -0.02).mean()),
        "blocked_pct": float(100 * log[:, 2].mean()),
        "mean_speed_moving": float(v[moving].mean()) if moving.any() else 0.0,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="10")
    ap.add_argument("--seeds", default="0")
    args = ap.parse_args(argv)
    v_max = control.Config().v_max
    print("%-12s %-10s %6s %7s %7s %6s %8s %8s %10s" % (
        "mission", "outcome", "steps", "align", "slow", "fast", "reverse", "blocked", "mean m/s"))
    for w in [int(x) for x in args.worlds.split(",")]:
        for s in [int(x) for x in args.seeds.split(",")]:
            res = control.run_mission(control.Config(world=w, seed=s))
            b = breakdown(res, v_max)
            if b is None:
                continue
            print("%-12s %-10s %6d %6.0f%% %6.0f%% %5.0f%% %7.0f%% %7.0f%% %10.2f" % (
                "%dw%d" % (w, s), (res.failure or "arrived")[:10], b["steps"], b["align_pct"],
                b["slow_pct"], b["fast_pct"], b["reverse_pct"], b["blocked_pct"],
                b["mean_speed_moving"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
