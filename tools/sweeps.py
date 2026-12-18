"""Degradation sweeps: how far the baseline bends before it breaks.

Each sweep varies one property of the world or the robot and holds everything else at the benchmark
setting. The point is not a headline number, it is to know which assumption the controller leans on:
a rover that survives three times the range noise but fails at twice the odometry error is telling
you which part of it is load-bearing.
"""
import argparse
import json
import os

from roverlab import bench

SWEEPS = {
    "clutter": ("clutter", [0.6, 1.0, 1.6]),
    "range_noise": ("range_noise_m", [0.01, 0.02, 0.05]),
    "odo_error": ("odo_scale_error", [0.01, 0.03, 0.08]),
    "movers": ("movers", [0, 3, 6]),
}


def summarise(records):
    n = len(records)
    ok = sum(1 for r in records if r["success"])
    ratios = sorted(r["path_ratio"] for r in records)
    poses = sorted(r["pose_error_m"] for r in records)
    ious = sorted(r["map"]["occupied_iou"] for r in records)
    med = lambda xs: xs[len(xs) // 2] if xs else 0.0
    return {"n": n, "arrived": ok, "rate": ok / n if n else 0.0,
            "median_path_ratio": med(ratios), "median_pose_error_m": med(poses),
            "median_map_iou": med(ious),
            "failures": {k: sum(1 for r in records if r["failure"] == k)
                         for k in set(r["failure"] for r in records if r["failure"])}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, choices=sorted(SWEEPS))
    ap.add_argument("--worlds", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    kind, values = SWEEPS[args.sweep]
    rows = []
    for v in values:
        jobs = bench.sweep_jobs(kind, [v], worlds=args.worlds, seeds=args.seeds)
        records, _ = bench.run_set(jobs, os.path.join("results", "cache_" + args.sweep),
                                   None, "%s=%s" % (kind, v))
        s = summarise(records)
        s["value"] = v
        rows.append(s)
        print("%s=%-6s arrived %2d/%2d (%.0f%%)  path %.2fx  pose %.3f m  IoU %.2f  %s" % (
            kind, v, s["arrived"], s["n"], 100 * s["rate"], s["median_path_ratio"],
            s["median_pose_error_m"], s["median_map_iou"], s["failures"]), flush=True)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "sweep_%s.json" % args.sweep)
    with open(path, "w") as f:
        json.dump({"sweep": args.sweep, "param": kind, "worlds": args.worlds,
                   "seeds": args.seeds, "rows": rows}, f, indent=1)
    print("written", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
