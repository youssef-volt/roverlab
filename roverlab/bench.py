"""The benchmark: a fixed set of missions, each scored against the ground truth of its world.

A mission is (world seed, control seed). The main set is 12 worlds times 2 control seeds, which is
24 missions of 90 simulated seconds each at 10 Hz. Records are cached per mission keyed by the
parameters that produced them, so an interrupted run resumes instead of starting again, and the
numbers in the README are the numbers in results/bench_main.json.
"""
import argparse
import hashlib
import json
import os
import pathlib
import statistics
import time

from . import control

MAIN_WORLDS = 12
MAIN_SEEDS = 2
MAIN_STEPS = control.MAX_STEPS


def code_version():
    """Hash of every source file, so a cached record can only belong to the code that made it."""
    h = hashlib.sha1()
    for path in sorted(pathlib.Path(__file__).parent.glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def mission_key(world, seed, cfg):
    blob = json.dumps({"w": world, "s": seed, "steps": cfg.max_steps, "clutter": cfg.clutter,
                       "code": code_version(),
                       "rn": cfg.range_noise_m, "dp": cfg.dropout_p,
                       "os": cfg.odo_scale_error, "slam": cfg.use_slam,
                       "esc": cfg.use_escape}, sort_keys=True)
    return "%dw%ds%s" % (world, seed, hashlib.sha1(blob.encode()).hexdigest()[:10])


def as_record(res):
    return {"world": res.world, "seed": res.seed, "success": res.success,
            "failure": res.failure, "steps": res.steps, "time_s": round(res.time_s, 2),
            "path_m": round(res.path_m, 3), "reference_m": round(res.reference_m, 3),
            "path_ratio": round(res.path_ratio, 4), "final_dist_m": round(res.final_dist_m, 3),
            "pose_error_m": round(res.pose_error_m, 4),
            "heading_error_rad": round(res.heading_error_rad, 4),
            "loop_closures": res.loop_closures, "match_failures": res.match_failures,
            "rebuilds": res.rebuilds,
            "map": {k: round(v, 4) for k, v in res.map.items()},
            "counters": res.counters,
            "cpu_s": round(res.cpu_s, 2), "cpu_per_op_s": round(res.cpu_per_op_s, 4)}


def run_set(jobs, cache_dir=None, budget_s=None, label=""):
    """Run (world, seed, cfg) jobs, reusing any cached record with the same key."""
    records = []
    t0 = time.time()
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    for n, (world, seed, cfg) in enumerate(jobs, 1):
        key = mission_key(world, seed, cfg)
        path = os.path.join(cache_dir, key + ".json") if cache_dir else None
        if path and os.path.exists(path):
            with open(path) as f:
                records.append(json.load(f))
            continue
        if budget_s is not None and time.time() - t0 > budget_s:
            print("%s: budget reached after %d of %d missions" % (label, n - 1, len(jobs)), flush=True)
            return records, False
        res = control.run_mission(cfg)
        rec = as_record(res)
        records.append(rec)
        if path:
            with open(path, "w") as f:
                json.dump(rec, f)
        print("%s %dw%ds: %s %s steps=%d path=%.2f ref=%.2f" % (
            label, world, seed, "arrived" if rec["success"] else "failed",
            rec["failure"], rec["steps"], rec["path_m"], rec["reference_m"]), flush=True)
    return records, True


def _median(values):
    values = [v for v in values if v == v]
    return round(statistics.median(values), 3) if values else float("nan")


def summarise(records):
    runs = len(records)
    wins = [r for r in records if r["success"]]
    modes = {}
    for r in records:
        if not r["success"]:
            modes[r["failure"]] = modes.get(r["failure"], 0) + 1
    return {
        "runs": runs,
        "successes": len(wins),
        "success_rate": len(wins) / runs if runs else 0.0,
        "failure_modes": modes,
        "time_to_goal_s": {"median": _median([r["time_s"] for r in wins])},
        "path_ratio": {"median": _median([r["path_ratio"] for r in wins])},
        "map_occupied_iou": {"median": _median([r["map"]["occupied_iou"] for r in records])},
        "map_occupied_precision": {"median": _median([r["map"]["occupied_precision"] for r in records])},
        "map_free_agreement": {"median": _median([r["map"]["free_agreement"] for r in records])},
        "pose_error_m": {"median": _median([r["pose_error_m"] for r in records])},
        "loop_closures": sum(r["loop_closures"] for r in records),
        "cpu_per_op_s": {"median": _median([r["cpu_per_op_s"] for r in records])},
    }


def main_jobs(worlds=MAIN_WORLDS, seeds=MAIN_SEEDS, start=1, **overrides):
    jobs = []
    for w in range(start, start + worlds):
        for s in range(seeds):
            cfg = control.Config(world=w, seed=s, **overrides)
            jobs.append((w, s, cfg))
    return jobs


def sweep_jobs(kind, values, worlds=4, seeds=1):
    jobs = []
    for w in range(1, worlds + 1):
        for s in range(seeds):
            for v in values:
                cfg = control.Config(world=w, seed=s, **{kind: v})
                jobs.append((w, s, cfg))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser(description="run the roverlab benchmark")
    ap.add_argument("--worlds", type=int, default=MAIN_WORLDS)
    ap.add_argument("--seeds", type=int, default=MAIN_SEEDS)
    ap.add_argument("--world-start", type=int, default=1)
    ap.add_argument("--cache", default="results/cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--budget-seconds", type=float, default=None,
                    help="stop cleanly after this many seconds and keep what is cached")
    ap.add_argument("--quick", action="store_true", help="2 worlds, 1 seed, no sweeps")
    ap.add_argument("--no-sweeps", action="store_true")
    ap.add_argument("--no-slam", action="store_true", help="dead reckoning only, for the ablation")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    overrides = {"use_slam": False} if args.no_slam else {}
    worlds, seeds = (2, 1) if args.quick else (args.worlds, args.seeds)

    jobs = main_jobs(worlds, seeds, args.world_start, **overrides)
    records, done = run_set(jobs, args.cache, args.budget_seconds, "main")
    if not done:
        return 1
    summary = summarise(records)
    summary["worlds"] = worlds
    summary["world_start"] = args.world_start
    summary["seeds_per_world"] = seeds
    summary["max_steps"] = MAIN_STEPS
    summary["code_version"] = code_version()
    summary["no_slam"] = bool(overrides)
    name = "bench_main.json" if args.world_start == 1 else "bench_main_%d.json" % args.world_start
    if overrides:
        name = "bench_deadreckoning.json"
    with open(os.path.join(args.out, name), "w") as f:
        json.dump({"summary": summary, "runs": records}, f, indent=1)
    print("main: %d/%d arrived (%.0f%%)" % (summary["successes"], summary["runs"],
                                            100 * summary["success_rate"]))
    print("      failures:", summary["failure_modes"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
