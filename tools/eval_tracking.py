"""Score the mover classifier on its own, before anything consumes it.

Runs real missions, feeds the classifier the scans a mission actually produces, and compares the
tracks it confirms against the ground truth of the world. Precision is the fraction of confirmed
track-steps that are within `MATCH_M` of a real mover; recall is the fraction of real movers within
sensor range that have a track on them. A wall counted as a mover shows up as precision loss, which
is exactly the failure that made the previous attempt worse than no tracker at all.
"""
import argparse
import json
import math

from roverlab import control

MATCH_M = 0.45
SENSOR_RANGE_M = 4.0


def score(log):
    tp = fp = 0
    hit = seen = 0
    pos_err = []
    vel_err = []
    for rec in log:
        px, py = rec["pose"][0], rec["pose"][1]
        movers = rec["movers"]
        used = set()
        for t in rec["tracks"]:
            best = None
            for k, m in enumerate(movers):
                d = math.hypot(t[0] - m[0], t[1] - m[1])
                if best is None or d < best[0]:
                    best = (d, k)
            if best is not None and best[0] <= MATCH_M:
                tp += 1
                used.add(best[1])
                pos_err.append(best[0])
                mv = math.hypot(t[3], t[4])
                vel_err.append(mv)
            else:
                fp += 1
        for k, m in enumerate(movers):
            # a mover only counts against recall if the lidar actually has returns on it
            visible = len(m) > 3 and m[3] >= 3
            if visible and math.hypot(m[0] - px, m[1] - py) <= SENSOR_RANGE_M:
                seen += 1
                if k in used:
                    hit += 1
    return {
        "track_steps": tp + fp,
        "precision": tp / max(tp + fp, 1),
        "mover_steps_in_range": seen,
        "recall": hit / max(seen, 1),
        "median_position_error_m": sorted(pos_err)[len(pos_err) // 2] if pos_err else float("nan"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--out", default="results/tracking_eval.json")
    args = ap.parse_args(argv)
    rows = []
    for w in range(1, args.worlds + 1):
        res = control.run_mission(control.Config(world=w, seed=0, max_steps=args.steps, track=True))
        s = score(res.track_log)
        s["world"] = w
        s["outcome"] = "arrived" if res.success else res.failure
        rows.append(s)
        print("world %d %-17s precision %.2f recall %.2f track-steps %4d pos-err %.2f m" % (
            w, s["outcome"], s["precision"], s["recall"], s["track_steps"],
            s["median_position_error_m"]), flush=True)
    total_tp = sum(r["precision"] * r["track_steps"] for r in rows)
    total = sum(r["track_steps"] for r in rows)
    print("overall precision %.2f on %d track-steps, recall %.2f" % (
        total_tp / max(total, 1), total,
        sum(r["recall"] * r["mover_steps_in_range"] for r in rows)
        / max(sum(r["mover_steps_in_range"] for r in rows), 1)))
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
