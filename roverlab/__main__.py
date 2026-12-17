"""Command line: look at a world, run one mission, run the benchmark."""
import argparse
import json

from . import bench, control, world as world_mod


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m roverlab", description="RoverLab")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("world", help="print the properties of a generated world")
    p.add_argument("--world", type=int, default=1)

    p = sub.add_parser("run", help="run one mission and print the record")
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=control.MAX_STEPS)

    p = sub.add_parser("bench", help="run the benchmark")
    p.add_argument("--worlds", type=int, default=bench.MAIN_WORLDS)
    p.add_argument("--seeds", type=int, default=bench.MAIN_SEEDS)
    p.add_argument("--cache", default="results/cache")
    p.add_argument("--out", default="results")
    p.add_argument("--budget-seconds", type=float, default=None)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--no-sweeps", action="store_true")
    p.add_argument("--no-slam", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "world":
        w = world_mod.generate(args.world)
        print(json.dumps({"world": args.world, "size_m": w.size_m, "cell_m": w.cell_m,
                          "clutter": w.clutter, "start": w.start, "goal": w.goal,
                          "reference_m": w.reference_m, "movers": len(w.movers),
                          "occupied_fraction": float(w.grid.mean())}, indent=1))
        return 0
    if args.cmd == "run":
        res = control.run_mission(control.Config(world=args.world, seed=args.seed,
                                                 max_steps=args.steps))
        print(json.dumps(bench.as_record(res), indent=1))
        return 0
    return bench.main(["--worlds", str(args.worlds), "--seeds", str(args.seeds),
                       "--cache", args.cache, "--out", args.out]
                      + (["--budget-seconds", str(args.budget_seconds)] if args.budget_seconds else [])
                      + (["--quick"] if args.quick else [])
                      + (["--no-sweeps"] if args.no_sweeps else [])
                      + (["--no-slam"] if args.no_slam else []))


if __name__ == "__main__":
    raise SystemExit(main())
