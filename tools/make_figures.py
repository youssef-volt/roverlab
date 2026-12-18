"""Every figure in the README, regenerated from the committed code.

Nothing here is drawn by hand. Each panel re-runs a mission with the config the benchmark uses and
draws the ground truth, the map the rover built, and the two trajectories, so the picture and the
numbers come from the same run.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from roverlab import control, world as world_mod

#: (world, seed, what the panel is meant to show). The outcome in each title comes from the run,
#: not from this list: the list says what to look for, the run says what happened.
CASES = [
    (8, 0, "a short clean run"),
    (12, 1, "a long run that comes back on itself"),
    (7, 0, "the mission the matcher used to fail on"),
    (6, 0, "explores away from the goal, then meets a mover"),
]


def panel(ax, cfg, title, res, world):
    ax.imshow(world.grid, cmap="gray_r", origin="lower",
              extent=[0, world.size_m, 0, world.size_m], alpha=0.85)
    occ = res.map_obj.occupied_mask()
    overlay = np.zeros((*occ.shape, 4))
    overlay[occ] = (0.85, 0.10, 0.10, 0.55)
    ax.imshow(overlay, origin="lower", extent=[0, world.size_m, 0, world.size_m])
    tr = np.array([(t[1], t[2]) for t in res.trace])
    es = np.array([(t[3], t[4]) for t in res.trace])
    ax.plot(tr[:, 0], tr[:, 1], "-", color="tab:blue", lw=1.4, label="true path")
    ax.plot(es[:, 0], es[:, 1], "--", color="tab:green", lw=1.0, label="estimated path")
    ax.plot(world.start[0], world.start[1], "o", color="tab:green", ms=6)
    ax.plot(world.goal[0], world.goal[1], "*", color="tab:orange", ms=13)
    for m in world.movers:
        ax.add_patch(plt.Circle((m.x, m.y), m.r, color="tab:purple", alpha=0.6))
    ax.set_xlim(0, world.size_m)
    ax.set_ylim(0, world.size_m)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("%dw%d: %s\noutcome %s, %d steps, %.1f m, pose err %.2f m" % (
        cfg.world, cfg.seed, title, "arrived" if res.success else res.failure, res.steps,
        res.path_m, res.pose_error_m), fontsize=9)
    ax.legend(loc="upper right", fontsize=6)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(11, 11))
    for ax, (w, s, title) in zip(axes.ravel(), CASES):
        cfg = control.Config(world=w, seed=s, max_steps=control.MAX_STEPS)
        res = control.run_mission(cfg)
        panel(ax, cfg, title, res, world_mod.generate(w))
        print("figure panel %dw%d: %s" % (w, s, "arrived" if res.success else res.failure), flush=True)
    fig.suptitle("RoverLab: ground truth (dark), the map the rover built (red), and the two paths",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "missions.png"), dpi=110)
    plt.close(fig)

    with open("results/bench_main.json") as f:
        bench = json.load(f)
    runs = bench["runs"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["%dw%d" % (r["world"], r["seed"]) for r in runs]
    ax[0].bar(range(len(runs)), [r["map"]["occupied_iou"] for r in runs],
              color=["tab:green" if r["success"] else "tab:red" for r in runs])
    ax[0].set_xticks(range(len(runs)))
    ax[0].set_xticklabels(labels, rotation=90, fontsize=7)
    ax[0].set_ylabel("occupied IoU against ground truth")
    ax[0].set_title("map accuracy per mission (green = arrived)")
    ax[1].bar(range(len(runs)), [r["pose_error_m"] for r in runs],
              color=["tab:green" if r["success"] else "tab:red" for r in runs])
    ax[1].set_xticks(range(len(runs)))
    ax[1].set_xticklabels(labels, rotation=90, fontsize=7)
    ax[1].set_ylabel("final pose error (m)")
    ax[1].set_title("state estimate at the end of the mission")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "map_quality.png"), dpi=110)
    plt.close(fig)

    track_path = "results/tracking_eval.json"
    if os.path.exists(track_path):
        with open(track_path) as f:
            rows = json.load(f)
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        x = np.arange(len(rows))
        ax.bar(x - 0.18, [r["precision"] for r in rows], width=0.36, label="precision")
        ax.bar(x + 0.18, [r["recall"] for r in rows], width=0.36, label="recall")
        ax.set_xticks(x)
        ax.set_xticklabels(["world %d" % r["world"] for r in rows])
        ax.set_ylim(0, 1.05)
        ax.set_title("mover classifier: never wrong, misses three movers in four")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "classifier.png"), dpi=110)
        plt.close(fig)
    print("figures written to", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
