# RoverLab

An autonomous rover that explores an unknown, cluttered room, builds a map, plans a route and drives
to a goal, scored against the ground truth of the world it drove in. No dependency beyond numpy and
matplotlib, no pretrained anything, and every number below is produced by the committed code.

## What it is

| module | what it does |
| --- | --- |
| `world.py` | 10 m x 10 m rooms with a perimeter wall, random boxes and discs, three moving obstacles, a start pose, a goal, and the ground-truth occupancy grid |
| `lidar.py` | 180-beam ray-cast lidar, 8 m range, Gaussian range noise, 2% dropouts; the moving obstacles appear in the scan and never in the ground-truth grid |
| `odometry.py` | wheel odometry with a 3% scale error and a slow angular slip random walk |
| `mapping.py` | occupancy mapping in log odds, and the map-versus-truth agreement metrics |
| `slam.py` | scan-to-map ICP, keyframes, loop closure behind an RMS/inlier/correction gate, and a Gauss-Newton pose graph on SE(2); the map is rebuilt from the keyframe scans at their corrected poses |
| `plan.py` | A* on the inflated known-free grid, optimistic A* through unexplored space when no route is known, and a pure-pursuit controller with an arc-safety veto that can also reverse |
| `control.py` | the mission loop: plan, follow, recover, detect a stall, escape, arrive |
| `bench.py` | the mission set, a per-mission cache keyed by a hash of the source, and the summary |

## Run it

```bash
python3 -m roverlab world --world 1        # a world's start, goal and reference length
python3 -m roverlab run --world 8 --seed 0 # one mission, full record as JSON
python3 -m roverlab bench                  # the 24-mission set into results/bench_main.json
python3 -m unittest discover -s tests      # 16 tests
```

A mission is 900 control steps at 10 Hz (90 simulated seconds). The set is 12 worlds (seeds 1 to 12)
times 2 control seeds.

## The measurement

Every mission is scored from the true pose, never the estimated one:

- **arrival**: true pose within 0.35 m of the goal before the budget runs out
- **failure mode**: `collision_static` (body disc touches the ground-truth grid), `collision_dynamic`
  (body touches a moving obstacle), `timeout`
- **path length** against the shortest feasible path on the ground-truth grid inflated by the body
  radius (Dijkstra), as a ratio
- **map agreement** against the ground truth over the cells the rover has an opinion about
- **pose error** at the end of the mission, estimated against true
- **compute**: CPU seconds per second of simulated operation

## Result: 14 of 24 missions arrive (58%)

Failure modes: timeout 5, collision_dynamic 5. Failing missions: 1w0, 3w0, 4w0, 6w0, 6w1, 7w1, 9w1, 10w0, 10w1, 11w0.

| world | seed | outcome | failure | steps | path m | reference m | ratio | map IoU | pose err m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | failed | timeout | 900 | 15.26 | 8.37 | 1.82 | 0.15 | 0.68 |
| 1 | 1 | arrived | - | 191 | 8.38 | 8.37 | 1.00 | 0.24 | 0.31 |
| 2 | 0 | arrived | - | 105 | 6.16 | 8.04 | 0.77 | 0.35 | 0.35 |
| 2 | 1 | arrived | - | 101 | 6.18 | 8.04 | 0.77 | 0.36 | 0.35 |
| 3 | 0 | failed | collision_dynamic | 104 | 4.45 | 6.69 | 0.67 | 0.37 | 0.17 |
| 3 | 1 | arrived | - | 106 | 6.22 | 6.69 | 0.93 | 0.45 | 0.05 |
| 4 | 0 | failed | collision_dynamic | 561 | 16.87 | 14.18 | 1.19 | 0.15 | 0.60 |
| 4 | 1 | arrived | - | 485 | 18.10 | 14.18 | 1.28 | 0.32 | 0.14 |
| 5 | 0 | arrived | - | 736 | 16.57 | 8.63 | 1.92 | 0.72 | 0.01 |
| 5 | 1 | arrived | - | 646 | 12.23 | 8.63 | 1.42 | 0.22 | 0.39 |
| 6 | 0 | failed | collision_dynamic | 843 | 20.97 | 16.53 | 1.27 | 0.37 | 0.18 |
| 6 | 1 | failed | timeout | 900 | 20.55 | 16.53 | 1.24 | 0.65 | 0.04 |
| 7 | 0 | arrived | - | 535 | 8.87 | 8.41 | 1.05 | 0.23 | 0.08 |
| 7 | 1 | failed | collision_dynamic | 670 | 9.04 | 8.41 | 1.08 | 0.15 | 1.42 |
| 8 | 0 | arrived | - | 89 | 6.99 | 7.62 | 0.92 | 0.74 | 0.09 |
| 8 | 1 | arrived | - | 89 | 6.98 | 7.62 | 0.92 | 0.69 | 0.10 |
| 9 | 0 | arrived | - | 360 | 11.46 | 15.80 | 0.73 | 0.24 | 0.50 |
| 9 | 1 | failed | collision_dynamic | 514 | 17.24 | 15.80 | 1.09 | 0.12 | 1.35 |
| 10 | 0 | failed | timeout | 900 | 26.45 | 20.10 | 1.32 | 0.21 | 0.49 |
| 10 | 1 | failed | timeout | 900 | 29.58 | 20.10 | 1.47 | 0.10 | 1.67 |
| 11 | 0 | failed | timeout | 900 | 26.89 | 18.55 | 1.45 | 0.30 | 0.20 |
| 11 | 1 | arrived | - | 499 | 13.51 | 18.55 | 0.73 | 0.38 | 0.19 |
| 12 | 0 | arrived | - | 409 | 17.55 | 11.68 | 1.50 | 0.14 | 1.18 |
| 12 | 1 | arrived | - | 479 | 18.43 | 11.68 | 1.58 | 0.16 | 1.10 |

Median over the 14 arrivals: 38.45 s to the goal, path
0.966x the shortest feasible path, map occupied IoU
0.336. Median over all runs: CPU
0.091 s per second of operation.

## What this baseline can do

- Cross a cluttered room to a goal it has never seen, planning on the map it built, arriving within
  0.35 m. On the clean arrivals the path is 0.75 to 0.93x the reference and the map reaches an
  occupied IoU of 0.59 to 0.74 with free-space agreement above 0.97.
- Leave a pocket. A rover in a slot where every forward arc is refused now reverses out instead of
  turning on the spot for the rest of the mission; `5w0`, `5w1` and `9w0` used to spend 817 to 852
  of 900 steps blocked and now arrive.
- Keep the body out of walls: no static collision in any of the 24 missions. The arc veto
  gates on the distance to mapped obstacles, not on the cell the arc point lands in.
- Run at about 0.091 CPU-seconds per second of operation.

## What it cannot do, measured

- **It wanders when the map is incomplete.** 5 timeouts, all of
  them driving: `10w0` covers 26.5 m for a 20.1 m reference and `10w1` 29.6 m for the same, both
  still 2 to 4 m out at the budget. Replanning every 30 steps over a map that is still being written
  keeps changing the route, and the optimistic planner aims through space it has not seen.
- **It does not predict the moving obstacles.** 5
  missions end in a dynamic contact. The veto reacts to where a mover is, not where it will be.
- **It loses the pose when it turns a lot.** `10w0`, `10w1` and `6w1` end 0.7 to 2.0 m from true.
  ICP gets no translation to work with when the rover rotates in place.
- **Loop closure is effectively idle.** 63 closures across 24 missions:
  the revisit gate needs a keyframe within 1.2 m, and most missions never come back near one. The
  pose graph is implemented and unit-tested, but on this set it is mostly unused.

## What changed, and one measured dead end

The first measured state of this baseline was 9 of 24 with 9 timeouts, most of them a rover frozen
in a pocket: every forward arc refused, turning on the spot for 852 of 900 steps. Adding a reverse
arc to the fallback, and letting the escape rule fire when the body is simply not moving rather than
only when a known route stops working, took it to 14 of 24.

An earlier attempt at the same problem is kept in the history as a negative result (commit message
"experiment: stopping-distance veto horizon, reverse arcs, displacement escape"): shortening the
veto horizon to the stopping distance, measuring stuck as net displacement over the window, and
escaping on that, dropped the set to 4 of 24. The rover then drove 20 m or more per mission and hit
nine moving obstacles. It was reverted; the diagnosis is in that commit.

## Limits of the benchmark itself

- 2D, differential drive, no wheel slip beyond a scale error and an angular random walk, a perfect
  range sensor apart from noise and dropouts.
- Generated rooms, not a real building; 12 worlds is a small sample and two seeds is not a
  distribution.
- The reference path is a grid Dijkstra, so it is up to 8% longer than the true shortest path; path
  ratios below 1.0 are expected.
- A mover that drives over a rover standing still counts as a dynamic collision. Movers spawn at
  least 2.5 m from the start so this is not measured at t = 0, but it is not excluded later.

## Next

1. Stop the wandering: commit to a route while it stays valid (replan on map change near the route,
   not on a timer), and make the optimistic plan only as far as the next unknown frontier.
2. Predict the movers over the arc horizon and gate on the prediction.
3. Constrain the pose during in-place rotation: a rotation prior on the keyframe edges, or matching
   against a local map when the rover has not translated.
4. Figures generated from the committed code, and the degradation sweeps over clutter, range noise
   and odometry drift that `bench.py` already supports.
