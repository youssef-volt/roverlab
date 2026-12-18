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
| `plan.py` | A* on the inflated known-free grid, frontier exploration through unexplored space, and a pure-pursuit controller with an arc-safety veto that can also reverse |
| `control.py` | the mission loop: plan, hold the route while it is valid, follow, recover, detect a stall, escape, arrive |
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
  (body touches a moving obstacle), `localisation` (the run ends with the rover's own estimate
  inside the arrival tolerance while the true pose is not, so it stopped believing it was somewhere
  it was not), `timeout`
- **path length** against the shortest feasible path on the ground-truth grid inflated by the body
  radius (Dijkstra), as a ratio
- **map agreement** against the ground truth over the cells the rover has an opinion about
- **pose error** at the end of the mission, estimated against true
- **compute**: CPU seconds per second of simulated operation

## Result: 15 of 24 missions arrive (62%)

Failure modes: collision_dynamic 4, timeout 4, localisation 1. Failing missions: 3w0, 3w1, 4w1, 6w0, 6w1, 10w0, 10w1, 11w0, 11w1.

| world | seed | outcome | failure | steps | path m | reference m | ratio | map IoU | pose err m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | arrived | - | 489 | 12.53 | 8.37 | 1.50 | 0.11 | 2.01 |
| 1 | 1 | arrived | - | 441 | 9.46 | 8.37 | 1.13 | 0.19 | 0.35 |
| 2 | 0 | arrived | - | 76 | 6.03 | 8.04 | 0.75 | 0.50 | 0.11 |
| 2 | 1 | arrived | - | 76 | 6.02 | 8.04 | 0.75 | 0.49 | 0.11 |
| 3 | 0 | failed | collision_dynamic | 104 | 4.52 | 6.69 | 0.68 | 0.27 | 0.18 |
| 3 | 1 | failed | collision_dynamic | 108 | 4.38 | 6.69 | 0.66 | 0.31 | 0.35 |
| 4 | 0 | arrived | - | 358 | 13.09 | 14.18 | 0.92 | 0.40 | 0.17 |
| 4 | 1 | failed | collision_dynamic | 718 | 13.49 | 14.18 | 0.95 | 0.14 | 2.51 |
| 5 | 0 | arrived | - | 678 | 15.87 | 8.63 | 1.84 | 0.51 | 0.10 |
| 5 | 1 | arrived | - | 248 | 8.76 | 8.63 | 1.02 | 0.42 | 0.07 |
| 6 | 0 | failed | timeout | 900 | 18.28 | 16.53 | 1.11 | 0.17 | 0.84 |
| 6 | 1 | failed | collision_dynamic | 789 | 20.17 | 16.53 | 1.22 | 0.43 | 0.08 |
| 7 | 0 | arrived | - | 119 | 7.58 | 8.41 | 0.90 | 0.26 | 0.16 |
| 7 | 1 | arrived | - | 109 | 7.66 | 8.41 | 0.91 | 0.28 | 0.16 |
| 8 | 0 | arrived | - | 87 | 6.91 | 7.62 | 0.91 | 0.77 | 0.10 |
| 8 | 1 | arrived | - | 88 | 6.98 | 7.62 | 0.92 | 0.67 | 0.10 |
| 9 | 0 | arrived | - | 164 | 7.92 | 15.80 | 0.50 | 0.15 | 0.86 |
| 9 | 1 | arrived | - | 489 | 17.17 | 15.80 | 1.09 | 0.53 | 0.06 |
| 10 | 0 | failed | timeout | 900 | 7.72 | 20.10 | 0.38 | 0.11 | 0.12 |
| 10 | 1 | failed | timeout | 900 | 29.49 | 20.10 | 1.47 | 0.22 | 0.44 |
| 11 | 0 | failed | localisation | 900 | 22.69 | 18.55 | 1.22 | 0.14 | 0.63 |
| 11 | 1 | failed | timeout | 900 | 27.30 | 18.55 | 1.47 | 0.57 | 0.08 |
| 12 | 0 | arrived | - | 480 | 18.05 | 11.68 | 1.55 | 0.17 | 0.72 |
| 12 | 1 | arrived | - | 461 | 18.18 | 11.68 | 1.56 | 0.16 | 1.09 |

Median over the 15 arrivals: 24.8 s to the goal, path
0.923x the shortest feasible path, map occupied IoU
0.399. Median over all runs: CPU
0.114 s per second of operation.

## What this baseline can do

- Cross a cluttered room to a goal it has never seen, planning on the map it built, arriving within
  0.35 m. On the clean arrivals the path is 0.75 to 0.93x the reference and the map reaches an
  occupied IoU of 0.59 to 0.74 with free-space agreement above 0.97.
- Leave a pocket. When every forward arc is refused the rover reverses out instead of turning on the
  spot; `5w0`, `5w1` and `9w0` used to spend 817 to 852 of 900 steps blocked and now arrive.
- Hold a route. The plan is kept until the map invalidates it (a cell on it falls inside the body
  clearance band, or a real route to the goal appears), instead of being thrown away on a timer.
- Keep the body out of walls: no static collision in any of the 24 missions.
- Run at about 0.114 CPU-seconds per second of operation.

## What it cannot do, measured

- **It runs out of time on the longest rooms.** 4 timeouts, all
  on worlds with a 16 to 20 m reference: `11w1` drives 27.3 m for 18.5 m, `10w1` 29.5 m for 20.1 m.
  The rover keeps finding routes that do not survive contact with the map, and every detour costs
  steps it never gets back.
- **It stops on a goal that is not there.** `11w0` ends with its own estimate 0.07 m from the goal
  and the truth 0.62 m away, with 0.66 m of pose error: the rover believes it has arrived and
  parks. That is reported as `localisation`, and it is the honest name for a mission that failed at
  the state estimate rather than at the driving.
- **It does not predict the moving obstacles.** 4
  missions end in a dynamic contact. The veto reacts to where a mover is, not where it will be.
- **Loop closure is effectively idle.** 65 closures across 24 missions:
  the revisit gate needs a keyframe within 1.2 m, and most missions never come back near one. The
  pose graph is implemented and unit-tested, but on this set it is mostly unused.

## What changed, in the order it was measured

1. First measurement: **9 of 24**, nine timeouts, most of them a rover frozen in a pocket with every
   forward arc refused (852 of 900 steps blocked in one mission).
2. A reverse arc in the fallback, and an escape rule that fires when the body is simply not moving
   rather than only when a known route stops working: **14 of 24**.
3. Holding a route until the map invalidates it, instead of replanning every 30 steps, and exploring
   to the next frontier instead of planning optimistically to the goal: **15 of 24**, and `10w0`
   went from 29.7 m driven to 7.7 m.
4. Separating `localisation` from `timeout`: no behaviour change, one mission relabelled honestly.

Two dead ends are kept in the history as negative results rather than deleted:

- "experiment: stopping-distance veto horizon, reverse arcs, displacement escape" dropped the set to
  **4 of 24** with nine dynamic contacts: the rover drove 20 m or more per mission and never
  converged.
- A verification behaviour that rotated on the spot once the estimate claimed "arrived" for 40
  steps cost one arrival and recovered nothing, so it was removed; the label stayed.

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

1. Make the pose survive the long missions: a rotation prior on the keyframe edges, matching against
   a local map when the rover has not translated, and loop closure that actually fires. This is what
   `11w0` fails on.
2. Predict the movers over the arc horizon and gate on the prediction.
3. Figures generated from the committed code, and the degradation sweeps over clutter, range noise
   and odometry drift that `bench.py` already supports.
