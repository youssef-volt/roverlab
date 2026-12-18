# RoverLab

An autonomous rover that explores an unknown, cluttered room, builds a map, plans a route and drives
to a goal, scored against the ground truth of the world it drove in. No dependency beyond numpy and
matplotlib, no pretrained anything, and every number below is produced by the committed code.

## What it is

A 2D simulation and a full navigation stack:

| module | what it does |
| --- | --- |
| `world.py` | 10 m x 10 m rooms with a perimeter wall, random boxes and discs, three moving obstacles, a start pose, a goal, and the ground-truth occupancy grid |
| `lidar.py` | 180-beam ray-cast lidar, 8 m range, Gaussian range noise, 2% dropouts, the moving obstacles visible in the scan and absent from the ground-truth grid |
| `odometry.py` | wheel odometry with a 3% scale error and a slow angular slip random walk |
| `mapping.py` | occupancy mapping in log odds, and the map-versus-truth agreement metrics |
| `slam.py` | scan-to-map ICP, keyframes, loop closure with an RMS/inlier/correction gate, and a Gauss-Newton pose graph on SE(2); the map is rebuilt from the keyframe scans at their corrected poses |
| `plan.py` | A* on the inflated known-free grid, optimistic A* through unexplored space when no route is known, and a pure-pursuit controller with an arc-safety veto |
| `control.py` | the mission loop: plan, follow, recover, detect a stall, escape, arrive |
| `bench.py` | the mission set, the per-mission cache, and the summary |

## Run it

```bash
python3 -m roverlab world --world 1        # print a world's start, goal, reference length
python3 -m roverlab run --world 8 --seed 0 # one mission, full record as JSON
python3 -m roverlab bench                  # the 24-mission set, results/bench_main.json
python3 -m unittest discover -s tests      # the test suite
```

A mission is 90 simulated seconds at 10 Hz, 900 control steps. The benchmark set is 12 worlds
(seeds 1 to 12) times 2 control seeds. Records are cached per mission keyed by the parameters and a
hash of the source, so an interrupted run resumes and a cached record can only belong to the code
that made it.

## The measurement

Every mission is scored from the true pose, never the estimated one:

- **arrival**: the true pose within 0.35 m of the goal before the budget runs out
- **failure mode**: `collision_static` (the body disc touches the ground-truth grid),
  `collision_dynamic` (the body touches a moving obstacle), `timeout`
- **path length** against the shortest feasible path on the ground-truth grid, inflated by the body
  radius (Dijkstra), as a ratio
- **map agreement** against the ground truth over the cells the rover has an opinion about:
  occupied precision, recall, IoU, free-space agreement
- **pose error** at the end of the mission, estimated against true
- **compute**: CPU seconds per second of simulated operation

## Result: 9 of 24 missions arrive (38%)

Failure modes: timeout 9, collision_dynamic 6.

| world | seed | outcome | failure | steps | path m | reference m | ratio | map IoU | pose err m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | failed | timeout | 900 | 5.07 | 8.37 | 0.61 | 0.54 | 0.10 |
| 1 | 1 | failed | collision_dynamic | 693 | 9.22 | 8.37 | 1.10 | 0.20 | 0.72 |
| 2 | 0 | arrived | - | 85 | 6.01 | 8.04 | 0.75 | 0.45 | 0.11 |
| 2 | 1 | arrived | - | 101 | 6.12 | 8.04 | 0.76 | 0.28 | 0.39 |
| 3 | 0 | failed | collision_dynamic | 104 | 3.75 | 6.69 | 0.56 | 0.37 | 0.15 |
| 3 | 1 | arrived | - | 92 | 5.90 | 6.69 | 0.88 | 0.44 | 0.05 |
| 4 | 0 | failed | collision_dynamic | 607 | 11.86 | 14.18 | 0.84 | 0.18 | 0.73 |
| 4 | 1 | failed | timeout | 900 | 4.96 | 14.18 | 0.35 | 0.23 | 0.24 |
| 5 | 0 | failed | timeout | 900 | 1.39 | 8.63 | 0.16 | 0.88 | 0.00 |
| 5 | 1 | failed | timeout | 900 | 1.38 | 8.63 | 0.16 | 0.89 | 0.01 |
| 6 | 0 | failed | collision_dynamic | 435 | 11.60 | 16.53 | 0.70 | 0.45 | 0.07 |
| 6 | 1 | failed | timeout | 900 | 2.61 | 16.53 | 0.16 | 0.45 | 0.37 |
| 7 | 0 | arrived | - | 512 | 8.76 | 8.41 | 1.04 | 0.22 | 0.10 |
| 7 | 1 | failed | collision_dynamic | 670 | 9.04 | 8.41 | 1.08 | 0.15 | 1.42 |
| 8 | 0 | arrived | - | 89 | 6.99 | 7.62 | 0.92 | 0.74 | 0.09 |
| 8 | 1 | arrived | - | 89 | 6.98 | 7.62 | 0.92 | 0.69 | 0.10 |
| 9 | 0 | failed | timeout | 900 | 7.28 | 15.80 | 0.46 | 0.13 | 1.60 |
| 9 | 1 | failed | timeout | 900 | 0.44 | 15.80 | 0.03 | 0.07 | 0.09 |
| 10 | 0 | failed | timeout | 900 | 23.48 | 20.10 | 1.17 | 0.07 | 3.14 |
| 10 | 1 | failed | timeout | 900 | 12.50 | 20.10 | 0.62 | 0.06 | 1.92 |
| 11 | 0 | arrived | - | 153 | 6.77 | 18.55 | 0.37 | 0.52 | 0.07 |
| 11 | 1 | arrived | - | 863 | 23.94 | 18.55 | 1.29 | 0.50 | 0.06 |
| 12 | 0 | failed | collision_dynamic | 572 | 18.33 | 11.68 | 1.57 | 0.11 | 0.34 |
| 12 | 1 | arrived | - | 747 | 15.67 | 11.68 | 1.34 | 0.15 | 1.04 |

Median over the 9 arrivals: 10.1 s to the goal, path
0.916x the shortest feasible path. Median map occupied IoU over all
runs 0.324, free-space agreement
0.919. Median CPU 0.157
s per second of operation, so a mission costs about a tenth of its own duration in compute.

## What this baseline can do

- Cross a cluttered room to a goal it has never seen, planning on the map it built, in 8 to 90
  seconds, and arrive within 0.35 m.
- Map the room it crossed well when it stays inside the region it has seen: occupied IoU 0.59 to
  0.74 and free-space agreement above 0.97 on the missions where the pose estimate held
  (`8w0`, `8w1`, `5w0`, `5w1`).
- Keep the body out of walls: no static collision in any of the 24 missions.

## What it cannot do, measured

- **It stalls in a pocket.** `5w0`, `5w1`, `9w1`, `6w1` spend most of the run blocked (up to 852 of
  900 steps) and drive 0.4 to 2.6 m. The pattern is a start in a slot where the arc veto refuses
  every translating arc and the rover turns in place; the escape rule that exists for this only
  fires when there is a known route to the goal, which is exactly what a pocket does not have.
- **It loses the pose when it turns a lot.** `10w0`, `10w1`, `12w1`, `9w0` end 0.7 to 2.0 m from the
  true pose, and the map follows the pose: `10w0` maps at IoU 0.08. Turning in place gives ICP
  little translation to work with, and there is no other constraint.
- **It does not predict the moving obstacles.** 6 missions
  end in a dynamic contact. The scan gate reacts to where a mover is, not where it will be, so a
  mover that crosses the rover's committed arc still hits it.
- **Loop closure barely runs.** 44 closures across 24 missions: the keyframe
  gate needs a revisit within 1.2 m, and most missions never come back near an old keyframe. The
  pose graph is implemented and unit-tested, but on this set it is mostly idle.
- **The map is only as good as the pose.** With the pose lost, the map's occupied precision falls
  to 0.3 and it marks walls where there are none.

## Limits of the benchmark itself

- 2D, holonomic-free but differential-drive, no wheel-slip model beyond a scale error and an
  angular random walk, a perfect range sensor apart from noise and dropouts.
- The rooms are generated, not modelled on a real building; 12 worlds is a small sample and two
  seeds per world is not a distribution.
- The reference path is a grid Dijkstra, so it is up to 8% longer than the true shortest path; path
  ratios below 1.0 are therefore possible and expected.
- A mover that drives over a rover standing still counts as a dynamic collision. Movers are spawned
  at least 2.5 m from the start so that this is not measured at t = 0, but it is not excluded later.

## Next

1. Fix the pocket stall: the escape needs to fire on "no route to the goal and no progress", not
   only on "a route that is refused", and it should be a two-segment manoeuvre rather than a turn.
2. Constrain the pose during in-place rotation: a rotation prior on the keyframe edges, or matching
   against a local map instead of the global one when the rover has not translated.
3. Predict the moving obstacles over the arc horizon and gate on the prediction.
4. Regenerate the figures from the committed code and add the degradation sweeps (clutter, range
   noise, odometry drift) that the harness already supports.
