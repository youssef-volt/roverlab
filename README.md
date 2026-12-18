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
  inside the arrival tolerance while the true pose is not), `timeout`
- **path length** against the shortest feasible path on the ground-truth grid inflated by the body
  radius (Dijkstra), as a ratio
- **map agreement** against the ground truth over the cells the rover has an opinion about
- **pose error** at the end of the mission, estimated against true
- **compute**: CPU seconds per second of simulated operation

## Result: 16 of 24 missions arrive (67%)

Failure modes: collision_dynamic 4, timeout 4. Failing missions: 3w0, 3w1, 4w1, 6w0, 6w1, 10w0, 10w1, 11w1.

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
| 6 | 1 | failed | collision_dynamic | 647 | 14.98 | 16.53 | 0.91 | 0.16 | 0.44 |
| 7 | 0 | arrived | - | 119 | 7.58 | 8.41 | 0.90 | 0.26 | 0.16 |
| 7 | 1 | arrived | - | 109 | 7.66 | 8.41 | 0.91 | 0.28 | 0.16 |
| 8 | 0 | arrived | - | 87 | 6.91 | 7.62 | 0.91 | 0.77 | 0.10 |
| 8 | 1 | arrived | - | 88 | 6.98 | 7.62 | 0.92 | 0.67 | 0.10 |
| 9 | 0 | arrived | - | 164 | 7.92 | 15.80 | 0.50 | 0.15 | 0.86 |
| 9 | 1 | arrived | - | 561 | 17.88 | 15.80 | 1.13 | 0.13 | 1.02 |
| 10 | 0 | failed | timeout | 900 | 7.72 | 20.10 | 0.38 | 0.11 | 0.12 |
| 10 | 1 | failed | timeout | 900 | 26.16 | 20.10 | 1.30 | 0.08 | 2.28 |
| 11 | 0 | arrived | - | 709 | 21.46 | 18.55 | 1.16 | 0.31 | 0.07 |
| 11 | 1 | failed | timeout | 900 | 28.33 | 18.55 | 1.53 | 0.26 | 0.28 |
| 12 | 0 | arrived | - | 480 | 18.05 | 11.68 | 1.55 | 0.17 | 0.72 |
| 12 | 1 | arrived | - | 461 | 18.18 | 11.68 | 1.56 | 0.16 | 1.09 |

Median over the 16 arrivals: 30.3 s to the goal, path
0.969x the shortest feasible path, map occupied IoU
0.291. Median over all runs: CPU
0.122 s per second of operation.

## What this baseline can do

- Cross a cluttered room to a goal it has never seen, planning on the map it built, arriving within
  0.35 m. On the clean arrivals the path is 0.75 to 0.93x the reference and the map reaches an
  occupied IoU of 0.59 to 0.74 with free-space agreement above 0.97.
- Leave a pocket. When every forward arc is refused the rover reverses out instead of turning on the
  spot; `5w0`, `5w1` and `9w0` used to spend 817 to 852 of 900 steps blocked and now arrive.
- Hold a route. The plan is kept until the map invalidates it, instead of being thrown away on a
  timer, and exploration goes to the next frontier rather than through unexplored space to the goal.
- Keep the body out of walls: no static collision in any of the 24 missions.
- Run at about 0.122 CPU-seconds per second of operation.

## What it cannot do, measured

- **It runs out of time on the longest rooms.** 4 timeouts:
  `11w1` drives 28.3 m for an 18.5 m reference, `10w1` 26.2 m for 20.1 m, `6w0` and `6w1` end 9 to
  10 m short. The routes do not survive contact with the map and each detour costs steps that are
  never recovered.
- **It does not predict the moving obstacles.** 4
  missions end in a dynamic contact. The veto reacts to where a mover is, not where it will be.
- **Loop closure is now strict, and that means it almost never fires.** 1 closures
  across 24 missions. That is deliberate: at the looser gate it fired 12 times in one 20 m
  mission, believed false matches, and left the rover parked 0.65 m from the goal believing it had
  arrived. A false closure is worse than no closure. The pose graph is implemented and unit-tested;
  on this set it is idle, and the drift it would correct is instead carried by the scan matcher.

## What changed, in the order it was measured

1. First measurement: **9 of 24**, nine timeouts, most of them a rover frozen in a pocket with every
   forward arc refused (852 of 900 steps blocked in one mission).
2. A reverse arc in the fallback, and an escape rule that fires when the body is simply not moving:
   **14 of 24**.
3. Holding a route until the map invalidates it, and exploring to the next frontier: **15 of 24**,
   and `10w0` went from 29.7 m driven to 7.7 m.
4. Separating `localisation` from `timeout`, which named the real defect in `11w0`.
5. Tightening the loop-closure gate (RMS 0.06 to 0.035 m, inliers 55% to 75%, correction 1.0 to
   0.35 m): **16 of 24**. `11w0` arrives, and its pose error falls from
   0.63 m to 0.07 m.

Three dead ends are kept in the history as negative results rather than deleted:

- a stopping-distance veto horizon with displacement-based escape: 4 of 24, nine dynamic contacts;
- a verification behaviour that rotated on the spot whenever the estimate claimed "arrived": cost
  one arrival, recovered nothing;
- moving-obstacle tracking. The attempt clustered the scan returns the map did not explain,
  associated them across steps, confirmed a track after three steps and 0.25 m of travel, and had
  the arc veto check the predicted position while dropping a track's own returns from the static
  set. It did not work: a cluster of wall returns jitters by a few centimetres between scans, which
  is 0.3 m/s of implied velocity, so walls were confirmed as movers, their returns left the static
  gate, and a mission that used to arrive gained a *static* collision. `11w0`, which now arrives,
  timed out on that build. Reverted.

The classifier is now measured on its own, before anything consumes it, which is the step that was
missing. `tools/eval_tracking.py` runs real missions with `Config.track`, records every confirmed
track against the ground truth of the world, and scores it: precision is the fraction of confirmed
track-steps that land within 0.45 m of a real mover, recall is the fraction of movers the lidar
actually has returns on that carry a track. Four configurations, 4 worlds x 500 steps each:

| centre estimate | wall evidence filter | precision | recall | centroid error |
| --- | --- | --- | --- | --- |
| cluster mean | no | 0.21 | 0.28 | 0.32 to 0.41 m |
| circle fit | no | 0.19 | 0.21 | 0.14 to 0.35 m |
| cluster mean | yes | 0.22 | 0.11 | 0.28 to 0.38 m |
| circle fit | yes | 0.22 | 0.11 | 0.28 to 0.38 m |

Reading it plainly: four out of five confirmed tracks are not movers, and no configuration fixes
that. Fitting a circle to the visible arc does cut the centroid error from about 0.37 m to 0.24 m,
which is what a prediction needs, so the circle fit is kept. The wall-evidence filter (a return is
static if the rover saw something in that spot a second ago) buys 0.01 of precision and costs 0.17
of recall, because pose error moves wall returns as much as a slow mover moves, so it is in the code
and off by default.

That is why the gate version made the rover worse: the gate believed four tracks in five, and
dropping a wall out of the static gate removes the protection the rover had. A classifier at 0.2
precision cannot be wired into a safety gate, whatever it does for the moving obstacles.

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

1. Get the mover classifier from 0.21 precision to something a gate can use, measured with
   `tools/eval_tracking.py`: the map should explain a wall the moment it is seen, and a track should
   carry its own extent so the centre is not biased by the visible arc. Only then wire it into the
   arc veto. 4 of the 8 remaining failures are dynamic contacts, and a gate fed by a bad classifier
   is worse than no gate.
2. Stop the long detours: `11w1` and `10w1` drive 26 to 28 m for an 18 to 20 m reference. The next
   lever is the cost the frontier target uses, which currently trades distance to the goal against
   distance already driven with fixed weights.
3. Figures generated from the committed code, and the degradation sweeps over clutter, range noise
   and odometry drift that `bench.py` already supports.
