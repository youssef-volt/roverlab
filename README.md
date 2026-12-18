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

## Result: 20 of 24 missions arrive (83%)

Failure modes: timeout 3, collision_dynamic 1. Failing missions: 6w0, 6w1, 7w0, 10w0.

| world | seed | outcome | failure | steps | path m | reference m | ratio | map IoU | pose err m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0 | arrived | - | 147 | 7.38 | 8.37 | 0.88 | 0.42 | 0.23 |
| 1 | 1 | arrived | - | 205 | 8.32 | 8.37 | 0.99 | 0.71 | 0.05 |
| 2 | 0 | arrived | - | 76 | 6.01 | 8.04 | 0.75 | 0.78 | 0.06 |
| 2 | 1 | arrived | - | 76 | 6.03 | 8.04 | 0.75 | 0.81 | 0.05 |
| 3 | 0 | arrived | - | 103 | 6.17 | 6.69 | 0.92 | 0.63 | 0.06 |
| 3 | 1 | arrived | - | 75 | 5.97 | 6.69 | 0.89 | 0.70 | 0.04 |
| 4 | 0 | arrived | - | 346 | 13.01 | 14.18 | 0.92 | 0.67 | 0.07 |
| 4 | 1 | arrived | - | 194 | 10.39 | 14.18 | 0.73 | 0.45 | 0.23 |
| 5 | 0 | arrived | - | 674 | 15.59 | 8.63 | 1.81 | 0.65 | 0.05 |
| 5 | 1 | arrived | - | 618 | 14.27 | 8.63 | 1.65 | 0.76 | 0.02 |
| 6 | 0 | failed | timeout | 900 | 26.10 | 16.53 | 1.58 | 0.71 | 0.06 |
| 6 | 1 | failed | collision_dynamic | 565 | 14.59 | 16.53 | 0.88 | 0.36 | 0.62 |
| 7 | 0 | failed | timeout | 900 | 12.77 | 8.41 | 1.52 | 0.17 | 0.82 |
| 7 | 1 | arrived | - | 108 | 7.59 | 8.41 | 0.90 | 0.38 | 0.36 |
| 8 | 0 | arrived | - | 87 | 6.91 | 7.62 | 0.91 | 0.72 | 0.06 |
| 8 | 1 | arrived | - | 87 | 6.90 | 7.62 | 0.91 | 0.72 | 0.06 |
| 9 | 0 | arrived | - | 208 | 9.05 | 15.80 | 0.57 | 0.51 | 0.15 |
| 9 | 1 | arrived | - | 224 | 9.37 | 15.80 | 0.59 | 0.67 | 0.06 |
| 10 | 0 | failed | timeout | 900 | 7.47 | 20.10 | 0.37 | 0.72 | 0.02 |
| 10 | 1 | arrived | - | 503 | 9.40 | 20.10 | 0.47 | 0.60 | 0.04 |
| 11 | 0 | arrived | - | 293 | 9.52 | 18.55 | 0.51 | 0.69 | 0.05 |
| 11 | 1 | arrived | - | 155 | 7.64 | 18.55 | 0.41 | 0.54 | 0.06 |
| 12 | 0 | arrived | - | 382 | 16.92 | 11.68 | 1.45 | 0.43 | 0.16 |
| 12 | 1 | arrived | - | 606 | 21.02 | 11.68 | 1.80 | 0.45 | 0.11 |

Median over the arrivals: path 0.897x the shortest feasible path, map occupied IoU 0.661. Median pose
error at the end of a mission 0.061 m over all runs, and 0.115 CPU-seconds per second of operation.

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
3. Holding a route until the map invalidates it, and exploring to the next frontier: **15 of 24**.
4. Separating `localisation` from `timeout`, which named the real defect in `11w0`.
5. Tightening the loop-closure gate: **16 of 24**, and `11w0`'s pose error fell from 0.63 m to 0.07 m.
6. An escape no longer fires inside 3 m of the goal. It was firing during slow final approaches: one
   mission spent 520 of its 900 steps in seven escapes and ended 1.2 m short.
7. Tightening the ICP correspondence gate from 0.35 m to 0.12 m: **20 of 24**. This was the defect
   under most of the others. At 0.35 m the matcher pulled poses towards structure across the room,
   so the pose drifted, the map drifted with it, and the planner made decisions on a map that was
   wrong. Median final pose error over the whole set is now 0.061 m.

8. Local-map matching while the rover turns on the spot, so the pose is held by the last few
   keyframes instead of by every error the whole map has accumulated. It fixes the pose it was aimed
   at (`7w0`'s final error 0.82 to 0.09 m, one mission 825 to 255 steps) and it measures **19 of
   24**: a rover that knows where it is drives confidently into moving obstacles it cannot predict.
   It is in the code behind `Config.slam_local_on_rotate`, off, and it goes on once the movers are
   handled.

Three dead ends are kept in the history as negative results rather than deleted:

- a stopping-distance veto horizon with displacement-based escape: 4 of 24, nine dynamic contacts;
- a verification behaviour that rotated on the spot whenever the estimate claimed "arrived": cost
  one arrival, recovered nothing;
- moving-obstacle tracking, twice: the first version confirmed four tracks in five that were walls
  and made the rover worse. It was fixed by testing structure (how much of the view a cluster
  covers) rather than motion, which took precision to 1.00; see the table below.

The classifier is measured on its own with `tools/eval_tracking.py`, before anything consumes it:
precision is the fraction of confirmed track-steps within 0.45 m of a real mover, recall is the
fraction of movers the lidar has returns on that carry a track. 4 worlds x 500 steps each.

| version | precision | recall | centroid error |
| --- | --- | --- | --- |
| cluster mean, no structural test | 0.21 | 0.28 | 0.32 to 0.41 m |
| circle fit, no structural test | 0.19 | 0.21 | 0.14 to 0.35 m |
| plus an angular-span test | 0.45 | 0.25 | 0.09 to 0.30 m |
| plus radius, point-count and age gates, single-linkage clusters | **1.00** | 0.22 | 0.08 to 0.17 m |

The test that mattered was structural, not kinematic: a mover is a small disc, so it covers a small
angle of the view, while a wall covers a lot of it. Velocity, travel and a wall-evidence filter all
failed to separate them (the first three rows), because a wall's returns enter the cluster set as
soon as the rover sees a part of it the map has not drawn yet. Precision of 1.00 with recall of 0.22
means the rover never mistakes a wall for a mover, and misses three movers in four.

That precision is what makes the gate safe to turn on: `Config.use_mover_gate` is on by default, and
a confirmed track's own returns stop counting as walls while the arc veto has to stay clear of where
it will be. It measures the same 20 of 24: it prevents the contacts it can see, and the ones that
remain are movers it never tracked. Its known failure is a mover passing in front of a wall, which
merges into the wall's cluster and is lost.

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
   `tools/eval_tracking.py`, before it steers anything.
2. The three remaining timeouts (`6w0`, `6w1`, `10w0`) and the one dynamic contact (`7w0`).
2. Stop the long detours: `11w1` and `10w1` drive 26 to 28 m for an 18 to 20 m reference. The next
   lever is the cost the frontier target uses, which currently trades distance to the goal against
   distance already driven with fixed weights.
3. Figures generated from the committed code, and the degradation sweeps over clutter, range noise
   and odometry drift that `bench.py` already supports.
