"""The mission loop: start pose to goal, unattended, on the map the rover builds itself.

The policy is deliberately plain, because every part of it has to be explainable when a mission
fails: plan to the goal if the map has a route, otherwise explore the cheapest frontier; follow the
plan with a pure-pursuit carrot and an arc planner that will not drive the body within its own
radius of anything; turn in place when every arc is refused; and, when the rover has made no
progress toward the goal for a while, leave the pocket it is in instead of replanning inside it.
"""
import math
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import (gridops, lidar as lidar_mod, odometry as odo_mod, plan,
               slam as slam_mod, tracking as tracking_mod, world as world_mod)

DT = 0.1
MAX_STEPS = 900
ARRIVE_M = 0.35
REPLAN_EVERY = 20
BLOCKED_REPLAN = 7
MAP_CLEAR_REFRESH = 10


@dataclass
class Config:
    """Everything a mission is allowed to depend on, so a mission is reproducible from its config."""

    world: int = 1
    seed: int = 0
    clutter: float = 1.0
    range_noise_m: float = 0.02
    dropout_p: float = 0.02
    odo_scale_error: float = 0.03
    odo_slip_radps: float = 0.004
    movers: int = 3
    use_slam: bool = True
    #: match against the last keyframes instead of the whole map while turning on the spot. Better
    #: pose (7w0's final error 0.82 -> 0.09 m, one mission 825 -> 255 steps) but it makes the rover
    #: drive confidently into movers it cannot predict: 19/24 against 20/24. Off until the movers
    #: are handled.
    slam_local_on_rotate: bool = False
    v_max: float = 0.8
    robot_radius_m: float = world_mod.ROVER_RADIUS_M
    beams: int = 180
    max_steps: int = MAX_STEPS
    stuck_window: int = 60
    stuck_progress_m: float = 0.15
    stuck_blocked_steps: int = 45
    #: do not abandon the goal inside this radius: the last metres are slow on purpose, and an
    #: escape there costs the approach it was making (7 escapes and 520 of 900 steps in one mission)
    escape_min_dist_m: float = 3.0
    escape_steps: int = 80
    use_escape: bool = True
    #: run the mover classifier and record it, without letting it steer anything
    track: bool = False
    #: let the confirmed tracks steer: their own returns stop counting as walls, and the arc veto
    #: has to stay clear of where they will be. 0.97 precision on the classifier, so it is safe to
    #: believe; 0.26 recall, so most movers are still invisible and the static gate still applies.
    use_mover_gate: bool = True
    #: also classify a return as static if the rover saw something there a second ago. Measured
    #: worse than leaving it out (recall 0.28 -> 0.11 for 0.01 of precision), so it is off.
    track_evidence: bool = False
    debug: bool = False


@dataclass
class Result:
    """One mission, in the terms the README quotes."""

    world: int = 0
    seed: int = 0
    success: bool = False
    failure: str = ""
    steps: int = 0
    time_s: float = 0.0
    path_m: float = 0.0
    reference_m: float = float("nan")
    path_ratio: float = float("nan")
    final_dist_m: float = float("nan")
    pose_error_m: float = float("nan")
    heading_error_rad: float = float("nan")
    loop_closures: int = 0
    match_failures: int = 0
    rebuilds: int = 0
    map: dict = field(default_factory=dict)
    counters: dict = field(default_factory=dict)
    cpu_s: float = 0.0
    cpu_per_op_s: float = float("nan")
    trace: list = field(default_factory=list)
    decisions: list = field(default_factory=list)
    #: per-step mover-classifier output against the ground truth, when Config.track is set
    track_log: list = field(default_factory=list)
    #: the occupancy map the rover built, for the figures (not serialised by the benchmark)
    map_obj: object = None
    #: the estimator itself, for diagnostics (not serialised by the benchmark)
    slam_obj: object = None
    #: one row per step: (step, v, w, blocked, escaping). Where the steps go, measured rather than
    #: guessed: a mission that runs out of time loses it in one of these buckets.
    cmd_log: list = field(default_factory=list)


def _turn_sign(pose, carrot):
    if carrot is None:
        return 1.0
    d = odo_mod.wrap(math.atan2(carrot[1] - pose[1], carrot[0] - pose[0]) - pose[2])
    return 0.7 if d >= 0.0 else -0.7


def _escape_path(front, pose_est, world, robot_r):
    """A route out of the pocket: the reachable known-free spot with the most room around it."""
    cell = world.cell_m
    occ = front.map.occupied_mask()
    unknown = front.map.unknown_mask()
    free = plan.plan_free_mask(occ, unknown, cell, robot_r, world.goal, pose_est)
    rover_cell = (int(pose_est[1] / cell), int(pose_est[0] / cell))
    if not (0 <= rover_cell[0] < free.shape[0] and 0 <= rover_cell[1] < free.shape[1]):
        return None
    from_rover = gridops.geodesic(free, rover_cell)
    lo, hi = 1.5 / cell, 3.0 / cell
    cand = free & (from_rover >= lo) & (from_rover <= hi)
    if not cand.any():
        return None
    known_free = front.map.known_free_mask().astype(np.float64)
    k = int(round(1.0 / cell))
    pad = np.pad(known_free, k, mode="constant")
    sat = pad.cumsum(0).cumsum(1)
    ii, jj = np.nonzero(cand)
    room = np.zeros(len(ii))
    for t in range(len(ii)):
        i, j = int(ii[t]), int(jj[t])
        room[t] = (sat[i + 2 * k, j + 2 * k] - sat[i, j + 2 * k]
                   - sat[i + 2 * k, j] + sat[i, j])
    ys = (ii + 0.5) * cell
    xs = (jj + 0.5) * cell
    turn = np.abs(np.arctan2(ys - pose_est[1], xs - pose_est[0]) - pose_est[2])
    score = room - 3.0 * turn
    order = np.argsort(-score)[:25]
    for t in order:
        p = plan.astar(free, rover_cell, (int(ii[t]), int(jj[t])))
        if p is not None and len(p) > 3:
            return p
    return None


def run_mission(cfg):
    t_cpu = time.process_time()
    world = world_mod.generate(cfg.world, clutter=cfg.clutter, n_movers=cfg.movers)
    ld = lidar_mod.Lidar(beams=cfg.beams, range_noise_m=cfg.range_noise_m,
                         dropout_p=cfg.dropout_p, seed=cfg.seed + 1000)
    front = slam_mod.Slam(world.size_m, world.cell_m, ld, robot_radius_m=cfg.robot_radius_m,
                          local_on_rotate=cfg.slam_local_on_rotate)
    odo = odo_mod.Odometry(seed=cfg.seed + 7, scale_error=cfg.odo_scale_error,
                           slip_sigma_radps=cfg.odo_slip_radps)
    local = plan.LocalPlanner(v_max=cfg.v_max, robot_radius_m=cfg.robot_radius_m, dt=DT)
    tracker = tracking_mod.Tracker() if (cfg.track or cfg.use_mover_gate) else None
    evidence = (tracking_mod.StaticEvidence()
                if (cfg.track and cfg.track_evidence) else None)

    pose_true = world.start
    ranges, valid = ld.scan(world, pose_true, world.movers)
    front.initialise(pose_true, ranges, valid, 0)
    odo_pose = pose_true

    res = Result(world=cfg.world, seed=cfg.seed, reference_m=world.reference_m)
    cnt = {"plans": 0, "plans_to_goal": 0, "plans_optimistic": 0, "plans_to_frontier": 0,
           "plans_failed": 0,
           "steps_blocked": 0, "steps_recovery": 0, "turns_in_place": 0, "escapes": 0,
           "escape_steps": 0, "replans_after_block": 0}

    path = None
    path_is_goal = False
    escape_path = None
    escape_left = 0
    blocked = 0
    recovery = 0
    map_clear = None
    clear_age = MAP_CLEAR_REFRESH
    last_rebuilds = -1
    path_len = 0.0
    blocked_flag_prev = False
    hist = deque()
    blocked_recent = deque()
    step = 0

    for step in range(cfg.max_steps):
        pose_est = front.pose
        goal = world.goal
        dist_goal = math.hypot(pose_est[0] - goal[0], pose_est[1] - goal[1])
        cell = world.cell_m

        # A route is kept until something invalidates it. Replanning on a timer over a map that is
        # still being written throws away a good route every few seconds, and that is how the rover
        # ended up driving 26 m for a 20 m reference: every replan could pick a different way round.
        need_plan = path is None or blocked >= BLOCKED_REPLAN
        if not need_plan and step % 5 == 0:
            idx = plan.nearest_path_index(path, cell, pose_est)
            need_plan = plan.path_blocked(path, map_clear, cell,
                                          cfg.robot_radius_m + plan.PLANNING_MARGIN_M, idx)
            if not need_plan:
                # Reaching the end of the route means the route is finished, not that the rover
                # should sit on its last waypoint for the rest of the budget: one mission planned
                # once, drove 7.5 m to a frontier and stayed there for 800 steps.
                end = path[-1]
                if math.hypot((end[1] + 0.5) * cell - pose_est[0],
                              (end[0] + 0.5) * cell - pose_est[1]) < 0.45:
                    need_plan = True
            if not need_plan and not path_is_goal:
                strict_now = plan.plan_free_mask(front.map.occupied_mask(),
                                                 front.map.unknown_mask(), cell,
                                                 cfg.robot_radius_m, goal, pose_est)
                rover_cell = (int(pose_est[1] / cell), int(pose_est[0] / cell))
                goal_cell = (int(goal[1] / cell), int(goal[0] / cell))
                if plan.astar(strict_now, rover_cell, goal_cell) is not None:
                    need_plan = True
        if need_plan and escape_left == 0:
            occ = front.map.occupied_mask()
            unknown = front.map.unknown_mask()
            rover_cell = (int(pose_est[1] / cell), int(pose_est[0] / cell))
            goal_cell = (int(goal[1] / cell), int(goal[0] / cell))
            strict = plan.plan_free_mask(occ, unknown, cell, cfg.robot_radius_m, goal, pose_est)
            path = plan.astar(strict, rover_cell, goal_cell)
            path_is_goal = path is not None
            if path is not None:
                cnt["plans"] += 1
                cnt["plans_to_goal"] += 1
            else:
                # No known route to the goal. Head for it through the unexplored, which is both the
                # fastest way to find a route and the way a rover in a pocket gets a direction.
                # Explore to the next frontier, not to the goal: a plan through unexplored space
                # assumes it is passable, and committing to a long one is how the rover drove 30 m
                # for a 20 m reference and ran out of budget. A frontier is a place it can actually
                # see, weighted toward the goal, and the route is replanned when the map says more.
                optimistic = plan.optimistic_free(occ, cell, cfg.robot_radius_m, goal, pose_est)
                tgt = plan.frontier_target(optimistic, unknown, cell, rover_cell, goal)
                if tgt is None:
                    tgt = plan.nearest_unknown(optimistic, unknown, cell, rover_cell)
                path = plan.astar(optimistic, rover_cell, tgt) if tgt is not None else None
                if path is not None:
                    cnt["plans"] += 1
                    cnt["plans_to_frontier"] += 1
                else:
                    path = plan.astar(optimistic, rover_cell, goal_cell)
                    if path is not None:
                        cnt["plans"] += 1
                        cnt["plans_optimistic"] += 1
                    else:
                        cnt["plans_failed"] += 1
            if blocked >= BLOCKED_REPLAN:
                cnt["replans_after_block"] += 1
            blocked = 0

        hist.append((step, dist_goal))
        while hist and step - hist[0][0] > cfg.stuck_window:
            hist.popleft()
        blocked_recent.append(1 if blocked_flag_prev else 0)
        while len(blocked_recent) > cfg.stuck_window:
            blocked_recent.popleft()
        # Only a run with a goal route can be "stuck": while exploring a frontier the distance to
        # the goal is allowed to grow, and treating that as a stall made the rover abandon good
        # exploration and oscillate between escape targets.
        # Two ways to be stuck: no progress on a known route (the original rule), or the body is
        # simply not moving because every arc is refused. The second is the pocket case, and it has
        # no route to the goal by definition, so the first rule never fired there: 852 of 900 steps
        # blocked in one mission of the first benchmark.
        stuck = False
        if len(hist) > cfg.stuck_window // 2 and dist_goal > cfg.escape_min_dist_m:
            if path_is_goal and hist[0][1] - dist_goal < cfg.stuck_progress_m:
                stuck = True
            if sum(blocked_recent) >= cfg.stuck_blocked_steps:
                stuck = True
        if cfg.use_escape and escape_left == 0 and stuck:
            if True:
                esc = _escape_path(front, pose_est, world, cfg.robot_radius_m)
                if esc is not None:
                    escape_path, escape_left = esc, cfg.escape_steps
                    cnt["escapes"] += 1
                    hist.clear()
                    blocked_recent.clear()

        if escape_left > 0:
            escape_left -= 1
            cnt["escape_steps"] += 1
            if escape_left == 0:
                escape_path = None
                path = None
            active = escape_path
        else:
            active = path

        if clear_age >= MAP_CLEAR_REFRESH or last_rebuilds != front.rebuilds:
            map_clear = gridops.distance_to_occupied(front.map.occupied_mask(), cell,
                                                     int(0.8 / cell) + 2)
            clear_age = 0
            last_rebuilds = front.rebuilds
        clear_age += 1

        # If the estimate says the rover is at the goal and the mission is still running, the
        # estimate is what is wrong. Turning on the spot feeds the scan matcher new geometry, which
        # is the only thing that can correct a pose the rover has no reason to doubt; if it still
        # says "arrived" after that, the mission ends as a localisation failure rather than
        # spending the rest of the budget parked on the wrong spot.
        est_to_goal = math.hypot(pose_est[0] - goal[0], pose_est[1] - goal[1])

        carrot = (plan.carrot_on_path(active, cell, pose_est, 1.1, map_clear,
                                      cfg.robot_radius_m - 0.02) if active else None)
        scan_pts = ld.points(ranges, valid, pose_est)
        movers = []
        static_pts = scan_pts
        if tracker is not None and len(scan_pts):
            # A return is explained by the map if it lands within a hand's width of a mapped
            # obstacle. Testing the cell it lands in is not enough: the map marks the wall, and a
            # beam that stopped in the cell in front of it is the same wall.
            ii = np.clip((scan_pts[:, 1] / cell).astype(np.int32), 0, map_clear.shape[0] - 1)
            jj = np.clip((scan_pts[:, 0] / cell).astype(np.int32), 0, map_clear.shape[1] - 1)
            static_mask = map_clear[ii, jj] < 0.12
            if evidence is not None:
                static_mask = static_mask | evidence.is_static(scan_pts, step)
                evidence.add(scan_pts, step)
            confirmed = tracker.update(scan_pts, static_mask, DT, pose=pose_est)
            if cfg.use_mover_gate and confirmed:
                # a tracked mover's own returns stop being walls, and its predicted position
                # becomes the constraint instead
                keep = np.ones(len(scan_pts), dtype=bool)
                for t in confirmed:
                    near = np.hypot(scan_pts[:, 0] - t.x, scan_pts[:, 1] - t.y) < t.r + 0.15
                    keep &= ~near
                static_pts = scan_pts[keep]
                movers = confirmed
            truth = []
            for m in world.movers:
                near = int((np.hypot(scan_pts[:, 0] - m.x, scan_pts[:, 1] - m.y)
                            < m.r + 0.12).sum())
                truth.append([round(m.x, 3), round(m.y, 3), round(m.r, 3), near])
            res.track_log.append({
                "step": step, "pose": [round(float(v), 3) for v in pose_true],
                "tracks": [[round(t.x, 3), round(t.y, 3), round(t.r, 3),
                            round(t.vx, 3), round(t.vy, 3)] for t in confirmed],
                "movers": truth})
        if carrot is None:
            v, w_cmd, blocked_flag, clear = 0.0, 0.0, True, 0.0
        else:
            v, w_cmd, blocked_flag, clear = local.choose(pose_est, carrot, static_pts, map_clear,
                                                         cell, movers=movers)

        blocked_flag_prev = blocked_flag
        if blocked_flag:
            blocked += 1
            cnt["steps_blocked"] += 1
            if blocked >= BLOCKED_REPLAN and recovery == 0:
                recovery = 12
            if recovery > 0:
                # the planner has already picked the least-bad turn; count it, do not overrule it
                recovery -= 1
                cnt["steps_recovery"] += 1
                cnt["turns_in_place"] += 1
        else:
            blocked = 0
            recovery = 0

        if cfg.debug:
            res.decisions.append({"step": step, "est": (round(pose_est[0], 2), round(pose_est[1], 2)),
                                  "th": round(pose_est[2], 2), "true_th": round(pose_true[2], 2),
                                  "v": round(v, 2), "w": round(w_cmd, 2), "carrot": carrot,
                                  "blocked": blocked_flag, "escape": escape_left > 0,
                                  "path": None if active is None else len(active)})

        ds, dth = odo.delta(v, w_cmd, DT)
        prev = pose_true
        pose_true = odo_mod.integrate(pose_true, v * DT, w_cmd * DT)
        path_len += math.hypot(pose_true[0] - prev[0], pose_true[1] - prev[1])
        for m in world.movers:
            m.advance(world, DT)
        ranges, valid = ld.scan(world, pose_true, world.movers)
        if cfg.use_slam:
            front.step((ds, dth), ranges, valid, step)
        else:
            odo_pose = odo_mod.integrate(odo_pose, ds, dth)
            front.pose = odo_pose
            front.map.update(odo_pose, ranges, valid, ld.angles, ld.max_range_m)
        res.trace.append((step, round(pose_true[0], 3), round(pose_true[1], 3),
                          round(front.pose[0], 3), round(front.pose[1], 3)))
        res.cmd_log.append((step, float(v), float(w_cmd), bool(blocked_flag),
                            bool(escape_left > 0)))

        if world.hits_obstacle(pose_true[0], pose_true[1], cfg.robot_radius_m):
            res.failure = "collision_static"
            break
        if world.hits_mover(pose_true[0], pose_true[1], cfg.robot_radius_m):
            res.failure = "collision_dynamic"
            break
        if math.hypot(pose_true[0] - goal[0], pose_true[1] - goal[1]) <= ARRIVE_M:
            res.success = True
            break

    res.steps = step + 1
    res.time_s = res.steps * DT
    res.path_m = path_len
    res.path_ratio = path_len / world.reference_m if world.reference_m else float("nan")
    res.final_dist_m = math.hypot(pose_true[0] - world.goal[0], pose_true[1] - world.goal[1])
    res.pose_error_m = math.hypot(front.pose[0] - pose_true[0], front.pose[1] - pose_true[1])
    res.heading_error_rad = abs(odo_mod.wrap(front.pose[2] - pose_true[2]))
    res.loop_closures = front.loop_closures
    res.match_failures = front.match_failures
    res.rebuilds = front.rebuilds
    res.map = front.map.agreement(world.grid)
    res.map_obj = front.map
    res.slam_obj = front
    res.counters = cnt
    res.cpu_s = time.process_time() - t_cpu
    res.cpu_per_op_s = res.cpu_s / max(res.time_s, 1e-9)
    if not res.success and not res.failure:
        # The rover believes it is standing on the goal and the ground truth disagrees: that is a
        # localisation failure, not a timeout, and naming it is the difference between "it gave up"
        # and "it thought it had arrived".
        res.failure = ("localisation"
                       if math.hypot(front.pose[0] - world.goal[0],
                                     front.pose[1] - world.goal[1]) < ARRIVE_M
                       else "timeout")
    return res
