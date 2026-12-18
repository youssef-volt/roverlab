"""Tests for the parts that the benchmark numbers rest on."""
import math
import unittest

import numpy as np

from roverlab import control, gridops, lidar as lidar_mod, mapping, odometry as odo_mod, plan
from roverlab import slam, tracking, world as world_mod


class TestWorld(unittest.TestCase):
    def test_same_seed_same_world(self):
        a = world_mod.generate(4)
        b = world_mod.generate(4)
        self.assertTrue(np.array_equal(a.grid, b.grid))
        self.assertEqual(a.start, b.start)
        self.assertEqual(a.goal, b.goal)

    def test_start_and_goal_have_room_and_a_route(self):
        for seed in (1, 5, 9):
            w = world_mod.generate(seed)
            r = world_mod.ROVER_RADIUS_M
            self.assertGreater(w.clearance(w.start[0], w.start[1]), r + 0.2)
            self.assertGreater(w.clearance(w.goal[0], w.goal[1]), r + 0.2)
            self.assertGreater(w.reference_m, 3.0)

    def test_movers_do_not_start_on_the_rover(self):
        for seed in (2, 7):
            w = world_mod.generate(seed)
            for m in w.movers:
                self.assertGreater(math.hypot(m.x - w.start[0], m.y - w.start[1]), 2.0)


class TestGridOps(unittest.TestCase):
    def test_distance_transform_is_metric(self):
        occ = np.zeros((41, 41), dtype=bool)
        occ[20, 20] = True
        d = gridops.distance_to_occupied(occ, 0.05)
        self.assertAlmostEqual(d[20, 20], 0.0)
        self.assertAlmostEqual(d[20, 30], 0.5, places=6)
        self.assertAlmostEqual(d[30, 30], math.hypot(0.5, 0.5), places=3)

    def test_inflation_keeps_the_body_clear(self):
        occ = np.zeros((60, 60), dtype=bool)
        occ[30, 30] = True
        free = gridops.inflate_free(occ, 0.3, 0.05)
        self.assertFalse(free[30, 30])
        self.assertFalse(free[30, 34])
        self.assertTrue(free[30, 40])


class TestLidar(unittest.TestCase):
    def test_range_to_a_wall_is_the_distance_to_it(self):
        w = world_mod.generate(1)
        ld = lidar_mod.Lidar(beams=4, range_noise_m=0.0, dropout_p=0.0)
        # a bare room, so the analytic answer is the distance to the perimeter wall
        w.grid[:] = False
        w.grid[:, 0] = w.grid[:, -1] = w.grid[0, :] = w.grid[-1, :] = True
        r, valid = ld.scan(w, (5.0, 5.0, 0.0))
        self.assertTrue(valid.all())
        self.assertAlmostEqual(float(r[0]), 5.0, delta=0.06)


class TestOdometry(unittest.TestCase):
    def test_arc_integration_matches_a_circle(self):
        pose = odo_mod.integrate((0.0, 0.0, 0.0), 0.5 * math.pi, 0.5 * math.pi)
        self.assertAlmostEqual(pose[0], 1.0, places=6)
        self.assertAlmostEqual(pose[1], 1.0, places=6)
        self.assertAlmostEqual(pose[2], 0.5 * math.pi, places=6)


class TestSlam(unittest.TestCase):
    def test_icp_recovers_a_known_transform(self):
        rng = np.random.default_rng(0)
        src = rng.uniform(-1.0, 1.0, (300, 2))
        # an offset inside the correspondence gate, which is the range a local refinement works in
        truth = (0.05, -0.03, 0.06)
        pose, rms, frac = slam.icp(src, slam.transform(src, truth), (0.0, 0.0, 0.0))
        for got, want in zip(pose, truth):
            self.assertAlmostEqual(got, want, places=3)
        self.assertLess(rms, 1e-3)
        self.assertEqual(frac, 1.0)

    def test_icp_is_a_local_refinement_not_a_search(self):
        """Started a long way off, a matcher that jumps to the right answer is a matcher that will
        jump to the wrong one when the room has repeated structure."""
        rng = np.random.default_rng(1)
        src = rng.uniform(-1.0, 1.0, (300, 2))
        truth = (0.0, 0.0, 0.0)
        dst = slam.transform(src, truth)
        pose, rms, frac = slam.icp(src, dst, (0.6, 0.0, 0.0))
        self.assertGreater(math.hypot(pose[0], pose[1]), 0.15)

    def test_pose_graph_closes_a_loop(self):
        poses = [(3.0 * math.cos(k * math.pi / 2), 3.0 * math.sin(k * math.pi / 2), k * math.pi / 2)
                 for k in range(4)]
        noisy = [poses[0]] + [(p[0] + 0.05 * k, p[1] - 0.03 * k, p[2] + 0.02 * k)
                              for k, p in enumerate(poses[1:], 1)]
        edges = [(k, k + 1, slam.relative(poses[k], poses[k + 1]), 1.0) for k in range(3)]
        edges.append((3, 0, slam.relative(noisy[3], noisy[0]), 1.0))
        before = math.hypot(noisy[3][0] - noisy[0][0], noisy[3][1] - noisy[0][1])
        out = slam.optimise(noisy, edges)
        closed = slam.compose(out[3], slam.relative(out[3], out[0]))
        after = math.hypot(closed[0] - out[0][0], closed[1] - out[0][1])
        self.assertLess(after, before / 10.0)


class TestPlan(unittest.TestCase):
    def test_astar_is_shortest_on_open_ground(self):
        free = np.ones((40, 40), dtype=bool)
        path = plan.astar(free, (2, 2), (30, 30))
        self.assertEqual(len(path), 29)
        self.assertEqual(path[0], (2, 2))
        self.assertEqual(path[-1], (30, 30))

    def test_astar_goes_round_a_wall(self):
        free = np.ones((40, 40), dtype=bool)
        free[20, :30] = False
        path = plan.astar(free, (10, 10), (10, 30))
        self.assertIsNotNone(path)
        self.assertTrue(all(free[c] for c in path))

    def test_optimistic_planning_treats_unknown_as_passable(self):
        occ = np.zeros((20, 20), dtype=bool)
        free = plan.optimistic_free(occ, 0.05, 0.22, (1.0, 1.0), (1.0, 1.0))
        self.assertTrue(free[10, 10])

    def test_veto_refuses_an_arc_into_a_wall(self):
        local = plan.LocalPlanner()
        occ = np.zeros((60, 60), dtype=bool)
        occ[:, 30] = True
        map_clear = gridops.distance_to_occupied(occ, 0.05, 20)
        pose = (1.0, 1.5, 0.0)  # facing the wall at x = 1.5
        ok, _ = local.arc_ok(pose, 0.8, 0.0, np.zeros((0, 2)), map_clear, 0.05)
        self.assertFalse(ok)


class TestMapping(unittest.TestCase):
    def test_a_wall_is_marked_where_it_is(self):
        w = world_mod.generate(1)
        w.grid[:] = False
        w.grid[:, 0] = w.grid[:, -1] = w.grid[0, :] = w.grid[-1, :] = True
        ld = lidar_mod.Lidar(beams=180, range_noise_m=0.0, dropout_p=0.0)
        m = mapping.OccupancyMap(w.size_m, w.cell_m)
        r, valid = ld.scan(w, (5.0, 5.0, 0.0))
        for _ in range(3):
            m.update((5.0, 5.0, 0.0), r, valid, ld.angles)
        # the beam that went straight at the wall at x = 0.1 stops in a cell on that wall
        band = m.occupied_mask()[:, :8]
        self.assertTrue(band.any())
        self.assertLess(abs(np.nonzero(band)[1].min() * w.cell_m - 0.1), 0.11)
        self.assertGreater(m.agreement(w.grid)["occupied_recall"], 0.5)


class TestTracking(unittest.TestCase):
    def _arc(self, cx, cy, r, n=8, span=0.24):
        a = np.linspace(-span / 2, span / 2, n)
        return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)

    def test_a_wall_is_not_a_mover_and_a_walking_disc_is(self):
        """The lesson from the failed gate: velocity alone confirms every wall in the room."""
        tracker = tracking.Tracker()
        pose = (0.0, 0.0, 0.0)
        # the wall is well away from the disc: a mover passing in front of a wall merges with it,
        # which is a known limitation of this classifier, not what this test is about
        wall = np.stack([np.full(24, 6.0), np.linspace(-1.2, 1.2, 24)], axis=1)
        confirmed = []
        for k in range(10):
            jitter = wall + np.random.default_rng(k).normal(0.0, 0.01, wall.shape)
            mover = self._arc(2.5 + 0.06 * k, 0.4, 0.3)
            pts = np.vstack([jitter, mover])
            confirmed = tracker.update(pts, np.zeros(len(pts), dtype=bool), 0.1, pose=pose)
        self.assertTrue(any(abs(t.x - (2.5 + 0.06 * 9)) < 0.25 and abs(t.y - 0.4) < 0.25
                            for t in confirmed), "the walking disc was not confirmed")
        self.assertFalse(any(abs(t.x - 6.0) < 0.2 for t in confirmed),
                         "the wall was confirmed as a mover")

    def test_nothing_is_confirmed_from_a_single_scan(self):
        tracker = tracking.Tracker()
        pts = self._arc(2.5, 0.4, 0.3)
        confirmed = tracker.update(pts, np.zeros(len(pts), dtype=bool), 0.1, pose=(0.0, 0.0, 0.0))
        self.assertEqual(confirmed, [])


class TestMission(unittest.TestCase):
    def test_a_mission_that_should_arrive_does(self):
        res = control.run_mission(control.Config(world=8, seed=0, max_steps=300))
        self.assertTrue(res.success, res.failure)
        self.assertLess(res.final_dist_m, control.ARRIVE_M)
        self.assertEqual(res.map["occupied_iou"] > 0.5, True)

    def test_same_config_same_mission(self):
        a = control.run_mission(control.Config(world=2, seed=0, max_steps=120))
        b = control.run_mission(control.Config(world=2, seed=0, max_steps=120))
        self.assertEqual(a.steps, b.steps)
        self.assertEqual(a.path_m, b.path_m)


if __name__ == "__main__":
    unittest.main()
