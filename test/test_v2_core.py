"""Run without ROS: python3 -m unittest discover -s test -p test_v2_core.py."""
import math
import unittest
import numpy as np

from farm_bot_v2.perception import model_size, score_scene
from farm_bot_v2.control import scan_clearance, decide


class VisionTest(unittest.TestCase):
    def scene(self, corridor):
        rgb = np.full((120, 180, 3), [45, 130, 45], dtype=np.uint8)
        inverse = np.full((120, 180), 8., dtype=np.float32)
        start = corridor * 60
        rgb[:, start:start+60] = [125, 94, 64]
        inverse[:, start:start+60] = 1.
        return rgb, inverse

    def test_patch_dimensions(self):
        self.assertEqual(model_size(240, 320, 280), (210, 280))

    def test_each_corridor_wins(self):
        for corridor in range(3):
            rgb, depth = self.scene(corridor)
            scores, soil, norm = score_scene(rgb, depth)
            self.assertEqual(np.argmax(scores), corridor)
            self.assertGreater(scores[corridor], .8)
            self.assertEqual(soil[corridor], 1.)
            self.assertEqual(norm.shape, depth.shape)

    def test_flat_and_invalid_depth(self):
        rgb, depth = self.scene(1)
        with self.assertRaises(ValueError):
            score_scene(rgb, np.ones_like(depth))
        depth[0, 0] = np.nan
        with self.assertRaises(ValueError):
            score_scene(rgb, depth)

    def test_no_soil_not_forward(self):
        rgb, depth = self.scene(1)
        rgb[:] = [45, 130, 45]
        scores, _, _ = score_scene(rgb, depth)
        self.assertLess(max(scores), .46)


class ControlTest(unittest.TestCase):
    def scan(self, hits=(), samples=360):
        r = np.full(samples, np.inf)
        for degree, distance in hits:
            r[int((degree + 180) * samples / 360) % samples] = distance
        return scan_clearance(r, -math.pi, 2 * math.pi / samples, .2, 10.)

    def test_camera_centre_go(self):
        d = decide((.2, .8, .2), self.scan())
        self.assertGreater(d.linear, 0.)
        self.assertEqual(d.angular, 0.)

    def test_camera_direction(self):
        c = self.scan()
        self.assertGreater(decide((.8, .2, .3), c).angular, 0.)
        self.assertLess(decide((.3, .2, .8), c).angular, 0.)

    def test_lidar_veto_forward(self):
        d = decide((.2, .8, .4), self.scan([(0, .65)]))
        self.assertEqual(d.linear, 0.)
        self.assertEqual(d.reason, 'lidar_blocks_forward')

    def test_close_obstacle_blocks_turn(self):
        d = decide((.2, .8, .1), self.scan([(0, .25)]))
        self.assertEqual((d.linear, d.angular), (0., 0.))
        self.assertEqual(d.reason, 'lidar_veto_pivot')

    def test_rear_obstacle_blocks_turn(self):
        d = decide((.9, .1, .2), self.scan([(180, .6)]))
        self.assertEqual((d.linear, d.angular), (0., 0.))

    def test_invalid_inputs_stop(self):
        for c in (self.scan([(0, np.nan)]), self.scan([(0, -np.inf)]),
                  self.scan([(0, .1)]), self.scan(samples=72)):
            self.assertFalse(c.valid)
            self.assertEqual(decide((.2, .8, .2), c).linear, 0.)
        self.assertEqual(decide((-1., -1., -1.), self.scan()).reason, 'invalid_vision')
        self.assertEqual(decide((), self.scan()).linear, 0.)

    def test_no_hit_range_and_noise(self):
        c = self.scan([(0, 10.0), (20, 10.02)])
        self.assertTrue(c.valid)
        self.assertEqual(c.front, 10.)

    def test_slow_near_stop_threshold(self):
        d = decide((.2, .8, .2), self.scan([(0, .8)]))
        self.assertGreater(d.linear, 0.)
        self.assertLess(d.linear, .22)


if __name__ == '__main__':
    unittest.main()
