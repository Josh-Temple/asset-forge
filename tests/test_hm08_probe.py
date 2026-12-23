import unittest

import numpy as np

from tools.hm08_probe import front_hit, measure


class ProbeTests(unittest.TestCase):
    def test_frontmost_triangle_and_uv(self):
        vertices = np.zeros((6, 9))
        vertices[:, :2] = [[0, 0], [1, 0], [0, 1]] * 2
        vertices[3:, 2] = [1, 2, 3]
        vertices[3:, 6:8] = vertices[3:, :2]
        faces = np.array([[0, 1, 2], [3, 5, 4], [0, 3, 4]])
        hit = front_hit(vertices, faces, [0.25, 0.5])
        self.assertEqual(hit["indices"], [3, 5, 4])
        np.testing.assert_allclose(hit["weights"], [0.25, 0.5, 0.25])
        np.testing.assert_allclose(hit["xyz_mm"], [0.25, 0.5, 2.25])
        np.testing.assert_allclose(hit["uv"], [0.25, 0.5])
        self.assertIsNone(front_hit(vertices, faces, [1, 1]))

    def test_bundled_mesh_at_documented_height(self):
        report = measure(1700, [[0, 164]])
        np.testing.assert_allclose(
            report["joint_centers_mm"]["l-eye"], [31.4051, 123.1867, 127.0849], atol=0.001
        )
        hit = report["samples"][0]["hit"]
        self.assertAlmostEqual(hit["xyz_mm"][2], 170.35, places=2)
        np.testing.assert_allclose(hit["uv"], [0.87445, 0.48317], atol=0.00001)

    def test_invalid_height(self):
        for height in [0, -1, float("nan")]:
            with self.assertRaises(ValueError):
                measure(height, [])
