"""Surface construction, pose deformation and the renderer interface."""

import unittest

import numpy as np

from forge.geometry import Scene, rotate, sample
from forge.model import woman
from forge.pose import twist_spine
from forge.recipe import Recipe
from forge.render import Camera, Renderer


def basic_scene():
    s = Scene()
    s.ellipsoid("stone", "gold", (0, 272, 0), (35, 62, 48))
    s.path("twig", "bamboo", [(-11, 210, 18, 2), (19, 245, 22, 5), (24, 277, 54, 2.5)], n=10)
    return s


class Surfaces(unittest.TestCase):
    def test_closed_interpolant(self):
        knots = np.array([[1.0, 2], [3, 4], [-2, 8], [6, 5]])
        np.testing.assert_allclose(sample(knots, 5, closed=True)[::5], knots)
        np.testing.assert_allclose(sample(knots, 8)[::8], knots)

    def test_wrapped_patch(self):
        s = Scene()
        surf = s.ellipsoid("ball", "gold", (0, 0, 0), (10, 10, 10), n=16, m=10)
        self.assertEqual(surf.faces.shape, (320, 3))
        self.assertTrue(any(0 in f and 15 in f for f in surf.faces))
        p = surf.vertices
        np.testing.assert_allclose(np.linalg.norm(p[:, 3:6], axis=1), 1.0, atol=1.0e-6)
        self.assertGreater((p[:, :3] * p[:, 3:6]).sum(axis=1).min(), 9.9)

    def test_deform_follows_differential(self):
        s = basic_scene()
        p = s.parts[0]
        before = p.vertices.copy()
        twist_spine(s, 25.0, 215.0, 310.0)
        for mask, degree in [(before[:, 1] <= 215, 25), (before[:, 1] >= 310, 0)]:
            expected = before[mask, :3] @ rotate("y", degree).T
            np.testing.assert_allclose(p.vertices[mask, :3], expected, atol=1.0e-5)
        np.testing.assert_allclose(np.linalg.norm(p.tangent, axis=1), 1.0, atol=1.0e-6)
        n = p.vertices[:, 3:6]
        np.testing.assert_allclose((p.tangent * n).sum(axis=1)[24:-24], 0.0, atol=1.0e-6)

    def test_face_and_grip(self):
        figure = woman(nod=30, turn=74, grip=True, blink=1.0, twist=-19, gaze=(1.0, 1.0))
        names = [p.name for p in figure.parts]
        self.assertNotIn("sclera", names)
        self.assertNotIn("iris", names)
        self.assertIn("lower eyelid", names)
        self.assertEqual(names.count("curled finger"), 4)
        self.assertEqual(names.count("split bamboo"), 32)
        self.assertEqual(names.count("ha"), 4)
        self.assertEqual(names.count("tama"), 2)
        base = next(p for p in figure.parts if p.name == "finial")
        self.assertAlmostEqual(float(base.vertices[:, 1].max()), 536.0, delta=0.1)
        self.assertTrue(all(np.isfinite(p.vertices).all() for p in figure.parts))

    def test_look_extremes(self):
        recipe = Recipe.parse(
            {
                "pose": {"turn": -85, "nod": -12, "gaze": [-1, -1], "blink": 0.76},
                "shape": {"pins": False},
            }
        )
        figure = recipe.scene()
        self.assertNotIn("tama", {p.name for p in figure.parts})
        self.assertTrue(all(np.isfinite(p.vertices).all() for p in figure.parts))


class Rasterizer(unittest.TestCase):
    def test_orbit_and_shadow_cache(self):
        r = Renderer(basic_scene())
        cam = Camera(160, 160)
        a = r.draw(cam, 2, 256)
        self.assertEqual(a.beauty.shape, (160, 160, 3))
        self.assertLess(a.alpha[0, 0], 1)
        self.assertEqual(a.alpha[80, 80], 255)
        self.assertGreater(a.normal[80, 80, 2], 250)
        self.assertTrue((a.ink < 150).any())
        cache = r._shadows
        b = r.draw(Camera(160, 160, yaw=63.0), 2, 256)
        self.assertIs(r._shadows, cache)
        self.assertFalse(np.array_equal(a.beauty, b.beauty))
        c = r.draw(cam, 2, 256)
        for key in vars(a):
            np.testing.assert_array_equal(getattr(a, key), getattr(c, key))
        r.draw(cam, 1, 192)
        self.assertIsNot(r._shadows, cache)

    def test_camera_limits(self):
        r = Renderer(basic_scene())
        for c, ss, shadow in [
            (Camera(12, 0), 1, 32),
            (Camera(8000, 8000), 1, 64),
            (Camera(), 0, 64),
            (Camera(), 1, 8193),
            (Camera(scale=0), 1, 32),
            (Camera(center=(2, 3)), 1, 32),
            (Camera(yaw=float("nan")), 1, 32),
        ]:
            with self.subTest(c=c, ss=ss, shadow=shadow), self.assertRaises(ValueError):
                r.draw(c, ss, shadow)

    def test_invalid_topology(self):
        scene = basic_scene()
        scene.parts[0].faces = scene.parts[0].faces.copy()
        # An out-of-range index local to one surface must not point into the next.
        scene.parts[0].faces[0, 0] = len(scene.parts[0].vertices)
        with self.assertRaisesRegex(ValueError, "indices"):
            Renderer(scene)
