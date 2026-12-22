"""Phase 5 tests: point/spot local lights, alpha transparency, planar water reflections, and NPR post-processing."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from forge.geometry import Scene
from forge.materials import EMISSIVE, PALETTE, WATER, Material
from forge.post import apply_post, post_settings
from forge.render import Camera, Renderer

ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "forge", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


class Phase5LightingTransparencyWaterPostTests(unittest.TestCase):
    def test_point_and_spot_light_illumination(self):
        palette = {
            **PALETTE,
            "wall": Material((90, 90, 90), (45, 45, 45)),
        }
        scene = Scene()
        scene.box("wall", "wall", (200, 120, 10), (0, 460, 0))
        cam = Camera(160, 120, fov=40, distance=260, center=(0, 460, 0))

        base_img = Renderer(scene, palette=palette, light=(0.2, -0.8, 0.2), ink=0).draw(cam, ss=1, shadow=256).beauty

        point_lights = [
            {"type": "point", "pos": (0, 460, 45), "color": (255, 180, 60), "intensity": 1.4, "radius": 140}
        ]
        lit_img = Renderer(
            scene, palette=palette, light=(0.2, -0.8, 0.2), ink=0, lights=point_lights
        ).draw(cam, ss=1, shadow=256).beauty

        # Center pixel near the point light must be significantly warmer/brighter than unlit base.
        c_base = base_img[60, 80].astype(float)
        c_lit = lit_img[60, 80].astype(float)
        self.assertGreater(c_lit[0] - c_base[0], 45.0)
        self.assertGreater(c_lit[0] - c_lit[2], c_base[0] - c_base[2] + 20.0)

        # Spot light aimed at left side should brighten left more than right.
        spot_lights = [
            {
                "type": "spot",
                "pos": (-45, 460, 60),
                "dir": (0, 0, -1),
                "color": (120, 200, 255),
                "intensity": 1.5,
                "radius": 180,
                "inner_angle": 12,
                "outer_angle": 25,
            }
        ]
        spot_img = Renderer(
            scene, palette=palette, light=(0.2, -0.8, 0.2), ink=0, lights=spot_lights
        ).draw(cam, ss=1, shadow=256).beauty
        left_delta = float(spot_img[60, 48, 2]) - float(base_img[60, 48, 2])
        right_delta = float(spot_img[60, 118, 2]) - float(base_img[60, 118, 2])
        self.assertGreater(left_delta, 35.0)
        self.assertLess(right_delta, 8.0)

    def test_alpha_transparency_blends_over_opaque_and_respects_z(self):
        palette = {
            **PALETTE,
            "red_bg": Material((220, 30, 30), (140, 20, 20), line=0.0),
            "blue_glass": Material((30, 60, 230), (20, 40, 180), alpha=0.5, line=0.0, casts=False),
            "green_front": Material((30, 200, 40), (20, 140, 30), line=0.0),
        }
        scene = Scene()
        scene.box("bg", "red_bg", (120, 120, 8), (0, 460, -20))
        scene.box("glass", "blue_glass", (80, 80, 4), (0, 460, 10))
        scene.box("front", "green_front", (30, 30, 6), (25, 460, 30))
        cam = Camera(120, 120, fov=35, distance=260, center=(0, 460, 0))
        img = Renderer(scene, palette=palette, ink=0).draw(cam, ss=1, shadow=256).beauty

        # Center pixel (double-sided glass box over red_bg): both R (~25% transmission) and B are visibly blended.
        mid = img[60, 60]
        self.assertGreater(int(mid[0]), 40)
        self.assertGreater(int(mid[2]), 60)
        # Front opaque green box occludes the glass behind it.
        front_px = img[60, 74]
        self.assertGreater(int(front_px[1]), int(front_px[2]) + 40)

    def test_water_planar_reflection_samples_above_water_geometry(self):
        palette = {
            **PALETTE,
            "water": Material((40, 70, 100), (20, 40, 60), kind=WATER, alpha=0.9, line=0.0, casts=False),
            "beacon": Material((255, 60, 40), (220, 40, 30), kind=EMISSIVE, line=0.0, casts=False),
        }
        cam = Camera(160, 140, fov=40, distance=280, pitch=-18, center=(0, 495, 0))

        water_only = Scene()
        water_only.box("w", "water", (300, 2, 300), (0, 520, 0))
        img_plain = Renderer(water_only, palette=palette, ink=0).draw(cam, ss=1, shadow=256).beauty

        water_plus_beacon = Scene()
        water_plus_beacon.box("w", "water", (300, 2, 300), (0, 520, 0))
        water_plus_beacon.box("b", "beacon", (55, 70, 20), (0, 480, 0))
        img_refl = Renderer(water_plus_beacon, palette=palette, ink=0).draw(cam, ss=1, shadow=256).beauty

        # Lower region of the image (on water surface in front/below the beacon) must pick up red reflection.
        lower_plain_r = float(img_plain[100:125, 65:95, 0].mean())
        lower_refl_r = float(img_refl[100:125, 65:95, 0].mean())
        self.assertGreater(lower_refl_r - lower_plain_r, 15.0)

    def test_post_processing_bloom_vignette_and_determinism(self):
        palette = {
            **PALETTE,
            "dark": Material((25, 25, 30), (15, 15, 20), line=0.0),
            "glow": Material((255, 240, 180), (255, 210, 120), kind=EMISSIVE, line=0.0, casts=False),
        }
        scene = Scene()
        scene.box("bg", "dark", (220, 220, 8), (0, 460, -20))
        scene.ellipsoid("lamp", "glow", (0, 460, 10), (16, 16, 16), n=16, m=12)
        cam = Camera(128, 128, fov=40, distance=240, center=(0, 460, 0))
        raw_frame = Renderer(scene, palette=palette, ink=0).draw(cam, ss=1, shadow=256)

        cfg = post_settings(
            {
                "bloom": {"strength": 1.0, "threshold": 0.7, "radius": 6.0},
                "paper_grain": {"strength": 0.1},
                "vignette": {"strength": 0.4},
                "grade": {"exposure": 1.0, "contrast": 1.05, "saturation": 1.05},
            }
        )
        p1 = apply_post(raw_frame, cfg)
        p2 = apply_post(raw_frame, cfg)
        # Bit-for-bit deterministic.
        np.testing.assert_array_equal(p1.beauty, p2.beauty)
        # Bloom halo brightens dark pixels just outside the lamp radius.
        ring_raw = float(raw_frame.beauty[64, 78].mean())
        ring_bloom = float(p1.beauty[64, 78].mean())
        self.assertGreater(ring_bloom - ring_raw, 10.0)
        # Vignette darkens corners relative to raw.
        self.assertLess(float(p1.beauty[2, 2].mean()), float(raw_frame.beauty[2, 2].mean()))

    def test_phase5_demo_cli_render_and_qa(self):
        demo = ROOT / "config/phase5_demo.json"
        qa_proc = _run_cli("qa", "--config", str(demo))
        self.assertEqual(qa_proc.returncode, 0, qa_proc.stderr)
        qa_res = json.loads(qa_proc.stdout)
        self.assertTrue(qa_res["passed"], qa_res)


if __name__ == "__main__":
    unittest.main()
