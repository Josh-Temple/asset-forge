"""Phase 3 tests: data-driven materials (emissive, custom textures), distance fog, and reference-free QA."""

import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from forge.cli import main
from forge.geometry import Scene
from forge.materials import EMISSIVE, Material
from forge.qa import audit_scene
from forge.recipe import Recipe, read_json
from forge.render import ROOT, Camera, Renderer


class DataDrivenMaterialsAndFogTests(unittest.TestCase):
    def test_emissive_ignores_dark_light(self):
        pal = {
            "glow": Material((255, 220, 120), (220, 120, 40), EMISSIVE, 30, 0.0, False),
            "matte": Material((255, 220, 120), (80, 40, 20), 0, 31, 0.0, True),
        }
        s = Scene()
        s.box("glow_box", "glow", (30, 30, 30), (-25, 0, 0))
        s.box("matte_box", "matte", (30, 30, 30), (25, 0, 0))
        # Light shining from directly behind the boxes so front faces are unlit.
        r = Renderer(
            s,
            light=(0.0, 0.0, -1.0),
            palette=pal,
            shadow_center="auto",
            shadow_extent="auto",
        )
        frame = r.draw(Camera(160, 100, scale=1.4, center=(0, 0, 0)), ss=1, shadow=128)
        glow_px = frame.beauty[50, 45].astype(float)
        matte_px = frame.beauty[50, 115].astype(float)
        self.assertGreater(glow_px.mean(), matte_px.mean() + 60.0)

    def test_custom_texture_sampling(self):
        with TemporaryDirectory() as tmp:
            tex = Path(tmp) / "checker.png"
            arr = np.zeros((16, 16, 3), dtype=np.uint8)
            arr[:8, :8] = (255, 0, 0)
            arr[8:, 8:] = (0, 255, 0)
            arr[:8, 8:] = (0, 0, 255)
            arr[8:, :8] = (255, 255, 0)
            Image.fromarray(arr).save(tex)

            pal = {
                "textured": Material(
                    (200, 200, 200), (100, 100, 100), 0, 40, 0.0, True, texture=str(tex)
                )
            }
            s = Scene()
            s.box("tex_box", "textured", (60, 60, 10), (0, 0, 0))
            frame = Renderer(
                s, palette=pal, shadow_center="auto", shadow_extent="auto"
            ).draw(Camera(120, 120, scale=1.5, center=(0, 0, 0)), ss=1, shadow=128)
            # Ensure multiple distinct colors appear on the front face from the texture.
            face_px = frame.beauty[frame.mask]
            self.assertGreater(face_px.std(axis=0).mean(), 40.0)

    def test_distance_fog_blends_far_geometry(self):
        s = Scene()
        s.box("near", "black", (30, 30, 30), (-30, 0, 100))
        s.box("far", "black", (30, 30, 30), (30, 0, -250))
        fog = {"color": (220, 190, 160), "start": 180.0, "end": 420.0}
        r = Renderer(s, fog=fog, shadow_center="auto", shadow_extent="auto")
        cam = Camera(200, 120, scale=1.0, center=(0, 0, 0), fov=45.0, distance=260.0)
        frame = r.draw(cam, ss=1, shadow=128)
        # Left half contains the near box (distance ~145), right half the far box (~495).
        left_mask = frame.mask[:, :100]
        right_mask = frame.mask[:, 100:]
        self.assertTrue(left_mask.any() and right_mask.any())
        near_mean = float(frame.beauty[:, :100][left_mask].mean())
        far_mean = float(frame.beauty[:, 100:][right_mask].mean())
        # Far black box should be lifted substantially toward warm fog color.
        self.assertGreater(far_mean, near_mean + 80.0)


class GeometryQATests(unittest.TestCase):
    def test_clean_scene_and_floating_detection(self):
        s = Scene()
        s.box("floor", "geta", (80, 10, 80), (0, 5, 0))
        s.box("pillar", "vermilion", (12, 40, 12), (0, -20, 0))
        s.box("floater", "gold", (10, 10, 10), (0, -90, 0))
        report = audit_scene(s, floating_threshold=2.0, check_silhouette=True, size=120)
        self.assertTrue(report["passed"])
        self.assertEqual(report["parts"], 3)
        self.assertEqual(report["non_unit_normals"], 0)
        self.assertEqual(report["non_manifold_edges"], 0)
        self.assertTrue(any(f["part"] == "floater" for f in report["floating_parts"]))
        self.assertIn("front", report["silhouette"])
        self.assertGreater(report["silhouette"]["front"]["coverage"], 0.05)

    def test_phase3_demo_cli_render_and_qa(self):
        demo = ROOT / "config/phase3_demo.json"
        Recipe.parse(read_json(demo), base_dir=demo.parent)
        with TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "p3.png"
            out_qa = Path(tmp) / "qa.json"
            for cmd in (
                ["render", "--config", str(demo), "--out", str(out_png), "--size", "240x160", "--ss", "1", "--shadow", "128"],
                ["qa", "--config", str(demo), "--silhouette", "--out", str(out_qa)],
            ):
                stream, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(err):
                    code = main(cmd)
                self.assertEqual(code, 0, err.getvalue())
            qa_data = json.loads(out_qa.read_text(encoding="utf-8"))
            self.assertTrue(qa_data["passed"])
            self.assertIn("silhouette", qa_data)
