"""Phase 2 tests: CAD operators, Loop subdivision, SDF Surface Nets, rigging (LBS/DQS), morphs, and skinned glTF."""

import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from forge.check import verify
from forge.cli import main
from forge.dsl import build_scene_with_rig
from forge.export import export
from forge.geometry import Scene
from forge.ops import array, extrude, lathe, mirror, subdivide
from forge.recipe import Recipe, read_json
from forge.render import ROOT, Camera, Renderer
from forge.rig import Bone, MorphTarget, Skeleton, apply_morphs, bind_auto, bind_parts, skin_scene
from forge.sdf import build_sdf, compile_sdf


class ModelingOperatorsTests(unittest.TestCase):
    def test_extrude_concave_with_bevel(self):
        # Concave L-shaped 2D polygon
        profile = [[0, 0], [30, 0], [30, 10], [10, 10], [10, 30], [0, 30]]
        s = Scene()
        parts = extrude(s, "bracket", "gold", profile, depth=12.0, bevel=2.0, bevel_steps=2)
        self.assertEqual(len(parts), 3)  # side + back cap + front cap
        for p in parts:
            self.assertTrue(np.isfinite(p.vertices).all())
            np.testing.assert_allclose(np.linalg.norm(p.vertices[:, 3:6], axis=1), 1.0, atol=1e-5)
        frame = Renderer(s, shadow_center="auto", shadow_extent="auto").draw(
            Camera(160, 160, scale=3.0, center=(15, 15, 0), yaw=25, pitch=-15, fov=40), ss=1, shadow=128
        )
        self.assertGreater(int(frame.mask.sum()), 1000)

    def test_lathe_vessel(self):
        s = Scene()
        profile = [[12, 40], [18, 25], [8, 8], [10, 0]]
        surf = lathe(s, "tokkuri", "vermilion", profile, segments=24, sub=3)
        self.assertGreater(len(surf.faces), 400)
        lo, hi = s.bounds()
        self.assertAlmostEqual(lo[1], 0.0, delta=0.5)
        self.assertAlmostEqual(hi[1], 40.0, delta=0.5)

    def test_loop_subdivision_welds_box(self):
        s = Scene()
        box = s.box("cube", "gold", (20, 20, 20), (0, 0, 0))
        orig_faces = len(box.faces)
        self.assertEqual(orig_faces, 12)
        subdivide(s, levels=2)
        # 12 * 4^2 = 192 faces
        self.assertEqual(len(s.parts[0].faces), 192)
        # Welded Loop subdivision shrinks cube corners toward a smooth sphere-like hull
        radii = np.linalg.norm(s.parts[0].vertices[:, :3], axis=1)
        self.assertLess(radii.max(), 13.0)
        self.assertGreater(radii.min(), 5.0)
        np.testing.assert_allclose(np.linalg.norm(s.parts[0].vertices[:, 3:6], axis=1), 1.0, atol=1e-5)

    def test_mirror_and_array(self):
        s = Scene()
        s.box("post", "geta", (6, 20, 6), (20, 0, 0))
        mirrored = mirror(s, axis="x", pivot=0.0)
        self.assertEqual(len(mirrored), 1)
        self.assertAlmostEqual(float(mirrored[0].vertices[:, 0].mean()), -20.0, delta=1e-4)

        s2 = Scene()
        s2.box("petal", "gold", (4, 4, 12), (0, 0, 15))
        added = array(s2, count=6, offset=(0, 0, 0), rotate_step=(0, 60, 0))
        self.assertEqual(len(added), 5)
        self.assertEqual(len(s2.parts), 6)


class SDFTests(unittest.TestCase):
    def test_smooth_union_and_subtract(self):
        tree = {
            "op": "subtract",
            "k": 1.5,
            "children": [
                {
                    "op": "union",
                    "k": 5.0,
                    "children": [
                        {"op": "sphere", "center": [0, 12, 0], "radius": 16},
                        {"op": "sphere", "center": [0, -10, 0], "radius": 12},
                    ],
                },
                {"op": "cylinder", "center": [0, 2, 0], "radius": 6, "height": 50},
            ],
        }
        s = Scene()
        surf = build_sdf(s, "carved", "gold", tree, resolution=28, smooth_iters=1)
        self.assertGreater(len(surf.vertices), 200)
        self.assertGreater(len(surf.faces), 300)
        self.assertTrue(np.isfinite(surf.vertices).all())
        np.testing.assert_allclose(np.linalg.norm(surf.vertices[:, 3:6], axis=1), 1.0, atol=1e-5)
        # Vertices should lie close to the SDF zero isosurface.
        fn = compile_sdf(tree)
        residual = np.abs(fn(surf.vertices[:, :3].astype(np.float64)))
        self.assertLess(float(np.median(residual)), 0.8)


class RiggingAndMorphTests(unittest.TestCase):
    def _arm_scene_and_rig(self):
        s = Scene()
        s.cylinder("limb", "bamboo", radius=6.0, height=80.0, center=(0, 40, 0), n=16)
        skel = Skeleton(
            [
                Bone("root", None, (0, 0, 0)),
                Bone("mid", "root", (0, 40, 0)),
                Bone("tip", "mid", (0, 80, 0)),
            ]
        )
        return s, skel

    def test_lbs_and_dqs_twist_volume_preservation(self):
        s, skel = self._arm_scene_and_rig()
        binding = bind_auto(s, skel, falloff=2.5)
        # Weights sum to 1 for every vertex.
        for w in binding.weights:
            np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-5)

        lbs = skin_scene(s, skel, binding, rotations={"mid": (0, 150, 0)}, method="lbs")
        dqs = skin_scene(s, skel, binding, rotations={"mid": (0, 150, 0)}, method="dqs")

        # Near the twist joint (y ~ 40), DQS avoids the candy-wrapper radius collapse of LBS.
        p_lbs = lbs.parts[0].vertices[:, :3]
        p_dqs = dqs.parts[0].vertices[:, :3]
        mid_mask = np.abs(s.parts[0].vertices[:, 1] - 40.0) < 12.0
        r_lbs = np.hypot(p_lbs[mid_mask, 0], p_lbs[mid_mask, 2]).mean()
        r_dqs = np.hypot(p_dqs[mid_mask, 0], p_dqs[mid_mask, 2]).mean()
        self.assertGreater(r_dqs, r_lbs)
        self.assertAlmostEqual(float(r_dqs), 6.0, delta=0.5)

    def test_part_binding_and_morph_targets(self):
        s, skel = self._arm_scene_and_rig()
        binding = bind_parts(s, skel, {"limb": "mid"}, default_bone="root")
        posed = skin_scene(s, skel, binding, rotations={"mid": (0, 0, 90)}, method="lbs")
        # Tip at y=80 should swing ~40 units along -X or +X after 90° Z rotation around (0,40,0)
        self.assertGreater(float(np.abs(posed.parts[0].vertices[:, 0]).max()), 35.0)

        # Morph target stretches the limb along +X
        delta = np.zeros((len(s.parts[0].vertices), 3), dtype=np.float32)
        delta[:, 0] = 10.0
        morph = MorphTarget("shift_x", {"limb": delta})
        morphed = apply_morphs(s, [morph], {"shift_x": 0.5})
        np.testing.assert_allclose(
            morphed.parts[0].vertices[:, 0], s.parts[0].vertices[:, 0] + 5.0, atol=1e-5
        )

    def test_skinned_gltf_export_and_verify(self):
        s, skel = self._arm_scene_and_rig()
        binding = bind_auto(s, skel)
        with TemporaryDirectory() as tmp:
            res = export(s, tmp, name="rigged_arm", fmt="gltf", skeleton=skel, binding=binding)
            self.assertTrue(res["skinned"])
            gltf_path = Path(res["paths"][0])
            doc = json.loads(gltf_path.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["skins"]), 1)
            self.assertEqual(len(doc["skins"][0]["joints"]), 3)
            self.assertIn("JOINTS_0", doc["meshes"][0]["primitives"][0]["attributes"])
            self.assertIn("WEIGHTS_0", doc["meshes"][0]["primitives"][0]["attributes"])
            # Must pass Forge's strict glTF verifier!
            report = verify([gltf_path])
            self.assertEqual(report["gltf"]["vertices"], res["vertices"])


class Phase2DemoAndCLITests(unittest.TestCase):
    def test_phase2_demo_render_and_skinned_export(self):
        demo = ROOT / "config/phase2_demo.json"
        recipe = Recipe.parse(read_json(demo), base_dir=demo.parent)
        scene, skel, binding = build_scene_with_rig(
            recipe.scene_spec, palette=recipe.palette, base_dir=recipe.base_dir
        )
        self.assertIsNotNone(skel)
        self.assertIsNotNone(binding)
        self.assertGreater(len(scene.parts), 6)

        with TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "p2.png"
            out_dir = Path(tmp) / "model"
            for cmd in (
                ["render", "--config", str(demo), "--out", str(out_png), "--size", "240x160", "--ss", "1", "--shadow", "128"],
                ["export", "--config", str(demo), "--out", str(out_dir), "--name", "p2", "--format", "gltf", "--check"],
            ):
                stream, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(err):
                    code = main(cmd)
                self.assertEqual(code, 0, err.getvalue())
            with Image.open(out_png) as im:
                self.assertEqual(im.size, (240, 160))
