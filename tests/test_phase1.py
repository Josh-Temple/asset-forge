"""Phase 1 tests: perspective camera, OBJ/glTF/GLB import, and declarative Scene DSL."""

import contextlib
import io
import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from forge.cli import main
from forge.dsl import GENERATORS, build_scene, register
from forge.export import export
from forge.geometry import Scene, euler
from forge.io import import_gltf, import_mesh, import_obj
from forge.recipe import Recipe, read_json
from forge.render import ROOT, Camera, Renderer


def _make_glb(path: Path):
    """Write a minimal valid GLB containing a single Y-up unit triangle."""
    pos = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.1, 0.2, 0.0]], dtype="<f4").tobytes()
    idx = np.array([0, 1, 2], dtype="<u2").tobytes()
    bin_body = pos + idx
    bin_pad = (-len(bin_body)) % 4
    bin_chunk = bin_body + b"\x00" * bin_pad

    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "tri", "mesh": 0, "translation": [0.0, 0.5, 0.0]}],
        "meshes": [
            {
                "name": "tri_mesh",
                "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}],
            }
        ],
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
            {"buffer": 0, "byteOffset": len(pos), "byteLength": len(idx)},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0.0, 0.0, 0.0],
                "max": [0.2, 0.2, 0.0],
            },
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
    }
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_chunk = json_bytes + b" " * json_pad

    total = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    header = struct.pack("<4sII", b"glTF", 2, total)
    chunks = (
        struct.pack("<II", len(json_chunk), 0x4E4F534A)
        + json_chunk
        + struct.pack("<II", len(bin_chunk), 0x004E4942)
        + bin_chunk
    )
    path.write_bytes(header + chunks)


class PerspectiveCameraTests(unittest.TestCase):
    def test_foreshortening_vs_ortho(self):
        # Two identical spheres: one closer (+Z), one farther (-Z), offset in X.
        s = Scene()
        s.ellipsoid("near_ball", "vermilion", (-55, 0, 90), (24, 24, 24), n=24, m=14)
        s.ellipsoid("far_ball", "gold", (55, 0, -90), (24, 24, 24), n=24, m=14)
        r = Renderer(s, shadow_center="auto", shadow_extent="auto")

        ortho = r.draw(Camera(240, 160, scale=0.8, center=(0, 0, 0), fov=0.0), ss=1, shadow=128)
        persp = r.draw(
            Camera(240, 160, scale=0.8, center=(0, 0, 0), fov=50.0, distance=260.0), ss=1, shadow=128
        )

        # In ortho, left (near) and right (far) halves have nearly equal coverage.
        o_left = int(ortho.mask[:, :120].sum())
        o_right = int(ortho.mask[:, 120:].sum())
        self.assertGreater(o_left, 500)
        self.assertAlmostEqual(o_left, o_right, delta=40)

        # In perspective, the nearer sphere (+Z) projects significantly larger than the farther one (-Z).
        p_left = int(persp.mask[:, :120].sum())
        p_right = int(persp.mask[:, 120:].sum())
        self.assertGreater(p_left, p_right * 1.8)
        self.assertGreater(p_right, 200)

    def test_near_plane_clipping(self):
        # Long box extending behind the camera eye should clip cleanly without crashing.
        s = Scene()
        s.box("beam", "geta", size=(40, 40, 400), center=(0, 0, 0))
        r = Renderer(s, shadow_center="auto", shadow_extent="auto")
        cam = Camera(160, 120, scale=1.0, center=(0, 0, 0), fov=60.0, distance=80.0, near=10.0)
        frame = r.draw(cam, ss=1, shadow=128)
        self.assertEqual(frame.beauty.shape, (120, 160, 3))
        self.assertTrue(frame.mask.any())
        self.assertTrue((frame.ink < 200).any())

    def test_perspective_validation(self):
        s = Scene()
        s.box("b", "gold", (10, 10, 10))
        r = Renderer(s, shadow_center="auto", shadow_extent="auto")
        for bad in (
            Camera(100, 100, fov=-1),
            Camera(100, 100, fov=151),
            Camera(100, 100, fov=45, distance=-10),
            Camera(100, 100, fov=45, near=0.0),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                r.draw(bad, ss=1, shadow=64)


class MeshImportTests(unittest.TestCase):
    def test_obj_and_gltf_roundtrip(self):
        orig = Scene()
        orig.box("pedestal", "geta", (40, 20, 40), (0, 526, 0))
        orig.ellipsoid("orb", "gold", (0, 496, 0), (14, 14, 14), n=16, m=10)
        lo_orig, hi_orig = orig.bounds()

        with TemporaryDirectory() as tmp:
            out = export(orig, tmp, name="prop", fmt="both")
            obj_path = Path(tmp) / "prop.obj"
            gltf_path = Path(tmp) / "prop.gltf"
            self.assertEqual(len(out["paths"]), 2)

            s_obj = Scene()
            import_obj(s_obj, obj_path, space="gltf")
            lo_obj, hi_obj = s_obj.bounds()
            np.testing.assert_allclose(lo_obj, lo_orig, atol=1e-2)
            np.testing.assert_allclose(hi_obj, hi_orig, atol=1e-2)
            self.assertEqual({p.material for p in s_obj.parts}, {"geta", "gold"})

            s_gltf = Scene()
            import_gltf(s_gltf, gltf_path, space="gltf")
            lo_g, hi_g = s_gltf.bounds()
            np.testing.assert_allclose(lo_g, lo_orig, atol=1e-2)
            np.testing.assert_allclose(hi_g, hi_orig, atol=1e-2)
            self.assertEqual({p.material for p in s_gltf.parts}, {"geta", "gold"})

            # Render imported glTF with perspective camera.
            frame = Renderer(s_gltf, shadow_center="auto", shadow_extent="auto").draw(
                Camera(160, 160, scale=1.5, center=(0, 510, 0), fov=38.0), ss=1, shadow=128
            )
            self.assertGreater(int(frame.mask.sum()), 500)

    def test_glb_import_and_auto_normals(self):
        with TemporaryDirectory() as tmp:
            glb = Path(tmp) / "tri.glb"
            _make_glb(glb)
            s = Scene()
            parts = import_mesh(s, glb, material="vermilion", space="meters")
            self.assertEqual(len(parts), 1)
            self.assertEqual(parts[0].material, "vermilion")
            self.assertEqual(parts[0].faces.shape, (1, 3))
            np.testing.assert_allclose(np.linalg.norm(parts[0].vertices[:, 3:6], axis=1), 1.0, atol=1e-5)

    def test_bad_import_extension(self):
        s = Scene()
        with self.assertRaises(ValueError):
            import_mesh(s, "model.fbx")


class SceneDSLTests(unittest.TestCase):
    def test_dsl_hierarchy_import_and_custom_generator(self):
        @register("test_lantern")
        def _lantern(params):
            sc = Scene()
            h = float(params.get("height", 30.0))
            sc.cylinder("body", "vermilion", radius=10.0, height=h, center=(0, 0, 0), n=16)
            return sc

        try:
            with TemporaryDirectory() as tmp:
                # Export a small glTF prop to import from the DSL.
                prop = Scene()
                prop.ellipsoid("stone", "gold", (0, 520, 0), (12, 12, 12), n=12, m=8)
                export(prop, tmp, name="stone", fmt="gltf")

                spec = {
                    "nodes": [
                        {
                            "type": "group",
                            "name": "courtyard",
                            "transform": {"translate": [0, 0, 0], "rotate": [0, 15, 0]},
                            "children": [
                                {"type": "box", "name": "deck", "material": "geta", "size": [140, 10, 100], "center": [0, 541, 0]},
                                {"type": "cylinder", "name": "pillar", "material": "vermilion", "radius": 8, "height": 90, "center": [-45, 491, 0]},
                                {"type": "loft", "name": "roof", "material": "haori", "rows": [[435, 10, 10, -10], [450, 65, 22, -22]], "n": 16, "sub": 2},
                                {"type": "path", "name": "rope", "material": "gold", "controls": [[-40, 460, 0, 2], [0, 472, 0, 2.5], [40, 460, 0, 2]], "n": 8, "sub": 3},
                                {"type": "generator", "name": "lantern", "use": "test_lantern", "params": {"height": 28}, "transform": {"translate": [40, 518, 0]}},
                                {"type": "import", "name": "imported_stone", "path": "stone.gltf", "space": "gltf", "transform": {"translate": [0, 0, 25]}},
                                {"type": "box", "name": "hidden", "material": "gold", "visible": False},
                            ],
                        }
                    ]
                }
                recipe = Recipe.parse({"scene": spec, "camera": {"fov": 40, "width": 200, "height": 160}}, base_dir=tmp)
                self.assertEqual(recipe.subject, "scene")
                sc = recipe.scene()
                names = [p.name for p in sc.parts]
                self.assertNotIn("hidden", names)
                self.assertIn("deck", names)
                self.assertIn("lantern/body", names)

                frame = recipe.renderer().draw(recipe.view(), ss=1, shadow=128)
                self.assertEqual(frame.beauty.shape, (160, 200, 3))
                self.assertGreater(int(frame.mask.sum()), 1000)

                # Direct custom generator subject via Recipe.
                direct = Recipe.parse({"subject": "test_lantern", "params": {"height": 40}})
                self.assertEqual(len(direct.scene().parts), 3)  # side + 2 caps
        finally:
            GENERATORS.pop("test_lantern", None)

    def test_dsl_validation_errors(self):
        for bad in (
            {"subject": "scene"},
            {"scene": {"nodes": []}},
            {"scene": {"nodes": [{"type": "unknown", "material": "gold"}]}},
            {"scene": {"nodes": [{"type": "box", "material": "no_such_mat"}]}},
            {"scene": {"nodes": [{"type": "box", "material": "gold", "typo": 1}]}},
            {"scene": {"nodes": [{"type": "generator", "use": "nonexistent"}]}},
            {"scene": {"nodes": [{"type": "import", "path": "does_not_exist.obj"}]}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Recipe.parse(bad)

    def test_demo_recipe_and_cli_perspective(self):
        demo = ROOT / "config/scene_demo.json"
        Recipe.parse(read_json(demo), base_dir=demo.parent)
        with TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "demo.png"
            stream, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(err):
                code = main(
                    [
                        "render",
                        "--config",
                        str(demo),
                        "--out",
                        str(out_png),
                        "--size",
                        "240x180",
                        "--fov",
                        "42",
                        "--ss",
                        "1",
                        "--shadow",
                        "128",
                    ]
                )
            self.assertEqual(code, 0, err.getvalue())
            data = json.loads(stream.getvalue())
            self.assertEqual(data["camera"]["fov"], 42.0)
            self.assertGreater(data["coverage"], 1000)
            with Image.open(out_png) as im:
                self.assertEqual(im.size, (240, 180))
