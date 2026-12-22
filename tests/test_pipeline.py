"""Headless commands, exchange formats and MP4 encoding."""

import contextlib
import io
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from forge.check import verify
from forge.cli import main
from forge.export import albedo, export
from forge.geometry import Scene
from forge.materials import PALETTE
from forge.movie import encode, inspect_mp4, orbit_angle
from forge.recipe import Recipe, merge, read_json
from forge.render import ROOT


class Config(unittest.TestCase):
    def test_examples(self):
        for name in ("woman", "hero", "indigo", "wagasa"):
            Recipe.parse(read_json(ROOT / f"config/{name}.json"))
        base = {"pose": {"nod": 4}, "palette": {"ink": {"base": [1, 2, 3]}}}
        result = merge(base, {"pose": {"turn": 45}, "palette": {"ink": {"base": [9, 8, 7]}}})
        self.assertEqual(result["pose"], {"turn": 45, "nod": 4})
        self.assertEqual(base["palette"]["ink"]["base"], [1, 2, 3])
        self.assertEqual(result["palette"]["ink"]["base"], [9, 8, 7])

    def test_bad_recipes(self):
        for raw in (
            {"version": True},
            {"camera": {"scale": 0}},
            {"pose": {"nod": float("nan")}},
            {"subject": "unknown"},
            {"shape": {"width": True}},
            {"pose": {"blink": 1.2}},
            {"pose": {"gaze": [1.5, 1]}},
            {"camera": {"widht": 1}},
            {"light": [0, 1, 0]},
            {"palette": {"obi": {"pattern": "abc"}}},
            {"palette": {"skin": {"pattern": "asanoha"}}},
            {"palette": {"obi": {"base": [0, 300, 3]}}},
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                Recipe.parse(raw)

    def test_no_reference_on_render(self):
        with patch("PIL.Image.open", side_effect=AssertionError("Unexpected reference read")):
            recipe = Recipe.parse({"subject": "wagasa"})
            result = recipe.renderer().draw(recipe.view(width=96, height=160), ss=1, shadow=128)
        self.assertTrue(result.mask.any())


class Exchange(unittest.TestCase):
    def scene(self):
        scene = Scene()
        scene.loft("obi", "obi", [(10, 2, 2, -2), (19, 3, 2, -3)], textile=True)
        scene.ellipsoid("gem", "gold", (0, 12, 2), (1, 1.4, 0.5))
        return scene

    def test_roundtrip_and_corruption(self):
        with TemporaryDirectory() as temp:
            data = export(self.scene(), temp)
            self.assertEqual(data["parts"], 2)
            package = verify(data["paths"])
            self.assertEqual(package["obj"], package["gltf"])
            self.assertEqual(package["gltf"]["vertices"], data["vertices"])
            binary = Path(temp) / "figure.bin"
            binary.write_bytes(binary.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "length"):
                verify(data["paths"])

    def test_invalid_targets(self):
        with TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                export(self.scene(), temp, name="../elsewhere")
            with self.assertRaises(ValueError):
                export(Scene(), temp)
            result = export(self.scene(), temp, fmt="gltf")
            record = Path(result["paths"][0])
            manifest = json.loads(record.read_text())
            manifest["meshes"][0]["primitives"][0]["indices"] = -1
            record.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "index"):
                verify([record])

    def test_procedural_tile(self):
        im = np.asarray(albedo(PALETTE["kimono"], size=64))
        self.assertEqual(im.shape, (64, 64, 3))
        self.assertGreater(im.std(axis=(0, 1)).mean(), 5.0)
        with self.assertRaises(ValueError):
            albedo(PALETTE["gilt"])


class CommandLine(unittest.TestCase):
    def invoke(self, *args):
        stream, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(err):
            code = main(list(args))
        return code, json.loads(err.getvalue() if code == 2 else stream.getvalue())

    def test_exit_codes(self):
        with TemporaryDirectory() as temp:
            with patch("forge.cli.measurements", return_value={"score": 97.999}):
                code, out = self.invoke("score", "--out", temp, "--require", "98")
                self.assertEqual(code, 3)
                self.assertFalse(out["passed"])
            code, obj = self.invoke("render", "--out", temp, "--size", "0x42")
            self.assertEqual(code, 2)
            self.assertIn("error", obj)
            config = Path(temp) / "duplicate.json"
            config.write_text('{"pose": {}, "pose": {}}')
            code, out = self.invoke("audit", "--config", str(config), "--out", temp)
            self.assertEqual(code, 2)
            self.assertIn("Duplicate", out["error"])

    def test_all_passes(self):
        with TemporaryDirectory() as temp:
            code, out = self.invoke(
                "render",
                "--config",
                str(ROOT / "config/wagasa.json"),
                "--out",
                temp,
                "--ss",
                "1",
                "--size",
                "120x160",
                "--shadow",
                "128",
                "--pass",
                "all",
            )
            self.assertEqual(code, 0)
            self.assertEqual(set(out["files"]), {"Mask", "Normal", "InkLineOnly", "Beauty"})
            for path in out["files"].values():
                with Image.open(path) as image:
                    self.assertEqual(image.size, (120, 160))
                    image.verify()

    def test_batch_prevalidates(self):
        with TemporaryDirectory() as temp:
            manifest = Path(temp) / "batch.json"
            manifest.write_text('{"variants":{"one":{},"bad":{"pose":{"trun":2}}}}')
            code, msg = self.invoke("batch", str(manifest), "--out", temp)
            self.assertEqual(code, 2)
            self.assertIn("trun", msg["error"])
            self.assertFalse((Path(temp) / "one").exists())


class Movie(unittest.TestCase):
    def test_orbit_no_duplicate(self):
        self.assertEqual(orbit_angle(13, 240, 240), 13)
        self.assertEqual(orbit_angle(0, 239, 240), 358.5)
        self.assertEqual(len({orbit_angle(37, i, 17) % 360 for i in range(17)}), 17)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "bad.mp4"
            path.write_bytes(b"\x00\x00\x00\x01moov")
            self.assertRaises(ValueError, inspect_mp4, path)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg needed for encoding")
    def test_encoder_and_readback(self):
        with TemporaryDirectory() as temp:
            work = Path(temp)

            def frame(i):
                return np.full((32, 48, 3), i * 24, np.uint8)

            movie = work / "clip.mp4"
            with contextlib.redirect_stderr(io.StringIO()):
                result = encode(movie, 48, 32, 8, 8, frame, sheet=work / "proof.png")
            report = verify([movie])["mp4"]
            self.assertEqual(report["frames"], 8)
            self.assertEqual(report["seconds"], 1)
            self.assertEqual(report["fps"], 8)
            self.assertEqual(report["bytes"], result["bytes"])
            # A failed render must leave the preceding output untouched.
            before = movie.read_bytes()
            with self.assertRaisesRegex(ValueError, "Invalid RGB"):
                encode(movie, 48, 32, 8, 8, lambda i: np.zeros((32, 48)))
            self.assertEqual(before, movie.read_bytes())
            movie.write_bytes(before[:-3])
            with self.assertRaises(ValueError):
                inspect_mp4(movie)
