"""The score has explicit negative controls and a slower Python oracle."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from forge.audit import both, delta
from forge.metrics import _matches, reference, score
from forge.recipe import Recipe
from forge.render import match


class Metrics(unittest.TestCase):
    def setUp(self):
        self.ref, self.mask, self.valid = reference("front", True)

    def test_identity_and_flood_fill(self):
        self.assertTrue(self.mask[197, 220])
        self.assertFalse(self.mask[0, 0])
        r = score(self.ref, self.ref, self.mask, self.mask, self.valid, match=match)
        self.assertEqual(r["score"], 100)
        self.assertEqual(r["strict"], 100)

    def test_negative_controls(self):
        empty = np.zeros_like(self.mask)
        with self.assertRaisesRegex(ValueError, "Empty"):
            score(self.ref, self.ref, empty, self.mask, self.valid, match=match)
        wrong = self.ref.copy()
        wrong[self.mask] = 0
        loss = score(self.ref, wrong, self.mask, self.mask, self.valid, match=match)
        self.assertLess(loss["score"], 95.0)
        shifted = score(
            self.ref,
            np.roll(self.ref, 45, axis=1),
            np.roll(self.mask, 45, axis=1),
            self.mask,
            self.valid,
            match=match,
        )
        self.assertLess(shifted["score"], 91.0)
        self.assertLess(shifted["iou"], 0.8)

    def test_exclusions_only_in_evaluation(self):
        for view in ("side", "back"):
            image, mask, valid = reference(view, True)
            self.assertTrue((~valid).any())
            diff = delta(mask, mask, valid)
            self.assertTrue((diff[~valid] == [193, 184, 175]).all())
            self.assertEqual(image.shape, (444, 444, 3))

    def test_native_score_matches_slow_path(self):
        rng = np.random.default_rng(867)
        a, b = rng.integers(0, 256, (2, 21, 15, 3), dtype=np.uint8)
        x, y = rng.random((2, 21, 15)) > 0.5
        for r in (0, 1, 4, 8):
            self.assertAlmostEqual(match(a, b, x, y, r), _matches(a, b, x, y, r))
        for args in [(a, b[:2], x, y, 1), (a, b, x, y, -1), (a, b, x, x.astype(float), 1)]:
            with self.assertRaises(ValueError):
                match(*args)


class MilestoneA(unittest.TestCase):
    def test_all_six_views_above_gate_in_aggregate(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            report = both(Recipe.parse({}).renderer(), out, ss=3)
            self.assertEqual(report, json.loads((out / "score.json").read_text()))
            self.assertGreaterEqual(report["score"], 98.0)
            self.assertGreater(report["strict"], 80.0)
            for key, size in [("face", (444, 444)), ("body", (280, 544))]:
                self.assertEqual(set(report[key]["views"]), {"front", "side", "back"})
                for v in report[key]["views"]:
                    for p in ("Beauty", "InkLineOnly", "Normal", "SilhouetteDiff"):
                        with Image.open(out / key / f"{v}_{p}.png") as image:
                            self.assertEqual(image.size, size)
                            image.verify()
                with Image.open(out / key / "sheet.png") as sheet:
                    self.assertGreater(sheet.width, 5 * size[0])
                    self.assertGreater(sheet.height, 3 * size[1])
                    sheet.verify()
