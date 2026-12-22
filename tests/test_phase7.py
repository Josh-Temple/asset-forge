"""Phase 7 tests: procedural asset library, offline HTML/WebGL viewer, and end-to-end Edo pier showcase."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from forge.dsl import GENERATORS, _register_builtins
from forge.library import standard_humanoid_skeleton
from forge.qa import audit_scene

ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "forge", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


class Phase7LibraryViewerShowcaseTests(unittest.TestCase):
    def test_all_library_generators_registered_and_build_clean_geometry(self):
        _register_builtins()
        expected = (
            "tiled_roof",
            "shoji_wall",
            "lantern",
            "wooden_bridge",
            "arch_building",
            "stylized_humanoid",
            "stylized_tree",
            "rock_cluster",
        )
        for name in expected:
            self.assertIn(name, GENERATORS)
            sc = GENERATORS[name]({})
            self.assertGreater(len(sc.parts), 0, name)
            total_tris = sum(len(p.faces) for p in sc.parts)
            self.assertGreater(total_tris, 20, name)
            qa = audit_scene(sc, check_silhouette=False)
            self.assertEqual(qa["non_manifold_edges"], 0, f"{name}: {qa}")
            self.assertEqual(qa["non_unit_normals"], 0, f"{name}: {qa}")

        skel = standard_humanoid_skeleton(160.0)
        self.assertGreaterEqual(len(skel.bones), 12)

    def test_viewer_cli_builds_offline_html_with_hud_and_animation(self):
        showcase = ROOT / "examples/showcase_edo_pier.json"
        with tempfile.TemporaryDirectory() as tmp:
            html_out = Path(tmp) / "preview.html"
            proc = _run_cli("viewer", "--config", str(showcase), "--out", str(html_out), "--title", "Edo Pier Test")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            res = json.loads(proc.stdout)
            self.assertTrue(html_out.is_file())
            self.assertTrue(res["qa_passed"])
            self.assertTrue(res["has_skeleton"])
            self.assertGreater(res["animation_frames"], 1)

            content = html_out.read_text(encoding="utf-8")
            self.assertIn("Edo Pier Test", content)
            self.assertIn("QA PASS", content)
            self.assertIn("btn-wire", content)
            self.assertIn("btn-normal", content)
            self.assertIn("btn-skel", content)
            self.assertIn("scrubber", content)
            # Strictly offline: no external CDN script/link references.
            self.assertNotIn("http://", content)
            self.assertNotIn("https://", content)

    def test_showcase_edo_pier_end_to_end_qa_and_animated_gltf(self):
        showcase = ROOT / "examples/showcase_edo_pier.json"
        qa_proc = _run_cli("qa", "--config", str(showcase))
        self.assertEqual(qa_proc.returncode, 0, qa_proc.stderr)
        qa_res = json.loads(qa_proc.stdout)
        self.assertTrue(qa_res["passed"], qa_res)

        with tempfile.TemporaryDirectory() as tmp:
            exp_proc = _run_cli(
                "export",
                "--config",
                str(showcase),
                "--format",
                "gltf",
                "--name",
                "edo_pier",
                "--check",
                "--out",
                tmp,
            )
            self.assertEqual(exp_proc.returncode, 0, exp_proc.stderr)
            exp_res = json.loads(exp_proc.stdout)
            self.assertTrue(exp_res["verified"])
            gltf_data = json.loads((Path(tmp) / "edo_pier.gltf").read_text(encoding="utf-8"))
            self.assertIn("skins", gltf_data)
            self.assertIn("animations", gltf_data)
            self.assertGreaterEqual(len(gltf_data["animations"]), 1)


if __name__ == "__main__":
    unittest.main()
