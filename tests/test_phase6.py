"""Phase 6 tests: Auto-UV unwrapping, QEM LOD decimation, sharp-edge Dual Contouring SDF, and crease subdivision."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from forge.geometry import Scene
from forge.lod import decimate_mesh, decimate_scene
from forge.ops import subdivide_surface
from forge.sdf import build_sdf
from forge.uv import box_project_uv, smart_uv_unwrap, validate_uvs

ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "forge", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


class Phase6UVLODDualContouringTests(unittest.TestCase):
    def test_uv_box_and_smart_unwrap_bounds_and_area(self):
        sc = Scene()
        tree = {
            "op": "subtract",
            "children": [
                {"op": "box", "center": [0, 0, 0], "size": [40, 40, 40]},
                {"op": "box", "center": [12, 12, 12], "size": [22, 22, 22]},
            ],
        }
        surf = build_sdf(sc, "notched", "cloth", tree, resolution=20, method="dual_contouring")

        box_uv = box_project_uv(surf)
        rep_box = validate_uvs(box_uv)
        self.assertTrue(rep_box["finite"], rep_box)
        self.assertTrue(rep_box["in_bounds"], rep_box)
        self.assertGreater(rep_box["total_area"], 0.1)

        smart_uv = smart_uv_unwrap(surf, angle_limit=55.0, margin=0.02)
        rep_smart = validate_uvs(smart_uv)
        self.assertTrue(rep_smart["finite"], rep_smart)
        self.assertTrue(rep_smart["in_bounds"], rep_smart)
        self.assertGreater(rep_smart["total_area"], 0.05)
        self.assertLessEqual(rep_smart["zero_area_tris"], 2)

    def test_qem_lod_decimation_reduces_triangles_and_preserves_bounds(self):
        sc = Scene()
        surf = sc.ellipsoid("ball", "cloth", (0, 0, 0), (30, 24, 30), n=28, m=18)
        orig_tris = len(surf.faces)
        orig_lo = surf.vertices[:, :3].min(axis=0)
        orig_hi = surf.vertices[:, :3].max(axis=0)

        lod50 = decimate_mesh(surf, target_ratio=0.5)
        lod20 = decimate_mesh(surf, target_ratio=0.2)

        self.assertLessEqual(len(lod50.faces), int(orig_tris * 0.55))
        self.assertGreaterEqual(len(lod50.faces), int(orig_tris * 0.40))
        self.assertLessEqual(len(lod20.faces), int(orig_tris * 0.25))
        self.assertGreater(len(lod20.faces), 20)

        # Bounding box fidelity within 5% of radius.
        for lod in (lod50, lod20):
            lo = lod.vertices[:, :3].min(axis=0)
            hi = lod.vertices[:, :3].max(axis=0)
            self.assertLess(float(np.max(np.abs(lo - orig_lo))), 2.5)
            self.assertLess(float(np.max(np.abs(hi - orig_hi))), 2.5)
            nrms = np.linalg.norm(lod.vertices[:, 3:6], axis=1)
            self.assertTrue(np.allclose(nrms, 1.0, atol=1e-3))

    def test_dual_contouring_preserves_sharp_box_normals_vs_surface_nets(self):
        tree = {"op": "box", "center": [0, 0, 0], "size": [40, 40, 40]}
        sc_sn = Scene()
        surf_sn = build_sdf(sc_sn, "sn", "cloth", tree, resolution=22, method="surface_nets", smooth_iters=1)
        sc_dc = Scene()
        surf_dc = build_sdf(sc_dc, "dc", "cloth", tree, resolution=22, method="dual_contouring")

        # Measure fraction of vertices with axis-aligned crisp normals (max |n_i| > 0.98).
        sn_crisp = float(np.mean(np.max(np.abs(surf_sn.vertices[:, 3:6]), axis=1) > 0.98))
        dc_crisp = float(np.mean(np.max(np.abs(surf_dc.vertices[:, 3:6]), axis=1) > 0.98))
        self.assertGreater(dc_crisp, 0.85)
        self.assertGreater(dc_crisp, 0.98)
        self.assertGreater(dc_crisp, sn_crisp + 0.05)

        # Dual Contouring reaches closer to the exact +/-20 box extents than smoothed Surface Nets.
        dc_extent = float(np.max(np.abs(surf_dc.vertices[:, :3])))
        sn_extent = float(np.max(np.abs(surf_sn.vertices[:, :3])))
        self.assertGreater(dc_extent, 19.6)
        self.assertGreater(dc_extent, sn_extent)

    def test_crease_subdivision_keeps_sharp_cube_corners(self):
        sc = Scene()
        box = sc.box("cube", "cloth", (40, 40, 40), (0, 0, 0))
        smooth_sub = subdivide_surface(box, levels=2)
        crease_sub = subdivide_surface(box, levels=2, crease_angle=45.0)

        smooth_span = smooth_sub.vertices[:, :3].max(axis=0) - smooth_sub.vertices[:, :3].min(axis=0)
        crease_span = crease_sub.vertices[:, :3].max(axis=0) - crease_sub.vertices[:, :3].min(axis=0)

        # Crease-preserving subdivision retains full 40x40x40 box extents; standard Loop shrinks/rounds.
        self.assertTrue(np.allclose(crease_span, [40.0, 40.0, 40.0], atol=0.1))
        self.assertLess(float(smooth_span.mean()), 37.5)
        # Crease normals stay axis-aligned.
        crisp_frac = float(np.mean(np.max(np.abs(crease_sub.vertices[:, 3:6]), axis=1) > 0.98))
        self.assertGreater(crisp_frac, 0.95)

    def test_phase6_cli_lod_export_verify_and_demo_qa(self):
        demo = ROOT / "config/phase6_demo.json"
        qa_proc = _run_cli("qa", "--config", str(demo))
        self.assertEqual(qa_proc.returncode, 0, qa_proc.stderr)
        qa_res = json.loads(qa_proc.stdout)
        self.assertTrue(qa_res["passed"], qa_res)

        with tempfile.TemporaryDirectory() as tmp:
            lod_proc = _run_cli(
                "lod",
                "--config",
                str(demo),
                "--ratio",
                "0.4",
                "--format",
                "gltf",
                "--check",
                "--out",
                tmp,
            )
            self.assertEqual(lod_proc.returncode, 0, lod_proc.stderr)
            lod_res = json.loads(lod_proc.stdout)
            self.assertLess(lod_res["lod"]["decimated_triangles"], lod_res["lod"]["original_triangles"])
            self.assertTrue(lod_res["verified"])


if __name__ == "__main__":
    unittest.main()
