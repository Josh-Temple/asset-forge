"""Phase 4 tests: animation timeline, SLERP/cubic interpolation, 2-bone IK, springs, and glTF animations."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from forge.anim import (
    Clip,
    IKConstraint,
    SpringChain,
    Track,
    apply_two_bone_ik,
    clip_to_gltf_animation,
    forge_quat_to_gltf,
    quat_from_euler,
    quat_slerp,
    solve_two_bone_ik,
)
from forge.check import check_gltf, verify
from forge.export import export
from forge.geometry import Scene
from forge.rig import Bone, MorphTarget, Skeleton, _quat_to_mat3, bind_auto

ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*args):
    proc = subprocess.run(
        [sys.executable, "-m", "forge", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc


class AnimationMathAndTimelineTests(unittest.TestCase):
    def test_track_step_linear_cubic_and_slerp(self):
        t = [0.0, 1.0, 2.0, 3.0]
        v = [[0, 0, 0], [10, 0, 0], [10, 10, 0], [20, 10, 0]]
        step_tr = Track("b", "translation", t, v, interpolation="STEP")
        lin_tr = Track("b", "translation", t, v, interpolation="LINEAR")
        cub_tr = Track("b", "translation", t, v, interpolation="CUBIC")

        np.testing.assert_allclose(step_tr.evaluate(0.9), [0, 0, 0])
        np.testing.assert_allclose(lin_tr.evaluate(0.5), [5, 0, 0])
        # Cubic passes smoothly through keyframes and stays finite in between.
        np.testing.assert_allclose(cub_tr.evaluate(1.0), [10, 0, 0], atol=1e-6)
        mid = cub_tr.evaluate(1.5)
        self.assertTrue(np.isfinite(mid).all())
        self.assertGreater(mid[1], 0.0)

        # Antipodal quaternion SLERP takes shortest path and preserves unit norm.
        q0 = quat_from_euler(0, 0, 0)
        q1 = -quat_from_euler(0, 90, 0)
        q_mid = quat_slerp(q0, q1, 0.5)
        self.assertAlmostEqual(float(np.linalg.norm(q_mid)), 1.0, places=6)
        q_expected = quat_from_euler(0, 45, 0)
        self.assertGreater(abs(float(np.dot(q_mid, q_expected))), 0.9999)

    def test_forge_quat_to_gltf_matches_y_flip_conjugation(self):
        q_forge = quat_from_euler(23.0, -41.0, 17.0)
        r_forge = _quat_to_mat3(q_forge)
        q_gltf_xyzw = forge_quat_to_gltf(q_forge)
        # Convert [x, y, z, w] back to [w, x, y, z] for _quat_to_mat3.
        q_gltf_wxyz = np.array([q_gltf_xyzw[3], q_gltf_xyzw[0], q_gltf_xyzw[1], q_gltf_xyzw[2]])
        r_gltf = _quat_to_mat3(q_gltf_wxyz)
        S = np.diag([1.0, -1.0, 1.0])
        p = np.array([3.5, -7.2, 4.1])
        np.testing.assert_allclose(S @ (r_forge @ p), r_gltf @ (S @ p), atol=1e-6)


class IKAndSpringTests(unittest.TestCase):
    def test_two_bone_ik_exact_reach_and_clamping(self):
        p0 = np.array([0.0, 0.0, 0.0])
        p1 = np.array([30.0, 0.0, 0.0])
        p2 = np.array([60.0, 0.0, 0.0])
        target = np.array([35.0, 20.0, 10.0])
        pole = np.array([20.0, -40.0, 0.0])

        new_mid, new_end, q_u, q_l = solve_two_bone_ik(p0, p1, p2, target, pole_pos=pole)
        self.assertAlmostEqual(float(np.linalg.norm(new_mid - p0)), 30.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(new_end - new_mid)), 30.0, places=5)
        np.testing.assert_allclose(new_end, target, atol=1e-4)
        self.assertAlmostEqual(float(np.linalg.norm(q_u)), 1.0, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(q_l)), 1.0, places=6)

        # Out-of-reach target clamps cleanly without NaN.
        far_target = np.array([500.0, 0.0, 0.0])
        mid_f, end_f, _, _ = solve_two_bone_ik(p0, p1, p2, far_target)
        self.assertTrue(np.isfinite(mid_f).all() and np.isfinite(end_f).all())
        self.assertLess(float(np.linalg.norm(end_f - p0)), 60.0)

    def test_apply_two_bone_ik_on_skeleton(self):
        skel = Skeleton(
            [
                Bone("root", None, (0, 0, 0)),
                Bone("upper", "root", (0, 0, 0)),
                Bone("lower", "upper", (40, 0, 0)),
                Bone("end", "lower", (80, 0, 0)),
            ]
        )
        rots = {}
        target = (48.0, 32.0, 12.0)
        constraint = IKConstraint("upper", "lower", "end", target=target, pole=(20.0, -50.0, 0.0))
        apply_two_bone_ik(skel, rots, {}, constraint)
        world, _ = skel.pose_matrices(rotations_quat=rots)
        end_pos = world[skel.index["end"], :3, 3]
        np.testing.assert_allclose(end_pos, target, atol=1e-3)

    def test_spring_chain_determinism_and_stability(self):
        skel = Skeleton(
            [
                Bone("root", None, (0, 0, 0)),
                Bone("hang1", "root", (0, 10, 0)),
                Bone("hang2", "hang1", (0, 30, 0)),
            ]
        )
        tr = Track("root", "translation", [0.0, 0.5, 1.0], [[0, 0, 0], [30, 0, 0], [30, 0, 0]])
        sp = SpringChain(["hang1", "hang2"], stiffness=100.0, damping=12.0, wind=(25.0, 0.0, 0.0), max_angle_deg=45.0)
        clip = Clip("sway", [tr], duration=1.0, springs=[sp])

        states_a = clip.bake(skel, fps=20)
        states_b = clip.bake(skel, fps=20)
        self.assertEqual(len(states_a), len(states_b))
        # Deterministic across runs.
        np.testing.assert_allclose(states_a[-1].rotations_quat["hang1"], states_b[-1].rotations_quat["hang1"], atol=1e-9)
        # Spring actually deflects under root motion + wind and stays unit-length & finite.
        ident = np.array([1.0, 0.0, 0.0, 0.0])
        max_dev = max(float(np.linalg.norm(s.rotations_quat["hang1"] - ident)) for s in states_a)
        self.assertGreater(max_dev, 0.02)
        for s in states_a:
            for q in s.rotations_quat.values():
                self.assertAlmostEqual(float(np.linalg.norm(q)), 1.0, places=6)


class AnimatedGltfAndCLITests(unittest.TestCase):
    def test_gltf_animation_and_morph_export_verify_and_corruption(self):
        scene = Scene()
        scene.cylinder("rod", "obi", 8, 60, (0, 480, 0), n=16)
        skel = Skeleton(
            [
                Bone("base", None, (0, 510, 0)),
                Bone("mid", "base", (0, 480, 0)),
                Bone("top", "mid", (0, 450, 0)),
            ]
        )
        binding = bind_auto(scene, skel)
        delta = np.zeros((len(scene.parts[0].vertices), 3), dtype=np.float32)
        delta[:, 0] = 5.0
        mt = MorphTarget("puff", {"rod": delta})

        clip = Clip(
            "wave",
            [
                Track("mid", "rotation", [0.0, 0.5, 1.0], [[0, 0, 0], [0, 0, 25], [0, 0, -20]]),
                Track("base", "translation", [0.0, 1.0], [[0, 0, 0], [10, 0, 0]]),
                Track("puff", "weights", [0.0, 0.5, 1.0], [0.0, 1.0, 0.0]),
            ],
            duration=1.0,
        )
        anim_payload = clip_to_gltf_animation(clip, skel, fps=10, morph_names=["puff"])

        with tempfile.TemporaryDirectory() as tmp:
            res = export(
                scene,
                tmp,
                name="anim_rod",
                fmt="gltf",
                skeleton=skel,
                binding=binding,
                animations=[anim_payload],
                morph_targets=[mt],
            )
            self.assertEqual(res["animations"], 1)
            gltf_path = Path(res["paths"][0])
            verified = verify([gltf_path])
            self.assertIn("gltf", verified)

            # Corrupt animation path in JSON and confirm check_gltf rejects it.
            model = json.loads(gltf_path.read_text(encoding="utf-8"))
            self.assertEqual(len(model["animations"]), 1)
            model["animations"][0]["channels"][0]["target"]["path"] = "invalid_path"
            bad_path = Path(tmp) / "bad.gltf"
            bad_path.write_text(json.dumps(model), encoding="utf-8")
            with self.assertRaises(ValueError):
                check_gltf(bad_path)

    def test_phase4_demo_cli_animate_export_and_qa(self):
        demo = ROOT / "config/phase4_demo.json"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Geometry QA
            qa_proc = _run_cli("qa", "--config", str(demo))
            self.assertEqual(qa_proc.returncode, 0, qa_proc.stderr)
            qa_res = json.loads(qa_proc.stdout)
            self.assertTrue(qa_res["passed"], qa_res)

            # 2. Export animated glTF + verify
            exp_dir = tmp_path / "exp"
            exp_proc = _run_cli(
                "export", "--config", str(demo), "--out", str(exp_dir), "--format", "gltf", "--check"
            )
            self.assertEqual(exp_proc.returncode, 0, exp_proc.stderr)
            exp_res = json.loads(exp_proc.stdout)
            self.assertTrue(exp_res["skinned"])
            self.assertEqual(exp_res["animations"], 1)
            self.assertIn("gltf", exp_res["verified"])

            # 3. Animate to MP4 + 8-frame contact sheet
            mp4_out = tmp_path / "demo.mp4"
            sheet_out = tmp_path / "sheet.png"
            anim_proc = _run_cli(
                "animate",
                "--config",
                str(demo),
                "--out",
                str(mp4_out),
                "--sheet",
                str(sheet_out),
                "--ss",
                "1",
                "--size",
                "240x240",
                "--fps",
                "8",
                "--seconds",
                "0.75",
            )
            self.assertEqual(anim_proc.returncode, 0, anim_proc.stderr)
            anim_res = json.loads(anim_proc.stdout)
            self.assertEqual(anim_res["frames"], 6)
            self.assertTrue(mp4_out.is_file() and sheet_out.is_file())


if __name__ == "__main__":
    unittest.main()
