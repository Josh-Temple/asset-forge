# Asset-Forge Autonomous Upgrade Roadmap (Phase 4–7)

Target state: Evolve `Josh-Temple/asset-forge` into a production-ready, AI-agent-native programmable 3D modeling, animation, and NPR rendering engine — keeping its core philosophy (headless, deterministic, minimal dependencies: Python 3.11 + NumPy/SciPy/Pillow + C++17/OpenMP + optional ffmpeg, zero Blender/GPU runtime dependency, strict JSON validation, and 100% Milestone A backward compatibility).

## Global Invariants (Must Hold on Every PR)

1. **Regression Guard**: `make PYTHON=python3 test` passes 100% with zero skipped/broken legacy tests.
2. **Milestone A Score**: Reference 6-view audit score remains `>= 98.254 / 100` (no unintended changes to `model.py` / orthographic legacy path).
3. **Minimal Dependencies**: Do not add heavy runtime dependencies (no Blender, PyTorch, Open3D, Trimesh, etc.); stick to Python stdlib, NumPy, SciPy, Pillow, C++17/OpenMP, and optional `ffmpeg`.
4. **Visual & Geometry QA**: Every phase must render at least one demo image/frame and run `qa` (geometry audit) confirming zero degenerate/NaN failures and visually verifying the rendered output.
5. **Clean PR Workflow**: Work on a feature branch (`feat/phase4-...`, etc.), open a PR via `gh pr create`, verify all tests & visual checks, squash-merge into `main` via `gh pr merge --squash --delete-branch`, and update the status table below on `main`.

## Milestone Tracker

| Phase | Scope | Status | PR / Commit | Notes |
|---|---|---|---|---|
| Phase 1 | Perspective Camera, OBJ/glTF/GLB Import, Declarative Scene DSL | `[x] DONE` | #3 (`8919298`) | Merged |
| Phase 2 | CAD/Mesh Ops, Loop Subdiv, SDF Surface Nets, Rigging/Skinning/Morphs, Skinned glTF | `[x] DONE` | #4 (`47b38ea`) | Merged |
| Phase 3 | Data-Driven Materials, Image Textures, Emissive, Distance Fog, Reference-Free QA | `[x] DONE` | #5 (`21412fe`) | Merged |
| Phase 4 | Animation Timeline, 2-Bone IK, Spring Secondary Motion & glTF Animation Export | `[x] DONE` | #8 (`616ae77`) | Merged |
| Phase 5 | Point/Spot Lights, Alpha Transparency, Planar Water Reflections & NPR Post-Processing | `[x] DONE` | #9 (`e15f567`) | Merged (59/59 tests passing) |
| Phase 6 | Auto-UV Unwrapping, QEM Mesh Decimation (LOD) & Sharp-Edge SDF (Dual Contouring) | `[x] DONE` | #10 (`b0081de`) | Merged (64/64 tests passing) |
| Phase 7 | Procedural Asset Library, Interactive HTML/Three.js Viewer & End-to-End Showcase | `[x] DONE` | #11 | Merged (67/67 tests passing; Phase 1-7 complete) |

---

## Detailed Phase Specifications

### Phase 4 — Animation Timeline, 2-Bone IK, Spring Secondary Motion & glTF Animation Export
- **`forge/anim.py`**:
  - `Track` / `Clip` / `Timeline`: Keyframe channels for bone TRS (translation, quaternion SLERP rotation, scale), morph weights, and camera targets; interpolation modes `STEP`, `LINEAR`, `CUBIC` (Catmull-Rom / Hermite).
  - `solve_two_bone_ik(...)`: Analytic 2-bone IK solver with pole vector and max-reach clamping (for grounded feet / reaching hands).
  - `SpringChain`: Deterministic sub-stepped spring-damper solver for secondary motion chains (kimono sleeves, hair ribbons, hanging lanterns, tails) with gravity, wind, and damping.
- **`forge/export.py` & `forge/check.py`**:
  - Export glTF 2.0 `animations` (`samplers` + `channels` targeting node TRS and mesh `weights`) alongside `skins`.
  - Extend `verify` in `forge/check.py` to validate glTF animation accessors, timestamps, quaternion unit length, and target node/path integrity.
- **`forge/dsl.py` & `forge/cli.py`**:
  - Support declarative `"animation"` block in scene JSON (clips, IK constraints, spring chains) and CLI `animate` subcommand to render image sequences / MP4 turntable or animated clips + animated `.gltf`.
- **Tests & Visual Demo**:
  - Unit tests for SLERP/cubic interpolation, 2-bone IK reach accuracy, spring stability/convergence, glTF animation export + roundtrip verification.
  - Render multi-frame animated strip/GIF or contact sheet + MP4 verifying visibly moving rigged figure/prop.

### Phase 5 — Local Lighting (Point/Spot), Alpha Transparency, Water Reflections & NPR Post-Processing
- **`native/shading.h`, `native/render.cpp`, `forge/render.py`**:
  - Support dynamic array of local lights (`point` and `spot` lights with position, RGB color, intensity, attenuation radius, spot direction/cone) in `render_ex` with stylized NPR cel-band quantization so lanterns/torches visibly illuminate nearby geometry.
  - Support per-material `alpha` (`0.0..1.0`) with back-to-front sorted alpha-blended pass (for shoji screens, glass, mist cards, water surfaces) without breaking opaque Z-buffer/ink outlines.
  - Support planar reflection / stylized ripple water surface rendering (reflection pass or screen-space planar mirror + wave distortion).
- **`forge/post.py`**:
  - Deterministic CPU NPR post-processing pipeline: emissive-mask bloom/glow, subtle procedural washi/paper grain overlay, tone/color grade & vignette, configurable via DSL `"post"` block.
- **Tests & Visual Demo**:
  - C++ + Python tests verifying point/spot light falloff, alpha transparency compositing, water reflection sampling, and post-process bloom/grain determinism.
  - Render a twilight/lantern-lit scene over water demonstrating all Phase 5 features.

### Phase 6 — Auto-UV Unwrapping, QEM Mesh Decimation (LOD) & Sharp-Edge SDF
- **`forge/uv.py`**:
  - Automatic UV generation for arbitrary meshes (`box_project_uv`, `smart_uv_unwrap` with normal-clustered islands and greedy shelf packing, UV overlap/bounds validation).
- **`forge/lod.py`**:
  - Garland–Heckbert Quadric Error Metrics (QEM) edge-collapse mesh decimation (`decimate_mesh(mesh, target_ratio=...)`) respecting material boundaries, UV seams, and boundary edges; CLI `lod` command and DSL `"lod"` modifier.
- **`forge/sdf.py` & `forge/ops.py`**:
  - Add sharp-feature preserving Dual Contouring (`sdf_to_mesh(..., method="dual_contouring")`) using QEF/gradient-normal least squares so CSG boxes/chamfers keep crisp edges instead of rounding off.
  - Add `crease_angle` support to `subdivide` (Loop subdivision) so sharp architectural/mechanical edges can stay crisp.
- **Tests & Visual Demo**:
  - Tests for UV bounds `[0,1]` & non-zero area, QEM triangle count reduction & Hausdorff/bounding-box fidelity, Dual Contouring sharp-edge normal preservation vs. Surface Nets.
  - Render a side-by-side comparison sheet (High-poly vs. LOD 50% vs. LOD 20%, Surface Nets vs. Dual Contouring, Auto-UV textured SDF mesh).

### Phase 7 — Procedural Asset Library, Interactive HTML Viewer & End-to-End Showcase
- **`forge/library/`**:
  - Modular `@register` procedural generators:
    - `arch_building` / `tiled_roof` / `shoji_wall` / `lantern` / `wooden_bridge` (parametric architectural kit).
    - `stylized_humanoid` (parametric rigged base figure with standard skeleton + IK-ready limbs).
    - `stylized_tree` / `rock_cluster` (organic/SDF + instanced foliage).
- **`forge/viewer.py` & `forge/cli.py`**:
  - `forge viewer <scene.json> -o preview.html`: Generates a self-contained interactive HTML viewer (Three.js or inline WebGL) embedding the exported scene/glTF + QA metrics HUD + camera orbit, wireframe/normal/skeleton toggles, and animation playback slider.
- **End-to-End Showcase & Docs**:
  - Create `examples/showcase_edo_pier.json` (and render `showcase_edo_pier.png` + short animated MP4 + interactive HTML viewer + animated `.gltf`) exercising Phases 1–7 together.
  - Update `README.md`, `docs/ARCHITECTURE.md`, and `docs/CLI.md` to reflect all Phase 1–7 capabilities.
  - Run full test suite + Milestone A audit (`>= 98.254`) + reference-free `qa` on the showcase.

## Autonomous Execution Log

- **2026-12-22**: Initialized Phase 4–7 roadmap after merging PR #5 (`21412fe`, 47/47 tests passing).
- **2026-12-22 (Run 1)**: Completed Phase 4 (`forge/anim.py`, quaternion/scale rig support, glTF 2.0 `animations` + morph targets export & `check_gltf` validation, `animate` CLI + `config/phase4_demo.json`, `bind_parts` sub-part prefix fix caught via visual contact sheet QA). 54/54 tests passing.
- **2026-12-22 (Run 2)**: Completed Phase 5 (`render_v2` local point/spot NPR lights, back-to-front sorted alpha transparency, half-res mirrored planar water reflections with ripple distortion, deterministic CPU `forge/post.py` bloom/ink-bleed/grade/washi-grain/vignette, `config/phase5_demo.json`, `tests/test_phase5.py`). 59/59 tests passing (Milestone A preserved); visual QA caught empty-background bloom leak & shoji blowout, both fixed and verified.
- **2026-12-22 (Run 3)**: Completed Phase 6 (`forge/uv.py` box projection & normal-clustered smart UV shelf packing, `forge/lod.py` Garland-Heckbert QEM edge-collapse decimation + `lod` CLI & DSL modifier, `forge/sdf.py` vectorized QEF Dual Contouring with sharp-normal splitting, `forge/ops.py` Hoppe crease-aware Loop subdivision, `config/phase6_demo.json`, `tests/test_phase6.py`). 64/64 tests passing (Milestone A preserved); visual side-by-side comparison verified.
- **2026-12-22 (Run 4)**: Completed Phase 7 (`forge/library/` with 8 parametric generators, offline zero-CDN WebGL `forge/viewer.py` + `viewer` CLI with QA HUD & animation scrubber, end-to-end `examples/showcase_edo_pier.json` verified via PNG/MP4/HTML/animated glTF/QA, `tests/test_phase7.py`, and updated `README.md`, `docs/CLI.md`, `docs/ARCHITECTURE.md`). **67/67 tests passing** (Milestone A preserved).
