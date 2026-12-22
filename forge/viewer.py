"""Self-contained offline interactive HTML5/WebGL viewer generator with QA HUD and animation playback."""

import html
import json
from pathlib import Path

import numpy as np

from .materials import EMISSIVE, PALETTE
from .qa import audit_scene

SCALE_METERS = 0.0032


def _scene_payload(scene, palette, *, skeleton=None, qa_report=None, frames=None, fps=24):
    """Serialize scene meshes, materials, optional skeleton, animation frames, and QA metrics."""
    pal = palette or PALETTE
    all_pts = [p.vertices[:, :3] for p in scene.parts if len(p.vertices)]
    if all_pts:
        cat = np.vstack(all_pts).astype(np.float64)
        lo = cat.min(axis=0)
        hi = cat.max(axis=0)
        center = 0.5 * (lo + hi)
        radius = max(float(np.linalg.norm(hi - lo)) * 0.5 * SCALE_METERS, 0.1)
    else:
        center = np.zeros(3, dtype=np.float64)
        radius = 1.0

    def to_gl(pts):
        p = (np.asarray(pts, dtype=np.float64) - center) * SCALE_METERS
        return np.column_stack([p[:, 0], -p[:, 1], p[:, 2]])

    parts_data = []
    for part in scene.parts:
        if len(part.vertices) == 0 or len(part.faces) == 0:
            continue
        mat = pal.get(part.material, PALETTE.get("cloth"))
        pos_gl = to_gl(part.vertices[:, :3])
        nrm = part.vertices[:, 3:6].astype(np.float64)
        nrm_gl = np.column_stack([nrm[:, 0], -nrm[:, 1], nrm[:, 2]])
        # Flip winding because Y was negated
        faces_gl = part.faces[:, ::-1].astype(np.int32)
        parts_data.append(
            {
                "name": part.name,
                "material": part.material,
                "base": [round(float(c) / 255.0, 4) for c in mat.base],
                "shade": [round(float(c) / 255.0, 4) for c in mat.shade],
                "alpha": round(float(getattr(mat, "alpha", 1.0)), 3),
                "emissive": bool(mat.kind == EMISSIVE),
                "positions": [round(float(v), 5) for v in pos_gl.ravel()],
                "normals": [round(float(v), 4) for v in nrm_gl.ravel()],
                "indices": [int(i) for i in faces_gl.ravel()],
            }
        )

    skel_data = None
    if skeleton is not None:
        joints = to_gl(np.array([b.pos for b in skeleton.bones], dtype=np.float64))
        edges = []
        for idx, b in enumerate(skeleton.bones):
            if b.parent is not None:
                p_idx = skeleton.index[b.parent]
                edges.append([int(p_idx), int(idx)])
        skel_data = {
            "names": [b.name for b in skeleton.bones],
            "joints": [[round(float(x), 5) for x in row] for row in joints],
            "edges": edges,
        }

    anim_data = None
    if frames:
        anim_frames = []
        for f_joints in frames:
            j_gl = to_gl(f_joints)
            anim_frames.append([[round(float(x), 5) for x in row] for row in j_gl])
        anim_data = {"fps": int(fps), "joint_frames": anim_frames}

    return {
        "radius": round(radius, 4),
        "parts": parts_data,
        "skeleton": skel_data,
        "animation": anim_data,
        "qa": qa_report or {},
    }


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: 100%; height: 100%; overflow: hidden; background: #141926; color: #e8ecf4; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  #viewport { width: 100%; height: 100%; display: block; cursor: grab; }
  #viewport:active { cursor: grabbing; }
  .hud { position: fixed; top: 14px; left: 14px; background: rgba(16,22,36,0.86); border: 1px solid rgba(255,255,255,0.12); border-radius: 10px; padding: 12px 14px; min-width: 220px; backdrop-filter: blur(6px); font-size: 12px; line-height: 1.5; }
  .hud h1 { font-size: 14px; font-weight: 600; margin-bottom: 6px; color: #fff; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; margin-left: 6px; }
  .badge.pass { background: #1e6f4c; color: #d5ffe8; }
  .badge.fail { background: #8c2626; color: #ffd9d9; }
  .kv { display: flex; justify-content: space-between; gap: 12px; color: #b8c4d9; }
  .kv b { color: #f2f5fa; font-weight: 500; }
  .controls { position: fixed; top: 14px; right: 14px; display: flex; flex-direction: column; gap: 6px; background: rgba(16,22,36,0.86); border: 1px solid rgba(255,255,255,0.12); border-radius: 10px; padding: 10px; }
  .controls button { background: #24304a; color: #e8ecf4; border: 1px solid rgba(255,255,255,0.14); border-radius: 6px; padding: 6px 10px; font-size: 12px; cursor: pointer; text-align: left; }
  .controls button.active { background: #3b6ea5; border-color: #7cb3f0; color: #fff; }
  .timeline { position: fixed; bottom: 16px; left: 50%; transform: translateX(-50%); display: none; align-items: center; gap: 10px; background: rgba(16,22,36,0.9); border: 1px solid rgba(255,255,255,0.14); border-radius: 999px; padding: 8px 16px; }
  .timeline.visible { display: flex; }
  .timeline button { background: #3b6ea5; color: #fff; border: none; border-radius: 999px; padding: 4px 12px; cursor: pointer; font-size: 12px; }
  .timeline input[type=range] { width: 220px; }
  .hint { position: fixed; bottom: 14px; right: 14px; font-size: 11px; color: #8c9ab3; background: rgba(16,22,36,0.72); padding: 5px 9px; border-radius: 6px; }
</style>
</head>
<body>
<canvas id="viewport"></canvas>
<div class="hud" id="hud"></div>
<div class="controls">
  <button id="btn-shaded" class="active">Shaded (NPR Cel)</button>
  <button id="btn-wire">Wireframe</button>
  <button id="btn-normal">Normals</button>
  <button id="btn-skel">Skeleton</button>
  <button id="btn-reset">Reset Camera</button>
</div>
<div class="timeline" id="timeline">
  <button id="btn-play">Pause</button>
  <input type="range" id="scrubber" min="0" max="1" step="1" value="0">
  <span id="frame-label">0 / 0</span>
</div>
<div class="hint">Drag: Orbit &middot; Scroll: Zoom &middot; Shift+Drag: Pan</div>
<script>
const SCENE = __PAYLOAD__;
(function() {
  const hud = document.getElementById("hud");
  const qa = SCENE.qa || {};
  const passed = qa.passed !== false;
  const badge = `<span class="badge ${passed ? "pass" : "fail"}">${passed ? "QA PASS" : "QA WARN"}</span>`;
  hud.innerHTML = `<h1>__TITLE__ ${badge}</h1>` +
    `<div class="kv"><span>Parts</span><b>${qa.parts ?? SCENE.parts.length}</b></div>` +
    `<div class="kv"><span>Vertices</span><b>${qa.vertices ?? "-"}</b></div>` +
    `<div class="kv"><span>Triangles</span><b>${qa.triangles ?? "-"}</b></div>` +
    `<div class="kv"><span>Non-manifold</span><b>${qa.non_manifold_edges ?? 0}</b></div>` +
    `<div class="kv"><span>Floating</span><b>${(qa.floating_parts || []).length}</b></div>`;

  const canvas = document.getElementById("viewport");
  const gl = canvas.getContext("webgl", { antialias: true, alpha: false });
  if (!gl) {
    hud.innerHTML += `<div style="margin-top:8px;color:#ffb4a2;">WebGL unavailable in this browser.</div>`;
    return;
  }

  let mode = "shaded";
  let showSkel = Boolean(SCENE.skeleton);
  let yaw = -0.38, pitch = 0.28, dist = Math.max(SCENE.radius * 3.1, 0.6);
  let panX = 0, panY = 0;

  const vsSrc = `
    attribute vec3 aPos;
    attribute vec3 aNrm;
    uniform mat4 uMVP;
    varying vec3 vNrm;
    void main() {
      vNrm = normalize(aNrm);
      gl_Position = uMVP * vec4(aPos, 1.0);
    }`;
  const fsSrc = `
    precision mediump float;
    varying vec3 vNrm;
    uniform vec3 uBase;
    uniform vec3 uShade;
    uniform float uAlpha;
    uniform int uEmissive;
    uniform int uMode;
    void main() {
      vec3 n = normalize(vNrm);
      if (uMode == 2) {
        gl_FragColor = vec4(n * 0.5 + 0.5, 1.0);
        return;
      }
      if (uMode == 1) {
        gl_FragColor = vec4(0.75, 0.88, 1.0, 1.0);
        return;
      }
      if (uEmissive == 1) {
        gl_FragColor = vec4(uBase, uAlpha);
        return;
      }
      vec3 L = normalize(vec3(-0.4, 0.72, 0.58));
      float ndl = dot(n, L);
      float band = ndl > 0.12 ? 1.0 : (ndl > -0.15 ? 0.55 : 0.15);
      vec3 col = mix(uShade, uBase, band);
      gl_FragColor = vec4(col, uAlpha);
    }`;

  function compile(type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    return s;
  }
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  gl.useProgram(prog);

  const aPos = gl.getAttribLocation(prog, "aPos");
  const aNrm = gl.getAttribLocation(prog, "aNrm");
  const uMVP = gl.getUniformLocation(prog, "uMVP");
  const uBase = gl.getUniformLocation(prog, "uBase");
  const uShade = gl.getUniformLocation(prog, "uShade");
  const uAlpha = gl.getUniformLocation(prog, "uAlpha");
  const uEmissive = gl.getUniformLocation(prog, "uEmissive");
  const uMode = gl.getUniformLocation(prog, "uMode");

  const gpuParts = SCENE.parts.map(p => {
    const pb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(p.positions), gl.STATIC_DRAW);
    const nb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, nb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(p.normals), gl.STATIC_DRAW);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    const use32 = p.positions.length / 3 > 65535;
    if (use32) gl.getExtension("OES_element_index_uint");
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, use32 ? new Uint32Array(p.indices) : new Uint16Array(p.indices), gl.STATIC_DRAW);
    const wireIdx = [];
    for (let i = 0; i < p.indices.length; i += 3) {
      wireIdx.push(p.indices[i], p.indices[i+1], p.indices[i+1], p.indices[i+2], p.indices[i+2], p.indices[i]);
    }
    const wb = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, wb);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, use32 ? new Uint32Array(wireIdx) : new Uint16Array(wireIdx), gl.STATIC_DRAW);
    return { meta: p, pb, nb, ib, wb, count: p.indices.length, wcount: wireIdx.length, idxType: use32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT };
  });

  const skelBuf = gl.createBuffer();
  const skelNrmBuf = gl.createBuffer();

  function mat4Mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++)
      for (let r = 0; r < 4; r++)
        o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
    return o;
  }
  function perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
  }
  function lookAt(eye, target, up) {
    const sub = (a,b) => [a[0]-b[0],a[1]-b[1],a[2]-b[2]];
    const norm = v => { const l = Math.hypot(v[0],v[1],v[2])||1; return [v[0]/l,v[1]/l,v[2]/l]; };
    const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
    const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
    const z = norm(sub(eye, target)), x = norm(cross(up, z)), y = cross(z, x);
    return new Float32Array([x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0, -dot(x,eye),-dot(y,eye),-dot(z,eye),1]);
  }

  let animFrame = 0, playing = true, lastT = 0;
  const tl = document.getElementById("timeline");
  const scrub = document.getElementById("scrubber");
  const flabel = document.getElementById("frame-label");
  const playBtn = document.getElementById("btn-play");
  if (SCENE.animation && SCENE.animation.joint_frames.length > 1) {
    tl.classList.add("visible");
    scrub.max = String(SCENE.animation.joint_frames.length - 1);
    playBtn.onclick = () => { playing = !playing; playBtn.textContent = playing ? "Pause" : "Play"; };
    scrub.oninput = () => { animFrame = Number(scrub.value); playing = false; playBtn.textContent = "Play"; };
  }

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.floor(window.innerWidth * dpr));
    canvas.height = Math.max(1, Math.floor(window.innerHeight * dpr));
    gl.viewport(0, 0, canvas.width, canvas.height);
  }
  window.addEventListener("resize", resize);
  resize();

  let dragging = false, lx = 0, ly = 0;
  canvas.addEventListener("mousedown", e => { dragging = true; lx = e.clientX; ly = e.clientY; });
  window.addEventListener("mouseup", () => { dragging = false; });
  window.addEventListener("mousemove", e => {
    if (!dragging) return;
    const dx = e.clientX - lx, dy = e.clientY - ly;
    lx = e.clientX; ly = e.clientY;
    if (e.shiftKey) { panX -= dx * dist * 0.0015; panY += dy * dist * 0.0015; }
    else { yaw -= dx * 0.008; pitch = Math.max(-1.45, Math.min(1.45, pitch + dy * 0.008)); }
  });
  canvas.addEventListener("wheel", e => { e.preventDefault(); dist = Math.max(0.15, dist * (1 + e.deltaY * 0.001)); }, { passive: false });

  function setMode(m) {
    mode = m;
    ["shaded","wire","normal"].forEach(k => document.getElementById("btn-" + k).classList.toggle("active", k === m));
  }
  document.getElementById("btn-shaded").onclick = () => setMode("shaded");
  document.getElementById("btn-wire").onclick = () => setMode("wire");
  document.getElementById("btn-normal").onclick = () => setMode("normal");
  const skelBtn = document.getElementById("btn-skel");
  skelBtn.classList.toggle("active", showSkel);
  skelBtn.onclick = () => { showSkel = !showSkel; skelBtn.classList.toggle("active", showSkel); };
  document.getElementById("btn-reset").onclick = () => { yaw = -0.38; pitch = 0.28; dist = Math.max(SCENE.radius * 3.1, 0.6); panX = 0; panY = 0; };

  function draw(now) {
    if (SCENE.animation && SCENE.animation.joint_frames.length > 1) {
      if (playing && now - lastT > 1000 / (SCENE.animation.fps || 12)) {
        lastT = now;
        animFrame = (animFrame + 1) % SCENE.animation.joint_frames.length;
        scrub.value = String(animFrame);
      }
      flabel.textContent = `${animFrame + 1} / ${SCENE.animation.joint_frames.length}`;
    }

    gl.clearColor(0.08, 0.10, 0.16, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    const eye = [panX + dist * Math.cos(pitch) * Math.sin(yaw), panY + dist * Math.sin(pitch), dist * Math.cos(pitch) * Math.cos(yaw)];
    const mvp = mat4Mul(perspective(0.72, canvas.width / canvas.height, 0.01, 200.0), lookAt(eye, [panX, panY, 0], [0, 1, 0]));
    gl.uniformMatrix4fv(uMVP, false, mvp);

    const modeInt = mode === "wire" ? 1 : (mode === "normal" ? 2 : 0);
    gl.uniform1i(uMode, modeInt);

    const ordered = gpuParts.slice().sort((a, b) => (a.meta.alpha < 0.99 ? 1 : 0) - (b.meta.alpha < 0.99 ? 1 : 0));
    for (const gp of ordered) {
      gl.depthMask(gp.meta.alpha >= 0.99);
      gl.uniform3fv(uBase, gp.meta.base);
      gl.uniform3fv(uShade, gp.meta.shade);
      gl.uniform1f(uAlpha, gp.meta.alpha);
      gl.uniform1i(uEmissive, gp.meta.emissive ? 1 : 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, gp.pb);
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, gp.nb);
      gl.enableVertexAttribArray(aNrm);
      gl.vertexAttribPointer(aNrm, 3, gl.FLOAT, false, 0, 0);
      if (mode === "wire") {
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gp.wb);
        gl.drawElements(gl.LINES, gp.wcount, gp.idxType, 0);
      } else {
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gp.ib);
        gl.drawElements(gl.TRIANGLES, gp.count, gp.idxType, 0);
      }
    }
    gl.depthMask(true);

    if (showSkel && SCENE.skeleton && SCENE.skeleton.edges.length > 0) {
      gl.disable(gl.DEPTH_TEST);
      const joints = (SCENE.animation && SCENE.animation.joint_frames.length)
        ? SCENE.animation.joint_frames[animFrame]
        : SCENE.skeleton.joints;
      const linePos = [];
      const lineNrm = [];
      for (const [a, b] of SCENE.skeleton.edges) {
        linePos.push(...joints[a], ...joints[b]);
        lineNrm.push(0, 1, 0, 0, 1, 0);
      }
      gl.uniform1i(uMode, 0);
      gl.uniform1i(uEmissive, 1);
      gl.uniform3fv(uBase, [1.0, 0.85, 0.25]);
      gl.uniform1f(uAlpha, 1.0);
      gl.bindBuffer(gl.ARRAY_BUFFER, skelBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(linePos), gl.DYNAMIC_DRAW);
      gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, skelNrmBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lineNrm), gl.DYNAMIC_DRAW);
      gl.vertexAttribPointer(aNrm, 3, gl.FLOAT, false, 0, 0);
      gl.drawArrays(gl.LINES, 0, linePos.length / 3);
    }
    requestAnimationFrame(draw);
  }
  requestAnimationFrame(draw);
})();
</script>
</body>
</html>
"""


def build_viewer_html(recipe, out, *, clip_name=None, title=None):
    """Build a self-contained offline interactive HTML viewer for a Recipe."""
    from .anim import parse_animation_spec
    from .dsl import build_scene_with_rig

    out_path = Path(out)
    if out_path.suffix.lower() != ".html":
        raise ValueError("Viewer output must have a .html extension")

    skeleton = None
    joint_frames = None
    anim_fps = 24
    if recipe.subject == "scene":
        has_anim = recipe.animation is not None
        scene, skeleton, _binding = build_scene_with_rig(
            recipe.scene_spec,
            palette=recipe.palette,
            base_dir=recipe.base_dir,
            apply_pose=not has_anim,
        )
        if has_anim and skeleton is not None:
            anim_fps, clips = parse_animation_spec(recipe.animation)
            chosen = clips[clip_name] if clip_name and clip_name in clips else next(iter(clips.values()))
            n_frames = min(24, max(2, int(round(chosen.duration * anim_fps))))
            joint_frames = []
            for fi in range(n_frames):
                t = chosen.duration * (fi / max(1, n_frames - 1))
                state = chosen.evaluate(t, skeleton)
                mats, _ = skeleton.pose_matrices(
                    rotations_quat=state.rotations_quat,
                    translations=state.translations,
                    scales=state.scales,
                )
                pts = np.array([mats[i][:3, 3] for i in range(len(skeleton.bones))], dtype=np.float64)
                joint_frames.append(pts)
    else:
        scene = recipe.scene()

    qa_report = audit_scene(scene, palette=recipe.palette, check_silhouette=False, base_dir=recipe.base_dir)
    payload = _scene_payload(
        scene,
        recipe.palette,
        skeleton=skeleton,
        qa_report=qa_report,
        frames=joint_frames,
        fps=anim_fps,
    )
    safe_title = html.escape(title or f"Asset Forge Viewer · {recipe.subject}")
    doc = _HTML_TEMPLATE.replace("__TITLE__", safe_title).replace(
        "__PAYLOAD__", json.dumps(payload, separators=(",", ":"))
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    return {
        "viewer": str(out_path),
        "bytes": len(doc.encode("utf-8")),
        "parts": len(payload["parts"]),
        "has_skeleton": skeleton is not None,
        "animation_frames": len(joint_frames) if joint_frames else 0,
        "qa_passed": bool(qa_report.get("passed", True)),
    }
