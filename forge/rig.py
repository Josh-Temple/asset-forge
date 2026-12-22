"""Lightweight skeleton hierarchy, LBS/DQS skinning, auto-binding, and blendshapes."""

from dataclasses import dataclass

import numpy as np

from .geometry import Scene, Surface, euler, unit
from .io import _compute_normals, _compute_tangents


@dataclass(frozen=True)
class Bone:
    name: str
    parent: str | None = None
    pos: tuple = (0.0, 0.0, 0.0)  # World-space rest position in Forge coordinates
    rot: tuple = (0.0, 0.0, 0.0)  # Local rest Euler rotation in degrees


def _mat4(rot3, pos3):
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rot3
    m[:3, 3] = pos3
    return m


def _mat3_to_quat(R):
    """Convert a 3x3 rotation matrix to unit quaternion (w, x, y, z)."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / max(1e-12, float(np.linalg.norm(q)))


def _quat_to_mat3(q):
    """Convert unit quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def _mat4_to_dq(M):
    """Convert rigid 4x4 transform matrix M to dual quaternion (qr, qd), each (w, x, y, z)."""
    qr = _mat3_to_quat(M[:3, :3])
    t = M[:3, 3]
    qt = np.array([0.0, t[0], t[1], t[2]], dtype=np.float64)
    qd = 0.5 * _quat_mul(qt, qr)
    return qr, qd


class Skeleton:
    """Hierarchical bone rig supporting rest pose, FK posing, and inverse bind matrices."""

    def __init__(self, bones):
        if not bones:
            raise ValueError("Skeleton requires at least 1 bone")
        self.bones = list(bones)
        self.index = {}
        for i, b in enumerate(self.bones):
            if b.name in self.index:
                raise ValueError(f"Duplicate bone name: {b.name}")
            self.index[b.name] = i
        self.parents = []
        for i, b in enumerate(self.bones):
            if b.parent is None:
                self.parents.append(-1)
            else:
                if b.parent not in self.index:
                    raise ValueError(f"Unknown parent bone {b.parent!r} for {b.name!r}")
                p_idx = self.index[b.parent]
                if p_idx >= i:
                    raise ValueError(f"Parent bone {b.parent!r} must precede child {b.name!r}")
                self.parents.append(p_idx)

        self.rest_world = np.zeros((len(self.bones), 4, 4), dtype=np.float64)
        self.local_rest_pos = np.zeros((len(self.bones), 3), dtype=np.float64)
        for i, b in enumerate(self.bones):
            p = self.parents[i]
            wpos = np.asarray(b.pos, dtype=np.float64)
            rot = euler(*b.rot) if any(b.rot) else np.eye(3, dtype=np.float64)
            if p < 0:
                self.local_rest_pos[i] = wpos
                self.rest_world[i] = _mat4(rot, wpos)
            else:
                pw = self.rest_world[p]
                lpos = np.linalg.solve(pw[:3, :3], wpos - pw[:3, 3])
                self.local_rest_pos[i] = lpos
                self.rest_world[i] = pw @ _mat4(rot, lpos)
        self.inv_bind = np.linalg.inv(self.rest_world)

    def pose_matrices(self, rotations=None, translations=None, *, rotations_quat=None, scales=None):
        """Compute (pose_world, skin_matrices) for per-bone Euler/quat rotations, offsets, and scales."""
        rots = rotations or {}
        qrots = rotations_quat or {}
        trans = translations or {}
        scs = scales or {}
        for name in set(rots) | set(qrots) | set(trans) | set(scs):
            if name not in self.index:
                raise ValueError(f"Unknown bone in pose: {name!r}")
        world = np.zeros_like(self.rest_world)
        for i, b in enumerate(self.bones):
            base_rot = euler(*b.rot) if any(b.rot) else np.eye(3, dtype=np.float64)
            if b.name in qrots:
                delta_rot = _quat_to_mat3(qrots[b.name])
            elif b.name in rots:
                delta_rot = euler(*rots[b.name])
            else:
                delta_rot = np.eye(3, dtype=np.float64)
            lrot = base_rot @ delta_rot
            if b.name in scs:
                s = np.asarray(scs[b.name], dtype=np.float64)
                lrot = lrot * s[None, :]
            lpos = self.local_rest_pos[i] + np.asarray(trans.get(b.name, (0, 0, 0)), dtype=np.float64)
            local = _mat4(lrot, lpos)
            p = self.parents[i]
            world[i] = local if p < 0 else (world[p] @ local)
        skin = world @ self.inv_bind
        return world, skin

    def segments(self):
        """Return (a, b) world-space segment endpoints per bone for distance-based auto-binding."""
        children = [[] for _ in self.bones]
        for i, p in enumerate(self.parents):
            if p >= 0:
                children[p].append(i)
        segs = []
        for i, b in enumerate(self.bones):
            head = self.rest_world[i, :3, 3]
            if children[i]:
                tail = np.mean([self.rest_world[c, :3, 3] for c in children[i]], axis=0)
            elif self.parents[i] >= 0:
                parent_pos = self.rest_world[self.parents[i], :3, 3]
                delta = head - parent_pos
                tail = head + delta * 0.5
            else:
                tail = head
            segs.append((head, tail))
        return segs


@dataclass
class SkinBinding:
    """Per-part joint indices (N, 4) uint16 and weights (N, 4) float32 matching Scene.parts order."""

    joints: list  # list[np.ndarray] shape (N, 4) uint16
    weights: list  # list[np.ndarray] shape (N, 4) float32


def _point_to_segment_dist(pts, a, b):
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return np.linalg.norm(pts - a, axis=-1)
    t = np.clip(np.sum((pts - a) * ab, axis=-1) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(pts - proj, axis=-1)


def bind_auto(scene, skeleton, *, falloff=2.5, eps=1.0):
    """Automatically bind every surface vertex to up to 4 nearest bones by inverse-distance weight."""
    segs = skeleton.segments()
    nb = len(skeleton.bones)
    k_max = min(4, nb)
    all_joints, all_weights = [], []
    for part in scene.parts:
        pts = part.vertices[:, :3].astype(np.float64)
        dists = np.stack([_point_to_segment_dist(pts, a, b) for a, b in segs], axis=1)  # (N, B)
        raw_w = 1.0 / np.power(dists + float(eps), float(falloff))
        order = np.argsort(-raw_w, axis=1)[:, :k_max]
        top_w = np.take_along_axis(raw_w, order, axis=1)
        top_w /= np.maximum(top_w.sum(axis=1, keepdims=True), 1e-12)
        j = np.zeros((len(pts), 4), dtype=np.uint16)
        w = np.zeros((len(pts), 4), dtype=np.float32)
        j[:, :k_max] = order.astype(np.uint16)
        w[:, :k_max] = top_w.astype(np.float32)
        all_joints.append(j)
        all_weights.append(w)
    return SkinBinding(all_joints, all_weights)


def bind_parts(scene, skeleton, part_map, *, default_bone=None):
    """Rigidly bind each scene part by name to a bone in skeleton."""
    fallback = default_bone or skeleton.bones[0].name
    if fallback not in skeleton.index:
        raise ValueError(f"Unknown default bone: {fallback!r}")
    all_joints, all_weights = [], []
    # Sort keys longest-first so prefix matches for sub-parts (e.g. foo_cap0 -> foo) are unambiguous.
    sorted_keys = sorted(part_map.keys(), key=len, reverse=True)
    for part in scene.parts:
        bname = part_map.get(part.name)
        if bname is None:
            for key in sorted_keys:
                if part.name.startswith(key + "_"):
                    bname = part_map[key]
                    break
        if bname is None:
            bname = fallback
        if bname not in skeleton.index:
            raise ValueError(f"Unknown bone {bname!r} for part {part.name!r}")
        bi = skeleton.index[bname]
        n = len(part.vertices)
        j = np.zeros((n, 4), dtype=np.uint16)
        w = np.zeros((n, 4), dtype=np.float32)
        j[:, 0] = bi
        w[:, 0] = 1.0
        all_joints.append(j)
        all_weights.append(w)
    return SkinBinding(all_joints, all_weights)


def skin_scene(
    scene,
    skeleton,
    binding,
    *,
    rotations=None,
    translations=None,
    rotations_quat=None,
    scales=None,
    method="lbs",
):
    """Deform a Scene with LBS or DQS skinning and return a new posed Scene."""
    if method not in ("lbs", "dqs"):
        raise ValueError(f"Unknown skinning method: {method!r} (expected 'lbs' or 'dqs')")
    _, skin_mats = skeleton.pose_matrices(
        rotations, translations, rotations_quat=rotations_quat, scales=scales
    )
    if method == "dqs" and scales:
        # DQS is strictly rigid; fall back to LBS when non-uniform scale is active.
        method = "lbs"
    if method == "dqs":
        dqs = [_mat4_to_dq(m) for m in skin_mats]
        qr_all = np.stack([q[0] for q in dqs], axis=0)  # (B, 4)
        qd_all = np.stack([q[1] for q in dqs], axis=0)  # (B, 4)

    out = Scene()
    for part, j_arr, w_arr in zip(scene.parts, binding.joints, binding.weights):
        v = part.vertices.copy()
        p0 = v[:, :3].astype(np.float64)
        n0 = v[:, 3:6].astype(np.float64)
        t0 = part.tangent.astype(np.float64)
        n_verts = len(p0)

        if method == "lbs":
            p_out = np.zeros_like(p0)
            n_out = np.zeros_like(n0)
            t_out = np.zeros_like(t0)
            for k in range(4):
                wk = w_arr[:, k].astype(np.float64)
                if not np.any(wk > 0):
                    continue
                mats = skin_mats[j_arr[:, k]]  # (N, 4, 4)
                rot = mats[:, :3, :3]
                tr = mats[:, :3, 3]
                p_out += wk[:, None] * (np.einsum("nij,nj->ni", rot, p0) + tr)
                n_out += wk[:, None] * np.einsum("nij,nj->ni", rot, n0)
                t_out += wk[:, None] * np.einsum("nij,nj->ni", rot, t0)
        else:
            # Dual Quaternion Skinning with antipodality sign alignment.
            qr = np.zeros((n_verts, 4), dtype=np.float64)
            qd = np.zeros((n_verts, 4), dtype=np.float64)
            ref = qr_all[j_arr[:, 0]]
            for k in range(4):
                wk = w_arr[:, k].astype(np.float64)
                if not np.any(wk > 0):
                    continue
                qk_r = qr_all[j_arr[:, k]]
                qk_d = qd_all[j_arr[:, k]]
                sign = np.where(np.sum(ref * qk_r, axis=1) < 0.0, -1.0, 1.0)
                w_signed = (wk * sign)[:, None]
                qr += w_signed * qk_r
                qd += w_signed * qk_d
            norm = np.maximum(np.linalg.norm(qr, axis=1, keepdims=True), 1e-12)
            qr /= norm
            qd /= norm

            rw = qr[:, 0:1]
            rv = qr[:, 1:4]
            dw = qd[:, 0:1]
            dv = qd[:, 1:4]

            def qrot(vec):
                c1 = np.cross(rv, vec)
                return vec + 2.0 * (rw * c1 + np.cross(rv, c1))

            trans = 2.0 * (rw * dv - dw * rv + np.cross(rv, dv))
            p_out = qrot(p0) + trans
            n_out = qrot(n0)
            t_out = qrot(t0)

        v[:, :3] = p_out.astype(np.float32)
        v[:, 3:6] = unit(n_out).astype(np.float32)
        t_new = unit(t_out).astype(np.float32)
        out.parts.append(Surface(part.name, part.material, v, part.faces.copy(), t_new))
    return out


@dataclass
class MorphTarget:
    """Vertex position delta per part name (or part index)."""

    name: str
    deltas: dict  # dict[str | int, np.ndarray] shape (N, 3)


def apply_morphs(scene, targets, weights):
    """Blend morph targets onto a copy of scene and recompute affected smooth normals."""
    out = Scene()
    tmap = {t.name: t for t in targets}
    for name in weights:
        if name not in tmap:
            raise ValueError(f"Unknown morph target: {name!r}")
    for idx, part in enumerate(scene.parts):
        v = part.vertices.copy()
        changed = False
        for mname, w in weights.items():
            w = float(w)
            if abs(w) < 1e-9:
                continue
            target = tmap[mname]
            delta = target.deltas.get(part.name)
            if delta is None:
                delta = target.deltas.get(idx)
            if delta is not None:
                d = np.asarray(delta, dtype=np.float32)
                if d.shape != (len(v), 3):
                    raise ValueError(f"Morph {mname!r} delta shape mismatch for {part.name!r}")
                v[:, :3] += w * d
                changed = True
        if changed:
            nrm = _compute_normals(v[:, :3], part.faces)
            v[:, 3:6] = nrm
            tan = _compute_tangents(nrm)
        else:
            tan = part.tangent.copy()
        out.parts.append(Surface(part.name, part.material, v, part.faces.copy(), tan))
    return out
