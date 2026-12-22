"""Animation timeline, keyframe interpolation, 2-bone IK, spring secondary motion, and glTF baking."""

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import euler
from .rig import _mat3_to_quat, _quat_mul, _quat_to_mat3

VALID_PATHS = ("translation", "rotation", "scale", "weights", "camera")
VALID_INTERP = ("STEP", "LINEAR", "CUBIC")
CAMERA_PROPS = ("yaw", "pitch", "roll", "scale", "fov", "distance", "near", "center", "shift")


def quat_normalize(q):
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_conj(q):
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_from_euler(rx, ry, rz):
    """Convert Forge Euler degrees (rx, ry, rz) to unit quaternion (w, x, y, z)."""
    return _mat3_to_quat(euler(rx, ry, rz))


def quat_slerp(q0, q1, u):
    """Shortest-path spherical linear interpolation between unit quaternions (w, x, y, z)."""
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    u = float(np.clip(u, 0.0, 1.0))
    if dot > 0.9995:
        return quat_normalize((1.0 - u) * q0 + u * q1)
    theta0 = math.acos(max(-1.0, min(1.0, dot)))
    sin0 = math.sin(theta0)
    s0 = math.sin((1.0 - u) * theta0) / sin0
    s1 = math.sin(u * theta0) / sin0
    return quat_normalize(s0 * q0 + s1 * q1)


def quat_from_two_vectors(u, v):
    """Shortest-arc unit quaternion (w, x, y, z) rotating unit vector u onto unit vector v."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u = u / nu
    v = v / nv
    dot = float(np.dot(u, v))
    if dot >= 1.0 - 1e-10:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if dot <= -1.0 + 1e-10:
        # 180-degree rotation around any orthogonal axis.
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(u, ortho)
        axis /= max(1e-12, float(np.linalg.norm(axis)))
        return np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float64)
    cross = np.cross(u, v)
    return quat_normalize(np.array([1.0 + dot, cross[0], cross[1], cross[2]], dtype=np.float64))


def forge_quat_to_gltf(q):
    """Convert Forge unit quaternion (w, x, y, z) to glTF [x, y, z, w] under Y-flip conjugation."""
    w, x, y, z = quat_normalize(q)
    # Conjugating by S = diag(1, -1, 1) (det -1) yields R_gltf = S R S -> quat (w, -x, y, -z).
    out = np.array([-x, y, -z, w], dtype=np.float64)
    return out / max(1e-12, float(np.linalg.norm(out)))


def _catmull_rom(p0, p1, p2, p3, t):
    """Uniform cubic Hermite / Catmull-Rom evaluation on segment [p1, p2] at t in [0, 1]."""
    t2 = t * t
    t3 = t2 * t
    m1 = 0.5 * (p2 - p0)
    m2 = 0.5 * (p3 - p1)
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2


@dataclass
class Track:
    """Keyframe channel for a bone TRS, morph weight, or camera property."""

    target: str
    path: str
    times: np.ndarray
    values: np.ndarray
    interpolation: str = "LINEAR"

    def __post_init__(self):
        if not isinstance(self.target, str) or not self.target:
            raise ValueError("Track target must be a non-empty string")
        if self.path not in VALID_PATHS:
            raise ValueError(f"Unknown track path: {self.path!r}")
        if self.interpolation not in VALID_INTERP:
            raise ValueError(f"Unknown interpolation: {self.interpolation!r}")
        t = np.asarray(self.times, dtype=np.float64)
        if t.ndim != 1 or len(t) == 0 or not np.isfinite(t).all():
            raise ValueError("Track times must be a non-empty 1D finite array")
        if len(t) > 1 and not np.all(np.diff(t) > 0):
            raise ValueError("Track times must be strictly increasing")
        if t[0] < 0.0:
            raise ValueError("Track times must be >= 0")
        v = np.asarray(self.values, dtype=np.float64)
        if len(v) != len(t) or not np.isfinite(v).all():
            raise ValueError("Track values must match times length and be finite")
        if self.path == "rotation":
            if v.ndim == 2 and v.shape[1] == 3:
                v = np.stack([quat_from_euler(*row) for row in v], axis=0)
            elif v.ndim == 2 and v.shape[1] == 4:
                v = np.stack([quat_normalize(row) for row in v], axis=0)
            else:
                raise ValueError("Rotation track values must be Nx3 Euler deg or Nx4 quaternions")
        elif self.path in ("translation", "scale"):
            if v.ndim != 2 or v.shape[1] != 3:
                raise ValueError(f"{self.path} track values must have shape (N, 3)")
        elif self.path == "weights":
            if v.ndim == 1:
                v = v[:, None]
            if v.ndim != 2 or v.shape[1] < 1:
                raise ValueError("weights track values must be 1D or 2D")
        elif self.path == "camera":
            if self.target not in CAMERA_PROPS:
                raise ValueError(f"Unknown camera track property: {self.target!r}")
        self.times = t
        self.values = v

    @property
    def duration(self):
        return float(self.times[-1])

    def evaluate(self, time_sec):
        t = float(time_sec)
        if t <= self.times[0] or len(self.times) == 1:
            return self.values[0].copy() if isinstance(self.values[0], np.ndarray) else float(self.values[0])
        if t >= self.times[-1]:
            return self.values[-1].copy() if isinstance(self.values[-1], np.ndarray) else float(self.values[-1])

        idx = int(np.searchsorted(self.times, t, side="right")) - 1
        idx = max(0, min(idx, len(self.times) - 2))
        if self.interpolation == "STEP":
            return self.values[idx].copy() if isinstance(self.values[idx], np.ndarray) else float(self.values[idx])

        dt = self.times[idx + 1] - self.times[idx]
        u = (t - self.times[idx]) / max(dt, 1e-12)

        if self.path == "rotation":
            if self.interpolation == "LINEAR" or len(self.times) == 2:
                return quat_slerp(self.values[idx], self.values[idx + 1], u)
            i0 = max(0, idx - 1)
            i3 = min(len(self.times) - 1, idx + 2)
            q1 = self.values[idx]
            q2 = self.values[idx + 1]
            if float(np.dot(q1, q2)) < 0.0:
                q2 = -q2
            q0 = self.values[i0]
            if float(np.dot(q0, q1)) < 0.0:
                q0 = -q0
            q3 = self.values[i3]
            if float(np.dot(q2, q3)) < 0.0:
                q3 = -q3
            return quat_normalize(_catmull_rom(q0, q1, q2, q3, u))

        if self.interpolation == "LINEAR" or len(self.times) == 2:
            val = (1.0 - u) * self.values[idx] + u * self.values[idx + 1]
        else:
            i0 = max(0, idx - 1)
            i3 = min(len(self.times) - 1, idx + 2)
            val = _catmull_rom(self.values[i0], self.values[idx], self.values[idx + 1], self.values[i3], u)
        return val.copy() if isinstance(val, np.ndarray) else float(val)


def solve_two_bone_ik(root_pos, mid_pos, end_pos, target_pos, pole_pos=None):
    """Analytic 2-bone IK solver in world space.

    Returns (new_mid_pos, new_end_pos, q_upper_world, q_lower_world) where q_* are
    world-space delta unit quaternions (w, x, y, z) rotating the rest/current limb
    segments onto the solved IK configuration.
    """
    p0 = np.asarray(root_pos, dtype=np.float64)
    p1 = np.asarray(mid_pos, dtype=np.float64)
    p2 = np.asarray(end_pos, dtype=np.float64)
    tgt = np.asarray(target_pos, dtype=np.float64)

    v1 = p1 - p0
    v2 = p2 - p1
    l1 = float(np.linalg.norm(v1))
    l2 = float(np.linalg.norm(v2))
    if l1 < 1e-8 or l2 < 1e-8:
        ident = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return p1.copy(), p2.copy(), ident, ident

    to_tgt = tgt - p0
    raw_dist = float(np.linalg.norm(to_tgt))
    eps = 1e-5 * (l1 + l2)
    min_dist = abs(l1 - l2) + eps
    max_dist = (l1 + l2) - eps
    dist = max(min_dist, min(max_dist, raw_dist))

    if raw_dist < 1e-10:
        dir_t = v1 / l1
    else:
        dir_t = to_tgt / raw_dist

    # Determine bend plane normal / pole direction orthogonal to dir_t.
    if pole_pos is not None:
        pole_vec = np.asarray(pole_pos, dtype=np.float64) - p0
    else:
        pole_vec = v1
    bend_dir = pole_vec - float(np.dot(pole_vec, dir_t)) * dir_t
    bn = float(np.linalg.norm(bend_dir))
    if bn < 1e-8:
        ref = np.array([0.0, 0.0, 1.0]) if abs(dir_t[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        bend_dir = ref - float(np.dot(ref, dir_t)) * dir_t
        bn = float(np.linalg.norm(bend_dir))
    bend_dir /= max(bn, 1e-12)

    # Law of cosines for upper-bone angle relative to dir_t.
    cos_a = (l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)
    cos_a = max(-1.0, min(1.0, cos_a))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

    new_v1 = l1 * (cos_a * dir_t + sin_a * bend_dir)
    new_mid = p0 + new_v1
    new_end = p0 + dist * dir_t
    new_v2 = new_end - new_mid

    q_upper = quat_from_two_vectors(v1, new_v1)
    r_upper = _quat_to_mat3(q_upper)
    v2_after_upper = r_upper @ v2
    q_lower = quat_from_two_vectors(v2_after_upper, new_v2)
    return new_mid, new_end, q_upper, q_lower


@dataclass
class IKConstraint:
    """Declarative 2-bone IK target bound to three bones in a Skeleton."""

    upper_bone: str
    lower_bone: str
    end_bone: str
    target: tuple  # (x, y, z) static target in Forge world space (or overridden by track)
    pole: tuple | None = None
    weight: float = 1.0
    target_track: Track | None = None


def apply_two_bone_ik(skeleton, rotations_quat, translations, constraint, time_sec=0.0):
    """Apply an IKConstraint in-place to rotations_quat (dict[bone -> unit quat])."""
    w = float(np.clip(constraint.weight, 0.0, 1.0))
    if w <= 1e-6:
        return
    iu = skeleton.index[constraint.upper_bone]
    il = skeleton.index[constraint.lower_bone]
    ie = skeleton.index[constraint.end_bone]

    world, _ = skeleton.pose_matrices(rotations_quat=rotations_quat, translations=translations)
    p0 = world[iu, :3, 3]
    p1 = world[il, :3, 3]
    p2 = world[ie, :3, 3]
    tgt = constraint.target_track.evaluate(time_sec) if constraint.target_track is not None else constraint.target

    _, _, q_upper_w, q_lower_w = solve_two_bone_ik(p0, p1, p2, tgt, pole_pos=constraint.pole)

    # Convert world delta rotation into each bone's local delta quaternion.
    r_upper_w = _quat_to_mat3(q_upper_w)
    r_curr_u = world[iu, :3, :3]
    r_desired_u = r_upper_w @ r_curr_u
    pu = skeleton.parents[iu]
    r_parent_u = world[pu, :3, :3] if pu >= 0 else np.eye(3, dtype=np.float64)
    base_u = euler(*skeleton.bones[iu].rot) if any(skeleton.bones[iu].rot) else np.eye(3, dtype=np.float64)
    delta_u = base_u.T @ r_parent_u.T @ r_desired_u
    q_u_new = _mat3_to_quat(delta_u)
    q_u_old = rotations_quat.get(constraint.upper_bone, np.array([1.0, 0.0, 0.0, 0.0]))
    rotations_quat[constraint.upper_bone] = quat_slerp(q_u_old, q_u_new, w)

    # Recompute FK after upper rotation so lower bone's parent world transform is exact.
    world2, _ = skeleton.pose_matrices(rotations_quat=rotations_quat, translations=translations)
    r_lower_w = _quat_to_mat3(q_lower_w)
    r_curr_l = world2[il, :3, :3]
    r_desired_l = r_lower_w @ r_curr_l
    pl = skeleton.parents[il]
    r_parent_l = world2[pl, :3, :3] if pl >= 0 else np.eye(3, dtype=np.float64)
    base_l = euler(*skeleton.bones[il].rot) if any(skeleton.bones[il].rot) else np.eye(3, dtype=np.float64)
    delta_l = base_l.T @ r_parent_l.T @ r_desired_l
    q_l_new = _mat3_to_quat(delta_l)
    q_l_old = rotations_quat.get(constraint.lower_bone, np.array([1.0, 0.0, 0.0, 0.0]))
    rotations_quat[constraint.lower_bone] = quat_slerp(q_l_old, q_l_new, w)


class SpringChain:
    """Deterministic sub-stepped spring-damper solver for secondary bone motion."""

    def __init__(
        self,
        bones,
        *,
        stiffness=120.0,
        damping=14.0,
        gravity=(0.0, 98.0, 0.0),
        wind=(0.0, 0.0, 0.0),
        substeps=4,
        max_angle_deg=55.0,
        tail_length=20.0,
    ):
        if not bones:
            raise ValueError("SpringChain requires at least 1 bone")
        self.bones = list(bones)
        self.stiffness = float(stiffness)
        self.damping = float(damping)
        self.gravity = np.asarray(gravity, dtype=np.float64)
        self.wind = np.asarray(wind, dtype=np.float64)
        self.substeps = max(1, int(substeps))
        self.max_angle_rad = math.radians(float(max_angle_deg))
        self.tail_length = float(tail_length)
        self._pos = None
        self._vel = None
        self._rest_dirs = None
        self._lengths = None

    def reset(self):
        self._pos = None
        self._vel = None

    def _init_state(self, skeleton):
        self._pos = []
        self._vel = []
        self._rest_dirs = []
        self._lengths = []
        segs = skeleton.segments()
        for idx_in_chain, bname in enumerate(self.bones):
            bi = skeleton.index[bname]
            head = skeleton.rest_world[bi, :3, 3]
            if idx_in_chain + 1 < len(self.bones):
                nxt = skeleton.index[self.bones[idx_in_chain + 1]]
                tail = skeleton.rest_world[nxt, :3, 3]
            else:
                _, seg_tail = segs[bi]
                tail = seg_tail if float(np.linalg.norm(seg_tail - head)) > 1e-4 else head + np.array([0.0, self.tail_length, 0.0])
            vec = tail - head
            length = max(1e-3, float(np.linalg.norm(vec)))
            # Local rest direction in bone's rest frame.
            local_dir = skeleton.rest_world[bi, :3, :3].T @ (vec / length)
            self._pos.append(tail.copy())
            self._vel.append(np.zeros(3, dtype=np.float64))
            self._rest_dirs.append(local_dir)
            self._lengths.append(length)

    def step(self, dt, skeleton, rotations_quat, translations):
        """Advance spring chain by dt seconds and update rotations_quat in-place."""
        if self._pos is None:
            self._init_state(skeleton)
        dt = max(0.0, float(dt))
        sub_dt = dt / self.substeps if dt > 0.0 else 0.0

        for k, bname in enumerate(self.bones):
            bi = skeleton.index[bname]
            world, _ = skeleton.pose_matrices(rotations_quat=rotations_quat, translations=translations)
            head = world[bi, :3, 3]
            r_bone = world[bi, :3, :3]
            rest_dir_world = r_bone @ self._rest_dirs[k]
            length = self._lengths[k]
            target_tail = head + rest_dir_world * length

            pos = self._pos[k]
            vel = self._vel[k]
            if sub_dt > 0.0:
                for _ in range(self.substeps):
                    acc = self.stiffness * (target_tail - pos) - self.damping * vel + self.gravity + self.wind
                    vel = vel + acc * sub_dt
                    pos = pos + vel * sub_dt
                    # Project onto bone-length sphere around head.
                    offset = pos - head
                    dist = float(np.linalg.norm(offset))
                    if dist > 1e-8:
                        dir_sim = offset / dist
                        # Clamp angular excursion relative to kinematic rest direction.
                        dot = max(-1.0, min(1.0, float(np.dot(rest_dir_world, dir_sim))))
                        ang = math.acos(dot)
                        if ang > self.max_angle_rad:
                            ortho = dir_sim - dot * rest_dir_world
                            on = float(np.linalg.norm(ortho))
                            if on > 1e-8:
                                dir_sim = (
                                    math.cos(self.max_angle_rad) * rest_dir_world
                                    + math.sin(self.max_angle_rad) * (ortho / on)
                                )
                        new_pos = head + dir_sim * length
                        vel = (new_pos - pos) / sub_dt * 0.2 + vel * 0.8
                        pos = new_pos
            self._pos[k] = pos
            self._vel[k] = vel

            sim_dir = pos - head
            if float(np.linalg.norm(sim_dir)) > 1e-8:
                q_delta_w = quat_from_two_vectors(rest_dir_world, sim_dir)
                r_delta_w = _quat_to_mat3(q_delta_w)
                r_desired = r_delta_w @ r_bone
                p_idx = skeleton.parents[bi]
                r_parent = world[p_idx, :3, :3] if p_idx >= 0 else np.eye(3, dtype=np.float64)
                base_r = euler(*skeleton.bones[bi].rot) if any(skeleton.bones[bi].rot) else np.eye(3, dtype=np.float64)
                local_delta = base_r.T @ r_parent.T @ r_desired
                rotations_quat[bname] = _mat3_to_quat(local_delta)


@dataclass
class PoseState:
    time: float
    rotations_quat: dict = field(default_factory=dict)
    translations: dict = field(default_factory=dict)
    scales: dict = field(default_factory=dict)
    morph_weights: dict = field(default_factory=dict)
    camera: dict = field(default_factory=dict)


@dataclass
class Clip:
    name: str
    tracks: list
    duration: float | None = None
    loop: bool = False
    ik: list = field(default_factory=list)
    springs: list = field(default_factory=list)

    def __post_init__(self):
        if self.duration is None:
            t_max = max((tr.duration for tr in self.tracks), default=1.0)
            self.duration = max(1e-3, float(t_max))
        else:
            self.duration = float(self.duration)
            if self.duration <= 0.0:
                raise ValueError("Clip duration must be positive")

    def evaluate(self, time_sec, skeleton=None):
        t = float(time_sec)
        if self.loop and self.duration > 0:
            t = t % self.duration
        else:
            t = max(0.0, min(self.duration, t))

        rots = {}
        trans = {}
        scales = {}
        morphs = {}
        cam = {}
        for tr in self.tracks:
            val = tr.evaluate(t)
            if tr.path == "rotation":
                rots[tr.target] = val
            elif tr.path == "translation":
                trans[tr.target] = val
            elif tr.path == "scale":
                scales[tr.target] = val
            elif tr.path == "weights":
                morphs[tr.target] = float(val[0]) if isinstance(val, np.ndarray) else float(val)
            elif tr.path == "camera":
                cam[tr.target] = tuple(float(x) for x in val) if isinstance(val, np.ndarray) and val.ndim > 0 else float(val)

        if skeleton is not None:
            for constraint in self.ik:
                apply_two_bone_ik(skeleton, rots, trans, constraint, time_sec=t)

        return PoseState(
            time=t,
            rotations_quat=rots,
            translations=trans,
            scales=scales,
            morph_weights=morphs,
            camera=cam,
        )

    def bake(self, skeleton=None, *, fps=24, frames=None):
        """Evaluate clip sequentially across frames, integrating spring chains deterministically."""
        fps = float(fps)
        if fps <= 0:
            raise ValueError("fps must be positive")
        count = int(frames) if frames is not None else max(2, int(round(self.duration * fps)) + 1)
        dt = 1.0 / fps
        for sp in self.springs:
            sp.reset()
        states = []
        for i in range(count):
            t = i * dt
            state = self.evaluate(t, skeleton=skeleton)
            if skeleton is not None and self.springs:
                step_dt = 0.0 if i == 0 else dt
                for sp in self.springs:
                    sp.step(step_dt, skeleton, state.rotations_quat, state.translations)
            states.append(state)
        return states


def clip_to_gltf_animation(clip, skeleton, *, fps=24, frames=None, morph_names=None):
    """Bake a Clip into a glTF-ready animation dictionary consumed by export.write_gltf."""
    states = clip.bake(skeleton, fps=fps, frames=frames)
    times = np.array([i / float(fps) for i in range(len(states))], dtype=np.float32)
    channels = []

    rot_bones = sorted({b for s in states for b in s.rotations_quat})
    trans_bones = sorted({b for s in states for b in s.translations})
    scale_bones = sorted({b for s in states for b in s.scales})

    ident_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for bname in rot_bones:
        vals = np.stack([forge_quat_to_gltf(s.rotations_quat.get(bname, ident_q)) for s in states], axis=0)
        channels.append({"bone": bname, "path": "rotation", "values": vals.astype("<f4"), "interpolation": "LINEAR"})

    for bname in trans_bones:
        vals = np.stack([np.asarray(s.translations.get(bname, (0.0, 0.0, 0.0)), dtype=np.float64) for s in states], axis=0)
        channels.append({"bone": bname, "path": "translation", "values": vals.astype("<f4"), "interpolation": "LINEAR"})

    for bname in scale_bones:
        vals = np.stack([np.asarray(s.scales.get(bname, (1.0, 1.0, 1.0)), dtype=np.float64) for s in states], axis=0)
        channels.append({"bone": bname, "path": "scale", "values": vals.astype("<f4"), "interpolation": "LINEAR"})

    if morph_names:
        m_vals = np.array(
            [[float(s.morph_weights.get(mn, 0.0)) for mn in morph_names] for s in states],
            dtype="<f4",
        )
        channels.append({"path": "weights", "values": m_vals.ravel(), "interpolation": "LINEAR"})

    return {"name": clip.name, "times": times, "channels": channels}


def _only(obj, keys, path):
    if not isinstance(obj, dict):
        raise ValueError(f"{path} must be an object")
    unknown = set(obj) - set(keys)
    if unknown:
        raise ValueError(f"Unknown {path} fields: {', '.join(sorted(unknown))}")


def _parse_track(raw, path):
    _only(raw, ("target", "path", "times", "values", "interpolation"), path)
    return Track(
        target=raw.get("target"),
        path=raw.get("path"),
        times=raw.get("times"),
        values=raw.get("values"),
        interpolation=raw.get("interpolation", "LINEAR"),
    )


def _parse_clip(name, raw, path):
    _only(raw, ("duration", "loop", "tracks", "ik", "springs"), path)
    tracks_raw = raw.get("tracks", [])
    if not isinstance(tracks_raw, list):
        raise ValueError(f"{path}.tracks must be a list")
    tracks = [_parse_track(tr, f"{path}.tracks[{i}]") for i, tr in enumerate(tracks_raw)]

    ik_list = []
    for i, ik_raw in enumerate(raw.get("ik", [])):
        ipath = f"{path}.ik[{i}]"
        _only(ik_raw, ("upper", "lower", "end", "target", "pole", "weight", "target_track"), ipath)
        t_track = None
        if "target_track" in ik_raw and ik_raw["target_track"] is not None:
            tt = ik_raw["target_track"]
            _only(tt, ("times", "values", "interpolation"), f"{ipath}.target_track")
            t_track = Track(
                target=f"ik_{i}",
                path="translation",
                times=tt["times"],
                values=tt["values"],
                interpolation=tt.get("interpolation", "LINEAR"),
            )
        ik_list.append(
            IKConstraint(
                upper_bone=ik_raw["upper"],
                lower_bone=ik_raw["lower"],
                end_bone=ik_raw["end"],
                target=tuple(float(x) for x in ik_raw.get("target", (0.0, 0.0, 0.0))),
                pole=tuple(float(x) for x in ik_raw["pole"]) if ik_raw.get("pole") is not None else None,
                weight=float(ik_raw.get("weight", 1.0)),
                target_track=t_track,
            )
        )

    springs = []
    for i, sp_raw in enumerate(raw.get("springs", [])):
        spath = f"{path}.springs[{i}]"
        _only(
            sp_raw,
            ("bones", "stiffness", "damping", "gravity", "wind", "substeps", "max_angle_deg", "tail_length"),
            spath,
        )
        springs.append(
            SpringChain(
                bones=sp_raw["bones"],
                stiffness=sp_raw.get("stiffness", 120.0),
                damping=sp_raw.get("damping", 14.0),
                gravity=sp_raw.get("gravity", (0.0, 98.0, 0.0)),
                wind=sp_raw.get("wind", (0.0, 0.0, 0.0)),
                substeps=sp_raw.get("substeps", 4),
                max_angle_deg=sp_raw.get("max_angle_deg", 55.0),
                tail_length=sp_raw.get("tail_length", 20.0),
            )
        )

    return Clip(
        name=name,
        tracks=tracks,
        duration=raw.get("duration"),
        loop=bool(raw.get("loop", False)),
        ik=ik_list,
        springs=springs,
    )


def parse_animation_spec(raw):
    """Validate and parse a declarative recipe 'animation' block into (fps, dict[name -> Clip])."""
    if raw is None:
        return None
    _only(raw, ("fps", "duration", "loop", "tracks", "ik", "springs", "clips"), "animation")
    fps = float(raw.get("fps", 24))
    if not 1.0 <= fps <= 120.0:
        raise ValueError("animation.fps must be in [1, 120]")
    clips = {}
    if "clips" in raw:
        if not isinstance(raw["clips"], dict) or not raw["clips"]:
            raise ValueError("animation.clips must be a non-empty object")
        for cname, cspec in raw["clips"].items():
            clips[cname] = _parse_clip(cname, cspec, f"animation.clips.{cname}")
    else:
        single = {k: raw[k] for k in ("duration", "loop", "tracks", "ik", "springs") if k in raw}
        clips["default"] = _parse_clip("default", single, "animation")
    return fps, clips
