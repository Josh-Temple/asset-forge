"""Bridge to the orthographic and perspective CPU rasterizer with local lights, transparency, water reflections, fog, textures, and post-processing."""

import ctypes as ct
import math
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from numpy.ctypeslib import ndpointer
from PIL import Image

from .geometry import rotate
from .materials import PALETTE, WATER, table
from .post import apply_post

ROOT = Path(__file__).resolve().parents[1]


@lru_cache
def library():
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    subprocess.run(["make", "-s", "build/forge.so"], cwd=ROOT, check=True)
    lib = ct.CDLL(str(ROOT / "build/forge.so"))
    f32, i32, u8, boolean = (
        ndpointer(t, flags="C_CONTIGUOUS") for t in (np.float32, np.int32, np.uint8, np.bool_)
    )
    i = ct.c_int
    lib.render.argtypes = [f32, i, i32, i, f32, f32, i, i, i, i, u8, f32, i]
    lib.render.restype = i
    lib.render_ex.argtypes = [
        f32, i, i32, i, f32, f32, i, i, i, i, u8, f32, i, ct.c_void_p, ct.c_void_p
    ]
    lib.render_ex.restype = i
    lib.render_v2.argtypes = [
        f32, i, i32, i, f32, f32, i, i, i, i, u8, f32, i,
        ct.c_void_p, ct.c_void_p, ct.c_void_p, i, ct.c_void_p, i, i,
    ]
    lib.render_v2.restype = i
    lib.fabric_tile.argtypes = [f32, i, ct.c_float, ct.c_float, u8]
    lib.fabric_tile.restype = None
    lib.nearest_rgb.argtypes = [u8, u8, boolean, boolean, i, i, i]
    lib.nearest_rgb.restype = ct.c_double
    return lib


def match(a, b, ma, mb, radius):
    """Fast score kernel. Check array extents before crossing the C interface."""
    if (
        type(radius) is not int
        or not 0 <= radius <= 32767
        or ma.ndim != 2
        or ma.size > 500_000_000
        or ma.shape != mb.shape
        or ma.shape + (3,) != a.shape
        or a.shape != b.shape
        or a.dtype != np.uint8
        or b.dtype != np.uint8
        or ma.dtype != np.bool_
        or mb.dtype != np.bool_
        or not ma.any()
    ):
        raise ValueError("Expected equal uint8 RGB images, boolean masks and a valid radius")
    return library().nearest_rgb(
        *(np.ascontiguousarray(x) for x in (a, b, ma, mb)), *ma.shape, radius
    )


def _pack_textures(palette, base_dir=None):
    """Load per-material RGB textures into a contiguous buffer and (offset, w, h) table."""
    has_any = any(m.texture for m in palette.values())
    if not has_any:
        return None, None
    chunks = []
    info = np.zeros((len(palette), 3), dtype=np.int32)
    offset = 0
    for idx, m in enumerate(palette.values()):
        if not m.texture:
            continue
        p = Path(m.texture)
        if not p.is_absolute():
            candidates = ([Path(base_dir) / p] if base_dir is not None else []) + [ROOT / p, p]
            p = next((c for c in candidates if c.is_file()), candidates[0])
        if not p.is_file():
            raise ValueError(f"Material texture not found: {m.texture}")
        with Image.open(p) as im:
            rgb = np.ascontiguousarray(im.convert("RGB"), dtype=np.uint8)
        h, w, _ = rgb.shape
        if w < 1 or h < 1 or w > 4096 or h > 4096:
            raise ValueError(f"Unsupported texture dimensions {w}x{h} for {m.texture}")
        info[idx] = (offset, w, h)
        chunks.append(rgb.ravel())
        offset += rgb.nbytes
    tex_buf = np.ascontiguousarray(np.concatenate(chunks), dtype=np.uint8)
    tex_info = np.ascontiguousarray(info, dtype=np.int32)
    return tex_buf, tex_info


def _pack_lights(lights):
    """Pack point/spot light dicts into a contiguous (N, 13) float32 array for C++."""
    if not lights:
        return None
    rows = []
    for lt in lights:
        ltype = lt.get("type", "point")
        pos = tuple(float(x) for x in lt["pos"])
        col = tuple(float(x) for x in lt.get("color", (255.0, 210.0, 140.0)))
        intensity = float(lt.get("intensity", 1.0))
        radius = float(lt.get("radius", 160.0))
        if ltype == "spot":
            d = np.asarray(lt.get("dir", (0.0, 1.0, 0.0)), dtype=np.float64)
            dn = float(np.linalg.norm(d))
            d = (d / dn) if dn > 1e-8 else np.array([0.0, 1.0, 0.0])
            inner = math.cos(math.radians(float(lt.get("inner_angle", 20.0))))
            outer = math.cos(math.radians(float(lt.get("outer_angle", 40.0))))
            if outer > inner:
                outer, inner = inner, outer
            rows.append((*pos, *col, float(d[0]), float(d[1]), float(d[2]), intensity, radius, inner, outer))
        else:
            rows.append((*pos, *col, 0.0, 1.0, 0.0, intensity, radius, -2.0, -2.0))
    return np.ascontiguousarray(np.asarray(rows, dtype=np.float32))


@dataclass(frozen=True)
class Camera:
    width: int = 280
    height: int = 544
    scale: float = 1.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    center: tuple = (0.0, 272.0, 0.0)
    shift: tuple = (0.0, 0.0)
    fov: float = 0.0
    distance: float = 0.0
    near: float = 5.0

    def params(
        self,
        light,
        ink,
        shadow_center=(0.0, 268.0, 0.0),
        shadow_extent=570.0,
        fog=None,
    ):
        if (
            np.shape(self.center) != (3,)
            or np.shape(self.shift) != (2,)
            or np.shape(light) != (3,)
            or np.shape(shadow_center) != (3,)
            or not 0.0001 <= self.scale <= 200
            or not 0 <= ink <= 5
            or not 0 <= self.fov <= 150
            or not 0 <= self.distance <= 100_000
            or not 0.01 <= self.near <= 10_000
            or shadow_extent <= 0
            or np.linalg.norm(np.asarray(light)[::2]) <= 1.0e-5
        ):
            raise ValueError("Invalid camera or light")
        rot = rotate("z", self.roll) @ rotate("x", self.pitch) @ rotate("y", -self.yaw)
        eff_scale = self.scale
        if self.fov > 0 and self.distance > 0:
            focal = (self.height * 0.5) / np.tan(np.deg2rad(self.fov * 0.5))
            eff_scale = focal / self.distance
        target = self.center - (rot[:2].T @ self.shift) / eff_scale
        if fog is not None:
            fc = fog.get("color", (228.0, 198.0, 165.0))
            f_start = float(fog.get("start", 0.0))
            f_end = float(fog.get("end", 0.0))
            fog_vals = (*fc, f_start, f_end)
        else:
            fog_vals = (0.0, 0.0, 0.0, 0.0, 0.0)
        return np.array(
            [
                *target,
                *rot.ravel(),
                *light,
                self.scale,
                ink,
                self.fov,
                self.distance,
                self.near,
                *shadow_center,
                shadow_extent,
                *fog_vals,
            ],
            np.float32,
        )


@dataclass
class Frame:
    beauty: np.ndarray
    ink: np.ndarray
    normal: np.ndarray
    alpha: np.ndarray

    @property
    def mask(self):
        return self.alpha >= 128


class Renderer:
    def __init__(
        self,
        scene,
        *,
        light=(-0.09, -0.46, 0.91),
        ink=1.0,
        palette=PALETTE,
        shadow_center=None,
        shadow_extent=None,
        fog=None,
        base_dir=None,
        lights=None,
        post=None,
    ):
        self._draw_lock = Lock()
        self.light, self.ink, self.fog, self.post = light, ink, fog, post
        self._lights_buf = _pack_lights(lights)
        self._lights_raw = list(lights) if lights else []
        self.materials = table(palette)
        if self.materials.shape != (len(palette), 16) or not np.isfinite(self.materials).all():
            raise ValueError("Invalid materials")
        self._tex_buf, self._tex_info = _pack_textures(palette, base_dir=base_dir)
        names = list(palette)
        if not scene.parts:
            raise ValueError("Empty scene")
        vertices, faces, offset = [], [], 0
        water_ys = []
        for part in scene.parts:
            if (
                part.faces.ndim != 2
                or part.faces.shape[1] != 3
                or not part.faces.size
                or not np.issubdtype(part.faces.dtype, np.integer)
                or part.faces.min() < 0
                or part.faces.max() >= len(part.vertices)
                or offset + len(part.vertices) > 2**31 - 1
            ):
                raise ValueError(f"Invalid indices in {part.name}")
            vertices.append(np.column_stack([part.vertices, part.tangent]))
            f = np.empty((len(part.faces), 4), dtype=np.int32)
            f[:, :3] = part.faces + offset
            mat_idx = names.index(part.material)
            f[:, 3] = mat_idx
            faces.append(f)
            if palette[part.material].kind == WATER:
                water_ys.append(part.vertices[:, 1])
            offset += len(part.vertices)
        self.v = np.ascontiguousarray(np.concatenate(vertices), dtype=np.float32)
        self._shadow_key = None
        self.f = np.concatenate(faces)
        if not np.isfinite(self.v).all() or self.v.shape[1] != 12 or np.abs(self.v).max() > 200_000:
            raise ValueError("Invalid vertex data")
        if len(self.f) > 2**31 - 1:
            raise ValueError("Too many triangles")

        # Prepare mirrored planar-reflection geometry if any WATER surfaces are present.
        self._water_y = float(np.mean(np.concatenate(water_ys))) if water_ys else None
        self._refl_v = None
        self._refl_f = None
        self._refl_lights = None
        if self._water_y is not None:
            wy = self._water_y
            non_water_mask = np.array(
                [int(self.materials[m, 6]) != WATER for m in self.f[:, 3]], dtype=bool
            )
            # Keep triangles whose vertices are above or touching the water plane (y <= wy + 2 in Forge Y-down).
            tri_y_min = np.minimum(
                np.minimum(self.v[self.f[:, 0], 1], self.v[self.f[:, 1], 1]),
                self.v[self.f[:, 2], 1],
            )
            keep = non_water_mask & (tri_y_min <= wy + 2.0)
            if np.any(keep):
                rv = self.v.copy()
                rv[:, 1] = 2.0 * wy - rv[:, 1]
                rv[:, 4] = -rv[:, 4]
                rv[:, 10] = -rv[:, 10]
                rf = self.f[keep].copy()
                rf[:, [1, 2]] = rf[:, [2, 1]]
                self._refl_v = np.ascontiguousarray(rv, dtype=np.float32)
                self._refl_f = np.ascontiguousarray(rf, dtype=np.int32)
                if self._lights_buf is not None:
                    rl = self._lights_buf.copy()
                    rl[:, 1] = 2.0 * wy - rl[:, 1]
                    rl[:, 7] = -rl[:, 7]
                    self._refl_lights = np.ascontiguousarray(rl, dtype=np.float32)

        if shadow_center == "auto" or shadow_extent == "auto":
            lo = self.v[:, :3].min(axis=0)
            hi = self.v[:, :3].max(axis=0)
            auto_center = tuple(float(x) for x in (lo + hi) * 0.5)
            auto_extent = max(10.0, float(np.linalg.norm(hi - lo)) * 1.15)
            self._shadow_center = auto_center if shadow_center in (None, "auto") else tuple(shadow_center)
            self._shadow_extent = auto_extent if shadow_extent in (None, "auto") else float(shadow_extent)
        else:
            self._shadow_center = (0.0, 268.0, 0.0) if shadow_center is None else tuple(shadow_center)
            self._shadow_extent = 570.0 if shadow_extent is None else float(shadow_extent)
        for buf in (self.f, self.v, self.materials):
            buf.flags.writeable = False

    def draw(self, camera, ss=3, shadow=1536):
        with self._draw_lock:
            frame = self._draw(camera, ss, shadow)
            if self.post:
                frame = apply_post(frame, self.post)
            return frame

    def _draw(self, camera, ss, shadow):
        w, h = camera.width, camera.height
        if not all(type(x) is int for x in (w, h, ss, shadow)) or ss > 8:
            raise ValueError("Sizes must be integers, ss ≤8")
        if (
            max(w, h) > 16384
            or min(w, h, ss, shadow) <= 0
            or w * h * ss * ss > 60_000_000
            or shadow > 8192
        ):
            raise ValueError("Use dimensions 1–16384, ≤60M samples, shadow map 1–8192")
        params = camera.params(
            self.light, self.ink, self._shadow_center, self._shadow_extent, fog=self.fog
        )
        if (
            params.shape != (29,)
            or not np.isfinite(params).all()
            or np.abs(params[:3] * params[15]).max() > 100_000_000
            or np.abs(params[12:15]).max() > 10_000
        ):
            raise ValueError("Invalid camera or light")
        pixels = np.empty((h, w, 8), dtype=np.uint8)
        key = (shadow, tuple(self.light), self._shadow_center, self._shadow_extent)
        reuse = self._shadow_key == key
        if not reuse:
            self._shadows = np.empty((2, shadow, shadow), dtype=np.float32)
            self._shadow_key = None
        tex_ptr = self._tex_buf.ctypes.data if self._tex_buf is not None else None
        info_ptr = self._tex_info.ctypes.data if self._tex_info is not None else None
        lights_ptr = self._lights_buf.ctypes.data if self._lights_buf is not None else None
        n_lights = len(self._lights_buf) if self._lights_buf is not None else 0

        # Optional planar water reflection pass (half resolution, ss=1).
        refl_rgb = None
        rw = rh = 0
        if self._refl_v is not None and self._refl_f is not None:
            rw = max(16, w // 2)
            rh = max(16, h // 2)
            refl_cam = Camera(
                width=rw,
                height=rh,
                scale=camera.scale * (rw / w),
                yaw=camera.yaw,
                pitch=camera.pitch,
                roll=camera.roll,
                center=camera.center,
                shift=(camera.shift[0] * (rw / w), camera.shift[1] * (rh / h)),
                fov=camera.fov,
                distance=camera.distance,
                near=camera.near,
            )
            r_params = refl_cam.params(
                self.light,
                self.ink * 0.5,
                self._shadow_center,
                self._shadow_extent,
                fog=self.fog,
            )
            refl_px = np.empty((rh, rw, 8), dtype=np.uint8)
            r_shadow = np.empty((2, min(shadow, 512), min(shadow, 512)), dtype=np.float32)
            rl_ptr = self._refl_lights.ctypes.data if self._refl_lights is not None else None
            if (
                library().render_v2(
                    self._refl_v,
                    len(self._refl_v),
                    self._refl_f,
                    len(self._refl_f),
                    self.materials,
                    r_params,
                    rw,
                    rh,
                    1,
                    min(shadow, 512),
                    refl_px,
                    r_shadow,
                    0,
                    tex_ptr,
                    info_ptr,
                    rl_ptr,
                    n_lights,
                    None,
                    0,
                    0,
                )
                == 0
            ):
                refl_rgb = np.ascontiguousarray(refl_px[..., :3])

        refl_ptr = refl_rgb.ctypes.data if refl_rgb is not None else None
        if library().render_v2(
            self.v,
            len(self.v),
            self.f,
            len(self.f),
            self.materials,
            params,
            w,
            h,
            ss,
            shadow,
            pixels,
            self._shadows,
            int(reuse),
            tex_ptr,
            info_ptr,
            lights_ptr,
            n_lights,
            refl_ptr,
            rw,
            rh,
        ):
            raise MemoryError("Cannot allocate renderer buffers")
        self._shadow_key = key
        return Frame(pixels[..., :3].copy(), pixels[..., 3], pixels[..., 4:7], pixels[..., 7])
