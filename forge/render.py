"""Bridge to the orthographic CPU rasterizer."""

import ctypes as ct
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from numpy.ctypeslib import ndpointer

from .geometry import rotate
from .materials import PALETTE, table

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

    def params(self, light, ink):
        if (
            np.shape(self.center) != (3,)
            or np.shape(self.shift) != (2,)
            or np.shape(light) != (3,)
            or not 0.0001 <= self.scale <= 200
            or not 0 <= ink <= 5
            or np.linalg.norm(np.asarray(light)[::2]) <= 1.0e-5
        ):
            raise ValueError("Invalid camera or light")
        rot = rotate("z", self.roll) @ rotate("x", self.pitch) @ rotate("y", -self.yaw)
        target = self.center - (rot[:2].T @ self.shift) / self.scale
        return np.array([*target, *rot.ravel(), *light, self.scale, ink], np.float32)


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
    def __init__(self, scene, *, light=(-0.09, -0.46, 0.91), ink=1.0, palette=PALETTE):
        self._draw_lock = Lock()
        self.light, self.ink = light, ink
        self.materials = table(palette)
        if self.materials.shape != (len(palette), 15) or not np.isfinite(self.materials).all():
            raise ValueError("Invalid materials")
        names = list(palette)
        vertices, faces, offset = [], [], 0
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
            f[:, 3] = names.index(part.material)
            faces.append(f)
            offset += len(part.vertices)
        self.v = np.ascontiguousarray(np.concatenate(vertices), dtype=np.float32)
        self._shadow_key = None
        self.f = np.concatenate(faces)
        if not np.isfinite(self.v).all() or self.v.shape[1] != 12 or np.abs(self.v).max() > 200_000:
            raise ValueError("Invalid vertex data")
        if len(self.f) > 2**31 - 1:
            raise ValueError("Too many triangles")
        # Depth cache keys assume a frozen scene. Build a new renderer for a new pose.
        for buf in (self.f, self.v, self.materials):
            buf.flags.writeable = False

    def draw(self, camera, ss=3, shadow=1536):
        with self._draw_lock:
            return self._draw(camera, ss, shadow)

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
        params = camera.params(self.light, self.ink)
        if (
            params.shape != (17,)
            or not np.isfinite(params).all()
            or np.abs(params[:3] * params[15]).max() > 100_000_000
            or np.abs(params[12:15]).max() > 10_000
        ):
            raise ValueError("Invalid camera or light")
        pixels = np.empty((h, w, 8), dtype=np.uint8)
        key = (shadow, tuple(self.light))
        reuse = self._shadow_key == key
        if not reuse:
            self._shadows = np.empty((2, shadow, shadow), dtype=np.float32)
            self._shadow_key = None
        if library().render(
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
        ):
            raise MemoryError("Cannot allocate renderer buffers")
        self._shadow_key = key
        return Frame(pixels[..., :3].copy(), pixels[..., 3], pixels[..., 4:7], pixels[..., 7])
