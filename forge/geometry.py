"""Parametric surface toolkit. +X right, +Y down, +Z toward the front camera.
One scene unit corresponds to ~3 mm. Angles around the Y axis start at +Z.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

TAU = 2 * np.pi


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.0e-12)


def spow(x, exponent):
    """Signed power for rounded rectangular sections."""
    return np.sign(x) * np.abs(x) ** exponent


def smooth(x):
    f = np.clip(x, 0.0, 1.0)
    return f * f * (3.0 - 2.0 * f)


def mix(a, b, f):
    return a + (b - a) * f


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def cubic(points, t, *, closed=False):
    """Uniform interpolating Catmull–Rom through a vector or a grid of controls."""
    p = np.asarray(points, float)
    t = np.atleast_1d(t) * (len(p) if closed else len(p) - 1)
    k = np.floor(t).astype(int)
    f = (t - k).reshape(t.shape + (1,) * (p.ndim - 1))
    idx = k[None] + np.arange(-1, 3).reshape((4,) + (1,) * t.ndim)
    a, b, c, d = p[idx % len(p) if closed else np.clip(idx, 0, len(p) - 1)]
    return b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))


def sample(points, subdivisions=4, closed=False):
    n = len(points) if closed else len(points) - 1
    return cubic(
        points,
        np.linspace(0.0, 1.0, n * subdivisions + int(not closed), endpoint=not closed),
        closed=closed,
    )


def tangent(p, axis, periodic=False):
    if not periodic:
        return np.gradient(p, axis=axis)
    return np.roll(p, -1, axis=axis) - np.roll(p, 1, axis=axis)


@lru_cache(maxsize=512)
def triangles(h, w, wrap, loop, reverse):
    index = np.arange(h * w, dtype=np.int32).reshape(h, w)
    if wrap:
        index = np.concatenate((index, index[:, :1]), axis=1)
    if loop:
        index = np.concatenate((index, index[:1]), axis=0)
    a, b, c, d = (
        x.ravel() for x in (index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1])
    )
    tri = np.column_stack([a, b, c, a, c, d]).reshape(-1, 3)
    return tri[:, ::-1] if reverse else tri


@dataclass
class Surface:
    name: str
    material: str
    vertices: np.ndarray  # xyz, smooth normal, u, v, paint
    faces: np.ndarray
    tangent: np.ndarray


class Scene:
    def __init__(self):
        self.parts = []

    def grid(
        self,
        name,
        material,
        p,
        *,
        wrap=False,
        loop=False,
        reverse=False,
        uv=None,
        paint=1.0,
        normal=None,
    ):
        """Two-sided patch, first dimension along length, second along width.
        The default normal is width tangent cross length tangent.
        """
        h, w, _ = p.shape
        if normal is None:
            normal = unit(np.cross(tangent(p, 1, wrap), tangent(p, 0, loop)))
        if reverse:
            normal = -normal
        if uv is None:
            uv = np.linspace(0, 1, w, endpoint=not wrap), np.linspace(0, 1, h)[:, None]
        data = np.empty((h, w, 9), dtype=np.float32)
        data[..., :3] = p
        data[..., 3:6] = normal
        data[..., 6], data[..., 7], data[..., 8] = *uv, paint
        surf = Surface(
            name,
            material,
            data.reshape(-1, 9),
            triangles(h, w, wrap, loop, reverse),
            unit(tangent(p, 0, loop)).reshape(-1, 3).astype(np.float32),
        )
        self.parts.append(surf)
        return surf

    def ellipsoid(
        self,
        name,
        material,
        center,
        radii,
        *,
        n=24,
        m=14,
        rotation=None,
        power=1.0,
        latitude=1.0,
        deform=None,
        paint=1.0,
    ):
        u = np.arange(n) * TAU / n
        v = np.linspace(-np.pi / 2, np.pi / 2, m + 1)[:, None]
        r = np.cos(v) ** latitude
        r[[0, -1]] = 0.0
        p = (
            xyz(r * spow(np.sin(u), power), spow(np.sin(v), latitude), r * spow(np.cos(u), power))
            * radii
        )
        if rotation is not None:
            p = p @ rotation.T
        if deform:
            p = deform(p, u, v)
        normal = unit(np.cross(tangent(p, 1, True), tangent(p, 0)))
        for k, neighbor in ((0, 1), (-1, -2)):
            normal[k] = unit(normal[neighbor].sum(axis=0))
        return self.grid(name, material, p + center, wrap=True, normal=normal, paint=paint)

    def loft(
        self, name, material, rows, *, n=48, sub=4, power=1.0, deform=None, textile=False, paint=1.0
    ):
        """Sections [y, half-width, z-front, z-back, optional x offset]."""
        a = sample(rows, sub)
        y, width, front, back = a[:, :4].T[:, :, None]
        x0 = a[:, 4, None] if a.shape[1] > 4 else 0.0
        theta = np.arange(n) * TAU / n
        x = x0 + np.maximum(0.001, width) * spow(np.sin(theta), power)
        z = mix(back, front, 0.5 + 0.5 * spow(np.cos(theta), power))
        p = xyz(x, y, z)
        if deform:
            p = deform(p, theta, a)
        if textile:
            return self.fabric_loop(name, material, p, paint=paint)
        return self.grid(name, material, p, wrap=True, paint=paint)

    def fabric_loop(self, name, material, p, *, reverse=False, paint=1.0):
        # Duplicate just the UV seam while retaining the periodic normal.
        def seam(a):
            return np.concatenate((a, a[:, :1]), axis=1)

        normal = unit(np.cross(tangent(p, 1, True), tangent(p, 0)))
        paint = np.broadcast_to(paint, p.shape[:2])
        p = seam(p)
        return self.grid(
            name,
            material,
            p,
            normal=seam(normal),
            uv=fabric_uv(p),
            reverse=reverse,
            paint=seam(paint),
        )

    def path(
        self,
        name,
        material,
        controls,
        *,
        sub=4,
        n=8,
        axis=None,
        loop=False,
        twist=0.0,
        paint=1.0,
        power=1.0,
        deform=None,
    ):
        """Sweep [x,y,z,radius,(secondary radius)] along an interpolating curve."""
        return self.tube(
            name,
            material,
            sample(controls, sub, loop),
            n=n,
            axis=axis,
            loop=loop,
            twist=twist,
            paint=paint,
            power=power,
            deform=deform,
        )

    def tube(
        self,
        name,
        material,
        spine,
        *,
        n=8,
        axis=None,
        loop=False,
        twist=0.0,
        paint=1.0,
        power=1.0,
        deform=None,
    ):
        center = spine[:, :3]
        direction = unit(tangent(center, 0, loop))
        if axis is None:
            # Pick a stable reference direction across the whole curve.
            axis = np.eye(3)[np.max(np.abs(direction), axis=0).argmin()]
        b = unit(np.cross(direction, axis))
        a = np.cross(b, direction)
        theta = np.arange(n) * TAU / n + twist
        r = np.maximum(spine[:, 3:4], 0.0001)
        s = np.maximum(spine[:, -1:], 0.0001)
        p = (
            center[:, None, :]
            + (spow(np.cos(theta), power) * r)[..., None] * a[:, None, :]
            + (spow(np.sin(theta), power) * s)[..., None] * b[:, None, :]
        )
        if deform:
            p = deform(p, theta, spine)
        return self.grid(name, material, p, wrap=True, loop=loop, paint=paint)

    def transform(self, start, rot, pivot=(0, 0, 0), scale=1.0, offset=(0, 0, 0)):
        for part in self.parts[start:]:
            v = part.vertices
            v[:, :3] = ((v[:, :3] - pivot) @ rot.T + pivot) * scale + offset
            v[:, 3:6] = v[:, 3:6] @ rot.T
            part.tangent[:] = part.tangent @ rot.T


def fabric_uv(p):
    """Use running cloth distance across a patch, in world units."""
    steps = np.linalg.norm(np.diff(p, axis=1), axis=-1)
    u = np.pad(np.cumsum(steps, axis=1), ((0, 0), (1, 0)))
    return u, p[..., 1]


def rotate(axis, degrees):
    i = "xyz".index(axis)
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    a, b = (i + 1) % 3, (i + 2) % 3
    mat = np.eye(3)
    mat[a, a] = mat[b, b] = c
    mat[a, b], mat[b, a] = -s, s
    return mat
