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

    def box(
        self,
        name,
        material,
        size=(20.0, 20.0, 20.0),
        center=(0.0, 0.0, 0.0),
        *,
        bevel=0.0,
        n=24,
        m=14,
        paint=1.0,
    ):
        """Axis-aligned box; bevel in (0, 1] builds a rounded superellipsoid box."""
        sx, sy, sz = (float(v) for v in size)
        cx, cy, cz = (float(v) for v in center)
        if bevel > 0.0:
            power = max(0.08, min(1.0, float(bevel)))
            return self.ellipsoid(
                name,
                material,
                (cx, cy, cz),
                (sx * 0.5, sy * 0.5, sz * 0.5),
                n=n,
                m=m,
                power=power,
                latitude=power,
                paint=paint,
            )
        hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
        # 6 crisp quad faces with outward normals (+X right, +Y down, +Z front).
        quads = [
            # +Z front
            ((hx, -hy, hz), (-hx, -hy, hz), (-hx, hy, hz), (hx, hy, hz), (0, 0, 1), (0, 1, 0)),
            # -Z back
            ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz), (0, 0, -1), (0, 1, 0)),
            # +X right
            ((hx, -hy, -hz), (hx, -hy, hz), (hx, hy, hz), (hx, hy, -hz), (1, 0, 0), (0, 1, 0)),
            # -X left
            ((-hx, -hy, hz), (-hx, -hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (-1, 0, 0), (0, 1, 0)),
            # -Y top
            ((-hx, -hy, hz), (hx, -hy, hz), (hx, -hy, -hz), (-hx, -hy, -hz), (0, -1, 0), (0, 0, -1)),
            # +Y bottom
            ((-hx, hy, -hz), (hx, hy, -hz), (hx, hy, hz), (-hx, hy, hz), (0, 1, 0), (0, 0, 1)),
        ]
        verts = np.empty((24, 9), dtype=np.float32)
        tangents = np.empty((24, 3), dtype=np.float32)
        faces = np.empty((12, 3), dtype=np.int32)
        uvs = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        origin = np.array([cx, cy, cz], dtype=np.float32)
        for i, (p0, p1, p2, p3, nrm, tan) in enumerate(quads):
            base = i * 4
            for k, (pt, (u, v)) in enumerate(zip((p0, p1, p2, p3), uvs)):
                verts[base + k, :3] = origin + np.array(pt, dtype=np.float32)
                verts[base + k, 3:6] = nrm
                verts[base + k, 6] = u
                verts[base + k, 7] = v
                verts[base + k, 8] = paint
                tangents[base + k] = tan
            faces[i * 2] = (base, base + 1, base + 2)
            faces[i * 2 + 1] = (base, base + 2, base + 3)
        surf = Surface(name, material, verts, faces, tangents)
        self.parts.append(surf)
        return surf

    def cylinder(
        self,
        name,
        material,
        radius=10.0,
        height=40.0,
        center=(0.0, 0.0, 0.0),
        *,
        radius_top=None,
        n=24,
        cap=True,
        textile=False,
        paint=1.0,
    ):
        """Vertical cylinder or frustum along Y, with optional top and bottom caps."""
        r_bot = float(radius)
        r_top = r_bot if radius_top is None else float(radius_top)
        cx, cy, cz = (float(v) for v in center)
        y0, y1 = cy - height * 0.5, cy + height * 0.5
        rows = np.array(
            [
                [y0, r_top, cz + r_top, cz - r_top, cx],
                [y1, r_bot, cz + r_bot, cz - r_bot, cx],
            ],
            dtype=float,
        )
        side = self.loft(name, material, rows, n=n, sub=2, textile=textile, paint=paint)
        if cap:
            theta = np.arange(n) * TAU / n
            for label, y, rad, nrm in (
                (f"{name}_top", y0, r_top, (0.0, -1.0, 0.0)),
                (f"{name}_bot", y1, r_bot, (0.0, 1.0, 0.0)),
            ):
                if rad <= 1e-6:
                    continue
                ring_x = cx + rad * np.sin(theta)
                ring_z = cz + rad * np.cos(theta)
                pts = np.empty((n + 1, 9), dtype=np.float32)
                pts[0, :3] = (cx, y, cz)
                pts[1:, 0] = ring_x
                pts[1:, 1] = y
                pts[1:, 2] = ring_z
                pts[:, 3:6] = nrm
                pts[0, 6:8] = (0.5, 0.5)
                pts[1:, 6] = 0.5 + 0.5 * np.sin(theta)
                pts[1:, 7] = 0.5 + 0.5 * np.cos(theta)
                pts[:, 8] = paint
                idx = np.arange(1, n + 1, dtype=np.int32)
                nxt = np.roll(idx, -1)
                tri = np.column_stack([np.zeros(n, dtype=np.int32), idx, nxt])
                if nrm[1] > 0:
                    tri = tri[:, ::-1]
                tan = np.broadcast_to(np.array([1.0, 0.0, 0.0], np.float32), (n + 1, 3)).copy()
                self.parts.append(Surface(label, material, pts, tri, tan))
        return side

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

    def transform(self, start, rot=None, pivot=(0, 0, 0), scale=1.0, offset=(0, 0, 0)):
        rot_m = np.eye(3) if rot is None else np.asarray(rot, float)
        piv = np.asarray(pivot, float)
        off = np.asarray(offset, float)
        sc = np.asarray(scale, float)
        non_uniform = sc.ndim > 0 and sc.size == 3
        if non_uniform and np.any(np.abs(sc) < 1e-12):
            raise ValueError("Scale components must be non-zero")
        for part in self.parts[start:]:
            v = part.vertices
            if non_uniform:
                local = (v[:, :3] - piv) * sc
                v[:, :3] = local @ rot_m.T + piv + off
                v[:, 3:6] = unit(v[:, 3:6] / sc) @ rot_m.T
                part.tangent[:] = unit(part.tangent * sc) @ rot_m.T
            else:
                v[:, :3] = ((v[:, :3] - piv) @ rot_m.T + piv) * sc + off
                v[:, 3:6] = v[:, 3:6] @ rot_m.T
                part.tangent[:] = part.tangent @ rot_m.T

    def merge(
        self,
        other,
        *,
        rot=None,
        pivot=(0, 0, 0),
        scale=1.0,
        offset=(0, 0, 0),
        material=None,
        prefix=None,
    ):
        """Copy all surfaces from another Scene into this Scene with an optional transform."""
        start = len(self.parts)
        for part in other.parts:
            name = f"{prefix}/{part.name}" if prefix else part.name
            mat = material if material is not None else part.material
            self.parts.append(
                Surface(
                    name,
                    mat,
                    part.vertices.copy(),
                    part.faces.copy(),
                    part.tangent.copy(),
                )
            )
        if (
            rot is not None
            or np.any(np.asarray(offset, float) != 0)
            or np.any(np.asarray(scale, float) != 1)
        ):
            self.transform(start, rot, pivot=pivot, scale=scale, offset=offset)
        return self.parts[start:]

    def bounds(self):
        """Return (min_xyz, max_xyz) across all surfaces in the scene."""
        if not self.parts:
            raise ValueError("Empty scene")
        lo = np.min([p.vertices[:, :3].min(axis=0) for p in self.parts], axis=0)
        hi = np.max([p.vertices[:, :3].max(axis=0) for p in self.parts], axis=0)
        return lo.astype(float), hi.astype(float)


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


def euler(rx=0.0, ry=0.0, rz=0.0):
    """Intrinsic XYZ Euler rotation matrix in degrees."""
    return rotate("z", rz) @ rotate("y", ry) @ rotate("x", rx)
