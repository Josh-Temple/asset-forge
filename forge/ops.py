"""Mesh modeling operators: extrude, lathe, Loop subdivision, mirror, and array."""

import numpy as np

from .geometry import TAU, Scene, Surface, euler, sample, unit
from .io import _compute_normals, _compute_tangents


def _signed_area_2d(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _point_in_tri_2d(p, a, b, c):
    v0 = c - a
    v1 = b - a
    v2 = p - a
    d00 = np.dot(v0, v0)
    d01 = np.dot(v0, v1)
    d02 = np.dot(v0, v2)
    d11 = np.dot(v1, v1)
    d12 = np.dot(v1, v2)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-12:
        return False
    inv = 1.0 / denom
    u = (d11 * d02 - d01 * d12) * inv
    v = (d00 * d12 - d01 * d02) * inv
    return u >= -1e-9 and v >= -1e-9 and (u + v) <= 1.0 + 1e-9


def triangulate_polygon_2d(pts):
    """Ear-clipping triangulation for a simple 2D polygon (assumed CCW)."""
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    if n < 3:
        raise ValueError("Polygon requires at least 3 vertices")
    if n == 3:
        return np.array([[0, 1, 2]], dtype=np.int32)
    idx = list(range(n))
    tris = []
    guard = n * n + 10
    while len(idx) > 3 and guard > 0:
        guard -= 1
        ear_found = False
        m = len(idx)
        for i in range(m):
            i0, i1, i2 = idx[(i - 1) % m], idx[i], idx[(i + 1) % m]
            a, b, c = pts[i0], pts[i1], pts[i2]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-10:
                continue
            blocked = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                if _point_in_tri_2d(pts[j], a, b, c):
                    blocked = True
                    break
            if not blocked:
                tris.append((i0, i1, i2))
                idx.pop(i)
                ear_found = True
                break
        if not ear_found:
            # Fallback fan for degenerate/collinear polygons
            for k in range(1, len(idx) - 1):
                tris.append((idx[0], idx[k], idx[k + 1]))
            idx = []
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return np.asarray(tris, dtype=np.int32)


def _inset_polygon_2d(pts, dist):
    """Inset a CCW 2D polygon inward by dist along mitered edge normals."""
    if dist <= 0.0:
        return pts.copy()
    n = len(pts)
    out = np.empty_like(pts)
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_cur = pts[i]
        p_next = pts[(i + 1) % n]
        e0 = p_cur - p_prev
        e1 = p_next - p_cur
        l0 = max(1e-12, float(np.linalg.norm(e0)))
        l1 = max(1e-12, float(np.linalg.norm(e1)))
        # Inward normal for CCW polygon is (-ey, ex)
        n0 = np.array([-e0[1] / l0, e0[0] / l0])
        n1 = np.array([-e1[1] / l1, e1[0] / l1])
        miter = n0 + n1
        ml = float(np.linalg.norm(miter))
        if ml < 1e-8:
            out[i] = p_cur + n0 * dist
        else:
            miter /= ml
            denom = max(0.35, float(np.dot(miter, n0)))
            out[i] = p_cur + miter * (dist / denom)
    return out


def _map_axis(u, v, w, axis):
    if axis == "z":
        return np.stack([u, v, w], axis=-1)
    if axis == "y":
        return np.stack([u, w, v], axis=-1)
    if axis == "x":
        return np.stack([w, v, u], axis=-1)
    raise ValueError(f"Unknown axis: {axis} (expected x, y, or z)")


def extrude(
    scene,
    name,
    material,
    profile,
    depth,
    *,
    bevel=0.0,
    bevel_steps=2,
    axis="z",
    center=(0.0, 0.0, 0.0),
    cap=True,
    paint=1.0,
):
    """Extrude a 2D closed polygon profile along an axis with optional chamfer/fillet bevel."""
    pts = np.asarray(profile, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError("extrude profile must be a list of at least 3 [x, y] points")
    if _signed_area_2d(pts) < 0:
        pts = pts[::-1].copy()
    depth = float(depth)
    if depth <= 0:
        raise ValueError("extrude depth must be positive")
    bevel = max(0.0, min(float(bevel), depth * 0.45))
    steps = max(1, int(bevel_steps)) if bevel > 0 else 0
    origin = np.asarray(center, dtype=np.float64)
    n = len(pts)

    # Build rings along extrusion axis w in [-depth/2, +depth/2].
    rings_2d = []
    rings_w = []
    half = depth * 0.5
    if steps > 0:
        for k in range(steps, -1, -1):
            ang = 0.5 * np.pi * (k / steps)
            inset = bevel * (1.0 - np.cos(ang))
            w = -half + bevel * (1.0 - np.sin(ang))
            rings_2d.append(_inset_polygon_2d(pts, inset))
            rings_w.append(w)
        for k in range(0, steps + 1):
            ang = 0.5 * np.pi * (k / steps)
            inset = bevel * (1.0 - np.cos(ang))
            w = half - bevel * (1.0 - np.sin(ang))
            rings_2d.append(_inset_polygon_2d(pts, inset))
            rings_w.append(w)
    else:
        rings_2d = [pts, pts]
        rings_w = [-half, half]

    grid_p = np.stack(
        [_map_axis(r[:, 0], r[:, 1], np.full(n, w), axis) + origin for r, w in zip(rings_2d, rings_w)],
        axis=0,
    )
    side = scene.grid(name, material, grid_p, wrap=True, paint=paint)
    added = [side]

    if cap:
        cap_tris = triangulate_polygon_2d(rings_2d[0])
        for suffix, ring2d, w, flip in (
            ("back", rings_2d[0], -half, True),
            ("front", rings_2d[-1], half, False),
        ):
            p3 = _map_axis(ring2d[:, 0], ring2d[:, 1], np.full(n, w), axis) + origin
            f = cap_tris[:, ::-1].copy() if flip else cap_tris.copy()
            nrm = _compute_normals(p3, f)
            uv = ring2d.astype(np.float32)
            span = np.maximum(uv.max(axis=0) - uv.min(axis=0), 1e-6)
            uv = (uv - uv.min(axis=0)) / span
            verts = np.empty((n, 9), dtype=np.float32)
            verts[:, :3] = p3
            verts[:, 3:6] = nrm
            verts[:, 6:8] = uv
            verts[:, 8] = paint
            tan = _compute_tangents(nrm)
            surf = Surface(f"{name}_{suffix}", material, verts, f, tan)
            scene.parts.append(surf)
            added.append(surf)
    return added


def lathe(
    scene,
    name,
    material,
    profile,
    *,
    segments=32,
    angle=360.0,
    axis="y",
    center=(0.0, 0.0, 0.0),
    sub=1,
    textile=False,
    paint=1.0,
):
    """Revolve a 2D [radius, height] profile around an axis."""
    pts = np.asarray(profile, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        raise ValueError("lathe profile must have at least 2 [radius, height] points")
    if sub > 1:
        pts = sample(pts, int(sub))
    r = np.maximum(pts[:, 0], 1e-4)[:, None]
    h = pts[:, 1][:, None]
    full = abs(float(angle) - 360.0) < 1e-5
    segs = max(3, int(segments))
    theta = np.linspace(0.0, np.deg2rad(float(angle)), segs, endpoint=not full)[None, :]
    c0 = r * np.sin(theta)
    c1 = r * np.cos(theta)
    hh = np.broadcast_to(h, c0.shape)
    origin = np.asarray(center, dtype=np.float64)
    if axis == "y":
        p = np.stack([c0, hh, c1], axis=-1) + origin
    elif axis == "z":
        p = np.stack([c0, c1, hh], axis=-1) + origin
    elif axis == "x":
        p = np.stack([hh, c0, c1], axis=-1) + origin
    else:
        raise ValueError(f"Unknown lathe axis: {axis}")
    if full and textile:
        return scene.fabric_loop(name, material, p, paint=paint)
    return scene.grid(name, material, p, wrap=full, paint=paint)


def _weld_vertices(positions, faces, tol=1e-4):
    """Weld coincident vertex positions so face-split primitives subdivide seamlessly."""
    keys = np.round(positions / tol).astype(np.int64)
    _, unique_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    new_pos = positions[unique_idx].astype(np.float64)
    new_faces = inv[faces].astype(np.int32)
    # Drop degenerate triangles created by welding.
    good = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 2] != new_faces[:, 0])
    )
    return new_pos, new_faces[good], unique_idx


def _detect_crease_edges(pos, faces, crease_angle):
    """Return set of undirected edges (u, v) whose adjacent face dihedral angle >= crease_angle (deg)."""
    cos_thresh = float(np.cos(np.deg2rad(float(crease_angle))))
    a, b, c = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    fl = np.linalg.norm(fn, axis=1)
    fn = fn / np.maximum(fl[:, None], 1e-12)

    edge_faces = {}
    for fi, (v0, v1, v2) in enumerate(faces):
        for u, v in ((int(v0), int(v1)), (int(v1), int(v2)), (int(v2), int(v0))):
            ek = (u, v) if u < v else (v, u)
            edge_faces.setdefault(ek, []).append(fi)

    creases = set()
    for ek, flist in edge_faces.items():
        if len(flist) == 2:
            dot = float(np.clip(np.dot(fn[flist[0]], fn[flist[1]]), -1.0, 1.0))
            if dot <= cos_thresh:
                creases.add(ek)
    return creases


def split_sharp_normals(pos, faces, crease_angle=45.0):
    """Split vertices across sharp dihedral edges so flat faces keep crisp normals while smooth regions average."""
    pos = np.asarray(pos, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    nf = len(faces)
    if nf == 0:
        return pos, faces, np.zeros_like(pos)

    a, b, c = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
    fn_raw = np.cross(b - a, c - a)
    fl = np.linalg.norm(fn_raw, axis=1)
    fn = fn_raw / np.maximum(fl[:, None], 1e-12)
    cos_thresh = float(np.cos(np.deg2rad(float(crease_angle))))

    # Group incident faces around each vertex into smooth fans separated by sharp edges.
    v_faces = [[] for _ in range(len(pos))]
    for fi in range(nf):
        for ci in range(3):
            v_faces[int(faces[fi, ci])].append(fi)

    new_pos = []
    new_nrm = []
    new_faces = np.empty_like(faces)

    for vi, flist in enumerate(v_faces):
        if not flist:
            continue
        # Cluster incident faces by normal similarity (connected components with dot >= cos_thresh).
        used = [False] * len(flist)
        for idx in range(len(flist)):
            if used[idx]:
                continue
            used[idx] = True
            cluster = [flist[idx]]
            stack = [idx]
            while stack:
                cur = stack.pop()
                n_cur = fn[flist[cur]]
                for j in range(len(flist)):
                    if not used[j] and float(np.dot(n_cur, fn[flist[j]])) >= cos_thresh:
                        used[j] = True
                        cluster.append(flist[j])
                        stack.append(j)
            avg_n = np.sum(fn_raw[cluster], axis=0)
            nl = float(np.linalg.norm(avg_n))
            avg_n = avg_n / nl if nl > 1e-12 else fn[cluster[0]]
            nvi = len(new_pos)
            new_pos.append(pos[vi])
            new_nrm.append(avg_n)
            for fi in cluster:
                for ci in range(3):
                    if int(faces[fi, ci]) == vi:
                        new_faces[fi, ci] = nvi

    return (
        np.asarray(new_pos, dtype=np.float64),
        new_faces,
        unit(np.asarray(new_nrm, dtype=np.float64)),
    )


def _loop_step(pos, faces, crease_edges=None):
    """One iteration of Loop subdivision (with optional Hoppe piecewise-smooth crease edges)."""
    nv = len(pos)
    creases = crease_edges if crease_edges is not None else set()
    # Build edge adjacency: edge (u, v) -> list of opposite vertices
    edge_opp = {}
    for a, b, c in faces:
        for u, v, opp in ((int(a), int(b), int(c)), (int(b), int(c), int(a)), (int(c), int(a), int(b))):
            key = (u, v) if u < v else (v, u)
            edge_opp.setdefault(key, []).append(opp)

    # Odd (edge) vertices
    edge_idx = {}
    odd_pos = []
    neighbors = [[] for _ in range(nv)]
    boundary_neighbors = [[] for _ in range(nv)]
    next_creases = set()

    for (u, v), opps in edge_opp.items():
        mid_id = nv + len(odd_pos)
        edge_idx[(u, v)] = mid_id
        neighbors[u].append(v)
        neighbors[v].append(u)
        is_crease = (len(opps) != 2) or ((u, v) in creases)
        if not is_crease:
            p = 0.375 * (pos[u] + pos[v]) + 0.125 * (pos[opps[0]] + pos[opps[1]])
        else:
            p = 0.5 * (pos[u] + pos[v])
            boundary_neighbors[u].append(v)
            boundary_neighbors[v].append(u)
            if (u, v) in creases:
                next_creases.add((u, mid_id) if u < mid_id else (mid_id, u))
                next_creases.add((v, mid_id) if v < mid_id else (mid_id, v))
        odd_pos.append(p)

    # Even (original) vertices
    even_pos = pos.copy()
    for i in range(nv):
        bn = boundary_neighbors[i]
        if len(bn) == 2:
            even_pos[i] = 0.75 * pos[i] + 0.125 * (pos[bn[0]] + pos[bn[1]])
        elif len(bn) >= 3:
            # Corner vertex (3+ incident crease/boundary edges): keep pinned.
            even_pos[i] = pos[i]
        elif not bn:
            nb = neighbors[i]
            k = len(nb)
            if k >= 3:
                beta = 3.0 / 16.0 if k == 3 else (3.0 / (8.0 * k))
                even_pos[i] = (1.0 - k * beta) * pos[i] + beta * pos[nb].sum(axis=0)

    all_pos = np.vstack([even_pos, np.asarray(odd_pos, dtype=np.float64)]) if odd_pos else even_pos
    new_faces = np.empty((len(faces) * 4, 3), dtype=np.int32)
    for fi, (a, b, c) in enumerate(faces):
        a, b, c = int(a), int(b), int(c)
        ab = edge_idx[(a, b) if a < b else (b, a)]
        bc = edge_idx[(b, c) if b < c else (c, b)]
        ca = edge_idx[(c, a) if c < a else (a, c)]
        base = fi * 4
        new_faces[base] = (a, ab, ca)
        new_faces[base + 1] = (b, bc, ab)
        new_faces[base + 2] = (c, ca, bc)
        new_faces[base + 3] = (ab, bc, ca)
    return all_pos, new_faces, next_creases


def subdivide_surface(surf, levels=1, *, crease_angle=None):
    """Apply Loop subdivision to a Surface, welding seam duplicates first and optionally preserving sharp creases."""
    levels = int(levels)
    if levels <= 0:
        return surf
    pos, faces, uidx = _weld_vertices(surf.vertices[:, :3].astype(np.float64), surf.faces)
    paint = float(np.mean(surf.vertices[uidx, 8]))
    creases = _detect_crease_edges(pos, faces, crease_angle) if crease_angle is not None else None
    for _ in range(levels):
        pos, faces, creases = _loop_step(pos, faces, crease_edges=creases)
    if crease_angle is not None:
        pos, faces, nrm = split_sharp_normals(pos, faces, crease_angle=crease_angle)
    else:
        nrm = _compute_normals(pos, faces)
    tan = _compute_tangents(nrm)
    verts = np.empty((len(pos), 9), dtype=np.float32)
    verts[:, :3] = pos
    verts[:, 3:6] = nrm
    # Simple spherical/planar UV fallback
    lo = pos.min(axis=0)
    span = np.maximum(pos.max(axis=0) - lo, 1e-6)
    verts[:, 6] = (pos[:, 0] - lo[0]) / span[0]
    verts[:, 7] = (pos[:, 1] - lo[1]) / span[1]
    verts[:, 8] = paint
    return Surface(surf.name, surf.material, verts, faces, tan)


def subdivide(scene, parts=None, *, levels=1, crease_angle=None):
    """Subdivide specified surfaces (or all surfaces in scene) in-place."""
    targets = scene.parts if parts is None else parts
    target_ids = {id(p) for p in targets}
    for i, part in enumerate(scene.parts):
        if id(part) in target_ids:
            scene.parts[i] = subdivide_surface(part, levels=levels, crease_angle=crease_angle)


def mirror(scene, parts=None, *, axis="x", pivot=0.0):
    """Append mirrored copies of surfaces across axis = pivot."""
    idx = "xyz".index(axis)
    targets = list(scene.parts if parts is None else parts)
    added = []
    for part in targets:
        v = part.vertices.copy()
        t = part.tangent.copy()
        f = part.faces[:, ::-1].copy()
        v[:, idx] = 2.0 * pivot - v[:, idx]
        v[:, 3 + idx] = -v[:, 3 + idx]
        t[:, idx] = -t[:, idx]
        surf = Surface(f"{part.name}_mirror", part.material, v, f, t)
        scene.parts.append(surf)
        added.append(surf)
    return added


def array(
    scene,
    parts=None,
    *,
    count=3,
    offset=(30.0, 0.0, 0.0),
    rotate_step=(0.0, 0.0, 0.0),
    scale_step=(1.0, 1.0, 1.0),
    pivot=(0.0, 0.0, 0.0),
):
    """Duplicate surfaces (count - 1) times with cumulative offset, rotation, and scale."""
    count = int(count)
    if count < 1:
        raise ValueError("array count must be >= 1")
    targets = list(scene.parts if parts is None else parts)
    off = np.asarray(offset, dtype=np.float64)
    rot_step = np.asarray(rotate_step, dtype=np.float64)
    sc_step = np.asarray(scale_step, dtype=np.float64)
    piv = np.asarray(pivot, dtype=np.float64)
    added = []
    for k in range(1, count):
        rot_m = euler(*(rot_step * k)) if np.any(rot_step != 0) else None
        sc = sc_step**k
        trans = off * k
        start = len(scene.parts)
        for part in targets:
            scene.parts.append(
                Surface(
                    f"{part.name}_{k}",
                    part.material,
                    part.vertices.copy(),
                    part.faces.copy(),
                    part.tangent.copy(),
                )
            )
        scene.transform(start, rot_m, pivot=piv, scale=sc, offset=trans)
        added.extend(scene.parts[start:])
    return added
