"""Automatic UV unwrapping (box projection & normal-clustered smart island packing) and UV validation."""

from collections import deque

import numpy as np

from .geometry import Surface, unit


def _face_normals(pos, faces):
    a, b, c = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    lens = np.linalg.norm(fn, axis=1)
    area = 0.5 * lens
    nrm = fn / np.maximum(lens[:, None], 1e-12)
    return nrm, area


def box_project_uv(surf, *, scale=None):
    """Triplanar box-projection UV unwrap with clean per-plane vertex splits into [0, 1]^2."""
    pos = surf.vertices[:, :3].astype(np.float64)
    faces = surf.faces.astype(np.int32)
    if len(faces) == 0:
        return surf

    fn, _ = _face_normals(pos, faces)
    # 6 box directions: +X, -X, +Y, -Y, +Z, -Z
    abs_n = np.abs(fn)
    dom = np.argmax(abs_n, axis=1)
    signs = np.take_along_axis(fn, dom[:, None], axis=1)[:, 0] >= 0.0
    plane_id = dom * 2 + np.where(signs, 0, 1)

    lo = pos.min(axis=0)
    span = np.maximum(pos.max(axis=0) - lo, 1e-6)
    max_span = float(span.max()) if scale is None else max(float(scale), 1e-6)

    # Split vertices by (orig_v, plane_id) so no triangle straddles a box projection seam.
    new_verts = []
    new_tan = []
    new_faces = np.empty_like(faces)
    vmap = {}

    for fi in range(len(faces)):
        pid = int(plane_id[fi])
        axis = pid // 2
        for ci in range(3):
            vi = int(faces[fi, ci])
            key = (vi, pid)
            nvi = vmap.get(key)
            if nvi is None:
                nvi = len(new_verts)
                vmap[key] = nvi
                v = surf.vertices[vi].copy()
                p = (pos[vi] - lo) / max_span
                if axis == 0:  # X dominant -> project YZ
                    u, w = p[2], p[1]
                elif axis == 1:  # Y dominant -> project XZ
                    u, w = p[0], p[2]
                else:  # Z dominant -> project XY
                    u, w = p[0], p[1]
                v[6] = float(np.clip(u, 0.0, 1.0))
                v[7] = float(np.clip(w, 0.0, 1.0))
                new_verts.append(v)
                new_tan.append(surf.tangent[vi])
            new_faces[fi, ci] = nvi

    return Surface(
        surf.name,
        surf.material,
        np.asarray(new_verts, dtype=np.float32),
        new_faces,
        np.asarray(new_tan, dtype=np.float32),
    )


def _island_basis(normal):
    n = unit(np.asarray(normal, dtype=np.float64))
    ref = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = unit(np.cross(ref, n))
    v = unit(np.cross(n, u))
    return u, v


def _pack_shelves(rects, margin):
    """Greedy deterministic shelf packing of (idx, w, h) rectangles into a square, normalized to [0, 1]."""
    if not rects:
        return {}, 1.0
    total_area = sum((w + margin) * (h + margin) for _, w, h in rects)
    max_w = max(w + margin for _, w, h in rects)
    target_w = max(max_w, float(np.sqrt(total_area)) * 1.12, 1e-6)

    order = sorted(rects, key=lambda r: (-r[2], -r[1], r[0]))
    placements = {}
    x = margin * 0.5
    y = margin * 0.5
    shelf_h = 0.0
    used_w = 0.0

    for idx, w, h in order:
        if x + w + margin * 0.5 > target_w and x > margin * 0.5:
            x = margin * 0.5
            y += shelf_h + margin
            shelf_h = 0.0
        placements[idx] = (x, y)
        x += w + margin
        used_w = max(used_w, x)
        shelf_h = max(shelf_h, h)

    used_h = y + shelf_h + margin * 0.5
    side = max(used_w, used_h, 1e-6)
    return placements, side


def smart_uv_unwrap(surf, *, angle_limit=66.0, margin=0.02):
    """Normal-clustered chart island UV unwrapping with deterministic shelf packing into [0, 1]^2."""
    pos = surf.vertices[:, :3].astype(np.float64)
    faces = surf.faces.astype(np.int32)
    nf = len(faces)
    if nf == 0:
        return surf

    cos_lim = float(np.cos(np.deg2rad(np.clip(angle_limit, 1.0, 179.0))))
    fn, area = _face_normals(pos, faces)

    # Build face adjacency via shared quantized positions so face-split boxes still cluster cleanly.
    pos_keys = [tuple(np.round(p * 1e4).astype(np.int64)) for p in pos]
    edge_faces = {}
    for fi in range(nf):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        ka, kb, kc = pos_keys[a], pos_keys[b], pos_keys[c]
        for u, v in ((ka, kb), (kb, kc), (kc, ka)):
            ek = (u, v) if u < v else (v, u)
            edge_faces.setdefault(ek, []).append(fi)

    adj = [[] for _ in range(nf)]
    for flist in edge_faces.values():
        if len(flist) == 2:
            f0, f1 = flist
            adj[f0].append(f1)
            adj[f1].append(f0)

    # BFS clustering into islands bounded by dihedral angle_limit against island seed normal.
    visited = np.zeros(nf, dtype=bool)
    islands = []
    for seed in range(nf):
        if visited[seed]:
            continue
        visited[seed] = True
        seed_n = fn[seed]
        comp = [seed]
        q = deque([seed])
        while q:
            cur = q.popleft()
            for nb in adj[cur]:
                if not visited[nb] and float(np.dot(fn[nb], seed_n)) >= cos_lim:
                    visited[nb] = True
                    comp.append(nb)
                    q.append(nb)
        islands.append(comp)

    # Project each island onto its area-weighted average normal plane.
    island_uvs = []
    rects = []
    world_scale = max(float(np.linalg.norm(pos.max(axis=0) - pos.min(axis=0))), 1e-6)
    pad = max(0.0, float(margin)) * world_scale

    for idx, comp in enumerate(islands):
        comp_arr = np.asarray(comp, dtype=np.int32)
        avg_n = np.sum(fn[comp_arr] * np.maximum(area[comp_arr], 1e-8)[:, None], axis=0)
        if np.linalg.norm(avg_n) < 1e-10:
            avg_n = fn[comp_arr[0]]
        u_ax, v_ax = _island_basis(avg_n)
        uniq_v = np.unique(faces[comp_arr].ravel())
        pts = pos[uniq_v]
        uv = np.column_stack([pts @ u_ax, pts @ v_ax])
        uv_min = uv.min(axis=0)
        uv_local = uv - uv_min
        w = max(float(uv_local[:, 0].max()), 1e-5 * world_scale)
        h = max(float(uv_local[:, 1].max()), 1e-5 * world_scale)
        island_uvs.append((comp, uniq_v, uv_local))
        rects.append((idx, w, h))

    placements, side = _pack_shelves(rects, pad)
    inv_side = 1.0 / side

    # Emit split vertices per island so every island has clean non-overlapping UVs in [0, 1].
    new_verts = []
    new_tan = []
    new_faces = np.empty_like(faces)

    for idx, (comp, uniq_v, uv_local) in enumerate(island_uvs):
        ox, oy = placements[idx]
        vmap = {}
        for local_i, vi in enumerate(uniq_v):
            vi_int = int(vi)
            nvi = len(new_verts)
            vmap[vi_int] = nvi
            v = surf.vertices[vi_int].copy()
            v[6] = float(np.clip((ox + uv_local[local_i, 0]) * inv_side, 0.0, 1.0))
            v[7] = float(np.clip((oy + uv_local[local_i, 1]) * inv_side, 0.0, 1.0))
            new_verts.append(v)
            new_tan.append(surf.tangent[vi_int])
        for fi in comp:
            new_faces[fi, 0] = vmap[int(faces[fi, 0])]
            new_faces[fi, 1] = vmap[int(faces[fi, 1])]
            new_faces[fi, 2] = vmap[int(faces[fi, 2])]

    return Surface(
        surf.name,
        surf.material,
        np.asarray(new_verts, dtype=np.float32),
        new_faces,
        np.asarray(new_tan, dtype=np.float32),
    )


def unwrap_scene(scene, parts=None, *, method="smart", angle_limit=66.0, margin=0.02):
    """Apply automatic UV unwrapping to specified surfaces (or all surfaces in scene) in-place."""
    if method not in ("smart", "box"):
        raise ValueError(f"Unknown UV unwrap method: {method!r} (expected 'smart' or 'box')")
    targets = scene.parts if parts is None else parts
    target_ids = {id(p) for p in targets}
    for i, part in enumerate(scene.parts):
        if id(part) in target_ids:
            if method == "box":
                scene.parts[i] = box_project_uv(part)
            else:
                scene.parts[i] = smart_uv_unwrap(part, angle_limit=angle_limit, margin=margin)


def validate_uvs(surf):
    """Validate UV bounds [0, 1], non-zero triangle UV area, and total UV coverage."""
    uv = surf.vertices[:, 6:8].astype(np.float64)
    faces = surf.faces.astype(np.int32)
    if len(uv) == 0 or len(faces) == 0:
        return {
            "in_bounds": True,
            "min_uv": [0.0, 0.0],
            "max_uv": [0.0, 0.0],
            "zero_area_tris": 0,
            "total_area": 0.0,
            "finite": True,
        }
    finite = bool(np.all(np.isfinite(uv)))
    lo = uv.min(axis=0)
    hi = uv.max(axis=0)
    in_bounds = bool(finite and lo[0] >= -1e-5 and lo[1] >= -1e-5 and hi[0] <= 1.0 + 1e-5 and hi[1] <= 1.0 + 1e-5)
    a, b, c = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    areas = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    zero_area = int(np.sum(areas < 1e-10))
    return {
        "in_bounds": in_bounds,
        "min_uv": [round(float(lo[0]), 6), round(float(lo[1]), 6)],
        "max_uv": [round(float(hi[0]), 6), round(float(hi[1]), 6)],
        "zero_area_tris": zero_area,
        "total_area": round(float(areas.sum()), 6),
        "finite": finite,
    }
