"""Garland-Heckbert Quadric Error Metrics (QEM) edge-collapse mesh decimation (LOD)."""

import heapq

import numpy as np

from .geometry import Surface
from .io import _compute_normals, _compute_tangents


def _plane_quadric(a, b, c):
    """Compute area-weighted 4x4 plane quadric matrix for triangle (a, b, c)."""
    n = np.cross(b - a, c - a)
    area2 = float(np.linalg.norm(n))
    if area2 < 1e-12:
        return np.zeros((4, 4), dtype=np.float64), np.zeros(3, dtype=np.float64), 0.0
    n_unit = n / area2
    d = -float(np.dot(n_unit, a))
    p = np.array([n_unit[0], n_unit[1], n_unit[2], d], dtype=np.float64)
    return np.outer(p, p) * (0.5 * area2), n_unit, 0.5 * area2


def _boundary_quadric(p0, p1, face_n, weight=100.0):
    """Perpendicular penalty plane along a boundary or UV seam edge."""
    edge = p1 - p0
    elen = float(np.linalg.norm(edge))
    if elen < 1e-12:
        return np.zeros((4, 4), dtype=np.float64)
    bn = np.cross(edge / elen, face_n)
    bn_len = float(np.linalg.norm(bn))
    if bn_len < 1e-12:
        return np.zeros((4, 4), dtype=np.float64)
    bn /= bn_len
    d = -float(np.dot(bn, p0))
    p = np.array([bn[0], bn[1], bn[2], d], dtype=np.float64)
    return np.outer(p, p) * (weight * elen)


def _eval_quadric(Q, v):
    x = np.array([v[0], v[1], v[2], 1.0], dtype=np.float64)
    return max(0.0, float(x @ Q @ x))


def _optimal_collapse(Q, p0, p1):
    """Return (cost, opt_pos, t) where t in [0, 1] is the blend parameter from p0 to p1."""
    A = Q[:3, :3]
    b = Q[:3, 3]
    cand = [
        (_eval_quadric(Q, p0), p0, 0.0),
        (_eval_quadric(Q, p1), p1, 1.0),
        (_eval_quadric(Q, 0.5 * (p0 + p1)), 0.5 * (p0 + p1), 0.5),
    ]
    det = float(np.linalg.det(A))
    if abs(det) > 1e-10:
        try:
            x = np.linalg.solve(A, -b)
            if np.all(np.isfinite(x)):
                # Reject wild extrapolations far outside the edge segment.
                edge_len = float(np.linalg.norm(p1 - p0))
                mid = 0.5 * (p0 + p1)
                if float(np.linalg.norm(x - mid)) <= max(edge_len * 2.0, 1e-3):
                    e = p1 - p0
                    e2 = float(np.dot(e, e))
                    t = float(np.clip(np.dot(x - p0, e) / max(e2, 1e-12), 0.0, 1.0))
                    cand.append((_eval_quadric(Q, x), x, t))
        except np.linalg.LinAlgError:
            pass
    cand.sort(key=lambda item: item[0])
    return cand[0]


def decimate_surface(
    surf,
    *,
    target_ratio=0.5,
    target_triangles=None,
    preserve_boundary=True,
    preserve_uv_seams=True,
):
    """Decimate a Surface via Garland-Heckbert QEM edge collapses."""
    orig_faces = surf.faces.astype(np.int32)
    orig_nf = len(orig_faces)
    if orig_nf <= 4:
        return surf

    if target_triangles is not None:
        goal = max(4, int(target_triangles))
    else:
        ratio = float(target_ratio)
        if not 0.0 < ratio <= 1.0:
            raise ValueError("target_ratio must be in (0, 1]")
        if ratio >= 0.999:
            return surf
        goal = max(4, int(round(orig_nf * ratio)))

    if orig_nf <= goal:
        return surf

    # Weld coincident positions for topological connectivity while tracking UV seam vertices.
    raw_pos = surf.vertices[:, :3].astype(np.float64)
    raw_uv = surf.vertices[:, 6:8].astype(np.float64)
    raw_paint = surf.vertices[:, 8].astype(np.float64)
    tol = 1e-4
    keys = np.round(raw_pos / tol).astype(np.int64)
    _, unique_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)

    nv = len(unique_idx)
    pos = raw_pos[unique_idx].copy()
    uv = raw_uv[unique_idx].copy()
    paint = raw_paint[unique_idx].copy()

    # Detect welded vertices that had multiple distinct UVs (UV seams).
    seam_vert = np.zeros(nv, dtype=bool)
    if preserve_uv_seams:
        for orig_i, wi in enumerate(inv):
            if np.linalg.norm(raw_uv[orig_i] - uv[wi]) > 1e-3:
                seam_vert[wi] = True

    faces = inv[orig_faces].astype(np.int32)
    valid_init = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces = faces[valid_init].copy()
    nf = len(faces)
    if nf <= goal:
        return surf

    face_alive = np.ones(nf, dtype=bool)
    vert_alive = np.ones(nv, dtype=bool)
    v_faces = [set() for _ in range(nv)]
    Q = np.zeros((nv, 4, 4), dtype=np.float64)
    face_normals = np.zeros((nf, 3), dtype=np.float64)

    edge_faces = {}
    for fi in range(nf):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        qf, fn, _ = _plane_quadric(pos[a], pos[b], pos[c])
        face_normals[fi] = fn
        Q[a] += qf
        Q[b] += qf
        Q[c] += qf
        v_faces[a].add(fi)
        v_faces[b].add(fi)
        v_faces[c].add(fi)
        for u, v in ((a, b), (b, c), (c, a)):
            ek = (u, v) if u < v else (v, u)
            edge_faces.setdefault(ek, []).append(fi)

    # Add boundary & UV seam penalty quadrics.
    boundary_vert = np.zeros(nv, dtype=bool)
    for (u, v), flist in edge_faces.items():
        if preserve_boundary and len(flist) == 1:
            boundary_vert[u] = True
            boundary_vert[v] = True
            qb = _boundary_quadric(pos[u], pos[v], face_normals[flist[0]], weight=120.0)
            Q[u] += qb
            Q[v] += qb
        elif preserve_uv_seams and seam_vert[u] and seam_vert[v]:
            qb = _boundary_quadric(pos[u], pos[v], face_normals[flist[0]], weight=25.0)
            Q[u] += qb
            Q[v] += qb

    # Build vertex neighbor sets and initial priority queue.
    v_nb = [set() for _ in range(nv)]
    for u, v in edge_faces:
        v_nb[u].add(v)
        v_nb[v].add(u)

    ver = np.zeros(nv, dtype=np.int32)
    heap = []

    def push_edge(u, v):
        if u > v:
            u, v = v, u
        if not (vert_alive[u] and vert_alive[v]) or v not in v_nb[u]:
            return
        cost, opt, t = _optimal_collapse(Q[u] + Q[v], pos[u], pos[v])
        heapq.heappush(heap, (cost, int(ver[u]), int(ver[v]), u, v, float(opt[0]), float(opt[1]), float(opt[2]), t))

    for u, v in edge_faces:
        push_edge(u, v)

    alive_tris = nf
    while alive_tris > goal and heap:
        cost, vu, vv, u, v, ox, oy, oz, t = heapq.heappop(heap)
        if not (vert_alive[u] and vert_alive[v]):
            continue
        if ver[u] != vu or ver[v] != vv or v not in v_nb[u]:
            continue

        opt = np.array([ox, oy, oz], dtype=np.float64)

        # Fold-over guard: reject collapse if any surviving incident triangle flips normal.
        affected = (v_faces[u] | v_faces[v])
        flipped = False
        for fi in affected:
            if not face_alive[fi]:
                continue
            a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
            if (u in (a, b, c)) and (v in (a, b, c)):
                continue  # This triangle will be removed.
            pa = opt if a in (u, v) else pos[a]
            pb = opt if b in (u, v) else pos[b]
            pc = opt if c in (u, v) else pos[c]
            new_n = np.cross(pb - pa, pc - pa)
            nl = float(np.linalg.norm(new_n))
            if nl < 1e-12:
                continue
            if float(np.dot(new_n / nl, face_normals[fi])) <= 0.15:
                flipped = True
                break
        if flipped:
            continue

        # Collapse v into u.
        pos[u] = opt
        uv[u] = (1.0 - t) * uv[u] + t * uv[v]
        paint[u] = (1.0 - t) * paint[u] + t * paint[v]
        Q[u] = Q[u] + Q[v]
        boundary_vert[u] = boundary_vert[u] or boundary_vert[v]
        vert_alive[v] = False
        ver[u] += 1
        ver[v] += 1

        # Update incident faces.
        for fi in list(v_faces[v]):
            if not face_alive[fi]:
                continue
            a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
            if u in (a, b, c):
                face_alive[fi] = False
                alive_tris -= 1
                v_faces[a].discard(fi)
                v_faces[b].discard(fi)
                v_faces[c].discard(fi)
            else:
                if a == v:
                    faces[fi, 0] = u
                elif b == v:
                    faces[fi, 1] = u
                elif c == v:
                    faces[fi, 2] = u
                v_faces[u].add(fi)

        # Recompute normals for surviving faces incident to u.
        for fi in list(v_faces[u]):
            if not face_alive[fi]:
                v_faces[u].discard(fi)
                continue
            a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
            if a == b or b == c or c == a:
                face_alive[fi] = False
                alive_tris -= 1
                v_faces[a].discard(fi)
                v_faces[b].discard(fi)
                v_faces[c].discard(fi)
                continue
            n = np.cross(pos[b] - pos[a], pos[c] - pos[a])
            nl = float(np.linalg.norm(n))
            if nl > 1e-12:
                face_normals[fi] = n / nl

        # Update neighbor graph and re-push edges incident to u.
        v_nb[u].discard(v)
        for nb in list(v_nb[v]):
            v_nb[nb].discard(v)
            if nb != u and vert_alive[nb]:
                v_nb[u].add(nb)
                v_nb[nb].add(u)
        v_nb[v].clear()

        for nb in v_nb[u]:
            push_edge(u, nb)

    # Compact surviving faces and vertices.
    kept_faces = faces[face_alive]
    if len(kept_faces) == 0:
        return surf
    used_v = np.unique(kept_faces.ravel())
    remap = np.full(nv, -1, dtype=np.int32)
    remap[used_v] = np.arange(len(used_v), dtype=np.int32)
    out_faces = remap[kept_faces].astype(np.int32)
    out_pos = pos[used_v]
    out_nrm = _compute_normals(out_pos, out_faces)
    out_tan = _compute_tangents(out_nrm)

    out_verts = np.empty((len(used_v), 9), dtype=np.float32)
    out_verts[:, :3] = out_pos
    out_verts[:, 3:6] = out_nrm
    out_verts[:, 6:8] = uv[used_v]
    out_verts[:, 8] = paint[used_v]
    return Surface(surf.name, surf.material, out_verts, out_faces, out_tan)


decimate_mesh = decimate_surface


def decimate_scene(
    scene,
    parts=None,
    *,
    target_ratio=0.5,
    target_triangles=None,
    preserve_boundary=True,
    preserve_uv_seams=True,
):
    """Decimate specified surfaces (or all surfaces in scene) in-place and return summary stats."""
    targets = scene.parts if parts is None else parts
    target_ids = {id(p) for p in targets}
    orig_total = sum(len(p.faces) for p in scene.parts if id(p) in target_ids)
    for i, part in enumerate(scene.parts):
        if id(part) in target_ids:
            per_part_target = None
            if target_triangles is not None and orig_total > 0:
                per_part_target = max(4, int(round(target_triangles * (len(part.faces) / orig_total))))
            scene.parts[i] = decimate_surface(
                part,
                target_ratio=target_ratio,
                target_triangles=per_part_target,
                preserve_boundary=preserve_boundary,
                preserve_uv_seams=preserve_uv_seams,
            )
    new_total = sum(len(p.faces) for p in scene.parts if id(p) in target_ids or p.name in {t.name for t in targets})
    return {
        "original_triangles": int(orig_total),
        "decimated_triangles": int(sum(len(p.faces) for p in scene.parts)),
        "ratio": round(float(sum(len(p.faces) for p in scene.parts)) / max(1, orig_total), 4),
    }
