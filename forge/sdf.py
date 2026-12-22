"""Signed Distance Field (SDF) hybrid modeling with Dual Surface Nets mesher."""

import numpy as np

from .geometry import Surface, unit
from .io import _compute_tangents
from .ops import split_sharp_normals


# --- Vectorized SDF primitives (p has shape (..., 3)) ---


def sdf_sphere(p, center=(0, 0, 0), radius=10.0):
    c = np.asarray(center, dtype=np.float64)
    return np.linalg.norm(p - c, axis=-1) - float(radius)


def sdf_box(p, center=(0, 0, 0), size=(20, 20, 20), radius=0.0):
    c = np.asarray(center, dtype=np.float64)
    r = float(radius)
    b = np.maximum(np.asarray(size, dtype=np.float64) * 0.5 - r, 1e-6)
    q = np.abs(p - c) - b
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0) - r


def sdf_capsule(p, a=(0, -10, 0), b=(0, 10, 0), radius=5.0):
    pa = p - np.asarray(a, dtype=np.float64)
    ba = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    denom = max(1e-12, float(np.dot(ba, ba)))
    h = np.clip(np.sum(pa * ba, axis=-1) / denom, 0.0, 1.0)
    return np.linalg.norm(pa - h[..., None] * ba, axis=-1) - float(radius)


def sdf_cylinder(p, center=(0, 0, 0), radius=10.0, height=30.0):
    q = p - np.asarray(center, dtype=np.float64)
    d_xz = np.hypot(q[..., 0], q[..., 2]) - float(radius)
    d_y = np.abs(q[..., 1]) - float(height) * 0.5
    return np.minimum(np.maximum(d_xz, d_y), 0.0) + np.hypot(np.maximum(d_xz, 0.0), np.maximum(d_y, 0.0))


def sdf_torus(p, center=(0, 0, 0), major=15.0, minor=4.0, axis="y"):
    q = p - np.asarray(center, dtype=np.float64)
    if axis == "y":
        r_plane, axial = np.hypot(q[..., 0], q[..., 2]), q[..., 1]
    elif axis == "z":
        r_plane, axial = np.hypot(q[..., 0], q[..., 1]), q[..., 2]
    elif axis == "x":
        r_plane, axial = np.hypot(q[..., 1], q[..., 2]), q[..., 0]
    else:
        raise ValueError(f"Unknown torus axis: {axis}")
    return np.hypot(r_plane - float(major), axial) - float(minor)


def sdf_ellipsoid(p, center=(0, 0, 0), radii=(10, 15, 10)):
    q = p - np.asarray(center, dtype=np.float64)
    r = np.maximum(np.asarray(radii, dtype=np.float64), 1e-6)
    k0 = np.linalg.norm(q / r, axis=-1)
    k1 = np.linalg.norm(q / (r * r), axis=-1)
    return np.where(k1 > 1e-12, k0 * (k0 - 1.0) / np.maximum(k1, 1e-12), -float(r.min()))


# --- CSG and smooth CSG combinators ---


def op_union(d1, d2, k=0.0):
    if k <= 0.0:
        return np.minimum(d1, d2)
    h = np.clip(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0)
    return d2 * (1.0 - h) + d1 * h - k * h * (1.0 - h)


def op_subtract(d1, d2, k=0.0):
    if k <= 0.0:
        return np.maximum(d1, -d2)
    h = np.clip(0.5 - 0.5 * (d1 + d2) / k, 0.0, 1.0)
    return d1 * (1.0 - h) + (-d2) * h + k * h * (1.0 - h)


def op_intersect(d1, d2, k=0.0):
    if k <= 0.0:
        return np.maximum(d1, d2)
    h = np.clip(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0)
    return d2 * (1.0 - h) + d1 * h + k * h * (1.0 - h)


# --- Declarative SDF tree compiler & bounds estimation ---


def _node_bounds(node):
    op = node.get("op")
    if op == "sphere":
        c = np.asarray(node.get("center", (0, 0, 0)), float)
        r = float(node.get("radius", 10.0))
        return c - r, c + r
    if op == "box":
        c = np.asarray(node.get("center", (0, 0, 0)), float)
        s = np.asarray(node.get("size", (20, 20, 20)), float) * 0.5
        return c - s, c + s
    if op == "capsule":
        a = np.asarray(node.get("a", (0, -10, 0)), float)
        b = np.asarray(node.get("b", (0, 10, 0)), float)
        r = float(node.get("radius", 5.0))
        return np.minimum(a, b) - r, np.maximum(a, b) + r
    if op == "cylinder":
        c = np.asarray(node.get("center", (0, 0, 0)), float)
        r = float(node.get("radius", 10.0))
        h = float(node.get("height", 30.0)) * 0.5
        e = np.array([r, h, r])
        return c - e, c + e
    if op == "torus":
        c = np.asarray(node.get("center", (0, 0, 0)), float)
        M = float(node.get("major", 15.0))
        m = float(node.get("minor", 4.0))
        axis = node.get("axis", "y")
        e = np.array([M + m, m, M + m]) if axis == "y" else (
            np.array([M + m, M + m, m]) if axis == "z" else np.array([m, M + m, M + m])
        )
        return c - e, c + e
    if op == "ellipsoid":
        c = np.asarray(node.get("center", (0, 0, 0)), float)
        r = np.asarray(node.get("radii", (10, 15, 10)), float)
        return c - r, c + r
    if op in ("union", "subtract", "intersect"):
        children = node.get("children", [])
        if not children:
            raise ValueError(f"SDF {op} requires at least 1 child")
        k = float(node.get("k", 0.0))
        if op == "subtract":
            lo, hi = _node_bounds(children[0])
            return lo - k, hi + k
        bnds = [_node_bounds(ch) for ch in children]
        lo = np.min([b[0] for b in bnds], axis=0) - k
        hi = np.max([b[1] for b in bnds], axis=0) + k
        return lo, hi
    raise ValueError(f"Unknown SDF op: {op!r}")


def compile_sdf(node):
    """Compile a declarative SDF JSON tree into a vectorized callable f(p) -> float64."""
    if not isinstance(node, dict) or "op" not in node:
        raise ValueError("SDF node must be an object with 'op'")
    op = node["op"]
    if op == "sphere":
        c = tuple(float(v) for v in node.get("center", (0, 0, 0)))
        r = float(node.get("radius", 10.0))
        return lambda p: sdf_sphere(p, c, r)
    if op == "box":
        c = tuple(float(v) for v in node.get("center", (0, 0, 0)))
        s = tuple(float(v) for v in node.get("size", (20, 20, 20)))
        r = float(node.get("radius", 0.0))
        return lambda p: sdf_box(p, c, s, r)
    if op == "capsule":
        a = tuple(float(v) for v in node.get("a", (0, -10, 0)))
        b = tuple(float(v) for v in node.get("b", (0, 10, 0)))
        r = float(node.get("radius", 5.0))
        return lambda p: sdf_capsule(p, a, b, r)
    if op == "cylinder":
        c = tuple(float(v) for v in node.get("center", (0, 0, 0)))
        r = float(node.get("radius", 10.0))
        h = float(node.get("height", 30.0))
        return lambda p: sdf_cylinder(p, c, r, h)
    if op == "torus":
        c = tuple(float(v) for v in node.get("center", (0, 0, 0)))
        M = float(node.get("major", 15.0))
        m = float(node.get("minor", 4.0))
        axis = node.get("axis", "y")
        return lambda p: sdf_torus(p, c, M, m, axis)
    if op == "ellipsoid":
        c = tuple(float(v) for v in node.get("center", (0, 0, 0)))
        r = tuple(float(v) for v in node.get("radii", (10, 15, 10)))
        return lambda p: sdf_ellipsoid(p, c, r)
    if op in ("union", "subtract", "intersect"):
        children = [compile_sdf(ch) for ch in node.get("children", [])]
        if not children:
            raise ValueError(f"SDF {op} requires at least 1 child")
        k = float(node.get("k", 0.0))
        comb = {"union": op_union, "subtract": op_subtract, "intersect": op_intersect}[op]

        def eval_comb(p):
            acc = children[0](p)
            for fn in children[1:]:
                acc = comb(acc, fn(p), k)
            return acc

        return eval_comb
    raise ValueError(f"Unknown SDF op: {op!r}")


# --- Dual Surface Nets mesher ---

_CUBE_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
    dtype=np.float64,
)


def _sdf_gradient(fn, pts, eps):
    g = np.empty_like(pts)
    for ax in range(3):
        off = np.zeros(3, dtype=np.float64)
        off[ax] = eps
        g[:, ax] = fn(pts + off) - fn(pts - off)
    return unit(g)


def _solve_dc_vertices(fn, coords, ac, origin, step, qef_reg=1e-3):
    """Vectorized QEF Dual Contouring vertex placement with 2-step edge bisection and cell clamping."""
    m = len(coords)
    # Accumulate per-cell crossing mass point, ATA (3x3), and ATb (3) in local cell space [0, 1]^3.
    cross_pts = []
    cross_cells = []
    for a, b in _CUBE_EDGES:
        va, vb = ac[:, a], ac[:, b]
        cross = (va < 0.0) != (vb < 0.0)
        if not np.any(cross):
            continue
        ci = np.nonzero(cross)[0]
        # Linear root + 2 bisection steps in world space for crisp zero-crossing points.
        pa = origin + (coords[ci] + _CORNERS[a]) * step
        pb = origin + (coords[ci] + _CORNERS[b]) * step
        fa = va[ci].copy()
        fb = vb[ci].copy()
        t = np.clip(fa / (fa - fb), 0.0, 1.0)
        pm = pa + t[:, None] * (pb - pa)
        for _ in range(2):
            fm = fn(pm)
            same_a = (fm < 0.0) == (fa < 0.0)
            pa = np.where(same_a[:, None], pm, pa)
            fa = np.where(same_a, fm, fa)
            pb = np.where(same_a[:, None], pb, pm)
            fb = np.where(same_a, fb, fm)
            t = np.clip(fa / np.where(np.abs(fa - fb) > 1e-12, fa - fb, 1.0), 0.0, 1.0)
            pm = pa + t[:, None] * (pb - pa)
        cross_pts.append(pm)
        cross_cells.append(ci)

    all_p = np.vstack(cross_pts)
    all_ci = np.concatenate(cross_cells)
    eps = step * 0.08
    all_n = _sdf_gradient(fn, all_p, eps)

    # Mass point per cell in world space.
    mass = np.zeros((m, 3), dtype=np.float64)
    cnt = np.zeros(m, dtype=np.float64)
    np.add.at(mass, all_ci, all_p)
    np.add.at(cnt, all_ci, 1.0)
    mass /= np.maximum(cnt[:, None], 1.0)

    # Solve QEF centered at mass point: (sum n n^T + reg*I) dx = sum n (n . (p - mass))
    dp = all_p - mass[all_ci]
    ndp = np.sum(all_n * dp, axis=1)
    nn = all_n[:, :, None] * all_n[:, None, :]  # (K, 3, 3)
    nb = all_n * ndp[:, None]  # (K, 3)

    A = np.zeros((m, 3, 3), dtype=np.float64)
    rhs = np.zeros((m, 3), dtype=np.float64)
    np.add.at(A, all_ci, nn)
    np.add.at(rhs, all_ci, nb)
    A[:, 0, 0] += qef_reg
    A[:, 1, 1] += qef_reg
    A[:, 2, 2] += qef_reg

    dx = np.linalg.solve(A, rhs[..., None])[..., 0]
    v_pos = mass + dx

    # Clamp each vertex to its cell bounds [origin + coords*step, origin + (coords+1)*step].
    cell_lo = origin + coords * step
    cell_hi = cell_lo + step
    v_pos = np.clip(v_pos, cell_lo, cell_hi)
    return v_pos


def mesh_sdf(
    scene,
    name,
    material,
    fn,
    bounds,
    *,
    resolution=40,
    smooth_iters=1,
    method="surface_nets",
    crease_angle=45.0,
    qef_reg=1e-3,
    paint=1.0,
):
    """Extract a triangle Surface from an SDF callable using Dual Surface Nets or sharp-feature Dual Contouring."""
    if method not in ("surface_nets", "dual_contouring"):
        raise ValueError(f"Unknown SDF meshing method: {method!r} (expected 'surface_nets' or 'dual_contouring')")
    res = int(resolution)
    if not 6 <= res <= 128:
        raise ValueError("SDF resolution must be in [6, 128]")
    lo = np.asarray(bounds[0], dtype=np.float64)
    hi = np.asarray(bounds[1], dtype=np.float64)
    span = np.maximum(hi - lo, 1e-4)
    step = span.max() / (res - 2)
    dims = np.maximum(np.ceil(span / step).astype(int) + 3, 6)
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    origin = (lo + hi) * 0.5 - 0.5 * (dims - 1) * step

    xs = origin[0] + np.arange(nx) * step
    ys = origin[1] + np.arange(ny) * step
    zs = origin[2] + np.arange(nz) * step
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx, gy, gz], axis=-1)
    vals = fn(pts)

    # Identify active cells (shape: (nx-1, ny-1, nz-1)) where corner signs differ.
    c_vals = np.stack(
        [
            vals[:-1, :-1, :-1], vals[1:, :-1, :-1], vals[:-1, 1:, :-1], vals[1:, 1:, :-1],
            vals[:-1, :-1, 1:], vals[1:, :-1, 1:], vals[:-1, 1:, 1:], vals[1:, 1:, 1:],
        ],
        axis=-1,
    )
    active = (c_vals.min(axis=-1) < 0.0) & (c_vals.max(axis=-1) >= 0.0)
    coords = np.argwhere(active)
    if len(coords) == 0:
        raise ValueError("SDF isosurface is empty within bounds")

    cell_id = np.full((nx - 1, ny - 1, nz - 1), -1, dtype=np.int32)
    cell_id[active] = np.arange(len(coords), dtype=np.int32)

    ac = c_vals[active]  # (M, 8)
    if method == "dual_contouring":
        v_pos = _solve_dc_vertices(fn, coords, ac, origin, step, qef_reg=float(qef_reg))
    else:
        # Compute one vertex per active cell as the mean of edge zero-crossings.
        v_sum = np.zeros((len(coords), 3), dtype=np.float64)
        v_cnt = np.zeros(len(coords), dtype=np.float64)
        for a, b in _CUBE_EDGES:
            va, vb = ac[:, a], ac[:, b]
            cross = (va < 0.0) != (vb < 0.0)
            if not np.any(cross):
                continue
            t = np.clip(va[cross] / (va[cross] - vb[cross]), 0.0, 1.0)
            p_local = _CORNERS[a] * (1.0 - t[:, None]) + _CORNERS[b] * t[:, None]
            v_sum[cross] += p_local
            v_cnt[cross] += 1.0
        v_pos = origin + (coords + v_sum / np.maximum(v_cnt[:, None], 1.0)) * step

    # Emit one quad (2 triangles) per interior sign-changing grid edge.
    faces = []

    def emit_axis(sign_mask, neg_to_pos, q0, q1, q2, q3):
        idx = np.argwhere(sign_mask)
        if len(idx) == 0:
            return
        v0 = q0[sign_mask]
        v1 = q1[sign_mask]
        v2 = q2[sign_mask]
        v3 = q3[sign_mask]
        valid = (v0 >= 0) & (v1 >= 0) & (v2 >= 0) & (v3 >= 0)
        v0, v1, v2, v3 = v0[valid], v1[valid], v2[valid], v3[valid]
        flip = neg_to_pos[sign_mask][valid]
        t1 = np.where(flip[:, None], np.column_stack([v0, v1, v2]), np.column_stack([v0, v2, v1]))
        t2 = np.where(flip[:, None], np.column_stack([v0, v2, v3]), np.column_stack([v0, v3, v2]))
        faces.append(t1)
        faces.append(t2)

    # X-edges: (i -> i+1, j, k), surrounded by cells (i, j-1..j, k-1..k)
    va, vb = vals[:-1, 1:-1, 1:-1], vals[1:, 1:-1, 1:-1]
    emit_axis(
        (va < 0) != (vb < 0),
        va < 0,
        cell_id[:, :-1, :-1],
        cell_id[:, 1:, :-1],
        cell_id[:, 1:, 1:],
        cell_id[:, :-1, 1:],
    )
    # Y-edges: (i, j -> j+1, k), surrounded by cells (i-1..i, j, k-1..k)
    va, vb = vals[1:-1, :-1, 1:-1], vals[1:-1, 1:, 1:-1]
    emit_axis(
        (va < 0) != (vb < 0),
        va < 0,
        cell_id[:-1, :, :-1],
        cell_id[:-1, :, 1:],
        cell_id[1:, :, 1:],
        cell_id[1:, :, :-1],
    )
    # Z-edges: (i, j, k -> k+1), surrounded by cells (i-1..i, j-1..j, k)
    va, vb = vals[1:-1, 1:-1, :-1], vals[1:-1, 1:-1, 1:]
    emit_axis(
        (va < 0) != (vb < 0),
        va < 0,
        cell_id[:-1, :-1, :],
        cell_id[1:, :-1, :],
        cell_id[1:, 1:, :],
        cell_id[:-1, 1:, :],
    )

    if not faces:
        raise ValueError("SDF mesher generated no faces")
    f_arr = np.vstack(faces).astype(np.int32)

    if method == "surface_nets":
        # Optional light Laplacian smoothing + Newton projection back onto the exact SDF zero-set.
        for _ in range(int(smooth_iters)):
            acc = np.zeros_like(v_pos)
            cnt = np.zeros(len(v_pos), dtype=np.float64)
            for c_a, c_b in ((0, 1), (1, 2), (2, 0)):
                np.add.at(acc, f_arr[:, c_a], v_pos[f_arr[:, c_b]])
                np.add.at(acc, f_arr[:, c_b], v_pos[f_arr[:, c_a]])
                np.add.at(cnt, f_arr[:, c_a], 1.0)
                np.add.at(cnt, f_arr[:, c_b], 1.0)
            v_pos = 0.65 * v_pos + 0.35 * (acc / np.maximum(cnt[:, None], 1.0))

        eps = step * 0.25
        nrm = _sdf_gradient(fn, v_pos, eps)
        dist = fn(v_pos)
        v_pos = v_pos - np.clip(dist, -step, step)[:, None] * nrm
        nrm = _sdf_gradient(fn, v_pos, eps)

        # Orient triangle winding consistently with outward SDF gradient normals.
        a, b, c = v_pos[f_arr[:, 0]], v_pos[f_arr[:, 1]], v_pos[f_arr[:, 2]]
        fnrm = np.cross(b - a, c - a)
        avg_n = nrm[f_arr[:, 0]] + nrm[f_arr[:, 1]] + nrm[f_arr[:, 2]]
        wrong = np.sum(fnrm * avg_n, axis=1) < 0.0
        f_arr[wrong] = f_arr[wrong, ::-1]
    else:
        # Dual Contouring: orient faces by SDF gradient at face centroids, then split normals along sharp creases.
        a, b, c = v_pos[f_arr[:, 0]], v_pos[f_arr[:, 1]], v_pos[f_arr[:, 2]]
        fnrm = np.cross(b - a, c - a)
        centroids = (a + b + c) / 3.0
        c_nrm = _sdf_gradient(fn, centroids, step * 0.15)
        wrong = np.sum(fnrm * c_nrm, axis=1) < 0.0
        f_arr[wrong] = f_arr[wrong, ::-1]
        v_pos, f_arr, nrm = split_sharp_normals(v_pos, f_arr, crease_angle=float(crease_angle))

    tan = _compute_tangents(nrm)
    verts = np.empty((len(v_pos), 9), dtype=np.float32)
    verts[:, :3] = v_pos
    verts[:, 3:6] = nrm
    v_lo = v_pos.min(axis=0)
    v_span = np.maximum(v_pos.max(axis=0) - v_lo, 1e-6)
    verts[:, 6] = (v_pos[:, 0] - v_lo[0]) / v_span[0]
    verts[:, 7] = (v_pos[:, 1] - v_lo[1]) / v_span[1]
    verts[:, 8] = paint
    surf = Surface(name, material, verts, f_arr, tan)
    scene.parts.append(surf)
    return surf


sdf_to_mesh = mesh_sdf


def build_sdf(
    scene,
    name,
    material,
    tree,
    *,
    resolution=40,
    bounds=None,
    smooth_iters=1,
    method="surface_nets",
    crease_angle=45.0,
    paint=1.0,
):
    """Build a mesh from a declarative SDF JSON tree and append it to scene."""
    fn = compile_sdf(tree)
    if bounds is None:
        lo, hi = _node_bounds(tree)
        pad = np.maximum((hi - lo) * 0.12, 2.0)
        bounds = (lo - pad, hi + pad)
    return mesh_sdf(
        scene,
        name,
        material,
        fn,
        bounds,
        resolution=resolution,
        smooth_iters=smooth_iters,
        method=method,
        crease_angle=crease_angle,
        paint=paint,
    )
