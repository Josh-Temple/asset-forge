"""Reference-free geometry and silhouette quality audit for arbitrary scenes."""

from collections import defaultdict

import numpy as np

from .export import METERS
from .render import Camera, Renderer


def _aabb_gap(lo_a, hi_a, lo_b, hi_b):
    """Euclidean gap between two axis-aligned bounding boxes (0 if touching or overlapping)."""
    dx = max(0.0, float(lo_a[0] - hi_b[0]), float(lo_b[0] - hi_a[0]))
    dy = max(0.0, float(lo_a[1] - hi_b[1]), float(lo_b[1] - hi_a[1]))
    dz = max(0.0, float(lo_a[2] - hi_b[2]), float(lo_b[2] - hi_a[2]))
    return float(np.sqrt(dx * dx + dy * dy + dz * dz))


def audit_scene(
    scene,
    *,
    palette=None,
    floating_threshold=2.0,
    check_silhouette=False,
    size=240,
    fog=None,
    base_dir=None,
):
    """Inspect a Scene without any reference image and return a structured QA report."""
    if not scene.parts:
        raise ValueError("Cannot audit an empty scene")

    total_verts = 0
    total_tris = 0
    degenerate_tris = 0
    non_manifold_edges = 0
    boundary_edges = 0
    bad_normals = 0
    non_finite_parts = []
    part_boxes = []
    warnings = []

    for part in scene.parts:
        v = part.vertices
        f = part.faces
        total_verts += len(v)
        total_tris += len(f)
        if not np.isfinite(v).all():
            non_finite_parts.append(part.name)
            continue

        pos = v[:, :3].astype(np.float64)
        nrm = v[:, 3:6].astype(np.float64)
        part_boxes.append((part.name, pos.min(axis=0), pos.max(axis=0)))

        # Normal unit-length check
        n_len = np.linalg.norm(nrm, axis=1)
        bad_normals += int(np.sum((n_len < 0.9) | (n_len > 1.1)))

        # Degenerate triangle check
        a, b, c = pos[f[:, 0]], pos[f[:, 1]], pos[f[:, 2]]
        area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        degenerate_tris += int(np.sum(area2 <= 1e-8))

        # Edge manifoldness (by quantized position key to ignore UV seam duplicates)
        qpos = np.round(pos / 1e-4).astype(np.int64)
        _, _, inv = np.unique(qpos, axis=0, return_index=True, return_inverse=True)
        edge_counts = defaultdict(int)
        for ta, tb, tc in inv[f]:
            if ta == tb or tb == tc or tc == ta:
                continue
            for u, w in ((ta, tb), (tb, tc), (tc, ta)):
                key = (u, w) if u < w else (w, u)
                edge_counts[key] += 1
        for cnt in edge_counts.values():
            if cnt == 1:
                boundary_edges += 1
            elif cnt > 2:
                non_manifold_edges += 1

    if non_finite_parts:
        warnings.append(f"Non-finite vertex data in: {', '.join(non_finite_parts)}")

    # Floating / disconnected part check using nearest AABB gap
    floating_parts = []
    if len(part_boxes) > 1:
        for i, (name_i, lo_i, hi_i) in enumerate(part_boxes):
            min_gap = min(
                _aabb_gap(lo_i, hi_i, lo_j, hi_j)
                for j, (_, lo_j, hi_j) in enumerate(part_boxes)
                if j != i
            )
            if min_gap > floating_threshold:
                floating_parts.append({"part": name_i, "gap": round(min_gap, 4)})
        if floating_parts:
            warnings.append(
                f"{len(floating_parts)} part(s) appear disconnected (gap > {floating_threshold})"
            )

    if degenerate_tris > 0:
        warnings.append(f"{degenerate_tris} degenerate zero-area triangle(s)")
    if non_manifold_edges > 0:
        warnings.append(f"{non_manifold_edges} non-manifold edge(s) (shared by >2 faces)")
    if bad_normals > 0:
        warnings.append(f"{bad_normals} non-unit vertex normal(s)")

    lo, hi = scene.bounds()
    span = hi - lo
    report = {
        "passed": len(non_finite_parts) == 0 and bad_normals == 0 and non_manifold_edges == 0,
        "parts": len(scene.parts),
        "vertices": total_verts,
        "triangles": total_tris,
        "bounds_forge": {
            "min": [round(float(x), 3) for x in lo],
            "max": [round(float(x), 3) for x in hi],
            "size": [round(float(x), 3) for x in span],
        },
        "bounds_meters": [round(float(x * METERS), 4) for x in span],
        "degenerate_triangles": degenerate_tris,
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "non_unit_normals": bad_normals,
        "floating_parts": floating_parts,
        "warnings": warnings,
    }

    if check_silhouette:
        from .materials import PALETTE

        pal = palette if palette is not None else PALETTE
        renderer = Renderer(
            scene,
            palette=pal,
            shadow_center="auto",
            shadow_extent="auto",
            fog=fog,
            base_dir=base_dir,
        )
        center = tuple(float(x) for x in (lo + hi) * 0.5)
        max_dim = max(float(span.max()), 1.0)
        scale = size / (max_dim * 1.25)
        sil = {}
        for label, yaw, pitch in (("front", 0.0, 0.0), ("side", 90.0, 0.0), ("three_quarter", 35.0, -15.0)):
            frame = renderer.draw(
                Camera(size, size, scale=scale, yaw=yaw, pitch=pitch, center=center),
                ss=1,
                shadow=256,
            )
            cov = float(frame.mask.mean())
            ink_ratio = float((frame.ink[frame.mask] < 180).mean()) if frame.mask.any() else 0.0
            sil[label] = {
                "coverage": round(cov, 4),
                "ink_ratio": round(ink_ratio, 4),
            }
        report["silhouette"] = sil
    return report
