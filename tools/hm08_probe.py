"""Measure the bundled hm08 and bind frontal samples to its imported triangles."""

import argparse
import json
from pathlib import Path

import numpy as np

from forge.geometry import Scene
from forge.io import import_obj

BASE = Path(__file__).resolve().parents[1] / "assets/base_meshes/makehuman_hm08_base.obj"


def front_hit(vertices, faces, xy):
    """Cast from +Z. Indices refer to the UV-split Surface, not the OBJ."""
    a, b, c = vertices[faces, :2].transpose(1, 0, 2)
    d, e, q = b - a, c - a, np.asarray(xy) - a

    def cross(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    det = cross(d, e)
    valid = np.flatnonzero(det != 0)
    u = cross(q, e)[valid] / det[valid]
    v = cross(d, q)[valid] / det[valid]
    weights = np.column_stack((1 - u - v, u, v))
    inside = np.flatnonzero(weights.min(axis=1) >= -1e-10)
    if not inside.size:
        return None
    z = vertices[faces[valid[inside]], 2]
    best = inside[np.argmax((weights[inside] * z).sum(axis=1))]
    ids = faces[valid[best]]
    point = weights[best] @ vertices[ids]
    return dict(
        indices=ids.tolist(),
        weights=weights[best].tolist(),
        xyz_mm=point[:3].tolist(),
        uv=point[6:8].tolist(),
    )


def measure(height_mm, samples):
    if not np.isfinite(height_mm) or height_mm <= 0 or not np.isfinite(samples).all():
        raise ValueError("Expected a positive height and finite sample coordinates")
    parts = {p.name: p for p in import_obj(Scene(), BASE, space="meters")}
    body = parts["body"]
    vertices = body.vertices.astype(float)
    crown = vertices[:, 1].min()
    scale = height_mm / np.ptp(vertices[:, 1])

    def mm(xyz):
        return (xyz - [0, crown, 0]) * scale

    vertices[:, :3] = mm(vertices[:, :3])
    centers = {}
    for name in (
        "head",
        "neck",
        "jaw",
        "mouth",
        "l-eye",
        "l-upperlid",
        "l-lowerlid",
        "r-eye",
        "r-upperlid",
        "r-lowerlid",
    ):
        xyz = mm(parts["joint-" + name].vertices[:, :3])
        centers[name] = ((xyz.min(axis=0) + xyz.max(axis=0)) / 2).round(4).tolist()
    return dict(
        height_mm=height_mm,
        joint_centers_mm=centers,
        samples=[dict(xy_mm=xy, hit=front_hit(vertices, body.faces, xy)) for xy in samples],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--height-mm", type=float, required=True)
    parser.add_argument(
        "--xy-mm",
        type=float,
        nargs=2,
        action="append",
        default=[],
        help="X from midline, Y down from crown (repeatable)",
    )
    args = parser.parse_args()
    print(json.dumps(measure(args.height_mm, args.xy_mm), indent=2, allow_nan=False))
