"""Procedural nature generators: stylized pine/willow tree and Dual-Contouring SDF rock clusters."""

import math

from ..geometry import Scene
from ..sdf import build_sdf
from ..uv import unwrap_scene


def _check_params(params, allowed, name):
    unknown = set(params) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {name} params: {', '.join(sorted(unknown))}")


def stylized_tree(params=None):
    """Generate a stylized Edo pine tree with curved trunk, branches, and tiered foliage canopies."""
    params = params or {}
    _check_params(
        params,
        ("height", "canopy_radius", "tiers", "trunk_material", "foliage_material"),
        "stylized_tree",
    )
    height = float(params.get("height", 130.0))
    canopy_r = float(params.get("canopy_radius", 42.0))
    tiers = max(2, int(params.get("tiers", 3)))
    trunk_mat = params.get("trunk_material", "pier_wood")
    foliage_mat = params.get("foliage_material", "pine_foliage")

    sc = Scene()
    # Curved trunk resting at y=0, growing upward into -Y
    controls = [
        [0.0, 0.0, 0.0, 9.5, 9.5],
        [4.0, -height * 0.28, 2.0, 7.2, 7.2],
        [-5.0, -height * 0.58, -3.0, 5.4, 5.4],
        [2.0, -height * 0.88, 1.0, 3.6, 3.6],
    ]
    sc.path("trunk", trunk_mat, controls, n=12, sub=4)

    # Layered cloud-like stylized pine foliage pads
    for t in range(tiers):
        frac = (t + 1) / (tiers + 0.25)
        y = -height * (0.45 + 0.50 * frac)
        r = canopy_r * (1.15 - 0.38 * frac)
        ang = t * 2.15
        ox = math.cos(ang) * r * 0.28
        oz = math.sin(ang) * r * 0.28
        sc.ellipsoid(f"canopy_{t}_main", foliage_mat, (ox, y, oz), (r, r * 0.42, r * 0.88), n=18, m=12)
        sc.ellipsoid(
            f"canopy_{t}_sub",
            foliage_mat,
            (ox - r * 0.42, y + r * 0.14, oz + r * 0.2),
            (r * 0.62, r * 0.30, r * 0.58),
            n=14,
            m=10,
        )
    return sc


def rock_cluster(params=None):
    """Generate a faceted stylized rock cluster via Dual Contouring SDF + Auto-UV unwrapping."""
    params = params or {}
    _check_params(params, ("scale", "resolution", "material", "auto_uv"), "rock_cluster")
    s = float(params.get("scale", 1.0))
    res = int(params.get("resolution", 20))
    mat = params.get("material", "stone_rock")
    auto_uv = bool(params.get("auto_uv", True))

    tree = {
        "op": "union",
        "k": 3.0 * s,
        "children": [
            {"op": "box", "center": [0.0, -11.0 * s, 0.0], "size": [34.0 * s, 22.0 * s, 28.0 * s], "radius": 4.0 * s},
            {"op": "box", "center": [16.0 * s, -8.0 * s, 10.0 * s], "size": [22.0 * s, 16.0 * s, 20.0 * s], "radius": 3.5 * s},
            {"op": "box", "center": [-15.0 * s, -7.0 * s, -8.0 * s], "size": [20.0 * s, 14.0 * s, 18.0 * s], "radius": 3.0 * s},
        ],
    }
    sc = Scene()
    build_sdf(sc, "rocks", mat, tree, resolution=res, method="dual_contouring", crease_angle=40.0)
    if auto_uv:
        unwrap_scene(sc, method="smart", angle_limit=55.0, margin=0.02)
    return sc
