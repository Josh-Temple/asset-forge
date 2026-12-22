"""Parametric Edo architectural procedural generators (roof, shoji, lantern, bridge, pavilion)."""

import math

import numpy as np

from ..geometry import Scene


def _check_params(params, allowed, name):
    unknown = set(params) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {name} params: {', '.join(sorted(unknown))}")


def tiled_roof(params=None):
    """Generate a curved Japanese kawara tiled gable roof centered around (0, 0, 0) (+Y down)."""
    params = params or {}
    _check_params(params, ("width", "depth", "height", "overhang", "ribs", "material", "ridge_material"), "tiled_roof")
    width = float(params.get("width", 140.0))
    depth = float(params.get("depth", 110.0))
    height = float(params.get("height", 36.0))
    overhang = float(params.get("overhang", 16.0))
    ribs = max(2, int(params.get("ribs", 9)))
    mat = params.get("material", "roof_tile")
    ridge_mat = params.get("ridge_material", mat)

    sc = Scene()
    half_w = width * 0.5 + overhang
    half_d = depth * 0.5 + overhang
    # Build two gently concave curved roof slopes (+Z front, -Z back) using grids.
    nx, nz = 12, 8
    xs = np.linspace(-half_w, half_w, nx)
    ts = np.linspace(0.0, 1.0, nz)
    for side_name, sign in (("front", 1.0), ("back", -1.0)):
        # Upper roof surface
        grid = np.zeros((nz, nx, 3), dtype=np.float64)
        for j, t in enumerate(ts):
            z = sign * t * half_d
            # Concave Edo roofline sag (sori)
            y = -height * (1.0 - t) ** 1.35
            for i, x in enumerate(xs):
                # Subtle upward corner lift (terimukuri)
                lift = 0.08 * height * (abs(x) / max(half_w, 1e-4)) ** 2 * t
                grid[j, i] = (x, y - lift, z)
        sc.grid(f"roof_{side_name}", mat, grid if sign > 0 else grid[::-1], wrap=False)

        # Raised tile ribs along the slope
        for r in range(ribs):
            rx = -half_w * 0.92 + (2.0 * half_w * 0.92) * (r / max(1, ribs - 1))
            sc.box(
                f"rib_{side_name}_{r}",
                mat,
                (3.0, 3.2, half_d * 0.96),
                (rx, -height * 0.42, sign * half_d * 0.5),
            )

    # Main ridge beam (mune) and end caps (onigawara)
    sc.box("ridge_beam", ridge_mat, (width + overhang * 1.6, 8.0, 10.0), (0.0, -height - 2.0, 0.0))
    for s_name, sx in (("l", -(width * 0.5 + overhang * 0.8)), ("r", width * 0.5 + overhang * 0.8)):
        sc.box(f"onigawara_{s_name}", ridge_mat, (7.0, 13.0, 12.0), (sx, -height - 4.0, 0.0))
    return sc


def shoji_wall(params=None):
    """Generate a framed shoji sliding screen with wooden kumiko lattice and translucent paper."""
    params = params or {}
    _check_params(
        params,
        ("width", "height", "thickness", "cols", "rows", "frame_material", "paper_material"),
        "shoji_wall",
    )
    width = float(params.get("width", 80.0))
    height = float(params.get("height", 84.0))
    thick = float(params.get("thickness", 4.5))
    cols = max(2, int(params.get("cols", 4)))
    rows = max(2, int(params.get("rows", 5)))
    frame_mat = params.get("frame_material", "pier_wood")
    paper_mat = params.get("paper_material", "shoji_paper")

    sc = Scene()
    bar = max(3.0, min(width, height) * 0.06)
    # Outer frame
    sc.box("frame_top", frame_mat, (width, bar, thick), (0.0, -height * 0.5 + bar * 0.5, 0.0))
    sc.box("frame_bot", frame_mat, (width, bar * 1.8, thick), (0.0, height * 0.5 - bar * 0.9, 0.0))
    sc.box("frame_l", frame_mat, (bar, height, thick), (-width * 0.5 + bar * 0.5, 0.0, 0.0))
    sc.box("frame_r", frame_mat, (bar, height, thick), (width * 0.5 - bar * 0.5, 0.0, 0.0))

    # Translucent paper sheet
    inner_w = max(4.0, width - bar * 2.0)
    inner_h = max(4.0, height - bar * 2.8)
    paper_y = -bar * 0.4
    sc.box("paper", paper_mat, (inner_w, inner_h, max(1.2, thick * 0.32)), (0.0, paper_y, 0.0))

    # Kumiko lattice muntins
    muntin = max(1.4, bar * 0.34)
    for c in range(1, cols):
        x = -inner_w * 0.5 + inner_w * (c / cols)
        sc.box(f"muntin_v_{c}", frame_mat, (muntin, inner_h, thick * 0.72), (x, paper_y, 0.0))
    for r in range(1, rows):
        y = (paper_y - inner_h * 0.5) + inner_h * (r / rows)
        sc.box(f"muntin_h_{r}", frame_mat, (inner_w, muntin, thick * 0.72), (0.0, y, 0.0))
    return sc


def lantern(params=None):
    """Generate a standing Edo post lantern with emissive paper globe and tiled cap."""
    params = params or {}
    _check_params(
        params,
        ("post_height", "globe_radius", "post_material", "glow_material", "roof_material"),
        "lantern",
    )
    post_h = float(params.get("post_height", 76.0))
    rad = float(params.get("globe_radius", 14.0))
    post_mat = params.get("post_material", "pier_wood")
    glow_mat = params.get("glow_material", "lantern_paper")
    roof_mat = params.get("roof_material", "roof_tile")

    sc = Scene()
    # Base rests at y = 0, extends upward into -Y
    sc.box("base", post_mat, (rad * 1.5, 6.0, rad * 1.5), (0.0, -3.0, 0.0))
    sc.cylinder("post", post_mat, max(3.5, rad * 0.35), post_h, (0.0, -post_h * 0.5, 0.0), n=12)
    globe_y = -post_h - rad * 1.15
    sc.ellipsoid("glow", glow_mat, (0.0, globe_y, 0.0), (rad, rad * 1.35, rad), n=20, m=14)
    sc.cylinder("collar_bot", post_mat, rad * 0.78, 4.0, (0.0, globe_y + rad * 1.25, 0.0), n=16)
    sc.cylinder("collar_top", post_mat, rad * 0.78, 4.0, (0.0, globe_y - rad * 1.25, 0.0), n=16)
    sc.box("cap", roof_mat, (rad * 2.8, 5.5, rad * 2.8), (0.0, globe_y - rad * 1.55, 0.0))
    sc.box("cap_ridge", roof_mat, (rad * 1.5, 4.5, rad * 1.5), (0.0, globe_y - rad * 1.9, 0.0))
    return sc


def wooden_bridge(params=None):
    """Generate a curved Japanese wooden pier/bridge with railings, giboshi posts, and pilings."""
    params = params or {}
    _check_params(
        params,
        ("length", "width", "arch", "planks", "wood_material", "piling_material", "rail_material"),
        "wooden_bridge",
    )
    length = float(params.get("length", 210.0))
    width = float(params.get("width", 78.0))
    arch = float(params.get("arch", 18.0))
    planks = max(4, int(params.get("planks", 12)))
    wood_mat = params.get("wood_material", "pier_wood")
    piling_mat = params.get("piling_material", "piling_dark")
    rail_mat = params.get("rail_material", "vermilion_post")

    sc = Scene()
    plank_len = length / planks
    for i in range(planks):
        t = (i + 0.5) / planks
        x = -length * 0.5 + t * length
        y = -arch * math.sin(math.pi * t)
        sc.box(f"plank_{i}", wood_mat, (plank_len * 0.94, 7.0, width), (x, y, 0.0))

    # Support pilings along the span
    n_pilings = 4
    for i in range(n_pilings):
        t = (i + 0.5) / n_pilings
        x = -length * 0.5 + t * length
        y = -arch * math.sin(math.pi * t)
        for side, sz in (("f", width * 0.42), ("b", -width * 0.42)):
            sc.cylinder(f"piling_{i}_{side}", piling_mat, 6.5, 64.0, (x, y + 32.0, sz), n=12)

    # Side railings and vermilion posts
    n_posts = 5
    for side, sz in (("f", width * 0.46), ("b", -width * 0.46)):
        prev_pt = None
        for i in range(n_posts):
            t = i / (n_posts - 1)
            x = -length * 0.46 + t * (length * 0.92)
            y = -arch * math.sin(math.pi * t)
            sc.box(f"rail_post_{side}_{i}", rail_mat, (6.0, 32.0, 6.0), (x, y - 16.0, sz))
            sc.ellipsoid(f"giboshi_{side}_{i}", rail_mat, (x, y - 34.0, sz), (4.2, 4.8, 4.2), n=10, m=8)
            if prev_pt is not None:
                mx = 0.5 * (prev_pt[0] + x)
                my = 0.5 * (prev_pt[1] + y) - 28.0
                seg = math.hypot(x - prev_pt[0], y - prev_pt[1])
                sc.box(f"rail_bar_{side}_{i}", rail_mat, (seg, 4.2, 4.6), (mx, my, sz))
            prev_pt = (x, y)
    return sc


def arch_building(params=None):
    """Generate a modular Edo waterside pavilion combining deck, pilings, shoji walls, and tiled roof."""
    params = params or {}
    _check_params(
        params,
        (
            "width",
            "depth",
            "wall_height",
            "wood_material",
            "piling_material",
            "paper_material",
            "roof_material",
        ),
        "arch_building",
    )
    width = float(params.get("width", 132.0))
    depth = float(params.get("depth", 96.0))
    wall_h = float(params.get("wall_height", 78.0))
    wood_mat = params.get("wood_material", "pier_wood")
    piling_mat = params.get("piling_material", "piling_dark")
    paper_mat = params.get("paper_material", "shoji_paper")
    roof_mat = params.get("roof_material", "roof_tile")

    sc = Scene()
    # Deck rests at y = 0
    sc.box("deck", wood_mat, (width + 24.0, 10.0, depth + 24.0), (0.0, 5.0, 0.0))

    # Corner pilings extending into water (+Y)
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            sc.cylinder(
                f"piling_{int(sx)}_{int(sz)}",
                piling_mat,
                7.5,
                60.0,
                (sx * (width * 0.5 + 4.0), 35.0, sz * (depth * 0.5 + 4.0)),
                n=12,
            )
            sc.box(
                f"pillar_{int(sx)}_{int(sz)}",
                wood_mat,
                (8.5, wall_h, 8.5),
                (sx * (width * 0.5 - 4.0), -wall_h * 0.5, sz * (depth * 0.5 - 4.0)),
            )

    # Front shoji wall
    front_shoji = shoji_wall(
        {
            "width": width - 16.0,
            "height": wall_h - 6.0,
            "cols": 4,
            "rows": 4,
            "frame_material": wood_mat,
            "paper_material": paper_mat,
        }
    )
    start = len(sc.parts)
    sc.merge(front_shoji, prefix="front_shoji")
    sc.transform(start, None, offset=(0.0, -wall_h * 0.5, depth * 0.5 - 4.0))

    # Solid wooden side and back walls
    sc.box("wall_back", wood_mat, (width - 8.0, wall_h, 5.0), (0.0, -wall_h * 0.5, -depth * 0.5 + 4.0))
    sc.box("wall_l", wood_mat, (5.0, wall_h, depth - 8.0), (-width * 0.5 + 4.0, -wall_h * 0.5, 0.0))
    sc.box("wall_r", wood_mat, (5.0, wall_h, depth - 8.0), (width * 0.5 - 4.0, -wall_h * 0.5, 0.0))

    # Tiled roof seated atop walls
    roof = tiled_roof(
        {
            "width": width,
            "depth": depth,
            "height": 34.0,
            "overhang": 20.0,
            "ribs": 9,
            "material": roof_mat,
        }
    )
    start = len(sc.parts)
    sc.merge(roof, prefix="roof")
    sc.transform(start, None, offset=(0.0, -wall_h, 0.0))
    return sc
