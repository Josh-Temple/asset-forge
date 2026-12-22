"""Parametric face sculpt. Local units are one third of a scene unit."""

import numpy as np
from scipy.interpolate import PchipInterpolator

from .geometry import TAU, mix, sample, smooth, unit, xyz

# Elevation, temple radius, forehead/muzzle depth, side depth, back depth.
_SKULL = np.array(
    [
        [75, 2, 36, 28, 20],
        [84, 31, 73, 23, -36],
        [94, 51, 116, 24, -62],
        [113, 57, 126, 25, -69],
        [130, 59, 134, 26, -70],
        [146, 59, 133, 26, -69],
        [155, 59, 131, 25, -66],
        [166, 58, 126, 24, -60],
        [175, 58, 121, 22, -54],
        [189, 57, 119, 21, -44],
        [203, 55, 118, 20, -30],
        [216, 53, 121, 22, -12],
        [223, 50, 122, 27, 0],
        [228, 47, 118, 30, 6],
        [232, 44.5, 115, 34, 14],
        [237, 41, 115, 39, 24],
        [241, 37.5, 111, 46, 31],
        [250, 29, 106, 55, 42],
        [259, 19, 105, 77, 62],
        [264, 11, 103, 86, 83],
        [267, 0.1, 98, 97, 96],
    ]
)
_profile = PchipInterpolator(_SKULL[:, 0], _SKULL[:, 1:], axis=0)
_NOSE = np.array(
    [
        [148, 0, 13],
        [162, 1, 10],
        [177, 4, 8],
        [189, 11, 7],
        [198, 17, 7],
        [203, 22, 7.5],
        [205, 21.5, 8],
        [208, 19, 8],
        [211, 10, 8],
        [215, 5, 6],
        [220, 2, 4],
        [225, 0, 4],
    ]
)
_nose = PchipInterpolator(_NOSE[:, 0], _NOSE[:, 1:], axis=0)


def depth(x, y):
    """Analytic facial height field shared with makeup and eye inlays."""
    w, center, side, _ = np.moveaxis(_profile(y), -1, 0)
    nx = np.clip(x / w, -1, 1)
    z = side + (center - side) * np.maximum(0.0, 1.0 - nx * nx) ** 0.45
    ridge, breadth = np.moveaxis(_nose(np.clip(y, 148, 225)), -1, 0)
    z += ridge * np.exp(-((x / breadth) ** 2))
    z += 5 * np.exp(-(((np.abs(x) - 6) / 5) ** 2) - ((y - 210) / 4.4) ** 2)
    z -= 5.5 * np.exp(-(((np.abs(x) - 24) / 19) ** 2) - ((y - 171) / 12) ** 2)
    z += 3 * np.exp(-(((np.abs(x) - 33) / 17) ** 2) - ((y - 195) / 17) ** 2)
    z += 3 * np.exp(-((x / 17) ** 2) - ((y - 228) / 10) ** 2)
    z -= 5.6 * np.exp(-(((np.abs(x) - 21) / 8) ** 2) - ((y - 229) / 9) ** 2)
    return z


def skull(scene):
    y = np.unique(np.r_[np.linspace(75, 267, 108), np.arange(198, 243, 0.85)])[:, None]
    w, _, side, back = np.moveaxis(_profile(y), -1, 0)
    theta = np.arange(176) * TAU / 176
    x = w * np.sin(theta)
    z = np.where(np.cos(theta) >= 0, depth(x, y), side + (side - back) * np.cos(theta))
    scene.grid("portrait", "face", xyz(x, y, z), wrap=True, uv=(x, y))


def inlay(scene, name, mat, x, y, relief):
    scene.grid(name, mat, xyz(x, y, depth(x, y) + relief))


def brush(scene, name, mat, controls, *, side=1, lift=0.65, n=6):
    a = sample(controls, 5)
    x, y, r = a.T
    z = depth(x, y) + lift
    scene.tube(name, mat, np.column_stack((x * side, y, z, r)), axis=(0, 0, 1), n=n)


def eye(scene, s, blink, gaze):
    start = len(scene.parts)
    t = np.linspace(0.0, 1.0, 45)
    x = 16 + 32 * t

    def lids(u):
        tilt = 181 - 9.5 * u
        arch = np.sin(np.pi * u)
        closed = tilt + 4.4 * arch
        return mix(tilt - 5.3 * arch**0.72, closed, blink), mix(tilt + 4.7 * arch, closed, blink)

    hi, lo = lids(t)
    v = np.linspace(0, 1, 10)[:, None]
    # Both eyelids occlude the iris geometrically. The iris can move
    # horizontally and vertically without escaping the corner of the eye.
    if blink < 0.99:
        inlay(scene, "sclera", "white", s * x, mix(hi, lo, v), 0.45 + 0.8 * np.sin(np.pi * v))
        cx, cy = 30 + s * 6.8 * gaze[0], 174.8 + 4.5 * gaze[1]
        for mat, r, z in [("iris", 6.8, 1.45), ("ink", 4.95, 1.75)]:
            xs = cx + np.linspace(-r, r, 21)
            dy = np.sqrt(np.maximum(0, r * r - (xs - cx) ** 2))
            top, bottom = lids((xs - 16) / 32)
            ty = np.maximum(top, cy - dy)
            by = np.maximum(ty, np.minimum(bottom, cy + dy))
            inlay(scene, "iris", mat, s * xs, mix(ty, by, v), z)
        top, bottom = lids((cx + 4 - 16) / 32)
        if top + 0.65 < cy + 1 < bottom - 0.65:
            scene.ellipsoid(
                "light in eye",
                "glint",
                (s * (cx + 4), cy + 1, depth(cx + 4, cy + 1) + 2.24),
                (1.05, 1.05, 0.65),
                n=10,
                m=6,
            )

    def line(material, points, lift=1.77, lower=False):
        brush(scene, "lower eyelid" if lower else "eyelid", material, points, side=s, lift=lift)

    line(
        "ochre",
        [[9, 184, 0.03], [17, 178, 0.85], [31, 173, 1.6], [45, 172, 1.5], [51, 169, 0.02]],
        0.39,
    )
    line(
        "ink",
        [
            [14, 183, 0.04],
            [18, 178.5, 1.12],
            [26, 173.7, 2.55],
            [38, 171.3, 2.94],
            [46, 171, 1.45],
            [51, 168, 0.04],
        ],
    )
    line(
        "umber",
        [[16, 181, 0.02], [22, 182, 0.3], [31, 181.6, 0.43], [40, 178, 0.39], [47, 174, 0.05]],
        1.56,
        lower=True,
    )
    line("lip_dark", [[39, 172, 0.3], [45, 170, 2.1], [53, 165, 0.03]], 1.18)
    line("ink", [[37, 173, 0.04], [45, 171, 1.2], [52, 166, 0.05]])
    line("ink", [[35, 173, 0.04], [44, 171, 0.65], [50, 165, 0.05]])
    line("ink", [[15, 182, 0.03], [19, 178, 0.9], [20, 175, 0.04]])
    line("umber", [[16, 175, 0.03], [24, 170, 0.48], [35, 169, 0.53], [44, 169, 0.03]], 0.52)
    brush(
        scene,
        "eyebrow",
        "ink",
        [
            [13, 162, 0.05],
            [19, 159, 1.94],
            [30, 155.5, 2.55],
            [40, 154.5, 1.65],
            [48, 155.7, 0.9],
            [52, 158, 0.03],
        ],
        side=s,
        lift=0.7,
    )

    # Bend the entire pierced eyelid and brow as one motif along the socket.
    # Re-evaluate depth to keep every raised stroke in contact with the skin.
    for part in scene.parts[start:]:
        p = part.vertices
        x, y, z = p[:, :3].T
        relief = z - depth(x, y)
        if blink and part.name in ("eyelid", "lower eyelid"):
            u = np.clip((np.abs(x) - 16) / 32, 0.0, 1.0)
            f = np.maximum(0.0, np.sin(np.pi * u))
            delta = 4.4 * f + 5.3 * f**0.72 if part.name == "eyelid" else -0.3 * f
            y += blink * delta
        if part.name == "eyebrow":
            y += 0.8 * smooth((np.abs(x) - 17) / 31)
        else:
            y += -2.35 + 4.55 * smooth((np.abs(x) - 14) / 36)
            x += 0.95 * s
        # Seat the inner corner more closely for the lowered eyelid.
        relief *= 1.0 - 0.58 * blink * smooth((22 - np.abs(x)) / 8)
        z[:] = depth(x, y) + relief * (1 - 0.75 * smooth((np.abs(x) - 44) / 9))


def mouth(scene):
    x = np.linspace(-16, 16, 71)
    d = np.abs(x) / 16
    v = np.linspace(0, 1, 8)[:, None]
    join = 230.1 + 0.73 * d**1.8
    peak = join - (1 - d**2) * (3.26 + 1.26 * np.exp(-(((d - 0.28) / 0.2) ** 2)))
    lower = join + (1 - d * d) ** 1.5 * 5.55
    inlay(
        scene,
        "upper lip",
        "lip_dark",
        x,
        mix(peak, join, v),
        5.4 * np.sin(v * 2.25) * (1 - d * d) + 0.2,
    )
    inlay(
        scene,
        "lower lip",
        "lip",
        x,
        mix(join, lower, v),
        4.9 * np.sin(2.14 * v + 0.91) * (1 - d * d) + 0.2,
    )
    brush(
        scene,
        "smile",
        "ink",
        [[-17, 231, 0.01], [-11, 230.5, 0.6], [0, 230.1, 1.1], [11, 230.5, 0.6], [17, 231, 0.01]],
        lift=4.28,
    )
    for s in [-1, 1]:
        brush(
            scene,
            "lip corner",
            "ink",
            [[8, 230.4, 0.36], [14, 230.6, 0.61], [17, 231.6, 0.05]],
            side=s,
            lift=1.1,
        )
    brush(
        scene, "lip shadow", "umber", [[-9, 239, 0.01], [0, 239.6, 0.8], [8, 239, 0.01]], lift=0.24
    )
    brush(
        scene,
        "lip glint",
        "glint",
        [[-5, 233, 0.01], [-2, 233.6, 0.51], [2, 233.6, 0.02]],
        lift=4.96,
    )


def ear(scene, s):
    # A huggable lobe and helix with a recessed bowl and a dark, hooked tragus.
    scene.loft(
        "pinna",
        "skin",
        [
            (159, 2, 10, 4, 55 * s),
            (163, 7, 22, -6, 59 * s),
            (173, 9, 25, -14, 62 * s),
            (185, 10, 22, -11, 62 * s),
            (194, 8, 20, -5, 60 * s),
            (199, 6, 19, 4, 58 * s),
            (201, 0.2, 14, 13, 56 * s),
        ],
        n=24,
    )
    scene.path(
        "concha",
        "blush",
        [
            (s * 69, 168, 0, 1),
            (s * 71, 171, 6, 4),
            (s * 71, 177, 11, 5),
            (s * 69, 184, 12, 3),
            (s * 68, 187, 16, 0.1),
        ],
        axis=(1, 0, 0),
    )
    scene.path(
        "helix",
        "umber",
        [
            (s * 65, 190, 6, 0.1),
            (s * 71, 184, -1, 0.75),
            (s * 73, 177, -6, 0.9),
            (s * 71, 169, -4, 1.3),
            (s * 68, 164, 6, 0.05),
        ],
    )
    scene.path(
        "ear lobe",
        "umber",
        [
            (s * 68, 190, -6, 0.04),
            (s * 67, 193, -5, 0.79),
            (s * 64, 197, 1, 0.71),
            (s * 60, 200, 6, 0.55),
            (s * 56, 201, 14, 0.03),
        ],
    )
    scene.path(
        "antihelix",
        "ink",
        [
            (s * 72, 165, 13, 0.2),
            (s * 74, 171, 5, 1.8),
            (s * 76, 178, 3, 2.4),
            (s * 76, 181, 10, 2.4),
            (s * 73, 185, 16, 1.75),
            (s * 72, 188, 14, 0.1),
        ],
    )


def sculpt(scene, blink=0.0, gaze=(0.0, 0.0)):
    first = len(scene.parts)
    skull(scene)
    for s in (-1, 1):
        eye(scene, s, blink, gaze)
        ear(scene, s)
        brush(
            scene,
            "nostril",
            "umber",
            [[2.3, 213, 0.04], [4.6, 211.7, 1.15], [8, 211, 0.84], [10, 212, 0.04]],
            side=s,
            lift=0.64,
        )
    mouth(scene)
    # Elevate the ear at the angle of the jaw. A common shear preserves
    # relief on the lips, lids and ears and keeps the nose tip in profile.
    for piece in scene.parts[first:]:
        v = piece.vertices
        # Carry the differential through each displacement (inverse
        # transpose for normals; ordinary Jacobian for strand tangents).
        for start, end, anchor, k in ((110, 165, 104, 0.105), (224, 250, 56, 0.051)):
            t = np.clip((v[:, 1] - start) / (end - start), 0.0, 1.0)
            shear = k * smooth(t)
            stretch = 1 + 6 * k * t * (1 - t) * (v[:, 2] - anchor) / (end - start)
            v[:, 1] += shear * (v[:, 2] - anchor)
            v[:, 4] /= stretch
            v[:, 5] -= shear * v[:, 4]
            piece.tangent[:, 1] = stretch * piece.tangent[:, 1] + shear * piece.tangent[:, 2]
        a = np.clip((v[:, 1] - 196) / 15, 0.0, 1.0)
        b = np.clip((252 - v[:, 1]) / 22, 0.0, 1.0)
        slope = 1.1 * 6 * (a * (1 - a) / 15 - b * (1 - b) / 22)
        v[:, 2] += 1.1 * smooth(a) * smooth(b)
        v[:, 4] -= slope * v[:, 5]
        piece.tangent[:, 2] += slope * piece.tangent[:, 1]
        v[:, 3:6] = unit(v[:, 3:6])
        piece.tangent[:] = unit(piece.tangent)
