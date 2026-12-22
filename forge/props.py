"""Folded wagasa. The shaft, its ferrules, pleated washi and ribs share one axis."""

import numpy as np

from .geometry import TAU, Scene, rotate, sample, smooth, xyz


def pole(scene, name, mat, sections, *, n=24, offset=(0, 0, 0)):
    """Turn a profile of (axial position, radius) about local +Y."""
    t = np.arange(n) * TAU / n
    y, r = np.asarray(sections, float).T[:, :, None]
    return scene.grid(name, mat, xyz(r * np.sin(t), y, r * np.cos(t)) + offset, wrap=True)


def wagasa(scene, length=246, ribs=32):
    # Axial zero goes through the center of the gripping hand.
    pole(
        scene,
        "ebony handle",
        "black",
        [
            (-31, 0.1),
            (-31, 2.6),
            (-29, 2.7),
            (45, 2.55),
            (48, 2.4),
            (length - 7, 2.2),
            (length - 6, 0.05),
        ],
    )
    for y, r in [(-29, 2.96), (-25, 2.82), (17, 2.9), (23, 3.3), (39, 4.4), (43, 4.8)]:
        pole(
            scene,
            "turned collar",
            "gold",
            [(y - 1.3, r * 0.82), (y - 1, r), (y + 0.7, r), (y + 1.24, r * 0.8)],
        )
    for y in np.arange(-21, 17, 1.4):
        pole(scene, "silk handle wrap", "bamboo", [(y, 2.6), (y + 0.32, 2.78), (y + 1.2, 2.61)])
    pole(scene, "runner", "bamboo", [(22, 3.3), (25, 4.2), (33, 4.2), (35, 5), (45, 5), (47, 4)])
    scene.ellipsoid("handle button", "brass", (0, -31, 0), (3.7, 2.1, 3.7))
    # Each facet folds inwards along a valley. Shift the individual pleat
    # crests along the shaft to suggest the staggered hand-bound mouths.
    theta = np.arange(ribs * 6) * TAU / (ribs * 6)
    strip = sample(
        [
            (43, 21.1, 4.9),
            (48, 21.6, 4.8),
            (72, 20.9, 4.25),
            (118, 18.6, 3.4),
            (169, 15.1, 2.55),
            (199, 11.8, 1.96),
            (218, 10.2, 1.8),
            (length - 22, 9.1, 1.7),
        ],
        5,
    )
    h, rad, depth = strip.T[:, :, None]
    u = theta + 0.0011 * (h - 43) + 0.016 * np.sin(3 * theta)
    valley = (1.0 - np.cos(theta * ribs)) * 0.5
    r = rad - depth * valley**0.55 + 0.31 * np.sin(5 * theta + 0.025 * h)
    y = h + (1 - smooth((h - 43) / 32)) * (1.8 * np.sin(3 * theta) - 2.5 * valley)
    p = xyz(r * np.sin(u), y, r * np.cos(u))
    shade = (1.0 - 0.4 * valley) * (0.94 + 0.075 * np.sin(7 * theta))
    scene.grid("folded washi", "vermilion", p, wrap=True, paint=shade)
    # The inside of the gathered mouth is a second, recessed folded layer.
    lip = np.stack(
        [
            p[0],
            p[0] * (0.95, 1, 0.95) + (0, 1.4, 0),
            p[0] * (0.45, 1, 0.45) + (0, 6, 0),
            p[0] * (0.12, 1, 0.12) + (0, 9, 0),
        ]
    )
    scene.grid("umbrella lining", "dark_red", lip, wrap=True)
    for k in range(ribs):
        spine = p[:, 6 * k]
        v = np.column_stack([spine, 0.25 + 0.26 * (1 - smooth((spine[:, 1] - 80) / 138))])
        scene.tube("split bamboo", "bamboo" if k % 3 else "brass", v, n=6)
        b = spine[0]
        scene.ellipsoid(
            "rib cap", "brass" if k % 4 == 0 else "black", b, (0.72, 1.5, 0.72), n=8, m=5
        )
        grip = b * 0.16 + [0, 32, 0]
        scene.path(
            "stretcher", "bamboo", [[*grip, 0.64], [*(b * 0.74 + [0, 4, 0]), 0.54], [*b, 0.42]], n=6
        )
    for y, r in [(66, 21.93), (194, 13.05), (218, 10.86)]:
        pole(
            scene,
            "fold binding",
            "dark_red",
            [(y - 1.92, r - 0.99), (y - 1.69, r), (y + 1.61, r), (y + 2, r - 0.99)],
            n=64,
        )
        for dy in [-1.34, 1.29]:
            pole(
                scene,
                "binding edge",
                "brass",
                [(y + dy - 0.24, r + 0.064), (y + dy + 0.24, r + 0.064)],
                n=64,
            )
    pole(
        scene,
        "tip socket",
        "black",
        [
            (length - 24, 8.9),
            (length - 23, 9.8),
            (length - 19, 9.6),
            (length - 17, 6.8),
            (length - 14, 5.8),
            (length - 10, 4.6),
        ],
    )
    pole(
        scene,
        "ishizuki",
        "gold",
        [
            (length - 20, 9.65),
            (length - 18, 9.67),
            (length - 17, 6.8),
            (length - 15, 6.4),
            (length - 14, 5.98),
            (length - 12, 6),
            (length - 11, 4.58),
            (length - 6, 4.2),
        ],
    )
    scene.ellipsoid("finial", "gold", (0, length - 4.7, 0), (4.7, 4.7, 4.7), n=22, m=12)


def standalone():
    scene = Scene()
    wagasa(scene)
    scene.transform(0, np.eye(3), offset=(0, 290, 0))
    return scene


def hold_wagasa(scene):
    """Wrap four fingers around the shaft and oppose them with a crossing thumb."""
    anchor = (-79, 298, 31)
    rot = rotate("x", 10) @ rotate("z", 12)
    start = len(scene.parts)
    wagasa(scene, (531.3 - anchor[1]) / rot[1, 1] + 4.7)
    scene.ellipsoid("thenar", "skin", (1, -3, -5.9), (8.5, 10.2, 4.3), power=0.81, n=28)
    for j in range(4):
        y = -7.1 + j * 4.7
        radius = 2.46 - 0.11 * j
        end = 4.64 - 0.65 * j
        scene.path(
            "curled finger",
            "skin",
            [
                (-2, y, -6.4, radius),
                (-5.3, y, -4.9, radius + 0.31),
                (-6.1, y, -0.4, radius + 0.17),
                (-4.8, y + 0.24, 3, radius),
                (-1.4, y + 0.32, 4.61, radius * 0.96),
                (end - 0.9, y + 0.14, 4, radius * 0.9),
                (end + 0.49, y - 0.28, 2.86, radius * 0.68),
                (end + 0.86, y - 0.25, 1.7, 0.19),
            ],
            sub=5,
            n=14,
            axis=(0, 1, 0),
        )
        scene.ellipsoid(
            "nail",
            "nail",
            (end - 0.51, y + 0.09, 5.69 - j * 0.16),
            (1.42, 1.25, 0.44),
            rotation=rotate("y", 30),
            n=10,
            m=6,
        )
        if j:
            scene.path(
                "grip crease",
                "umber",
                [
                    (-6.74, y - 2.3, 2.4, 0.04),
                    (-4, y - 1.88, 5.1, 0.24),
                    (-0.9, y - 1.92, 5.8, 0.26),
                    (end - 0.1, y - 1.98, 5.34, 0.04),
                ],
                n=6,
            )
    scene.path(
        "opposable thumb",
        "skin",
        [
            (3.8, -9, -5, 4.1),
            (6.1, -7, -2.8, 3.5),
            (6.72, -5, 2.1, 3.08),
            (4.44, -3, 6, 2.82),
            (0.9, -0.65, 7.8, 2.63),
            (-0.8, 0.12, 7.9, 2.23),
            (-2.27, 0.8, 7.27, 0.23),
        ],
        sub=5,
        n=16,
        axis=(0, 1, 0),
    )
    scene.ellipsoid(
        "thumbnail",
        "nail",
        (0.21, -0.56, 10.18),
        (2, 1.45, 0.34),
        n=12,
        m=8,
        rotation=rotate("z", -26),
    )
    # Shorten the part of the handle under the cuff for the carrying pose.
    for part in scene.parts[start:]:
        v = part.vertices
        v[:, 1] += 9 * smooth((-v[:, 1] - 11) / 18)
    scene.transform(start, rot, offset=anchor)
    scene.path(
        "bent wrist",
        "skin",
        [
            (-67, 254, 9, 5.3),
            (-68, 271, 12, 6.3),
            (-69, 280, 16.6, 6.7),
            (-72, 286, 21, 7.5),
            (-76, 292, 24, 7.3),
            (-78, 299, 25, 6.8),
            (-80, 303, 25, 0.58),
        ],
        n=22,
        sub=5,
        axis=(1, 0, 0),
    )
