"""Hands and two-tooth lacquered geta."""

import numpy as np

from .geometry import rotate, sample


def reflect(scene, start):
    for part in scene.parts[start:]:
        part.vertices[:, [0, 3]] *= -1
        part.tangent[:, 0] *= -1
        part.faces = part.faces[:, ::-1]


def hand(scene, s):
    start = len(scene.parts)
    # Local +Z faces the knuckles, U runs from thumb to little finger.
    scene.loft(
        "palm",
        "skin",
        [
            (252, 5.2, 2, -5),
            (273, 6, 4.8, -4.6),
            (282, 6.8, 4.6, -5),
            (288, 8.3, 4.5, -5.2),
            (294, 9.4, 4, -4.6),
            (298, 9.1, 3.6, -3.9),
            (301, 7.7, 2.6, -3.2),
            (302, 4, 1, -1.6),
            (302.5, 0.05, 0, -0.1),
        ],
        n=36,
        power=0.86,
    )
    for i, length in enumerate((16, 18.4, 17, 13.8)):
        x = -6.45 + 4.26 * i
        y = 297.5 - abs(i - 1) * 0.8
        w = [2.4, 2.48, 2.27, 2.14][i]
        points = np.array(
            [
                (x * 0.78, y - 6, 0.3, w * 0.72),
                (x * 0.94, y - 1, 0.51, w * 1.16),
                (x, y + length * 0.2, 0.78, w * 1.03),
                (x + 0.16, y + length * 0.416, 0.1, w * 0.93),
                (x + 0.2, y + length * 0.52, -0.46, w * 0.98),
                (x + 0.4, y + length * 0.75, -2.35, w * 0.78),
                (x + 0.48, y + length * 0.92, -4.22, w * 0.72),
                (x + 0.5, y + length, -5.63, w * 0.56),
                (x + 0.52, y + length + 0.48, -6.6, 0.09),
            ]
        )
        points[:, 0] += (i - 1.1) * 0.44 * np.sin(np.linspace(0, np.pi / 2, len(points)))
        curve = sample(points, 4)
        scene.tube("finger", "skin", curve, n=12, axis=(1, 0, 0))
        # Tapered marks emphasize the valley between adjacent fingers.
        if i:
            line = curve[10:31:4].copy()
            line[:, 0] -= 0.98 * line[:, 3]
            line[:, 2] += 0.58 * line[:, 3]
            line[:, 3] = [0.02, 0.25, 0.34, 0.32, 0.21, 0.04]
            scene.path("finger crease", "umber", line)
        scene.ellipsoid(
            "nail",
            "nail",
            (x + 0.45 + (i - 1.1) * 0.42, y + length * 0.887, -2.14),
            (w * 0.6, 1.78, 0.57),
            rotation=rotate("x", -36),
            n=12,
            m=8,
        )
        # Knuckle and two short creases on the inside of each finger.
        for j in (16, 23):
            a, b, c, r = curve[j]
            scene.path(
                "joint",
                "ochre",
                [
                    (a - r * 0.7, b, c - r * 0.7, 0.02),
                    (a, b - 0.13, c - r - 0.04, 0.13),
                    (a + r * 0.82, b, c - r * 0.68, 0.02),
                ],
                n=5,
                sub=3,
            )
    scene.path(
        "thumb",
        "skin",
        [
            (-3, 280, -1, 2.1),
            (-5.6, 284, -1, 3.35),
            (-8.4, 288, -1.5, 3.15),
            (-10.6, 292, -3, 2.77),
            (-11.8, 296, -3.7, 2.46),
            (-12.2, 301, -3.5, 2.13),
            (-11.9, 304, -2.7, 1.7),
            (-11.8, 305.1, -2, 0.22),
        ],
        n=16,
        axis=(1, 0, 0),
    )
    scene.ellipsoid(
        "thumbnail",
        "nail",
        (-13.7, 302, -3.1),
        (0.46, 1.7, 1.2),
        n=10,
        m=6,
        rotation=rotate("y", 27),
    )
    scene.transform(
        start, rotate("y", 43) @ rotate("x", -4), pivot=(0, 279, 0), offset=(71.4, 0, 16)
    )
    for surf in scene.parts[start:]:
        v = surf.vertices
        transition = np.clip((279 - v[:, 1]) / 16, 0.0, 1.0)
        v[:, 0] -= 3.8 * transition
        v[:, 2] -= 6 * transition
    if s < 0:
        reflect(scene, start)


def geta(scene, s):
    start = len(scene.parts)
    for z in (-16, 14):
        scene.ellipsoid("ha", "geta", (0, 529, z), (11.5, 7, 5), power=0.16, latitude=0.21, n=28)
        scene.ellipsoid(
            "ashigane",
            "black",
            (0, 535.2, z),
            (11.6, 0.8, 5.1),
            power=0.18,
            latitude=0.35,
            n=24,
            m=6,
        )
        for x in (-1, 1):
            scene.path(
                "ha bevel",
                "bamboo",
                [
                    (x * 11, 522, z + 4, 0.09),
                    (x * 11.3, 525, z + 4.65, 0.4),
                    (x * 11.3, 532, z + 4.62, 0.26),
                    (x * 11, 534.5, z + 4, 0.08),
                ],
            )
    scene.ellipsoid("dai", "geta", (0, 519, 1), (14.8, 3.5, 32), power=0.38, latitude=0.29, n=36)
    scene.ellipsoid(
        "lacquer", "rim", (0, 516.9, 1), (14.88, 0.57, 32.2), power=0.38, latitude=0.31, n=36, m=6
    )
    scene.loft(
        "ankle",
        "skin",
        [
            (478, 10, 7, -15),
            (495, 10, 6, -16),
            (505, 11, 11, -20),
            (511, 11, 14, -20),
            (516, 10, 11, -19),
        ],
        n=28,
    )
    scene.ellipsoid("instep", "skin", (0, 511, 4), (12, 6, 25), n=32)
    for i in range(5):
        x, z = (-8.2, -2.65, 2.04, 6.32, 9.84)[i], 28.2 - 0.84 * i
        r = (3.44, 2.63, 2.39, 2.18, 1.88)[i]
        scene.ellipsoid(
            "toe", "skin", (x, 513.8, z), (r, 3.2 - 0.2 * i, 4.65 - i * 0.31), n=16, m=10
        )
        scene.ellipsoid(
            "toe nail",
            "nail",
            (x, 511.8 + 0.21 * i, z + 2.84 - i * 0.25),
            (r * 0.56, 0.54, 1.4),
            rotation=rotate("x", -29),
            n=12,
            m=6,
        )
        if i:
            scene.path(
                "toe crease",
                "umber",
                [
                    (x - r * 0.8, 511.3, z + 1, 0.04),
                    (x - r * 0.92, 513.6, z + 2.7, 0.26),
                    (x - r, 515.6, z + 3, 0.08),
                ],
                n=6,
            )
    scene.ellipsoid("heel", "skin", (0, 512, -11), (10.7, 4.4, 11.4), n=20)
    for a in (-1, 1):
        scene.path(
            "hanao",
            "dark_red",
            [
                (-6, 516, 29, 2),
                (-5, 509, 25, 2),
                (a * 7, 505, 17, 2.4),
                (a * 12, 508, 6, 2.6),
                (a * 13, 516, 0, 2.4),
            ],
            n=12,
        )
        scene.path(
            "woven strap",
            "bamboo",
            [
                (-5.5, 511, 28, 0.1),
                (-5, 507, 25, 0.51),
                (a * 7, 502.84, 17, 0.49),
                (a * 12.6, 506, 6, 0.47),
                (a * 14, 515, 0, 0.08),
            ],
        )
    scene.transform(start, rotate("y", 2.7), offset=(15.6, 0, 1))
    if s < 0:
        reflect(scene, start)
