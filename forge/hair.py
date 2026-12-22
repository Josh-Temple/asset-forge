"""Shimada-inspired bun, sculpted wings, comb and two tama-kanzashi."""

import numpy as np

from .geometry import TAU, rotate, sample, smooth, xyz


def wing(scene, side, lift):
    # Cross sections travel from the central part to the root of the bun.
    # Each section specifies the center and two independent ellipse vectors in XY.
    controls = [
        (12, 100, 126, 0.1, 0, 0, 0.1),
        (14, 99, 124, 14, -3, 2, 12),
        (15, 94, 117, 24, -5, 3, 18),
        (24, 94, 99, 30, 0, 1, 20),
        (39, 101, 79, 34, 12, -4, 30),
        (53, 112, 55, 33, 15, -9, 40),
        (70, 126, 31, 29, 17, -12, 37),
        (84, 131, 4, 26, 13, -7, 35),
        (86, 149, -22, 28, 7, -6, 45),
        (77, 167, -43, 31, 3, -4, 45),
        (57, 163, -71, 21, 0, -5, 38),
        (45, 157, -92, 17, 1, -4, 17),
        (35, 151, -104, 1, 0, 0, 1),
    ]
    theta = np.arange(52) * TAU / 52
    x, y, z, a, b, c, d = sample(controls, 6).T[:, :, None]
    p = xyz(
        side * (x + a * np.cos(theta) + c * np.sin(theta)),
        y + b * np.cos(theta) + d * np.sin(theta),
        z,
    )
    p[..., 0] -= side * 14 * smooth((np.abs(p[..., 0]) - 60) / 39) * smooth((164 - p[..., 1]) / 53)
    # Lift and tuck the lower edge around the pinna while preserving the
    # full, low outer sweep. The far side of the roll turns into the tabo.
    x, y, z = np.moveaxis(p, -1, 0)
    turn = smooth((y - 153) / 51) * smooth((z + 82) / 43)
    if side < 0:
        # This side is pinned up behind the ear, opposite the fuller roll.
        near = smooth((z + 77) / 54) * smooth((y - 160) / 31)
        z -= 18 * turn
        y -= 9 * near * smooth((116 - np.abs(x)) / 28)
        x += 0.5 * turn
    else:
        z -= 3 * turn
        x -= 4.5 * turn
        y -= 2 * turn
    x += side * 2.9 * smooth((y - 121) / 48) * smooth((np.abs(x) - 82) / 29)
    sweep = smooth((np.abs(x) - 77) / 26) * smooth((y - 124) / 50)
    if side > 0:
        z += 16 * sweep
    else:
        x += 6 * smooth((np.abs(x) - 73) / 39)
        z += 18 * smooth((np.abs(x) - 81) / 26) * smooth((y - 89) / 47)
        z += 16 * smooth((np.abs(x) - 76) / 31) * smooth((194 - y) / 58)
        x -= 5 * smooth((79 - z) / 52) * smooth((155 - y) / 57) * smooth((np.abs(x) - 51) / 36)
    y += (10.5 if side > 0 else 9) * sweep
    y -= (27 if side > 0 else 11) * smooth((z + 18) / 31) * smooth((y - 145) / 53)
    if side > 0:
        pinna = smooth((z + 24) / 18) * smooth((y - 129) / 62)
        z -= 16 * pinna
        y -= 10 * pinna
    # Blend off the lower corner to a rounded droplet.
    x -= side * 5.5 * smooth((np.abs(x) - 80) / 21) * smooth((y - 176) / 32)
    scene.grid("bin", "wing", p, wrap=True, reverse=side > 0)
    # Stray tapered, three-dimensional locks where the wing crosses the temple.
    scene.path(
        "sideburn",
        "wisp",
        [
            (side * 65, 142, 41, 6, 7),
            (side * 64, 151, 38, 6, 8),
            (side * 61, 160, 35, 5, 6),
            (side * 59, 171, 33, 1.8, 3),
            (side * 58, 180, 31, 0.7, 1.5),
            (side * 57, 186, 29, 0.06, 0.06),
        ],
        axis=(1, 0, 0),
        n=16,
    )
    for k in range(4):
        scene.path(
            "down",
            "ink",
            [
                (side * 65, 141, 41 + 3 * k, 1.4),
                (side * 63, 157, 40 + 2 * k, 0.7),
                (side * 59, 167, 37 + 2 * k, 0.42),
                (side * (57 - k * 0.6), 175 + 3 * k, 35 + 2 * k, 0.04),
            ],
        )
    scene.loft(
        "temple roll",
        "raven",
        [
            (145, 1, -7, -10, side * 47),
            (172, 11, -4, -34, side * 49),
            (194, 13, -6, -48, side * 46),
            (211, 13, -10, -46, side * 46),
            (223, 10, -13, -42, side * 44),
            (230, 8, -18, -40, side * 42),
            (234, 0.2, -29, -34, side * 43),
        ],
        n=24,
    )

    # The roots follow the skull. The free ends hang away from both
    # cheeks as the chin lifts. Elliptical cross sections taper independently.
    def relax(rest, hanging):
        return (1 - lift) * np.array(rest) + lift * np.array(hanging)

    if side < 0:
        scene.path(
            "temple",
            "wisp",
            relax(
                [
                    (-20, 92, 119, 3, 3),
                    (-32, 108, 129, 4, 5.1),
                    (-40, 125, 133, 2.92, 4.8),
                    (-44, 141, 134, 2.48, 5.7),
                    (-47, 160, 133, 1.8, 6.5),
                    (-49, 188, 126, 0.12, 0.8),
                ],
                [
                    (-24, 92, 106, 2, 2),
                    (-34, 104, 110, 3, 3),
                    (-43, 121, 103, 2, 3),
                    (-52, 143, 90, 1.2, 2),
                    (-58, 161, 76, 0.8, 2),
                    (-64, 181, 53, 0.1, 0.2),
                ],
            ),
            axis=(1, 0, 0),
            sub=6,
            n=14,
        )
        scene.path(
            "loose lock",
            "wisp",
            relax(
                [
                    (-26, 97, 113, 5),
                    (-35, 111, 129, 2),
                    (-42, 138, 140, 1.28),
                    (-44, 171, 144, 1.2),
                    (-45, 204, 142, 0.97),
                    (-41, 229, 138, 0.79),
                    (-33, 251, 131, 0.52),
                    (-24, 278, 111, 0.07),
                ],
                [
                    (-26, 93, 112, 4),
                    (-37, 106, 107, 3),
                    (-50, 134, 98, 1.86),
                    (-57, 163, 84, 1.42),
                    (-62, 198, 54, 1.1),
                    (-66, 240, 34, 0.83),
                    (-60, 266, 19, 0.51),
                    (-48, 289, 17, 0.03),
                ],
            ),
            sub=7,
        )
        scene.path(
            "tendril",
            "ink",
            relax(
                [
                    (-32, 98, 99, 2),
                    (-40, 113, 107, 1.65),
                    (-52, 145, 97, 0.92),
                    (-61, 183, 77, 1.04),
                    (-65, 216, 56, 0.91),
                    (-58, 263, 38, 0.08),
                ],
                [
                    (-30, 97, 102, 1.4),
                    (-40, 113, 105, 1.6),
                    (-54, 147, 91, 1.1),
                    (-63, 181, 67, 0.64),
                    (-70, 219, 49, 0.72),
                    (-64, 271, 19, 0.06),
                ],
            ),
            sub=7,
        )
    else:
        scene.path(
            "loose lock",
            "wisp",
            relax(
                [
                    (30, 92, 113, 3),
                    (42, 112, 104, 2.45),
                    (52, 148, 90, 1.53),
                    (59, 181, 68, 1.06),
                    (66, 207, 42, 0.91),
                    (68, 232, 19, 0.67),
                    (63, 260, 7, 0.06),
                ],
                [
                    (28, 94, 108, 3.2),
                    (41, 112, 105, 2.33),
                    (52, 146, 105, 1.72),
                    (63, 175, 104, 1.5),
                    (69, 214, 91, 1.36),
                    (66, 252, 74, 0.89),
                    (53, 282, 51, 0.05),
                ],
            ),
            sub=7,
        )
        scene.path(
            "wisp",
            "ink",
            relax(
                [
                    (36, 102, 105, 0.7),
                    (48, 137, 98, 0.94),
                    (56, 177, 76, 0.87),
                    (65, 203, 46, 0.39),
                    (68, 229, 34, 0.02),
                ],
                [
                    (31, 102, 113, 1.1),
                    (49, 145, 105, 1.22),
                    (58, 172, 99, 0.89),
                    (67, 209, 89, 0.73),
                    (69, 249, 75, 0.04),
                ],
            ),
            sub=6,
        )


def ornament(scene, s):
    scene.ellipsoid(
        "folded silk",
        "dark_red",
        (s * 80, 84, -37),
        (15, 19, 11),
        n=22,
        m=16,
        rotation=rotate("z", -s * 30),
    )
    scene.path(
        "ribbon loop",
        "red",
        [
            (s * 53, 72, -2, 3, 4),
            (s * 73, 62, -42, 6, 5),
            (s * 88, 72, -45, 8, 5),
            (s * 94, 94, -39, 6, 6),
            (s * 87, 101, -33, 7, 5),
            (s * 75, 103, -4, 6, 4),
            (s * 56, 95, 7, 3, 4),
        ],
        axis=(0, 0, 1),
        n=16,
    )
    # A pleated length of kanoko is pinned behind the lower roll.
    if s < 0:
        # Bias folds curve away from the roll. A doubled, squared hem gives
        # the textile thickness even where it emerges from behind the knot.
        for k in range(2):
            length = 228 - 8 * k
            z = -97 - 19 * k

            def fold(p, theta, stations, z=z):
                t = smooth((p[..., 1] - 145) / 68)
                p[..., 1] += t * (0.13 * (p[..., 2] - z) + np.sin(2 * theta))
                p[..., 0] += t * (1.5 * np.cos(theta * 3) - 7)
                return p

            scene.loft(
                "kanoko",
                "red" if k else "dark_red",
                [
                    (113, 5, -82, -98, -4),
                    (142, 8, -86, -109, -10),
                    (170, 8, z + 12, z - 7, -7),
                    (191, 6, z + 11, z - 8, -12),
                    (length - 3, 5, z + 10, z - 11, -7),
                    (length, 5, z + 10, z - 12, -7),
                    (length + 0.8, 4.5, z + 10, z - 11, -7),
                    (length + 0.4, 1, z + 2, z - 1, -7),
                ],
                n=32,
                power=0.48,
                deform=fold,
                paint=0.73,
            )
    start = np.array([s * 15, 106, -57])
    end = np.array([s * 161, 135, -161])
    shaft = [
        [*(start + t * (end - start)), r]
        for t, r in ((0, 1), (0.2, 4.45), (0.72, 4.48), (0.92, 4.46), (1, 4))
    ]
    scene.path("kanzashi", "gold", shaft, n=16)
    # Carved red lacquer sleeve on the pin.
    collar = [
        [*(start + t * (end - start)), r]
        for t, r in ((0.12, 4.1), (0.15, 4.9), (0.44, 5.2), (0.485, 5.4), (0.5, 4.1))
    ]
    scene.path("lacquered pin", "red", collar, n=16)
    for t in (0.68, 0.705, 0.78, 0.945):
        scene.ellipsoid(
            "chased brass", "brass", start + t * (end - start), (5.5, 5.5, 5.5), n=14, m=8
        )
    scene.ellipsoid("tama", "gold", end, (10, 10, 10))


def comb(scene):
    def arc(t, drop):
        return xyz(74 * t, 49 + 23 * t * t + drop, 28 - 61 * t * t + drop * 0.32)

    ts = np.linspace(-1, 1, 61)
    profile = np.array([[0, -2], [0, 1], [2, 3], [14, 3], [16, 1], [16, -2], [1, -3]])
    p = arc(ts[:, None], profile[:, 0])
    p[:, :, 2] += profile[:, 1]
    scene.grid("kushi", "gilt", p, wrap=True)
    # Embossed plum blossoms on the curved lacquer. The ornament is swept
    # along the same arc as the comb so the relief works from both sides.
    for t in np.linspace(-0.89, 0.89, 11):
        phase = TAU * np.arange(40) / 40
        r = 3.3 + 0.95 * np.cos(phase * 5)
        flower = arc(t + r * np.sin(phase) / 74, 8 + r * np.cos(phase))
        flower[..., 2] += 3.38
        scene.tube(
            "ume relief",
            "brass",
            np.column_stack((flower, np.full(40, 0.57))),
            n=5,
            loop=True,
            axis=(0, 0, 1),
        )
        scene.ellipsoid("pollen", "gold", arc(t, 8) + [0, 0, 3.5], (1.35, 1.4, 1.35), m=5, n=8)
    for y in [2, 14]:
        scene.tube(
            "comb fillet",
            "brass",
            np.column_stack([arc(ts, y) + (0, 0, 3), np.full(len(ts), 0.68)]),
        )
    # Solid amber base, continued inside the pinned roll. The lower
    # portion of every tooth penetrates a gathered cushion of hair.
    bed = np.array([[14, -3], [14, 1], [23, 1], [27, -0.3], [27, -4]])
    root = arc(ts[:, None], bed[:, 0])
    root[..., 2] += bed[:, 1]
    scene.grid("comb foot", "tooth", root, wrap=True)
    u = np.arange(24) * TAU / 24
    p = arc(ts[:, None], 35 + 12 * np.sin(u))
    p[..., 2] += 15 * np.cos(u)
    p[..., 1] += 2 * np.sin(3 * ts)[:, None]
    scene.grid("swept cushion", "hair", p, wrap=True)
    for t in np.linspace(-0.98, 0.98, 43):
        scene.path(
            "comb tooth",
            "tooth",
            [[*arc(t, y), r] for y, r in ((13, 1.1), (18, 1.24), (28, 0.87), (36, 0.01))],
            sub=2,
        )

    for s in (-1, 1):
        # Curled ends of the kushi wrap behind the ribbon, around the knot.
        rim = sample(
            [
                (72, 72, -29),
                (78, 74, -45),
                (85, 76, -61),
                (91, 82, -74),
                (92, 89, -81),
                (88, 96, -89),
                (79, 102, -94),
            ],
            5,
        )
        x, y, z = rim.T[:, :, None]
        down, out = profile.T
        q = xyz(s * (x + out - 0.12 * down), y + down, z + down * 0.25)
        scene.grid("comb wing", "brass", q, wrap=True)
        for k in (0.0, 15.0):
            scene.tube(
                "gold rim",
                "gold",
                np.column_stack(
                    (s * (x + 3 - 0.12 * k), y + k, z + 0.25 * k, np.ones(len(x)) * 0.94)
                ),
            )
        for a, b, c in rim[::3]:
            scene.path(
                "comb fluting",
                "gold",
                [
                    (s * (a + 2), b + 1, c, 0.4),
                    (s * (a + 2), b + 7, c + 1, 0.94),
                    (s * (a - 0.5), b + 14, c + 3, 0.46),
                    (s * (a - 5), b + 19, c + 4, 0.28),
                ],
                n=6,
                sub=2,
            )


def coiffure(scene, lift=0.0):
    # The central peak at the split grows out from under both swept locks.
    scene.loft(
        "widow peak",
        "hair",
        [
            (78, 3, 105, 101),
            (86, 20, 119, 84),
            (100, 35, 129, 85),
            (109, 27, 131, 99),
            (111, 11, 132, 110),
            (116, 0.15, 133, 132),
        ],
        n=48,
    )
    scene.ellipsoid("forelock", "hair", (0, 92, 62), (48, 26, 50), n=48, m=22)
    scene.ellipsoid("crown", "raven", (0, 73, -15), (49, 35, 45), n=56, m=24)
    scene.ellipsoid("root", "raven", (0, 103, -10), (64, 36, 64), n=48, m=20)
    scene.ellipsoid("cap", "raven", (0, 136, -13), (63, 79, 80), n=52, m=30)

    # A roll of pinned hair opens toward the crown. Small groups of
    # strands break free below the irregular scallops of its hairline.
    def nape(p, theta, rows):
        amount = smooth((p[..., 1] - 213) / 32)
        p[..., 1] += amount * (1.55 * np.sin(13 * theta) + 1.1 * np.sin(27 * theta + 0.7))
        p[..., 0] += amount * 2.4 * np.sin(7 * theta)
        p[..., 0] -= smooth((p[..., 1] - 191) / 41) * 1.6
        return p

    scene.loft(
        "tabo",
        "raven",
        [
            (153, 6, -18, -53),
            (169, 37, 3, -82),
            (187, 48, 1, -104),
            (205, 41, -6, -99),
            (219, 37, -9, -86),
            (232, 31, -18, -76),
            (241, 22, -26, -68),
            (246, 11, -32, -57),
            (250, 0.35, -37, -39),
        ],
        n=96,
        deform=nape,
    )
    scene.ellipsoid(
        "lower bun", "lower", (-3, 168, -76), (73, 49, 51), n=48, m=30, rotation=rotate("x", -8)
    )

    def sweep(p, t, rows):
        x, y, z = np.moveaxis(p, -1, 0)
        z -= 55 * (x / 72) ** 2 * smooth(np.cos(t)) * smooth((y - 41) / 22)
        return p

    scene.loft(
        "mage",
        "mage",
        [
            (21, 1, -36, -37, 3),
            (25, 23, -8, -70, 5),
            (33, 43, 18, -90, 5),
            (47, 63, 29, -109, 3),
            (63, 76, 24, -121, 4),
            (82, 87, 7, -128, 2),
            (97, 88, -32, -130, -2),
            (111, 81, -39, -120, -2),
            (121, 59, -41, -112, 3),
            (126, 27, -65, -94, 2),
            (127, 0.1, -78, -79, 0),
        ],
        n=88,
        power=0.79,
        deform=sweep,
    )
    scene.ellipsoid("tie", "red", (0, 121, -85), (56, 14, 45), n=44, m=16, latitude=0.69)
    for s in (-1, 1):
        wing(scene, s, lift)
        ornament(scene, s)
    for i in range(-13, 14):
        x = i * 2.45
        j = np.sin(i * 79)
        rise = 0.022 * x * x
        scene.path(
            "nape wisp",
            "wisp",
            [
                (x, 198, -85, 4.6),
                (x * 0.96 + j * 3, 216, -91 + 0.013 * x * x, 3.45),
                (x * 0.98 + j, 235 - 0.29 * rise, -79 + 0.012 * x * x, 2.38),
                (x * 0.85, 245 - 0.79 * rise, -63 + 0.006 * x * x, 0.83),
                (x * 0.78 + j * 6, 253 - 1.1 * rise + 6 * j, -44 + 0.003 * x * x, 0.02),
            ],
        )
    for x in [-42, -27, 14, 43]:
        z = -85 - 46 * np.sqrt(1 - (x / 56) ** 2)
        scene.path(
            "shibori fold",
            "dark_red",
            [
                (x + 7, 109, z + 8, 0.5),
                (x, 114, z + 2, 1.1),
                (x - 2, 122, z - 1, 1.2),
                (x + 3, 130, z + 3, 0.7),
                (x + 8, 134, z + 9, 0.2),
            ],
        )
    comb(scene)
