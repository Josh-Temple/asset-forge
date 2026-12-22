"""Layered kosode, obi and haori surfaces built around the figure."""

import numpy as np

from .geometry import TAU, fabric_uv, mix, rotate, sample, smooth, spow, xyz


def folds(angle, height, descriptors):
    """Tapered darts. The dipped center is inked and flanked by a raised lip."""
    dent, dye = 0.0, 1.0
    for top, bottom, a, b, width, depth, bend in descriptors:
        t = np.clip((height - top) / (bottom - top), 0, 1)
        shape = np.sin(np.pi * t) ** 0.75
        mid = mix(a, b, t) + shape * bend
        delta = np.arctan2(np.sin(angle - mid), np.cos(angle - mid))
        d = delta / (width * (0.15 + 0.85 * shape))
        cut = np.exp(-d * d)
        dent += depth * shape * (0.48 * np.exp(-(((d - 1.8) / 1.7) ** 2)) - cut)
        dye *= 1 - 0.53 * smooth((cut - 0.18) / 0.25) * smooth(shape * 3)
    return dent, dye


def robe(scene):
    def hem(p, theta, a):
        bend = smooth((a[:, 0, None] - 409) / 94)
        p[..., 1] += bend * (6 * np.sin(theta) - 4 * np.cos(theta))
        return p

    for s in (-1, 1):
        scene.loft(
            "shoulder pad",
            "haori",
            [
                (101, 2, -14, -18, s * 18),
                (104, 7, 0, -27, s * 20),
                (109, 8, 4, -31, s * 20),
                (116, 9, 6, -33, s * 22),
                (129, 8, 8, -31, s * 24),
            ],
            textile=True,
        )
    scene.loft(
        "nagajuban",
        "dark_red",
        [
            (206, 37, 40, -32, -1),
            (249, 38, 43, -33, -1),
            (353, 40, 44, -34, -2),
            (436, 40, 48, -35, -3),
            (483, 40, 48, -35, -3),
            (497, 40, 48, -35, -3),
        ],
        power=0.8,
        n=72,
        deform=hem,
    )
    # A second folded strip of red lining peeks past the left overlap.
    q = sample(
        [
            (-33, 344, 23, -31, 344, 35),
            (-37, 404, 30, -30, 405, 39),
            (-43, 459, 33, -31, 459, 40),
            (-48, 493, 36, -32, 496, 40),
        ],
        7,
    )
    u = np.linspace(0, 1, 15)
    p = mix(q[:, None, :3], q[:, None, 3:], u[None, :, None])
    p[..., 2] += np.sin(u * np.pi) * 5
    scene.grid("hakkake", "dark_red", p, paint=0.74 + 0.28 * np.sin(u * 2 * np.pi))
    scene.tube("lining seam", "ink", np.column_stack([p[:, 0], np.full(len(q), 0.55)]))
    rows = sample(
        [
            (102, 20, 5, -22),
            (108, 31, 17, -25),
            (118, 39, 28, -27),
            (131, 41, 36, -30),
            (155, 42, 47, -32),
            (164, 41, 47, -32),
            (180, 40, 43, -33),
            (223, 42, 47, -35),
            (239, 43, 50, -37),
            (264, 43, 52, -38),
            (325, 45, 54, -39),
            (405, 46, 55, -40),
            (463, 46, 54, -40),
            (502, 46, 54, -40),
        ],
        5,
    )
    y, w, f, b = rows.T[:, :, None]
    t = np.linspace(0, 1, 108)
    # Offset overlap, opening towards the wearer's right near the feet.
    open_at = smooth((y - 256) / 240)
    theta = mix(-1.12 + 0.51 * open_at, TAU - 1.12 - 0.52 * open_at, t)
    x = w * spow(np.sin(theta), 0.78)
    z = mix(b, f, 0.5 + 0.5 * spow(np.cos(theta), 0.78))
    chest = smooth((y - 112) / 36) * smooth((286 - y) / 42)
    z += chest * (4 - 10 * smooth(np.abs(x) / 27)) * smooth(z / 27)
    waist = smooth((y - 212) / 44) * smooth((425 - y) / 40)
    z -= 7.5 * smooth((np.abs(x) - 6) / 18) * smooth(z / 27) * waist
    y = y + 22 * np.maximum(0, 1 - np.abs(x) / 18) * smooth((116 - y) / 14) * smooth(z / 4)
    y += 10 * smooth((-z) / 17) * smooth((117 - y) / 15)
    y += (
        smooth((y - 397) / 105)
        * (np.sin(theta) * 5 - 3 * np.cos(theta))
        * smooth((np.cos(theta) + 1) / 1.15)
    )
    # The left overlap tightens towards the ankle and tilts across the toes.
    ankle = smooth((y - 407) / 92)
    x += 2.2 * ankle * smooth((z - 1) / 22) * smooth((-x - 21) / 12)
    y -= 9.5 * ankle * smooth((z + 12) / 51) * smooth((10 - x) / 55)
    z -= 1.4 * ankle * np.cos(13 * theta + 0.2 * y / 47)
    crease = np.exp(-(((theta - 0.01 - 0.66 * ankle) / 0.029) ** 2)) * ankle
    z -= 2 * crease
    p = xyz(x, y, z)
    scene.grid("kosode", "kimono", p, uv=fabric_uv(p), paint=1.0 - 0.33 * crease)
    scene.tube("hem piping", "umber", np.column_stack([p[-1], np.full(len(t), 0.56)]))
    scene.tube("overlap", "umber", np.column_stack([p[:, 0], np.full(len(rows), 0.44)]))
    # Narrow cord follows the actual outer surface rather than a circular hoop.
    r = np.searchsorted(rows[:, 0], 247)
    line = mix(p[r - 1], p[r], (247 - rows[r - 1, 0]) / (rows[r, 0] - rows[r - 1, 0]))
    scene.tube("waist tie", "black", np.column_stack([line, np.full(len(line), 0.96)]))
    # Collar pairs. Each station sets the inner and outer edge; the outside
    # tucks into the coat, the left panel crosses last in front of the chest.
    for s in [-1, 1]:
        path = [
            (14, 99, -17, 18, 102, -23),
            (13.4, 96, -5, 19, 101, -8),
            (14, 98, 6, 21, 104, 6),
            (11, 105, 17, 24, 116, 18),
            (6, 112, 25, 24, 129, 28),
            (0, 120, 32, 20, 142, 36),
            (-7, 131, 40, 13, 153, 42),
            (-14, 143, 46, 6, 161, 46),
            (-20, 155, 49, -1, 166, 46),
            (-25, 162, 48, -5, 169, 45),
        ]
        if s < 0:
            path = path[:6] + [(-4, 126, 35, 13, 148, 39)]
        rails = sample(path, 6)
        rails[:, [0, 3]] *= s
        for lo, hi, mat in [(0, 0.235, "collar"), (0.235, 1, "kimono")]:
            u = np.linspace(lo, hi, 16)
            q = mix(rails[:, None, :3], rails[:, None, 3:], u[None, :, None])
            q[..., 2] += smooth((q[..., 1] - 97) / 23) * (
                (4 if s > 0 else 1.75) + np.sin(u * np.pi) * 2.1
            )
            q[..., 2] -= smooth((q[..., 1] - 153) / 12) * 6
            scene.grid("eri", mat, q, uv=(u * 24, q[..., 1]))
            scene.tube("eri seam", "umber", np.column_stack([q[:, 0], np.full(len(q), 0.31)]))
    # Rolled neckline: the fabric stands away from the nape. Keep all three
    # bands on the same continuous section to avoid a stepped junction.
    controls = np.array(
        [
            (14, 98, 5, 22, 105, 5),
            (14, 96, -6, 24, 103, -7),
            (15, 97, -15, 25, 102, -19),
            (15, 99, -21, 29, 104, -27),
            (12, 102, -25, 23, 109, -33),
            (6, 106, -28, 11, 116, -38),
            (0, 108, -29, 0, 118, -40),
        ]
    )
    mirror = controls[-2::-1] * np.array([-1, 1, 1, -1, 1, 1])
    rails = sample(np.concatenate([controls, mirror]), 5)
    for mat, lo, hi in [("collar", 0, 0.28), ("kimono", 0.28, 0.4), ("lapel", 0.4, 1)]:
        u = np.linspace(lo, hi, 6)
        q = mix(rails[:, None, :3], rails[:, None, 3:], u[None, :, None])
        q[..., 2] -= 2 * np.sin(np.pi * u)
        scene.grid("nape", mat, q, uv=fabric_uv(q))
        scene.tube("nape piping", "ink", np.column_stack([q[:, 0], np.full(len(q), 0.32)]))


def belt(scene):
    def arch(p, theta, rows):
        p[..., 2] += (1.0 - 6 * smooth(np.abs(p[..., 0]) / 26)) * smooth(p[..., 2] / 30)

        p[..., 1] += 4 * np.sin(theta) ** 2 + smooth((185 - p[..., 1]) / 23) * (-2)
        return p

    scene.loft(
        "obi",
        "obi",
        [
            (165, 40, 49, -34),
            (168, 42, 51, -36),
            (182, 43, 52, -37),
            (211, 43, 53, -37),
            (225, 44, 53, -38),
            (228, 43, 51, -37),
        ],
        n=88,
        power=1.0,
        textile=True,
        deform=arch,
    )
    for y, f in [(165, 51), (227, 54)]:
        scene.loft(
            "obi piping",
            "black",
            [(y - 1, 42, f, -36), (y + 1, 42, f, -36)],
            sub=1,
            power=1.0,
            deform=arch,
        )
    # Folded obiage under the upper seam.
    u = np.linspace(-0.93, 0.93, 48)
    v = np.linspace(0.0, 1.0, 7)[:, None]
    x = 41.5 * np.sin(u)
    y = 163.1 + u**2 * 7 + v * 4.25 + 0.68 * np.sin(4 * u)
    z = 7 + 44.7 * np.cos(u) + np.sin(v * np.pi) * 0.87 - 5 * smooth(np.abs(x) / 24)
    silk = xyz(x, y, z)
    scene.grid("obiage", "kimono", silk, uv=fabric_uv(silk))
    for edge in (silk[0], silk[-1]):
        scene.tube("obiage welt", "ink", np.column_stack([edge, np.full(len(u), 0.54)]))
    for s in (-1, 1):
        scene.path(
            "obijime",
            "red",
            [
                (-42, 201 + 2 * s, 17, 1.8),
                (-31, 198 + 2 * s, 33, 1.9),
                (-17, 197 + 2 * s, 45.6, 1.95),
                (0, 195 + 2 * s, 54.25, 2),
                (17, 197 + 2 * s, 45.6, 1.95),
                (31, 198 + 2 * s, 33, 1.9),
                (42, 201 + 2 * s, 17, 1.8),
            ],
        )
        scene.path(
            "knot",
            "scarlet",
            [
                (0, 197, 56, 1.8),
                (s * 4, 191, 55, 1.9),
                (s * 7, 192, 55, 2),
                (s * 6, 198, 56, 2),
                (s * 2, 201, 56, 2),
                (0, 196, 58, 2),
            ],
        )
    scene.path(
        "tie", "red", [(0, 191, 56, 1.6), (1, 195, 60, 2), (7, 200, 58, 1.8), (11, 204, 56, 1.3)]
    )
    scene.ellipsoid(
        "otaiko",
        "obi",
        (0, 209, -42),
        (26, 36, 15),
        n=44,
        m=32,
        rotation=rotate("x", 5),
        power=0.53,
        latitude=0.65,
    )


def coat(scene):
    # y, width, front, back, lapel edge distance to center
    rows = sample(
        [
            (99, 20, 1, -26, 18),
            (105, 31, 14, -39, 21),
            (115, 44, 23, -42, 22),
            (127, 50, 31, -39, 23),
            (147, 51, 39, -38, 23),
            (160, 52, 41, -38, 23),
            (176, 52, 43, -39, 23),
            (193, 53, 44, -40, 22),
            (222, 53, 46, -41, 21),
            (242, 54, 49, -43, 20),
            (255, 55, 51, -45, 20),
            (283, 56, 55, -47, 19),
            (352, 59, 69, -49, 17),
            (422, 64, 72, -51, 13),
        ],
        6,
    )
    y, w, f, b, opening = rows.T[:, :, None]
    power = 0.67
    start = np.arcsin(np.clip(opening / w, 0, 1) ** (1 / power))
    t = np.linspace(0, 1, 297)
    theta = mix(start, TAU - start, t)
    nx = spow(np.sin(theta), power)
    nz = spow(np.cos(theta), power)
    fluting = np.cos(14 * theta + np.sin(y / 74)) + 0.55 * np.sin(23 * theta - y / 61)
    pleat = fluting * (0.25 + 1.3 * smooth((y - 127) / 185))
    depth, dye = folds(
        np.minimum(theta, TAU - theta),
        y,
        [
            (119, 226, 0.79, 1.32, 0.061, 2.4, -0.06),
            (128, 307, 1.05, 1.4, 0.075, 3.0, -0.1),
            (120, 192, 0.86, 0.96, 0.039, 1.0, 0.08),
            (135, 277, 2.57, 1.83, 0.09, 3.4, -0.03),
            (115, 227, 2.09, 1.92, 0.061, 2.2, 0.11),
            (145, 370, 1.83, 2.02, 0.058, 2.0, 0.08),
            (161, 323, 2.7, 2.99, 0.03, 1.6, -0.03),
        ],
    )
    pleat += depth
    # Tuck the coat where the wrist lays against it.
    relief = 4 * smooth((y - 253) / 37) * smooth((355 - y) / 47) * smooth((np.abs(nx) - 0.65) / 0.3)
    x = nx * (w + pleat - relief)
    z = mix(b, f, 0.5 + 0.5 * nz) + nz * pleat
    z -= 8 * smooth((y - 228) / 98) * smooth(nx / 0.24) * smooth(nz / 0.92)
    # The rear panel drapes over the obi; the cloth and center seam continue
    # across the knot. Constrain the outermost section by the padded wrap.
    over = np.interp(
        y,
        [161, 164, 166, 170, 180, 199, 215, 240, 250, 253, 258, 273],
        [0, 4, 9, 15, 22, 27, 26, 20, 15, 10, 4, 0],
        left=0,
        right=0,
    )
    z -= over * smooth((47 - np.abs(x)) / 19) * smooth((-nz - 0.38) / 0.52)
    sash = smooth((over - 4) / 10) * smooth((-nz - 0.51) / 0.4) * smooth((np.abs(x) - 17) / 12)
    # Cloth draws up to the corners of the otaiko. A few tapered pleats
    # converge where a taut panel folds over the box, rather than a ripple.
    corner = np.abs(nx) - 0.54
    for h, rise, wid in [(176, 29, 3.7), (188, 50, 4.6), (241, -52, 4.1)]:
        line = (y - h - rise * corner) / wid
        z += sash * (1.35 * np.exp(-line * line) - 0.58 * np.exp(-((line + 1.48) ** 2)))
        dye *= 1 - 0.47 * sash * np.exp(-0.92 * line * line)
    y = y + (16 - 12 * np.abs(nx)) * smooth((122 - y) / 23) * np.maximum(-nz, 0)
    y += smooth((y - 347) / 75) * (
        2 - 20 * np.maximum(nz, 0) ** 4 + 0.39 * fluting + 2 * np.abs(nx)
    )
    p = xyz(x, y, z)
    scene.grid("haori", "haori", p, uv=fabric_uv(p), paint=dye)
    for edge, sign in [(0, 1), (-1, -1)]:
        q = p[:, edge, None, :].copy()
        band = np.linspace(0.0, 1.0, 14)
        wid = mix(6, 22, smooth((q[..., 1] - 99) / 56))
        x = q[..., 0] + sign * band * wid
        z = q[..., 2] + 1.2 - 5 * band**2 + 1.2 * np.sin(band * 3)
        # Keep the raised facing outside each actual fluted section.
        body = p[:, :65] if sign > 0 else p[:, -1:-66:-1]
        shell = np.array(
            [np.interp(a * sign, b[:, 0] * sign, b[:, 2]) for a, b in zip(x, body, strict=True)]
        )
        z = np.maximum(z, shell + 0.67)
        front = xyz(x, q[..., 1] + band * 2, z)
        # Fill the folded front edge with a dark return.
        inner = front.copy()
        inner[..., 2] -= 2
        inner[..., 1] += 2
        scene.grid("facing", "black", np.stack([front[-1], inner[-1]]))
        scene.grid("haori eri", "lapel", front, uv=fabric_uv(front))
        for k in (0, -1):
            scene.tube(
                "lapel seam", "ink", np.column_stack([front[:, k], np.full(len(front), 0.43)])
            )
    scene.grid(
        "hem return",
        "black",
        np.stack(
            [p[-1], p[-1] * (0.956, 1, 0.96) + (0, 4, 0), p[-1] * (0.89, 1, 0.89) + (0, 7, 0)]
        ),
    )
    # Close the gap between the raised collar and the top of the shoulder.
    top = p[0].copy()
    inner = top * (0.7, 1, 0.69) + (0, 7, 0)
    for section in (slice(0, 108), slice(-108, None)):
        turning = np.stack([p[2, section], top[section], inner[section]])
        scene.grid("shoulder return", "haori", turning, uv=fabric_uv(turning))
    scene.tube("back seam", "ink", np.column_stack([p[:, len(t) // 2], np.full(len(p), 0.48)]))
    scene.tube("haori hem", "black", np.column_stack([p[-1], np.full(len(t), 1.1)]))


def sleeve(scene, s):
    # A pitched bell mouth. Front edge rises to reveal the cuff and hand.
    y, x0, w, z0, d = sample(
        [
            (112, 37, 2, -5, 4),
            (118, 43, 8, -5, 16),
            (129, 49, 10, -4, 24),
            (147, 53, 13, -3, 28),
            (202, 61, 20, -2, 30),
            (255, 70, 25, -2, 33),
            (285, 75, 26, -1, 33),
        ],
        7,
    ).T[:, :, None]
    theta = np.arange(164) * TAU / 164
    nx, nz = np.sin(theta), np.cos(theta)
    f = smooth((y - 180) / 105)
    fold = (1.8 * np.sin(7 * theta + y * 0.006) + np.cos(12 * theta - y * 0.009)) * smooth(
        (y - 113) / 50
    )
    dart, dye = folds(
        theta,
        y,
        [
            (130, 257, -0.49, 0.04, 0.12, 3.2, 0.03),
            (123, 221, 0.45, -0.21, 0.101, 3.5, 0.11),
            (145, 275, 1.2, 0.89, 0.073, 1.7, 0.12),
            (117, 186, 0.79, 1.34, 0.14, 2.0, -0.11),
            (130, 280, 2.3, 3.62, 0.09, 3.2, 0.02),
            (128, 251, 2.78, 3.4, 0.073, 2.0, 0.08),
            (157, 251, 2.19, 2.33, 0.058, 2.0, 0.01),
        ],
    )
    fold += dart
    x = s * (x0 - 1 + (w + 0.68 * fold) * nx)
    z = z0 + (d + fold) * nz
    y = y - f * (15 * nx + 16 * nz + 2.1 * nx * nz)
    x += s * 1.7 * f * nx
    z += 2 * f * nz
    p = xyz(x, y, z)
    scene.fabric_loop("sode", "haori", p, reverse=s < 0, paint=dye)
    lining = p[-13:].copy()
    lining[..., 0] = (lining[..., 0] - s * x0[-13:]) * 0.97 + s * x0[-13:]
    lining[..., 2] = (lining[..., 2] - z0[-13:]) * 0.97 + z0[-13:]
    lining = np.concatenate([lining, p[-1:]])
    scene.grid("sleeve lining", "black", lining, wrap=True, reverse=s < 0)
    scene.tube("sleeve seam", "ink", np.column_stack([p[-1], np.full(len(theta), 0.56)]), loop=True)
    # A tucked fold between sleeve and body. This is dark, recessed lining
    # visible through the sleeve mouth and behind the fingers.
    scene.loft(
        "gore",
        "fold",
        [
            (218, 6, 2, -18, s * 53),
            (272, 11, 2, -17, s * 55),
            (322, 12, -1, -21, s * 56),
            (343, 9, -9, -21, s * 57),
            (357, 5, -14, -21, s * 56),
        ],
        n=24,
    )

    def tucked(p, t, rows):
        x, y, z = np.moveaxis(p, -1, 0)
        taper = smooth((y - 271) / 48) * smooth((364 - y) / 33)
        valley = np.exp(-(((y - 318 + 0.83 * z) / 7) ** 2))
        x -= s * taper * (2.7 * valley + 1.8 * np.cos(5 * t))
        z -= taper * 4.3 * valley
        return p

    scene.loft(
        "tamoto",
        "haori",
        [
            (191, 8, 10, -21, s * 59),
            (239, 11, 14, -27, s * 67),
            (279, 12, 3, -34, s * 70),
            (310, 13, -1, -45, s * 69),
            (335, 15, -7, -49, s * 70),
            (356, 6, -22, -36, s * 67),
            (369, 0.2, -28, -29, s * 65),
        ],
        n=56,
        power=0.62,
        textile=True,
        deform=tucked,
    )

    def cuff(p, theta, rows):
        p[..., 1] += 2 * np.sin(theta) + 1.05 * np.cos(theta * 2)
        return p

    scene.loft(
        "cuff",
        "dark_red",
        [(246, 11, 22, -2, s * 67), (266, 12.7, 24, -3, s * 68), (281, 12, 24, -4, s * 68)],
        n=36,
        deform=cuff,
    )
    scene.loft(
        "cuff lining",
        "fold",
        [
            (281, 12.6, 24.1, -4, s * 68),
            (281.25, 11, 23, -3, s * 68),
            (279, 10.8, 22.7, -2.8, s * 68),
            (273, 10.8, 22.6, -2.7, s * 68),
        ],
        n=36,
        deform=cuff,
    )
    scene.loft(
        "wrist piping",
        "red",
        [
            (278, 12.3, 24.4, -5, s * 68),
            (280, 12.8, 24.5, -5, s * 68),
            (281, 12.6, 24.12, -4, s * 68),
        ],
        n=36,
        deform=cuff,
    )


def dress(scene, *, grip=False):
    robe(scene)
    belt(scene)
    coat(scene)
    from .extremities import geta, hand

    for s in (-1, 1):
        sleeve(scene, s)
        if not (grip and s == -1):
            hand(scene, s)
        geta(scene, s)
