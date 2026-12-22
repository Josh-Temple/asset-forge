"""Assemble a single mesh collection for every view."""

import numpy as np

from .face import sculpt
from .geometry import Scene, rotate, smooth, unit
from .hair import coiffure


def woman(nod=0, turn=0, *, head=1.0, pins=True, grip=False, twist=0.0, blink=0.0, gaze=(0.0, 0.0)):
    scene = Scene()
    sculpt(scene, blink, gaze)
    lift = smooth(nod / 20)
    coiffure(scene, lift)
    if not pins:
        scene.parts = [
            p
            for p in scene.parts
            if p.name not in {"kanzashi", "lacquered pin", "chased brass", "tama"}
        ]
    if head != 1:
        scene.transform(0, np.eye(3), scale=head, offset=(0, 211 * (1 - head), 0))
    scene.transform(
        0, rotate("y", turn) @ rotate("x", nod), pivot=(0, 211, 0), scale=1 / 3, offset=(0, 0, -6)
    )
    sections = np.array(
        [
            [61, 11, 11, -22],
            [73, 13, 15, -21],
            [81, 12.8, 18, -20],
            [86, 12.5, 11, -21],
            [91, 12.3, 5.9, -23],
            [96, 13.3, 3, -25],
            [100, 14.4, 4, -24],
            [107, 18, 19, -22],
            [114, 21, 27, -23],
            [120, 25, 32, -25],
            [130, 31, 29, -26],
        ],
        float,
    )
    sections[:6, 2] += lift * np.array([0, -2, -9.2, -4.4, -1, 1])
    lean = 4 * np.sin(np.radians(turn)) * smooth((105 - sections[:, 0]) / 35)
    neck = scene.loft("neck", "skin", np.column_stack([sections, lean]))
    # Trace arcs of the actual neck, so the contour stays on the skin.
    rings = neck.vertices.reshape(-1, 48, 9)
    for side in (-1, 1):
        row = np.arange(8, 26)
        arc = np.linspace(7.7, 5.9, len(row)) * side
        i = np.floor(arc).astype(int)
        rail = rings[row, i, :3] + (rings[row, i + 1, :3] - rings[row, i, :3]) * (arc - i)[:, None]
        rail[:, 2] += 0.06
        radii = 0.154 * np.sin(np.linspace(0, np.pi, len(row)))
        scene.tube("neck tendon", "ochre", np.column_stack([rail, radii]))
    for side in (-1, 1):
        scene.path(
            "collarbone",
            "ochre",
            [
                (side * 10, 105, 14, 0.07),
                (side * 7, 109, 21, 0.27),
                (side * 4, 112 + 0.7 * side, 24.3, 0.13),
                (side * 1, 114, 26, 0.02),
            ],
        )
    from .costume import dress

    dress(scene, grip=grip)
    # Upright neck transitioning into a slight forward stance at the feet.
    for part in scene.parts:
        v = part.vertices
        y = v[:, 1]
        v[:, 2] += 3 * smooth((y - 390) / 95) - 6 * smooth((157 - y) / 72)
        for a, b, amount in [(390, 95, 3), (85, 72, 6)]:
            u = (y - a) / b
            dy = (6 * amount / b) * u * (1 - u) * ((u > 0) & (u < 1))
            v[:, 4] -= dy * v[:, 5]
            part.tangent[:, 2] += dy * part.tangent[:, 1]
        v[:, 3:6] = unit(v[:, 3:6])
        part.tangent[:] = unit(part.tangent)
    if twist:
        from .pose import twist_spine

        twist_spine(scene, twist)
    if grip:
        from .props import hold_wagasa

        start = len(scene.parts)
        hold_wagasa(scene)
        if twist:
            scene.transform(start, rotate("y", twist))
    return scene
