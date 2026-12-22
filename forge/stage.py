"""Set pieces in world coordinates for a print-inspired studio."""

import numpy as np

from .geometry import TAU, rotate, xyz


def contact(scene, x=0, z=0, width=89, depth=47):
    # Thin irregular pools of sumi on the floor. A fixed mesh under the sandals
    # retains its perspective and occlusion when the observer orbits.
    for i in range(3):

        def brush(p, u, v, i=i):
            p[..., 0] *= 1 + 0.089 * np.cos(7 * u + i) + 0.047 * np.cos(17 * u - i)
            p[..., 2] *= 1 + 0.21 * np.cos(9 * u - i)
            return p

        scene.ellipsoid(
            "sumi on floor",
            "sumi",
            (x, 536.37 + i * 0.34, z + depth * 0.18 * (i - 1)),
            (width * (1 - 0.11 * i), 0.86 - i * 0.16, depth * (0.84 - 0.14 * i)),
            n=87,
            m=6,
            deform=brush,
            rotation=rotate("y", i * 4 - 3),
        )


def studio(scene, umbrella=False):
    contact(scene)
    if umbrella:
        f = next(p for p in scene.parts if p.name == "finial")
        x, _, z = f.vertices[:, :3].mean(axis=0)
        contact(scene, x, z, 23, 13)


def backdrop(scene):
    """Lacquer panel, disk, fine bands of gilded mist, all behind the sitter."""
    start = len(scene.parts)
    t = TAU * np.arange(200) / 200
    rho = np.array([0.001, 0.91, 0.988, 1, 1, 0.997, 0.002])[:, None]
    z = np.array([0, 0, 0, -0.6, -3, -4, -4])[:, None]
    scene.grid(
        "setting sun",
        "sun",
        xyz(17 + 120 * rho * np.cos(t), 91 + 120 * rho * np.sin(t), -184 + z),
        wrap=True,
    )
    # A curved edge on a standing screen.
    for target, mat, delta in [(-214, "lacquer", 0), (-209, "dust", 2.4)]:
        y = np.linspace(-100, 666, 90)[:, None]
        edge = -337 + 209 * np.sqrt(np.maximum(0.001, 1 - ((y - 177) / 500) ** 2))
        x = edge + np.linspace(-300, 0, 3) if not delta else edge + np.linspace(1, delta, 3)
        scene.grid("curved panel", mat, xyz(x, y, target))
    for x, y, width in [
        (155, 113, 43),
        (175, 123, 86),
        (195, 133, 37),
        (-172, 278, 63),
        (-186, 288, 58),
        (-153, 298, 43),
    ]:
        scene.ellipsoid(
            "kasumi", "dust", (x, y, -158), (width, 1.9, 1.4), power=0.27, latitude=0.38, n=24, m=10
        )
    # The set is freestanding; none of it tracks the camera.
    scene.transform(start, rotate("y", 19))
