"""Differentiable posing functions. Coordinates and directions stay in 3D."""

import numpy as np

from .geometry import smooth, unit


def twist_spine(scene, degrees, top=314.0, bottom=493.0):
    """Turn the upper body while the soles of the feet remain planted."""
    for part in scene.parts:
        v, t = part.vertices, part.tangent
        u = np.clip((bottom - v[:, 1]) / (bottom - top), 0.0, 1.0)
        angle = np.radians(degrees) * smooth(u)
        derivative = -np.radians(degrees) * 6 * u * (1 - u) / (bottom - top)
        c, s = np.cos(angle), np.sin(angle)
        for a in (v, v[:, 3:6], t):
            x, z = a[:, 0].copy(), a[:, 2].copy()
            a[:, 0] = x * c + z * s
            a[:, 2] = z * c - x * s
        dx, dz = v[:, 2] * derivative, -v[:, 0] * derivative
        v[:, 4] -= dx * v[:, 3] + dz * v[:, 5]
        t[:, 0] += dx * t[:, 1]
        t[:, 2] += dz * t[:, 1]
        v[:, 3:6] = unit(v[:, 3:6])
        part.tangent[:] = unit(t)
