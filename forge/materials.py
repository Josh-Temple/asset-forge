"""sRGB illustrator's palette. Materials and line groups are shared by all cameras."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Material:
    base: tuple
    shade: tuple
    kind: int = 0
    group: int = 1
    line: float = 1.0
    casts: bool = True
    pattern: str = "plain"
    repeat: float = 1.0
    dye: tuple = (0, 0, 0)
    texture: str | None = None
    alpha: float = 1.0

    @property
    def textile(self):
        return self.kind in (WAVE, JACQUARD, OBI)

    @property
    def tile(self):
        return (
            4 * self.repeat,
            4 * self.repeat * (np.sqrt(0.75) if self.pattern == "asanoha" else 1.0),
        )


(
    PLAIN,
    SKIN,
    FACE,
    HAIR,
    GOLD,
    WAVE,
    JACQUARD,
    OBI,
    STROKE,
    SILK,
    WOOD,
    LINING,
    WASH,
    EMISSIVE,
    WATER,
) = range(15)
KIND_NAMES = {
    "plain": PLAIN,
    "skin": SKIN,
    "face": FACE,
    "hair": HAIR,
    "gold": GOLD,
    "wave": WAVE,
    "jacquard": JACQUARD,
    "obi": OBI,
    "stroke": STROKE,
    "silk": SILK,
    "wood": WOOD,
    "lining": LINING,
    "wash": WASH,
    "emissive": EMISSIVE,
    "water": WATER,
}
MOTIFS = ("plain", "seigaiha", "asanoha")
M = Material
PALETTE = {
    "skin": M((253, 194, 150), (156, 93, 62), SKIN, 1),
    "face": M((255, 197, 154), (211, 127, 88), FACE, 1),
    "nail": M((254, 205, 160), (196, 132, 95), SKIN, 1, 0.0, False),
    "blush": M((242, 147, 106), (194, 99, 68), SKIN, 1, 0.1, False),
    "ink": M((34, 19, 14), (23, 13, 9), STROKE, 2, 0.0, False),
    "umber": M((105, 53, 31), (74, 32, 22), STROKE, 2, 0.0, False),
    "ochre": M((176, 88, 51), (138, 65, 38), STROKE, 2, 0.0, False),
    "white": M((255, 226, 194), (247, 175, 129), PLAIN, 1, 0.0, False),
    "glint": M((255, 240, 196), (255, 219, 161), PLAIN, 1, 0.0, False),
    "iris": M((79, 38, 20), (41, 17, 10), PLAIN, 1, 0.0, False),
    "lip": M((193, 60, 34), (135, 40, 24), PLAIN, 1, 0.0, False),
    "lip_dark": M((142, 40, 23), (98, 26, 17), PLAIN, 1, 0.0, False),
    "hair": M((36, 24, 19), (20, 16, 14), HAIR, 3, 0.84),
    "wisp": M((32, 20, 17), (20, 14, 12), HAIR, 3, 0.32, False),
    "wing": M((38, 25, 22), (20, 15, 13), HAIR, 14, 0.65),
    "mage": M((33, 22, 18), (18, 14, 13), HAIR, 15, 0.8),
    "lower": M((35, 23, 19), (17, 15, 13), HAIR, 16, 0.7),
    "raven": M((27, 19, 17), (20, 15, 14), HAIR, 3, 0.75),
    "strand": M((86, 52, 34), (47, 30, 22), STROKE, 3, 0.0, False),
    "shine": M((205, 131, 78), (109, 59, 38), PLAIN, 3, 0.0, False),
    "gold": M((233, 146, 59), (104, 43, 17), GOLD, 4, 0.84),
    "gilt": M((228, 140, 59), (155, 72, 28), GOLD, 4, 0.77),
    "tooth": M((186, 102, 41), (125, 59, 29), PLAIN, 4, 0.18),
    "brass": M((196, 110, 45), (108, 51, 22), GOLD, 4, 0.7),
    "red": M((166, 50, 31), (82, 23, 16), SILK, 5, 0.85),
    "scarlet": M((203, 63, 35), (126, 31, 19), SILK, 5, 0.75),
    "dark_red": M((101, 32, 21), (50, 17, 11), LINING, 5),
    "kimono": M(
        (250, 195, 151),
        (170, 108, 76),
        WAVE,
        6,
        0.8,
        pattern="seigaiha",
        repeat=22.5,
        dye=(156, 92, 57),
    ),
    "collar": M((255, 219, 183), (203, 147, 105), PLAIN, 7, 0.8),
    "haori": M(
        (47, 34, 28),
        (29, 21, 18),
        JACQUARD,
        8,
        0.92,
        pattern="seigaiha",
        repeat=34,
        dye=(85, 57, 40),
    ),
    "lapel": M(
        (49, 35, 30),
        (35, 24, 21),
        JACQUARD,
        9,
        0.96,
        pattern="seigaiha",
        repeat=34,
        dye=(85, 57, 40),
    ),
    "obi": M((56, 39, 31), (33, 23, 20), OBI, 10, pattern="seigaiha", repeat=23, dye=(135, 93, 61)),
    "fold": M((28, 20, 17), (21, 16, 14), LINING, 8, 0.5),
    "black": M((26, 20, 17), (17, 13, 12), LINING, 11, 0.8),
    "geta": M((58, 37, 28), (30, 21, 18), WOOD, 12),
    "rim": M((207, 136, 87), (127, 67, 37), PLAIN, 12, 0.2),
    "sun": M((181, 52, 30), (133, 33, 24), WASH, 19, 0, False),
    "lacquer": M((46, 32, 27), (25, 18, 17), WASH, 20, 0, False),
    "dust": M((220, 156, 82), (185, 109, 47), WASH, 21, 0, False),
    "sumi": M((33, 22, 18), (25, 18, 14), WASH, 22, 0, False),
    "vermilion": M((179, 54, 35), (88, 27, 21), PLAIN, 17, 0.76),
    "bamboo": M((104, 52, 27), (49, 25, 17), WOOD, 13),
}


def table(palette):
    return np.array(
        [
            (
                *m.base,
                *m.shade,
                m.kind,
                m.group,
                m.line,
                m.casts,
                MOTIFS.index(m.pattern),
                m.repeat,
                *m.dye,
                m.alpha,
            )
            for m in palette.values()
        ],
        dtype=np.float32,
    )
