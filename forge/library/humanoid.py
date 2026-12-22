"""Parametric rigged stylized humanoid base figure with standard IK-ready limb parts."""

from ..geometry import Scene
from ..rig import Bone, Skeleton


def _check_params(params, allowed, name):
    unknown = set(params) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {name} params: {', '.join(sorted(unknown))}")


def standard_humanoid_skeleton(height=160.0):
    """Build a standard IK-ready Skeleton matching stylized_humanoid (feet at y=0, +Y down)."""
    s = float(height) / 160.0
    return Skeleton(
        [
            Bone("root", None, (0.0, -78.0 * s, 0.0)),
            Bone("spine", "root", (0.0, -104.0 * s, 0.0)),
            Bone("head", "spine", (0.0, -134.0 * s, 0.0)),
            Bone("arm_l", "spine", (-18.0 * s, -124.0 * s, 0.0)),
            Bone("forearm_l", "arm_l", (-34.0 * s, -102.0 * s, 0.0)),
            Bone("hand_l", "forearm_l", (-46.0 * s, -82.0 * s, 0.0)),
            Bone("arm_r", "spine", (18.0 * s, -124.0 * s, 0.0)),
            Bone("forearm_r", "arm_r", (34.0 * s, -102.0 * s, 0.0)),
            Bone("hand_r", "forearm_r", (46.0 * s, -82.0 * s, 0.0)),
            Bone("thigh_l", "root", (-10.0 * s, -74.0 * s, 0.0)),
            Bone("shin_l", "thigh_l", (-10.0 * s, -38.0 * s, 0.0)),
            Bone("foot_l", "shin_l", (-10.0 * s, -4.0 * s, 4.0 * s)),
            Bone("thigh_r", "root", (10.0 * s, -74.0 * s, 0.0)),
            Bone("shin_r", "thigh_r", (10.0 * s, -38.0 * s, 0.0)),
            Bone("foot_r", "shin_r", (10.0 * s, -4.0 * s, 4.0 * s)),
        ]
    )


def stylized_humanoid(params=None):
    """Generate a parametric stylized humanoid figure (feet at y=0, extending upward into -Y)."""
    params = params or {}
    _check_params(
        params,
        ("height", "body_material", "skin_material", "hair_material", "accent_material"),
        "stylized_humanoid",
    )
    height = float(params.get("height", 160.0))
    if not 20.0 <= height <= 1000.0:
        raise ValueError("stylized_humanoid height must be in [20, 1000]")
    s = height / 160.0
    body_mat = params.get("body_material", "haori")
    skin_mat = params.get("skin_material", "skin")
    hair_mat = params.get("hair_material", "hair")
    accent_mat = params.get("accent_material", "obi")

    sc = Scene()
    # Pelvis & torso
    sc.ellipsoid("root_pelvis", body_mat, (0.0, -78.0 * s, 0.0), (14.0 * s, 11.0 * s, 10.0 * s), n=16, m=12)
    sc.cylinder("spine_torso", body_mat, 14.5 * s, 44.0 * s, (0.0, -104.0 * s, 0.0), radius_top=16.5 * s, n=18)
    sc.cylinder("spine_obi", accent_mat, 15.8 * s, 12.0 * s, (0.0, -88.0 * s, 0.0), n=18)

    # Neck, head & stylized topknot/hair
    sc.cylinder("head_neck", skin_mat, 5.2 * s, 10.0 * s, (0.0, -130.0 * s, 0.0), n=12)
    sc.ellipsoid("head_skull", skin_mat, (0.0, -145.0 * s, 0.0), (11.5 * s, 13.5 * s, 11.5 * s), n=18, m=14)
    sc.ellipsoid("head_hair", hair_mat, (0.0, -149.0 * s, -1.5 * s), (12.2 * s, 12.0 * s, 12.2 * s), n=16, m=12)
    sc.ellipsoid("head_bun", hair_mat, (0.0, -161.0 * s, -4.0 * s), (5.5 * s, 5.0 * s, 5.5 * s), n=12, m=10)

    # Left & right arms (named with arm_l / forearm_l / hand_l prefixes for bind_parts)
    for side, sx in (("l", -1.0), ("r", 1.0)):
        sc.ellipsoid(
            f"arm_{side}_upper",
            body_mat,
            (sx * 25.0 * s, -114.0 * s, 0.0),
            (8.5 * s, 14.0 * s, 7.5 * s),
            n=14,
            m=10,
        )
        sc.ellipsoid(
            f"forearm_{side}_lower",
            body_mat,
            (sx * 39.0 * s, -93.0 * s, 0.0),
            (7.0 * s, 13.0 * s, 6.5 * s),
            n=14,
            m=10,
        )
        sc.ellipsoid(
            f"hand_{side}_palm",
            skin_mat,
            (sx * 46.0 * s, -81.0 * s, 1.0 * s),
            (4.5 * s, 5.0 * s, 3.8 * s),
            n=12,
            m=10,
        )

    # Legs & feet (feet bottoms sit at y = 0)
    for side, sx in (("l", -1.0), ("r", 1.0)):
        sc.cylinder(
            f"thigh_{side}_seg",
            body_mat,
            7.2 * s,
            38.0 * s,
            (sx * 10.0 * s, -56.0 * s, 0.0),
            radius_top=8.4 * s,
            n=14,
        )
        sc.cylinder(
            f"shin_{side}_seg",
            body_mat,
            5.8 * s,
            34.0 * s,
            (sx * 10.0 * s, -22.0 * s, 0.0),
            radius_top=6.8 * s,
            n=14,
        )
        sc.box(
            f"foot_{side}_base",
            hair_mat,
            (9.5 * s, 5.5 * s, 17.0 * s),
            (sx * 10.0 * s, -2.75 * s, 3.5 * s),
        )
    return sc
