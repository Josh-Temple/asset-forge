"""Procedural 3D asset library registered into the declarative Scene DSL."""

from .arch import arch_building, lantern, shoji_wall, tiled_roof, wooden_bridge
from .humanoid import standard_humanoid_skeleton, stylized_humanoid
from .nature import rock_cluster, stylized_tree


def register_library(register_fn):
    """Register all built-in procedural library generators with the DSL registry."""
    generators = {
        "tiled_roof": tiled_roof,
        "shoji_wall": shoji_wall,
        "lantern": lantern,
        "wooden_bridge": wooden_bridge,
        "arch_building": arch_building,
        "stylized_humanoid": stylized_humanoid,
        "stylized_tree": stylized_tree,
        "rock_cluster": rock_cluster,
    }
    for name, fn in generators.items():
        register_fn(name, fn)


__all__ = [
    "arch_building",
    "lantern",
    "register_library",
    "rock_cluster",
    "shoji_wall",
    "standard_humanoid_skeleton",
    "stylized_humanoid",
    "stylized_tree",
    "tiled_roof",
    "wooden_bridge",
]
