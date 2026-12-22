"""Validated, serializable inputs for headless jobs. No evaluation of user code."""

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .anim import parse_animation_spec
from .dsl import GENERATORS, _register_builtins, build_scene, validate_scene_spec
from .geometry import unit
from .materials import KIND_NAMES, MOTIFS, PALETTE, Material
from .post import post_settings
from .render import Camera, Renderer


def only(obj, keys, path):
    if not isinstance(obj, dict):
        raise ValueError(f"{path} must be an object")
    unknown = set(obj) - set(keys)
    if unknown:
        raise ValueError(f"Unknown {path} fields: {', '.join(sorted(unknown))}")


def number(x, low, high, name):
    if type(x) not in (int, float) or not low <= x <= high or not math.isfinite(x):
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return x


def vector(x, length, low, high, name):
    if not isinstance(x, (list, tuple)) or len(x) != length:
        raise ValueError(f"{name} requires {length} numbers")
    return tuple(number(v, low, high, name) for v in x)


def merge(left, right):
    """Recursively override objects, replacing arrays as whole values."""
    result = dict(left)
    for k, v in right.items():
        if isinstance(v, dict) and isinstance(left.get(k), dict):
            result[k] = merge(left[k], v)
        else:
            result[k] = v
    return result


def read_json(path):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate JSON key: {key}")
            obj[key] = value
        return obj

    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def colors(overrides):
    if not isinstance(overrides, dict):
        raise ValueError("palette must be an object")
    mats = PALETTE.copy()
    for key, values in overrides.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Material name must be a non-empty string")
        is_new = key not in mats
        if is_new:
            mat = Material((200, 200, 200), (120, 120, 120))
            allowed = ["base", "shade", "line", "kind", "group", "casts", "pattern", "repeat", "dye", "texture", "alpha"]
        else:
            mat = mats[key]
            allowed = ["base", "shade", "line", "texture", "kind", "casts", "alpha"]
            if mat.textile:
                allowed += ["pattern", "repeat", "dye"]
        only(values, allowed, f"material {key}")
        changes = values.copy()
        for k in ("base", "shade", "dye"):
            if k in changes:
                changes[k] = vector(changes[k], 3, 0, 255, k)
        if "kind" in changes:
            kval = changes["kind"]
            if not isinstance(kval, str) or kval not in KIND_NAMES:
                raise ValueError(f"Unknown material kind {kval!r} in material {key}")
            changes["kind"] = KIND_NAMES[kval]
        if "group" in changes:
            if type(changes["group"]) is not int or not 0 <= changes["group"] <= 1000:
                raise ValueError(f"material {key} group must be an int in [0, 1000]")
        if "casts" in changes:
            if type(changes["casts"]) is not bool:
                raise ValueError(f"material {key} casts must be a boolean")
        if "texture" in changes and changes["texture"] is not None:
            if not isinstance(changes["texture"], str) or not changes["texture"]:
                raise ValueError(f"material {key} texture must be a non-empty path string")
        if "pattern" in changes and changes["pattern"] not in MOTIFS:
            raise ValueError("pattern must be " + ", ".join(MOTIFS))
        if "repeat" in changes:
            number(changes["repeat"], 3, 250, "repeat")
        if "line" in changes:
            number(changes["line"], 0, 1.2, "line")
        if "alpha" in changes:
            changes["alpha"] = float(number(changes["alpha"], 0.0, 1.0, "alpha"))
        mats[key] = replace(mat, **changes)
    return mats



def lights_settings(raw):
    if raw is None:
        return ()
    if not isinstance(raw, list) or len(raw) > 32:
        raise ValueError("lights must be a list of at most 32 light objects")
    out = []
    for i, lt in enumerate(raw):
        lpath = f"lights[{i}]"
        only(lt, ("type", "pos", "color", "intensity", "radius", "dir", "inner_angle", "outer_angle"), lpath)
        ltype = lt.get("type", "point")
        if ltype not in ("point", "spot"):
            raise ValueError(f"{lpath}.type must be 'point' or 'spot'")
        entry = {
            "type": ltype,
            "pos": vector(lt.get("pos"), 3, -100_000, 100_000, f"{lpath}.pos"),
            "color": vector(lt.get("color", (255, 210, 140)), 3, 0, 255, f"{lpath}.color"),
            "intensity": float(number(lt.get("intensity", 1.0), 0.0, 10.0, f"{lpath}.intensity")),
            "radius": float(number(lt.get("radius", 160.0), 1.0, 100_000, f"{lpath}.radius")),
        }
        if ltype == "spot":
            entry["dir"] = vector(lt.get("dir", (0, 1, 0)), 3, -100, 100, f"{lpath}.dir")
            entry["inner_angle"] = float(number(lt.get("inner_angle", 20.0), 0.5, 89.0, f"{lpath}.inner_angle"))
            entry["outer_angle"] = float(number(lt.get("outer_angle", 40.0), 1.0, 89.5, f"{lpath}.outer_angle"))
        out.append(entry)
    return tuple(out)


def fog_settings(raw):
    if raw is None:
        return None
    only(raw, ("color", "start", "end"), "fog")
    color = vector(raw.get("color", (228, 198, 165)), 3, 0, 255, "fog.color")
    start = number(raw.get("start", 200.0), 0, 100_000, "fog.start")
    end = number(raw.get("end", 1000.0), 0, 100_000, "fog.end")
    if end < start:
        raise ValueError("fog.end must be >= fog.start")
    return {"color": color, "start": float(start), "end": float(end)}


def camera_settings(d):
    only(d, Camera.__dataclass_fields__, "camera")
    result = d.copy()
    for k in ("width", "height"):
        if k in d:
            if type(d[k]) is not int:
                raise ValueError(f"{k} must be an integer")
            number(d[k], 1, 16384, k)
    for k in ("yaw", "pitch", "roll"):
        if k in d:
            number(d[k], -3600, 3600, k)
    if "scale" in d:
        number(d["scale"], 0.01, 200, "scale")
    if "fov" in d:
        number(d["fov"], 0, 150, "fov")
    if "distance" in d:
        number(d["distance"], 0, 100000, "distance")
    if "near" in d:
        number(d["near"], 0.01, 10000, "near")
    for k, n in [("center", 3), ("shift", 2)]:
        if k in d:
            result[k] = vector(d[k], n, -100000, 100000, k)
    return result


@dataclass(frozen=True)
class Recipe:
    subject: str = "woman"
    stage: str = "paper"
    nod: float = 0
    turn: float = 0
    twist: float = 0
    gaze: tuple = (0.0, 0.0)
    blink: float = 0
    width: float = 1.0
    stature: float = 1.0
    head: float = 1.0
    pins: bool = True
    light: tuple = (-0.09, -0.46, 0.91)
    ink: float = 1.0
    palette: dict = field(default_factory=PALETTE.copy)
    camera: dict = field(default_factory=dict)
    scene_spec: object = None
    base_dir: Path | None = None
    generator_params: dict = field(default_factory=dict)
    fog: dict | None = None
    animation: dict | None = None
    lights: tuple = ()
    post: dict | None = None

    @classmethod
    def parse(cls, raw, *, base_dir=None):
        _register_builtins()
        only(
            raw,
            [
                "version",
                "subject",
                "stage",
                "pose",
                "shape",
                "light",
                "ink",
                "palette",
                "camera",
                "scene",
                "params",
                "fog",
                "animation",
                "lights",
                "post",
            ],
            "recipe",
        )
        version = raw.get("version", 1)
        if type(version) is not int or version != 1:
            raise ValueError("Expected recipe version 1")
        scene_spec = raw.get("scene")
        default_subject = "scene" if scene_spec is not None else "woman"
        subject = raw.get("subject", default_subject)
        valid_subjects = {"woman", "wagasa", "hero", "scene"} | set(GENERATORS)
        if subject not in valid_subjects:
            raise ValueError("Unknown subject")
        if subject == "scene" and scene_spec is None:
            raise ValueError("subject 'scene' requires a 'scene' field")
        if scene_spec is not None and subject != "scene":
            raise ValueError("'scene' field requires subject 'scene'")
        stage = raw.get("stage", "paper")
        if stage not in ("paper", "floor", "sun"):
            raise ValueError("Expected stage paper, floor or sun")
        pose = raw.get("pose", {})
        only(pose, ["turn", "nod", "twist", "gaze", "blink"], "pose")
        shape = raw.get("shape", {})
        only(shape, ["width", "stature", "head", "pins"], "shape")
        pins = shape.get("pins", True)
        if type(pins) is not bool:
            raise ValueError("shape.pins must be a boolean")
        light = vector(raw.get("light", cls.light), 3, -10, 10, "light")
        if math.hypot(light[0], light[2]) < 0.001:
            raise ValueError("light cannot be vertical or zero")
        palette = colors(raw.get("palette", {}))
        gen_params = raw.get("params", {})
        if not isinstance(gen_params, dict):
            raise ValueError("params must be an object")
        resolved_dir = Path(base_dir) if base_dir is not None else None
        if scene_spec is not None:
            validate_scene_spec(scene_spec, palette=palette, base_dir=resolved_dir)
        anim_raw = raw.get("animation")
        if anim_raw is not None:
            parse_animation_spec(anim_raw)
        return cls(
            subject=subject,
            stage=stage,
            turn=number(pose.get("turn", 0), -85, 85, "turn"),
            twist=number(pose.get("twist", 0), -40, 40, "twist"),
            gaze=vector(pose.get("gaze", (0.0, 0.0)), 2, -1, 1, "gaze"),
            blink=number(pose.get("blink", 0.0), 0, 1, "blink"),
            nod=number(pose.get("nod", 0), -12, 32, "nod"),
            width=number(shape.get("width", 1), 0.85, 1.2, "width"),
            stature=number(shape.get("stature", 1), 0.88, 1.15, "stature"),
            head=number(shape.get("head", 1), 0.92, 1.1, "head"),
            pins=pins,
            light=light,
            ink=number(raw.get("ink", 1), 0, 3, "ink"),
            palette=palette,
            camera=camera_settings(raw.get("camera", {})),
            scene_spec=scene_spec,
            base_dir=resolved_dir,
            generator_params=gen_params,
            fog=fog_settings(raw.get("fog")),
            animation=anim_raw,
            lights=lights_settings(raw.get("lights")),
            post=post_settings(raw.get("post")),
        )

    def scene(self):
        if self.subject == "scene":
            scene = build_scene(self.scene_spec, palette=self.palette, base_dir=self.base_dir)
            if self.stage != "paper":
                from .stage import backdrop, studio

                studio(scene, False)
                if self.stage == "sun":
                    backdrop(scene)
            return scene

        if self.subject == "wagasa":
            from .props import standalone

            return standalone()

        if self.subject not in ("woman", "hero"):
            _register_builtins()
            return GENERATORS[self.subject](self.generator_params)

        from .model import woman

        scene = woman(
            self.nod,
            self.turn,
            head=self.head,
            pins=self.pins,
            grip=self.subject == "hero",
            twist=self.twist,
            blink=self.blink,
            gaze=self.gaze,
        )
        if self.width != 1 or self.stature != 1:
            deform(scene, (self.width, self.stature, self.width))
        if self.stage != "paper":
            from .stage import backdrop, studio

            studio(scene, self.subject == "hero")
            if self.stage == "sun":
                backdrop(scene)
        return scene

    def renderer(self):
        if self.subject in ("woman", "hero", "wagasa"):
            return Renderer(
                self.scene(),
                ink=self.ink,
                light=self.light,
                palette=self.palette,
                fog=self.fog,
                base_dir=self.base_dir,
                lights=self.lights,
                post=self.post,
            )
        return Renderer(
            self.scene(),
            ink=self.ink,
            light=self.light,
            palette=self.palette,
            shadow_center="auto",
            shadow_extent="auto",
            fog=self.fog,
            base_dir=self.base_dir,
            lights=self.lights,
            post=self.post,
        )

    def view(self, **overrides):
        settings = {**self.camera, **{k: v for k, v in overrides.items() if v is not None}}
        w, h = settings.pop("width", 800), settings.pop("height", 1200)
        if self.subject == "wagasa":
            center, default = (0, 399, 0), min(w / 150, h / 319)
        elif self.subject in ("woman", "hero"):
            center = (0, 536 - 264 * self.stature, 0)
            default = min(w / (313 * self.width), h / (591 * self.stature))
        else:
            if "center" not in settings or "scale" not in settings:
                lo, hi = self.scene().bounds()
                span = np.maximum(hi - lo, 1.0)
                center = tuple(float(x) for x in (lo + hi) * 0.5)
                default = min(w / (float(span[0]) * 1.25), h / (float(span[1]) * 1.25))
            else:
                center, default = settings["center"], settings["scale"]
        settings.setdefault("center", center)
        settings.setdefault("scale", default)
        return Camera(w, h, **settings)


def deform(scene, scale, origin=(0, 536, 0)):
    scale = np.asarray(scale, float)
    for part in scene.parts:
        v = part.vertices
        v[:, :3] = (v[:, :3] - origin) * scale + origin
        v[:, 3:6] = unit(v[:, 3:6] / scale)
        part.tangent[:] = unit(part.tangent * scale)
