"""Declarative scene graph DSL, modifiers, SDF/CAD nodes, rigging, and generator registry."""

import math
from pathlib import Path

from .geometry import Scene, euler
from .io import import_mesh
from .materials import PALETTE
from .ops import array, extrude, lathe, mirror, subdivide
from .render import ROOT
from .rig import Bone, Skeleton, bind_auto, bind_parts, skin_scene
from .lod import decimate_scene
from .sdf import build_sdf
from .uv import unwrap_scene

GENERATORS = {}


def register(name, fn=None):
    """Register a procedural generator fn(params: dict) -> Scene."""
    if fn is None:
        return lambda f: register(name, f)
    if not isinstance(name, str) or not name:
        raise ValueError("Generator name must be a non-empty string")
    GENERATORS[name] = fn
    return fn


def _register_builtins():
    if "woman" not in GENERATORS:

        @register("woman")
        def _gen_woman(params):
            from .model import woman

            allowed = {"nod", "turn", "head", "pins", "grip", "twist", "blink", "gaze"}
            unknown = set(params) - allowed
            if unknown:
                raise ValueError(f"Unknown woman generator params: {', '.join(sorted(unknown))}")
            kw = dict(params)
            if "gaze" in kw:
                kw["gaze"] = tuple(kw["gaze"])
            return woman(**kw)

    if "hero" not in GENERATORS:

        @register("hero")
        def _gen_hero(params):
            kw = dict(params)
            kw.setdefault("grip", True)
            return GENERATORS["woman"](kw)

    if "wagasa" not in GENERATORS:

        @register("wagasa")
        def _gen_wagasa(params):
            from .props import standalone

            if params:
                raise ValueError(f"Unknown wagasa generator params: {', '.join(sorted(params))}")
            return standalone()

    if "arch_building" not in GENERATORS:
        from .library import register_library

        register_library(register)


def _only(obj, keys, path):
    if not isinstance(obj, dict):
        raise ValueError(f"{path} must be an object")
    unknown = set(obj) - set(keys)
    if unknown:
        raise ValueError(f"Unknown {path} fields: {', '.join(sorted(unknown))}")


def _num(x, low, high, name):
    if type(x) not in (int, float) or not low <= x <= high or not math.isfinite(x):
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return float(x)


def _int(x, low, high, name):
    if type(x) is not int or not low <= x <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return x


def _bool(x, name):
    if type(x) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return x


def _vec(x, length, low, high, name):
    if not isinstance(x, (list, tuple)) or len(x) != length:
        raise ValueError(f"{name} requires {length} numbers")
    return tuple(_num(v, low, high, name) for v in x)


def _parse_transform(raw, path):
    if raw is None:
        return None, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)
    _only(raw, ("translate", "rotate", "scale", "pivot"), f"{path}.transform")
    translate = _vec(raw.get("translate", (0, 0, 0)), 3, -100_000, 100_000, f"{path}.translate")
    pivot = _vec(raw.get("pivot", (0, 0, 0)), 3, -100_000, 100_000, f"{path}.pivot")
    rot_deg = _vec(raw.get("rotate", (0, 0, 0)), 3, -3600, 3600, f"{path}.rotate")
    rot = euler(*rot_deg) if any(rot_deg) else None
    sc_raw = raw.get("scale", 1.0)
    if type(sc_raw) in (int, float):
        s = _num(sc_raw, -1000, 1000, f"{path}.scale")
        if abs(s) < 1e-6:
            raise ValueError(f"{path}.scale must be non-zero")
        scale = (s, s, s)
    else:
        scale = _vec(sc_raw, 3, -1000, 1000, f"{path}.scale")
        if any(abs(v) < 1e-6 for v in scale):
            raise ValueError(f"{path}.scale components must be non-zero")
    return rot, pivot, scale, translate


def _material(raw, palette, path, *, required=True):
    mat = raw.get("material")
    if mat is None:
        if required:
            raise ValueError(f"{path}.material is required")
        return None
    if not isinstance(mat, str) or mat not in palette:
        raise ValueError(f"Unknown material {mat!r} in {path}")
    return mat


def _rows(raw, min_cols, max_cols, path, *, min_rows=2):
    if not isinstance(raw, list) or len(raw) < min_rows:
        raise ValueError(f"{path} must be a list of at least {min_rows} rows")
    cols = None
    out = []
    for i, row in enumerate(raw):
        if not isinstance(row, list) or not min_cols <= len(row) <= max_cols:
            raise ValueError(f"{path}[{i}] must have {min_cols}..{max_cols} numbers")
        if cols is None:
            cols = len(row)
        elif len(row) != cols:
            raise ValueError(f"{path} rows must have equal length")
        out.append([_num(v, -100_000, 100_000, f"{path}[{i}]") for v in row])
    return out


def _resolve_import_path(rel_path, base_dir):
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError("import.path must be a non-empty string")
    p = Path(rel_path)
    if p.is_absolute():
        target = p
    else:
        candidates = ([Path(base_dir) / p] if base_dir is not None else []) + [ROOT / p, p]
        target = next((c for c in candidates if c.is_file()), candidates[0])
    if not target.is_file():
        raise ValueError(f"Imported mesh not found: {rel_path}")
    return target


def _apply_modifiers(sub, modifiers, path):
    if not modifiers:
        return
    if not isinstance(modifiers, list):
        raise ValueError(f"{path}.modifiers must be a list")
    for i, mod in enumerate(modifiers):
        mpath = f"{path}.modifiers[{i}]"
        if not isinstance(mod, dict) or "type" not in mod:
            raise ValueError(f"{mpath} must be an object with 'type'")
        mtype = mod["type"]
        if mtype == "subdivide":
            _only(mod, ("type", "levels", "crease_angle"), mpath)
            levels = _int(mod.get("levels", 1), 1, 3, f"{mpath}.levels")
            crease = mod.get("crease_angle")
            if crease is not None:
                crease = _num(crease, 0.0, 180.0, f"{mpath}.crease_angle")
            subdivide(sub, levels=levels, crease_angle=crease)
        elif mtype == "lod":
            _only(mod, ("type", "ratio", "target_triangles", "preserve_boundary", "preserve_uv_seams"), mpath)
            ratio = _num(mod.get("ratio", 0.5), 0.01, 1.0, f"{mpath}.ratio")
            target_tris = mod.get("target_triangles")
            if target_tris is not None:
                target_tris = _int(target_tris, 4, 1_000_000, f"{mpath}.target_triangles")
            preserve_b = _bool(mod.get("preserve_boundary", True), f"{mpath}.preserve_boundary")
            preserve_uv = _bool(mod.get("preserve_uv_seams", True), f"{mpath}.preserve_uv_seams")
            decimate_scene(
                sub,
                target_ratio=ratio,
                target_triangles=target_tris,
                preserve_boundary=preserve_b,
                preserve_uv_seams=preserve_uv,
            )
        elif mtype == "uv":
            _only(mod, ("type", "method", "angle_limit", "margin"), mpath)
            method = mod.get("method", "smart")
            if method not in ("smart", "box"):
                raise ValueError(f"{mpath}.method must be 'smart' or 'box'")
            angle_lim = _num(mod.get("angle_limit", 66.0), 1.0, 179.0, f"{mpath}.angle_limit")
            margin = _num(mod.get("margin", 0.02), 0.0, 0.25, f"{mpath}.margin")
            unwrap_scene(sub, method=method, angle_limit=angle_lim, margin=margin)
        elif mtype == "mirror":
            _only(mod, ("type", "axis", "pivot"), mpath)
            axis = mod.get("axis", "x")
            if axis not in ("x", "y", "z"):
                raise ValueError(f"{mpath}.axis must be x, y, or z")
            piv = _num(mod.get("pivot", 0.0), -100_000, 100_000, f"{mpath}.pivot")
            mirror(sub, axis=axis, pivot=piv)
        elif mtype == "array":
            _only(mod, ("type", "count", "offset", "rotate", "scale", "pivot"), mpath)
            count = _int(mod.get("count", 3), 1, 256, f"{mpath}.count")
            off = _vec(mod.get("offset", (0, 0, 0)), 3, -100_000, 100_000, f"{mpath}.offset")
            rot = _vec(mod.get("rotate", (0, 0, 0)), 3, -3600, 3600, f"{mpath}.rotate")
            sc_raw = mod.get("scale", (1, 1, 1))
            if type(sc_raw) in (int, float):
                s = _num(sc_raw, 0.01, 100, f"{mpath}.scale")
                sc = (s, s, s)
            else:
                sc = _vec(sc_raw, 3, 0.01, 100, f"{mpath}.scale")
            piv = _vec(mod.get("pivot", (0, 0, 0)), 3, -100_000, 100_000, f"{mpath}.pivot")
            array(sub, count=count, offset=off, rotate_step=rot, scale_step=sc, pivot=piv)
        else:
            raise ValueError(f"Unknown modifier type {mtype!r} in {mpath}")


def _build_node(node, *, palette, base_dir, path):
    _register_builtins()
    if not isinstance(node, dict):
        raise ValueError(f"{path} must be an object")
    if "visible" in node and not _bool(node["visible"], f"{path}.visible"):
        return Scene()
    kind = node.get("type")
    if not isinstance(kind, str):
        raise ValueError(f"{path}.type is required")
    name = node.get("name", kind)
    if not isinstance(name, str) or not name:
        raise ValueError(f"{path}.name must be a non-empty string")

    common = {"type", "name", "visible", "transform", "modifiers"}
    sub = Scene()

    if kind == "group":
        _only(node, common | {"children", "material"}, path)
        children = node.get("children", [])
        if not isinstance(children, list):
            raise ValueError(f"{path}.children must be a list")
        override_mat = _material(node, palette, path, required=False)
        for i, child in enumerate(children):
            child_scene = _build_node(child, palette=palette, base_dir=base_dir, path=f"{path}.children[{i}]")
            sub.merge(child_scene, material=override_mat)

    elif kind == "box":
        _only(node, common | {"material", "size", "center", "bevel", "n", "m", "paint"}, path)
        mat = _material(node, palette, path)
        size = _vec(node.get("size", (20, 20, 20)), 3, 0.001, 100_000, f"{path}.size")
        center = _vec(node.get("center", (0, 0, 0)), 3, -100_000, 100_000, f"{path}.center")
        bevel = _num(node.get("bevel", 0.0), 0.0, 1.0, f"{path}.bevel")
        n = _int(node.get("n", 24), 4, 256, f"{path}.n")
        m = _int(node.get("m", 14), 4, 256, f"{path}.m")
        paint = _num(node.get("paint", 1.0), 0.0, 2.0, f"{path}.paint")
        sub.box(name, mat, size, center, bevel=bevel, n=n, m=m, paint=paint)

    elif kind == "cylinder":
        _only(
            node,
            common | {"material", "radius", "radius_top", "height", "center", "n", "cap", "textile", "paint"},
            path,
        )
        mat = _material(node, palette, path)
        radius = _num(node.get("radius", 10.0), 0.001, 100_000, f"{path}.radius")
        r_top = node.get("radius_top")
        if r_top is not None:
            r_top = _num(r_top, 0.0, 100_000, f"{path}.radius_top")
        height = _num(node.get("height", 40.0), 0.001, 100_000, f"{path}.height")
        center = _vec(node.get("center", (0, 0, 0)), 3, -100_000, 100_000, f"{path}.center")
        n = _int(node.get("n", 24), 3, 256, f"{path}.n")
        cap = _bool(node.get("cap", True), f"{path}.cap")
        textile = _bool(node.get("textile", False), f"{path}.textile")
        paint = _num(node.get("paint", 1.0), 0.0, 2.0, f"{path}.paint")
        sub.cylinder(
            name, mat, radius, height, center, radius_top=r_top, n=n, cap=cap, textile=textile, paint=paint
        )

    elif kind == "ellipsoid":
        _only(node, common | {"material", "center", "radii", "n", "m", "power", "latitude", "paint"}, path)
        mat = _material(node, palette, path)
        center = _vec(node.get("center", (0, 0, 0)), 3, -100_000, 100_000, f"{path}.center")
        radii = _vec(node.get("radii", (10, 10, 10)), 3, 0.001, 100_000, f"{path}.radii")
        n = _int(node.get("n", 24), 4, 256, f"{path}.n")
        m = _int(node.get("m", 14), 4, 256, f"{path}.m")
        power = _num(node.get("power", 1.0), 0.05, 4.0, f"{path}.power")
        latitude = _num(node.get("latitude", 1.0), 0.05, 4.0, f"{path}.latitude")
        paint = _num(node.get("paint", 1.0), 0.0, 2.0, f"{path}.paint")
        sub.ellipsoid(name, mat, center, radii, n=n, m=m, power=power, latitude=latitude, paint=paint)

    elif kind == "loft":
        _only(node, common | {"material", "rows", "n", "sub", "power", "textile", "paint"}, path)
        mat = _material(node, palette, path)
        rows = _rows(node.get("rows"), 4, 5, f"{path}.rows")
        n = _int(node.get("n", 48), 3, 256, f"{path}.n")
        sub_div = _int(node.get("sub", 4), 1, 32, f"{path}.sub")
        power = _num(node.get("power", 1.0), 0.05, 4.0, f"{path}.power")
        textile = _bool(node.get("textile", False), f"{path}.textile")
        paint = _num(node.get("paint", 1.0), 0.0, 2.0, f"{path}.paint")
        sub.loft(name, mat, rows, n=n, sub=sub_div, power=power, textile=textile, paint=paint)

    elif kind == "path":
        _only(node, common | {"material", "controls", "n", "sub", "loop", "twist", "power", "paint"}, path)
        mat = _material(node, palette, path)
        controls = _rows(node.get("controls"), 4, 5, f"{path}.controls")
        n = _int(node.get("n", 8), 3, 128, f"{path}.n")
        sub_div = _int(node.get("sub", 4), 1, 32, f"{path}.sub")
        loop = _bool(node.get("loop", False), f"{path}.loop")
        twist = _num(node.get("twist", 0.0), -100.0, 100.0, f"{path}.twist")
        power = _num(node.get("power", 1.0), 0.05, 4.0, f"{path}.power")
        paint = _num(node.get("paint", 1.0), 0.0, 2.0, f"{path}.paint")
        sub.path(name, mat, controls, n=n, sub=sub_div, loop=loop, twist=twist, power=power, paint=paint)

    elif kind == "extrude":
        _only(
            node,
            common | {"material", "profile", "depth", "bevel", "bevel_steps", "axis", "center", "cap", "paint"},
            path,
        )
        mat = _material(node, palette, path)
        profile = _rows(node.get("profile"), 2, 2, f"{path}.profile", min_rows=3)
        depth = _num(node.get("depth", 10.0), 0.001, 100_000, f"{path}.depth")
        bevel = _num(node.get("bevel", 0.0), 0.0, 100_000, f"{path}.bevel")
        bevel_steps = _int(node.get("bevel_steps", 2), 1, 16, f"{path}.bevel_steps")
        axis = node.get("axis", "z")
        if axis not in ("x", "y", "z"):
            raise ValueError(f"{path}.axis must be x, y, or z")
        center = _vec(node.get("center", (0, 0, 0)), 3, -100_000, 100_000, f"{path}.center")
        cap = _bool(node.get("cap", True), f"{path}.cap")
        paint = _num(node.get("paint", 1.0), 0.0, 2.0, f"{path}.paint")
        extrude(
            sub,
            name,
            mat,
            profile,
            depth,
            bevel=bevel,
            bevel_steps=bevel_steps,
            axis=axis,
            center=center,
            cap=cap,
            paint=paint,
        )

    elif kind == "lathe":
        _only(
            node,
            common | {"material", "profile", "segments", "angle", "axis", "center", "sub", "textile", "paint"},
            path,
        )
        mat = _material(node, palette, path)
        profile = _rows(node.get("profile"), 2, 2, f"{path}.profile", min_rows=2)
        segments = _int(node.get("segments", 32), 3, 256, f"{path}.segments")
        angle = _num(node.get("angle", 360.0), 1.0, 360.0, f"{path}.angle")
        axis = node.get("axis", "y")
        if axis not in ("x", "y", "z"):
            raise ValueError(f"{path}.axis must be x, y, or z")
        center = _vec(node.get("center", (0, 0, 0)), 3, -100_000, 100_000, f"{path}.center")
        sub_div = _int(node.get("sub", 1), 1, 16, f"{path}.sub")
        textile = _bool(node.get("textile", False), f"{path}.textile")
        paint = _num(node.get("paint", 1.0), 0.0, 2.0, f"{path}.paint")
        lathe(
            sub,
            name,
            mat,
            profile,
            segments=segments,
            angle=angle,
            axis=axis,
            center=center,
            sub=sub_div,
            textile=textile,
            paint=paint,
        )

    elif kind == "sdf":
        _only(
            node,
            common | {"material", "tree", "resolution", "bounds", "smooth_iters", "method", "crease_angle", "paint"},
            path,
        )
        mat = _material(node, palette, path)
        tree = node.get("tree")
        if not isinstance(tree, dict):
            raise ValueError(f"{path}.tree must be an SDF object")
        resolution = _int(node.get("resolution", 36), 6, 128, f"{path}.resolution")
        smooth_iters = _int(node.get("smooth_iters", 1), 0, 10, f"{path}.smooth_iters")
        method = node.get("method", "surface_nets")
        if method not in ("surface_nets", "dual_contouring"):
            raise ValueError(f"{path}.method must be 'surface_nets' or 'dual_contouring'")
        crease_angle = _num(node.get("crease_angle", 45.0), 1.0, 179.0, f"{path}.crease_angle")
        bounds = node.get("bounds")
        if bounds is not None:
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError(f"{path}.bounds must be [[x0,y0,z0],[x1,y1,z1]]")
            bounds = (
                _vec(bounds[0], 3, -100_000, 100_000, f"{path}.bounds[0]"),
                _vec(bounds[1], 3, -100_000, 100_000, f"{path}.bounds[1]"),
            )
        paint = _num(node.get("paint", 1.0), 0.0, 2.0, f"{path}.paint")
        build_sdf(
            sub,
            name,
            mat,
            tree,
            resolution=resolution,
            bounds=bounds,
            smooth_iters=smooth_iters,
            method=method,
            crease_angle=crease_angle,
            paint=paint,
        )

    elif kind == "import":
        _only(node, common | {"path", "space", "material", "paint"}, path)
        target = _resolve_import_path(node.get("path"), base_dir)
        space = node.get("space", "gltf")
        if space not in ("gltf", "meters", "forge"):
            raise ValueError(f"{path}.space must be gltf, meters, or forge")
        mat = _material(node, palette, path, required=False)
        paint = _num(node.get("paint", 1.0), 0.0, 2.0, f"{path}.paint")
        import_mesh(
            sub,
            target,
            material=mat,
            name=node.get("name"),
            space=space,
            paint=paint,
            palette=palette,
        )

    elif kind == "generator":
        _only(node, common | {"use", "params", "material"}, path)
        use = node.get("use")
        if not isinstance(use, str) or use not in GENERATORS:
            raise ValueError(f"Unknown generator {use!r} in {path}")
        params = node.get("params", {})
        if not isinstance(params, dict):
            raise ValueError(f"{path}.params must be an object")
        override_mat = _material(node, palette, path, required=False)
        gen_scene = GENERATORS[use](params)
        sub.merge(gen_scene, material=override_mat, prefix=node.get("name"))

    else:
        raise ValueError(f"Unknown node type {kind!r} in {path}")

    _apply_modifiers(sub, node.get("modifiers"), path)

    rot, pivot, scale, translate = _parse_transform(node.get("transform"), path)
    if (
        sub.parts
        and (rot is not None or translate != (0.0, 0.0, 0.0) or scale != (1.0, 1.0, 1.0))
    ):
        sub.transform(0, rot, pivot=pivot, scale=scale, offset=translate)
    return sub


def _apply_rig(scene, rig_spec, *, apply_pose=True):
    _only(rig_spec, ("bones", "method", "falloff", "pose", "translations", "part_map"), "scene.rig")
    raw_bones = rig_spec.get("bones")
    if not isinstance(raw_bones, list) or not raw_bones:
        raise ValueError("scene.rig.bones must be a non-empty list")
    bones = []
    for i, b in enumerate(raw_bones):
        bpath = f"scene.rig.bones[{i}]"
        _only(b, ("name", "parent", "pos", "rot"), bpath)
        bname = b.get("name")
        if not isinstance(bname, str) or not bname:
            raise ValueError(f"{bpath}.name must be a non-empty string")
        parent = b.get("parent")
        if parent is not None and not isinstance(parent, str):
            raise ValueError(f"{bpath}.parent must be a string or null")
        pos = _vec(b.get("pos", (0, 0, 0)), 3, -100_000, 100_000, f"{bpath}.pos")
        rot = _vec(b.get("rot", (0, 0, 0)), 3, -3600, 3600, f"{bpath}.rot")
        bones.append(Bone(bname, parent, pos, rot))
    skeleton = Skeleton(bones)
    part_map = rig_spec.get("part_map")
    if part_map is not None:
        if not isinstance(part_map, dict):
            raise ValueError("scene.rig.part_map must be an object")
        binding = bind_parts(scene, skeleton, part_map)
    else:
        falloff = _num(rig_spec.get("falloff", 2.5), 0.5, 12.0, "scene.rig.falloff")
        binding = bind_auto(scene, skeleton, falloff=falloff)
    method = rig_spec.get("method", "dqs")
    pose = rig_spec.get("pose")
    translations = rig_spec.get("translations")
    if pose is not None:
        if not isinstance(pose, dict):
            raise ValueError("scene.rig.pose must be an object")
        pose = {k: _vec(v, 3, -3600, 3600, f"scene.rig.pose.{k}") for k, v in pose.items()}
    if translations is not None:
        if not isinstance(translations, dict):
            raise ValueError("scene.rig.translations must be an object")
        translations = {
            k: _vec(v, 3, -100_000, 100_000, f"scene.rig.translations.{k}")
            for k, v in translations.items()
        }
    if apply_pose and (pose or translations):
        scene = skin_scene(scene, skeleton, binding, rotations=pose, translations=translations, method=method)
    return scene, skeleton, binding


def build_scene_with_rig(spec, *, palette=PALETTE, base_dir=None, apply_pose=True):
    """Build (Scene, Skeleton | None, SkinBinding | None) from a declarative scene DSL."""
    rig_spec = None
    if isinstance(spec, list):
        nodes = spec
    elif isinstance(spec, dict):
        _only(spec, ("nodes", "rig"), "scene")
        nodes = spec.get("nodes")
        rig_spec = spec.get("rig")
    else:
        raise ValueError("scene must be a list of nodes or an object with 'nodes'")
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("scene.nodes must be a non-empty list")
    scene = Scene()
    for i, node in enumerate(nodes):
        sub = _build_node(node, palette=palette, base_dir=base_dir, path=f"scene.nodes[{i}]")
        scene.merge(sub)
    if not scene.parts:
        raise ValueError("scene produced no visible geometry")
    if rig_spec is not None:
        return _apply_rig(scene, rig_spec, apply_pose=apply_pose)
    return scene, None, None


def validate_scene_spec(spec, *, palette=PALETTE, base_dir=None):
    """Validate a declarative scene specification without requiring rendering."""
    scene, _, _ = build_scene_with_rig(spec, palette=palette, base_dir=base_dir)
    return scene


def build_scene(spec, *, palette=PALETTE, base_dir=None):
    """Build a Scene from a validated declarative scene DSL."""
    scene, _, _ = build_scene_with_rig(spec, palette=palette, base_dir=base_dir)
    return scene
