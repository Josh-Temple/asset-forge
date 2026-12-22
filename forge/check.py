"""Round-trip checks for asset-forge's own static OBJ / glTF output profile."""

import hashlib
import json
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image


def require(test, message):
    if not test:
        raise ValueError(message)


def local(folder, uri):
    require(isinstance(uri, str), "Expected a URI string")
    name = unquote(uri)
    require(
        name and name == Path(name).name and name not in (".", ".."), "Expected a sibling resource"
    )
    path = folder / name
    require(not path.is_symlink(), "Expected a regular sibling file")
    return path


def index(items, i):
    require(type(i) is int and 0 <= i < len(items), "Invalid glTF index")
    return items[i]


def geometry(positions, faces):
    """Compare every position and triangle after glTF's per-mesh rebasing."""
    hasher = hashlib.sha256()
    hasher.update(np.ascontiguousarray(positions, dtype="<f4").tobytes())
    hasher.update(np.ascontiguousarray(faces, dtype="<u4").tobytes())
    return dict(
        vertices=len(positions),
        triangles=len(faces),
        bounds=[positions.min(axis=0).tolist(), positions.max(axis=0).tolist()],
        geometry_sha256=hasher.hexdigest(),
    )


def attributes(p, n, uv, f):
    require(
        p.ndim == 2
        and p.shape[1] == 3
        and len(p) > 0
        and n.shape == p.shape
        and uv.shape == (len(p), 2),
        "Invalid attribute dimensions",
    )
    require(all(np.isfinite(a).all() for a in (p, n, uv)), "Non-finite attributes")
    require(np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=2.0e-5), "Non-unit normal")
    require(
        f.ndim == 2 and f.shape[1] == 3 and f.size and f.min() >= 0 and f.max() < len(p),
        "Triangle index outside vertex array",
    )
    a, b, c = p[f].transpose((1, 0, 2))
    area = np.cross(b - a, c - a)
    require(np.all(np.linalg.norm(area, axis=1) > 0), "Zero-area triangle")
    require(np.all((area * n[f].sum(axis=1)).sum(axis=1) >= -1e-12), "Inconsistent winding")


def check_gltf(path):
    path = Path(path)
    model = json.loads(path.read_text())
    require(model["asset"]["version"] == "2.0", "Not glTF 2.0")
    (b,) = model["buffers"]
    data = local(path.parent, b["uri"]).read_bytes()
    require(len(data) == b["byteLength"], "Wrong buffer length")
    for entry in model.get("images", []):
        with Image.open(local(path.parent, entry["uri"])) as im:
            im.verify()
    for mat in model["materials"]:
        tex = mat["pbrMetallicRoughness"].get("baseColorTexture")
        if tex is not None:
            image = index(model["textures"], tex["index"])
            index(model["images"], image["source"])
            index(model["samplers"], image["sampler"])

    def read(i, kind, comp_type=None, require_target=True):
        acc = index(model["accessors"], i)
        view = index(model["bufferViews"], acc["bufferView"])
        offset = view.get("byteOffset", 0)
        indices = kind == "SCALAR"
        expected_comp = comp_type if comp_type is not None else (5125 if indices else 5126)
        target_ok = (not require_target) or (view.get("target") == (34963 if indices else 34962))
        require(
            acc["type"] == kind
            and acc["componentType"] == expected_comp
            and acc.get("byteOffset", 0) == 0
            and "byteStride" not in view
            and target_ok
            and "sparse" not in acc,
            "Unexpected Forge accessor format",
        )
        require(
            type(acc["count"]) is int and acc["count"] > 0 and type(offset) is int and offset >= 0,
            "Invalid accessor count or offset",
        )
        arity = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
        itemsize = {5126: 4, 5125: 4, 5123: 2}[acc["componentType"]]
        count = arity * acc["count"]
        size = count * itemsize
        require(
            offset % 4 == 0
            and view["buffer"] == 0
            and offset + size <= len(data)
            and view["byteLength"] == size,
            "Unaligned or truncated accessor",
        )
        dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[acc["componentType"]]
        items = np.frombuffer(data, dtype, count, offset).reshape(-1, arity)
        if "min" in acc:
            require(
                np.allclose(acc["min"], items.min(axis=0))
                and np.allclose(acc["max"], items.max(axis=0)),
                "Incorrect bounds",
            )
        return items

    positions = []
    faces = []
    base = 0
    nodes = index(model["scenes"], model["scene"])["nodes"]
    require(bool(nodes), "Empty scene")
    skins = model.get("skins", [])
    joint_set = {j for sk in skins for j in sk.get("joints", [])}
    for sk in skins:
        joints = sk.get("joints", [])
        require(bool(joints), "Empty skin")
        for j in joints:
            index(model["nodes"], j)
        ibm = read(sk["inverseBindMatrices"], "MAT4", comp_type=5126, require_target=False)
        require(len(ibm) == len(joints) and np.isfinite(ibm).all(), "Invalid inverseBindMatrices")
    for i in nodes:
        node = index(model["nodes"], i)
        if i in joint_set and "mesh" not in node:
            continue
        require(
            not (node.keys() & {"translation", "scale", "rotation", "matrix", "children"}),
            "Expected baked transforms",
        )
        mesh = index(model["meshes"], node["mesh"])
        for prim in mesh["primitives"]:
            require(prim.get("mode", 4) == 4, "Expected triangle primitive")
            index(model["materials"], prim["material"])
            att = {}
            for k, v in prim["attributes"].items():
                if k == "TEXCOORD_0":
                    att[k] = read(v, "VEC2")
                elif k == "JOINTS_0":
                    att[k] = read(v, "VEC4", comp_type=5123)
                elif k == "WEIGHTS_0":
                    att[k] = read(v, "VEC4", comp_type=5126)
                else:
                    att[k] = read(v, "VEC3")
            p = att["POSITION"]
            f = read(prim["indices"], "SCALAR").reshape(-1, 3)
            attributes(p, att["NORMAL"], att["TEXCOORD_0"], f)
            if "COLOR_0" in att:
                color = att["COLOR_0"]
                require(
                    color.shape == p.shape and color.min() >= 0 and color.max() <= 1,
                    "Invalid vertex color",
                )
            if "JOINTS_0" in att or "WEIGHTS_0" in att:
                require("JOINTS_0" in att and "WEIGHTS_0" in att and skins, "Incomplete skin attributes")
                j_arr, w_arr = att["JOINTS_0"], att["WEIGHTS_0"]
                require(
                    len(j_arr) == len(p)
                    and len(w_arr) == len(p)
                    and int(j_arr.max()) < len(skins[0]["joints"])
                    and np.isfinite(w_arr).all()
                    and w_arr.min() >= -1e-6,
                    "Invalid skin weights or joint indices",
                )
            for target_dict in prim.get("targets", []):
                require("POSITION" in target_dict, "Morph target missing POSITION")
                delta = read(target_dict["POSITION"], "VEC3")
                require(delta.shape == p.shape and np.isfinite(delta).all(), "Invalid morph target delta")
            positions.append(p)
            faces.append(f + base)
            base += len(p)

    # Validate glTF 2.0 animations if present.
    for anim in model.get("animations", []):
        samplers = anim.get("samplers", [])
        channels = anim.get("channels", [])
        require(bool(samplers) and bool(channels), "Animation must have samplers and channels")
        for ch in channels:
            s = index(samplers, ch["sampler"])
            tgt = ch["target"]
            node_idx = tgt["node"]
            node = index(model["nodes"], node_idx)
            cpath = tgt["path"]
            require(cpath in ("translation", "rotation", "scale", "weights"), "Unsupported animation path")
            interp = s.get("interpolation", "LINEAR")
            require(interp in ("STEP", "LINEAR", "CUBICSPLINE"), "Unsupported animation interpolation")
            times = read(s["input"], "SCALAR", comp_type=5126, require_target=False).ravel()
            require(
                np.isfinite(times).all()
                and times[0] >= -1e-6
                and (len(times) == 1 or np.all(np.diff(times) > 0)),
                "Invalid animation keyframe timestamps",
            )
            kind = {"translation": "VEC3", "scale": "VEC3", "rotation": "VEC4", "weights": "SCALAR"}[cpath]
            vals = read(s["output"], kind, comp_type=5126, require_target=False)
            require(np.isfinite(vals).all(), "Non-finite animation output values")
            if cpath == "weights":
                mesh = index(model["meshes"], node["mesh"])
                n_targets = len(mesh.get("weights", []))
                require(n_targets > 0 and len(vals) == len(times) * n_targets, "Morph weight count mismatch")
            else:
                require(len(vals) == len(times), "Animation output length mismatch")
                if cpath == "rotation":
                    norms = np.linalg.norm(vals, axis=1)
                    require(np.allclose(norms, 1.0, atol=1e-4), "Non-unit animation quaternion")

    return geometry(np.concatenate(positions), np.concatenate(faces))


def check_obj(path):
    path = Path(path)
    positions, normals, texcoords, faces = [], [], [], []
    materials = set()
    with path.open() as file:
        for line in file:
            if not line.strip() or line.startswith("#"):
                continue
            token, *args = line.split()
            if token == "mtllib":
                for rule in local(path.parent, args[0]).read_text().splitlines():
                    if rule.startswith("newmtl "):
                        materials.add(rule.split()[1])
                    elif rule.startswith("map_Kd "):
                        with Image.open(local(path.parent, rule.split()[1])) as im:
                            im.verify()
            elif token == "usemtl":
                require(args[0] in materials, "Unknown OBJ material")
            elif token in ("v", "vn", "vt"):
                {"v": positions, "vn": normals, "vt": texcoords}[token].append(
                    list(map(float, args))
                )
            elif token == "f":
                tri = []
                for entry in args:
                    v, t, n = entry.split("/")
                    require(v == t == n, "Expected shared OBJ indices")
                    tri.append(int(v) - 1)
                faces.append(tri)
    p = np.asarray(positions, dtype=np.float32)
    attributes(p, np.asarray(normals), np.asarray(texcoords), np.asarray(faces))
    return geometry(p, faces)


def verify(paths):
    from .movie import inspect_mp4

    result = {}
    for path in paths:
        ext = Path(path).suffix.lower()
        reader = {".obj": check_obj, ".gltf": check_gltf, ".mp4": inspect_mp4}.get(ext)
        require(reader is not None, "Expected .obj, .gltf or .mp4")
        require(ext[1:] not in result, "One input per format is supported")
        try:
            result[ext[1:]] = reader(path)
        except (TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
            raise ValueError(f"Malformed asset: {path}") from exc
    if "obj" in result and "gltf" in result:
        require(result["obj"] == result["gltf"], "OBJ and glTF geometry disagree")
    return result
