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

    def read(i, kind):
        acc = index(model["accessors"], i)
        view = index(model["bufferViews"], acc["bufferView"])
        offset = view.get("byteOffset", 0)
        indices = kind == "SCALAR"
        require(
            acc["type"] == kind
            and acc["componentType"] == (5125 if indices else 5126)
            and acc.get("byteOffset", 0) == 0
            and "byteStride" not in view
            and view["target"] == (34963 if indices else 34962)
            and "sparse" not in acc,
            "Unexpected Forge accessor format",
        )
        require(
            type(acc["count"]) is int and acc["count"] > 0 and type(offset) is int and offset >= 0,
            "Invalid accessor count or offset",
        )
        arity = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[acc["type"]]
        count = arity * acc["count"]
        size = count * 4
        require(
            offset % 4 == 0
            and view["buffer"] == 0
            and offset + size <= len(data)
            and view["byteLength"] == size,
            "Unaligned or truncated accessor",
        )
        dtype = {5126: "<f4", 5125: "<u4"}[acc["componentType"]]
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
    for i in nodes:
        node = index(model["nodes"], i)
        require(
            not (node.keys() & {"translation", "scale", "rotation", "matrix", "children"}),
            "Expected baked transforms",
        )
        mesh = index(model["meshes"], node["mesh"])
        for prim in mesh["primitives"]:
            require(prim.get("mode", 4) == 4, "Expected triangle primitive")
            index(model["materials"], prim["material"])
            att = {
                k: read(v, "VEC2" if k == "TEXCOORD_0" else "VEC3")
                for k, v in prim["attributes"].items()
            }
            p = att["POSITION"]
            f = read(prim["indices"], "SCALAR").reshape(-1, 3)
            attributes(p, att["NORMAL"], att["TEXCOORD_0"], f)
            if "COLOR_0" in att:
                color = att["COLOR_0"]
                require(
                    color.shape == p.shape and color.min() >= 0 and color.max() <= 1,
                    "Invalid vertex color",
                )
            positions.append(p)
            faces.append(f + base)
            base += len(p)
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
