"""Static and skinned mesh interchange. No DCC, interchange library or reference images."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np
from PIL import Image

from .geometry import unit
from .materials import GOLD, HAIR, PALETTE, table
from .render import library

METERS = 0.0032


@dataclass
class Mesh:
    name: str
    material: str
    positions: np.ndarray
    normals: np.ndarray
    uv: np.ndarray
    tint: np.ndarray
    indices: np.ndarray
    joints: np.ndarray | None = None
    weights: np.ndarray | None = None


def convert(part, material, joints=None, weights=None):
    """Change handedness and remove pole degeneracies without welding UV seams."""
    v = part.vertices
    p = (v[:, :3] - (0, 536, 0)) * (METERS, -METERS, METERS)
    n = v[:, 3:6] * [1, -1, 1]
    uv = v[:, 6:8].astype(float)
    if material.textile:
        uv /= material.tile
    f = part.faces[:, ::-1].copy()
    # Reject a collapsed triangle, including at the ends of surface sweeps.
    p = p.astype("<f4")
    a, b, c = p[f].transpose((1, 0, 2))
    area = np.cross(b - a, c - a)
    good = np.einsum("ij,ij->i", area, area) > 1e-28
    f = f[good]
    if not len(f):
        return None
    used, idx = np.unique(f.ravel(), return_inverse=True)
    # Normals can vanish at pinched corners, e.g. the lip inlay.
    missing = np.linalg.norm(n, axis=1) < 1e-6
    if missing.any():
        backup = np.zeros_like(n)
        for col in f.T:
            np.add.at(backup, col, area[good])
        n[missing] = unit(backup[missing])
        n[np.linalg.norm(n, axis=1) < 1e-6] = (0, 1, 0)
    n = unit(n)
    # Mirrored makeup and sleeve patches can face inwards, so use two-sided
    # materials and orient triangles consistently with their vertex normals.
    wrong = (area[good] * n[f].sum(axis=1)).sum(axis=1) < 0
    idx = idx.reshape(-1, 3)
    idx[wrong] = idx[wrong, ::-1]
    tint = np.clip(v[used, 8], 0.0, 1.0) ** 2.2
    j_used = joints[used].astype("<u2") if joints is not None else None
    w_used = weights[used].astype("<f4") if weights is not None else None
    return Mesh(
        part.name,
        part.material,
        p[used],
        n[used].astype("<f4"),
        uv[used].astype("<f4"),
        tint.astype("<f4"),
        idx.astype("<u4"),
        j_used,
        w_used,
    )


def meshes(scene, palette, binding=None):
    # Group repeated strand sweeps and carved decorations by part type.
    groups = {}
    for idx, part in enumerate(scene.parts):
        j = binding.joints[idx] if binding is not None else None
        w = binding.weights[idx] if binding is not None else None
        mesh = convert(part, palette[part.material], j, w)
        if mesh is not None:
            groups.setdefault((mesh.name, mesh.material), []).append(mesh)
    result = []
    for (name, mat), items in groups.items():
        faces = []
        offset = 0
        for m in items:
            faces.append(m.indices + offset)
            offset += len(m.positions)
        j_all = (
            np.concatenate([m.joints for m in items])
            if all(m.joints is not None for m in items)
            else None
        )
        w_all = (
            np.concatenate([m.weights for m in items])
            if all(m.weights is not None for m in items)
            else None
        )
        result.append(
            Mesh(
                name,
                mat,
                *(
                    np.concatenate([getattr(m, field) for m in items])
                    for field in ("positions", "normals", "uv", "tint")
                ),
                np.vstack(faces),
                j_all,
                w_all,
            )
        )
    if not result:
        raise ValueError("No valid triangles")
    return result


def albedo(material, size=512):
    if not material.textile or not 16 <= size <= 2048:
        raise ValueError("Expected a textile and size 16–2048")
    buf = np.empty((size, size, 3), np.uint8)
    library().fabric_tile(table({"fabric": material}), size, *material.tile, buf)
    return Image.fromarray(buf)


def linear(rgb):
    c = np.array(rgb) / 255.0
    return np.where(c < 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).tolist()


def write_obj(stem, items, palette, maps):
    mtl = stem.with_suffix(".mtl")
    with mtl.open("w", encoding="utf8") as out:
        for name, mat in palette.items():
            kd = [1.0, 1.0, 1.0] if name in maps else linear(mat.base)
            ks = 0.49 if mat.kind == GOLD else 0.03
            out.write(f"newmtl {name}\nKd %.6g %.6g %.6g\n" % (tuple(kd)))
            out.write(f"Ks {ks} {ks} {ks}\nNs 30\nillum 2\n")
            if name in maps:
                out.write(f"map_Kd {maps[name]}\n")
            out.write("\n")
    path = stem.with_suffix(".obj")
    with path.open("w", encoding="utf8", buffering=1024 * 1024) as out:
        out.write(f"# asset-forge | right-handed Y up | metres\nmtllib {mtl.name}\n")
        base = 1
        for i, m in enumerate(items):
            name = m.name.replace(" ", "_")
            out.write(f"o {i:03}_{name}\nusemtl {m.material}\n")
            out.writelines("v %.9g %.9g %.9g\n" % tuple(p) for p in m.positions.tolist())
            out.writelines(f"vt {u:.8g} {1 - v:.8g}\n" for u, v in m.uv.tolist())
            out.writelines("vn %.8g %.8g %.8g\n" % tuple(n) for n in m.normals.tolist())
            out.writelines(
                f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n"
                for a, b, c in (m.indices + base).tolist()
            )
            base += len(m.positions)
    return path


def _forge_to_gltf_pos(p):
    return np.array([p[0] * METERS, -(p[1] - 536.0) * METERS, p[2] * METERS], dtype=np.float64)


def write_gltf(stem, items, palette, maps, *, skeleton=None):
    path = stem.with_suffix(".gltf")
    binary = stem.with_suffix(".bin")
    model = {
        "asset": {"version": "2.0", "generator": "asset-forge"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(items)))}],
        "nodes": [],
        "meshes": [],
        "accessors": [],
        "bufferViews": [],
        "materials": [],
    }
    if maps:
        model.update(
            images=[],
            textures=[],
            samplers=[{"wrapS": 10497, "wrapT": 10497, "magFilter": 9729, "minFilter": 9987}],
        )
    for name, mat in palette.items():
        pbr = {
            "roughnessFactor": 0.32 if mat.kind in (HAIR, GOLD) else 0.85,
            "metallicFactor": 0.68 if mat.kind == GOLD else 0.0,
        }
        if name in maps:
            i = len(model["textures"])
            model["images"].append({"uri": quote(maps[name])})
            model["textures"].append({"sampler": 0, "source": i})
            pbr["baseColorTexture"] = {"index": i}
        else:
            pbr["baseColorFactor"] = [*linear(mat.base), 1.0]
        model["materials"].append(
            {
                "name": name,
                "pbrMetallicRoughness": pbr,
                "doubleSided": True,
                "extras": {"forgeMotif": mat.pattern},
            }
        )
    names = list(palette)
    data = bytearray()

    def put(a, *, bounds=False, indices=False, comp_type=None, acc_type=None, target=None):
        if len(data) % 4:
            data.extend(b"\x00" * (4 - len(data) % 4))
        if comp_type == 5123:
            a = np.ascontiguousarray(a, dtype="<u2")
        elif indices or comp_type == 5125:
            a = np.ascontiguousarray(a, dtype="<u4")
        else:
            a = np.ascontiguousarray(a, dtype="<f4")
        if not np.isfinite(a).all():
            raise ValueError("Non-finite values in mesh")
        i = len(model["accessors"])
        bv = {
            "buffer": 0,
            "byteOffset": len(data),
            "byteLength": a.nbytes,
        }
        if target is not None:
            bv["target"] = target
        elif comp_type is None:
            bv["target"] = 34963 if indices else 34962
        model["bufferViews"].append(bv)
        acc = {
            "bufferView": i,
            "componentType": comp_type if comp_type is not None else (5125 if indices else 5126),
            "count": len(a),
            "type": acc_type or ("SCALAR" if indices else f"VEC{a.shape[1]}"),
        }
        if bounds:
            acc.update(min=a.min(axis=0).tolist(), max=a.max(axis=0).tolist())
        model["accessors"].append(acc)
        data.extend(a.tobytes())
        return i

    skinned = skeleton is not None and all(m.joints is not None and m.weights is not None for m in items)
    for i, m in enumerate(items):
        attrib = {
            "POSITION": put(m.positions, bounds=True),
            "NORMAL": put(m.normals),
            "TEXCOORD_0": put(m.uv),
        }
        if not np.all(m.tint == 1.0):
            attrib["COLOR_0"] = put(np.repeat(m.tint[:, None], 3, axis=1))
        if skinned:
            attrib["JOINTS_0"] = put(m.joints, comp_type=5123, acc_type="VEC4", target=34962)
            attrib["WEIGHTS_0"] = put(m.weights, comp_type=5126, acc_type="VEC4", target=34962)
        primitive = {
            "attributes": attrib,
            "indices": put(m.indices.ravel(), indices=True),
            "material": names.index(m.material),
        }
        model["meshes"].append({"name": m.name, "primitives": [primitive]})
        node = {"name": f"{i:03} {m.name}", "mesh": i}
        if skinned:
            node["skin"] = 0
        model["nodes"].append(node)

    if skinned:
        joint_base = len(model["nodes"])
        joint_indices = list(range(joint_base, joint_base + len(skeleton.bones)))
        world_gltf = [_forge_to_gltf_pos(skeleton.rest_world[i, :3, 3]) for i in range(len(skeleton.bones))]
        children_map = [[] for _ in skeleton.bones]
        roots = []
        for i, p in enumerate(skeleton.parents):
            if p < 0:
                roots.append(joint_base + i)
            else:
                children_map[p].append(joint_base + i)
        ibms = np.zeros((len(skeleton.bones), 16), dtype=np.float32)
        for i, b in enumerate(skeleton.bones):
            p = skeleton.parents[i]
            t = world_gltf[i] if p < 0 else (world_gltf[i] - world_gltf[p])
            jnode = {"name": b.name, "translation": [float(x) for x in t]}
            if children_map[i]:
                jnode["children"] = children_map[i]
            model["nodes"].append(jnode)
            # Column-major inverse bind matrix (pure translation inverse in glTF rest space).
            ibm = np.eye(4, dtype=np.float32)
            ibm[:3, 3] = -world_gltf[i].astype(np.float32)
            ibms[i] = ibm.T.ravel()
        ibm_acc = put(ibms, comp_type=5126, acc_type="MAT4")
        model["skins"] = [{"name": "skeleton", "joints": joint_indices, "inverseBindMatrices": ibm_acc}]
        model["scenes"][0]["nodes"].extend(roots)

    model["buffers"] = [{"uri": quote(binary.name), "byteLength": len(data)}]
    binary.write_bytes(data)
    path.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n", encoding="utf8")
    return path


def export(scene, directory, *, name="figure", fmt="both", palette=PALETTE, skeleton=None, binding=None):
    if fmt not in ("both", "obj", "gltf") or not re.fullmatch("[A-Za-z0-9_-]+", name):
        raise ValueError("Expected format obj, gltf or both and a portable asset name")
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    items = meshes(scene, palette, binding=binding)
    mats = {m.material: palette[m.material] for m in items}
    maps = {}
    for key, mat in mats.items():
        if not mat.textile:
            continue
        if not re.fullmatch("[A-Za-z0-9_-]+", key):
            raise ValueError("Unsafe material name")
        maps[key] = f"{name}_{key}.png"
        albedo(mat).save(folder / maps[key])
    files = []
    if fmt in ("both", "obj"):
        files.append(str(write_obj(folder / name, items, mats, maps)))
    if fmt in ("both", "gltf"):
        files.append(str(write_gltf(folder / name, items, mats, maps, skeleton=skeleton)))
    return dict(
        paths=files,
        parts=len(items),
        vertices=sum(len(m.positions) for m in items),
        triangles=sum(len(m.indices) for m in items),
        units="m",
        skinned=bool(skeleton is not None and binding is not None),
    )
