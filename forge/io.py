"""Static mesh import (OBJ, glTF 2.0, GLB) into Scene without external 3D libraries."""

import base64
import json
import struct
from pathlib import Path

import numpy as np

from .geometry import Scene, Surface, unit
from .materials import PALETTE

METERS = 0.0032
INV_METERS = 1.0 / METERS

_COMP_DTYPE = {
    5120: np.dtype("<i1"),
    5121: np.dtype("<u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
_COMP_MAX = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}
_TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


def _compute_normals(positions, faces):
    n = np.zeros_like(positions, dtype=np.float64)
    p = positions.astype(np.float64)
    a, b, c = p[faces[:, 0]], p[faces[:, 1]], p[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    for col in range(3):
        np.add.at(n, faces[:, col], fn)
    mag = np.linalg.norm(n, axis=1)
    bad = mag < 1e-12
    n[~bad] /= mag[~bad, None]
    n[bad] = (0.0, 0.0, 1.0)
    return n.astype(np.float32)


def _compute_tangents(normals):
    n = normals.astype(np.float64)
    ref = np.where(np.abs(n[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    t = np.cross(n, ref)
    return unit(t).astype(np.float32)


def _apply_space(positions, normals, faces, space):
    if space == "forge":
        return positions, normals, faces
    if space == "gltf":
        p = positions * np.array([INV_METERS, -INV_METERS, INV_METERS], dtype=np.float64) + np.array(
            [0.0, 536.0, 0.0], dtype=np.float64
        )
        n = normals * np.array([1.0, -1.0, 1.0], dtype=np.float64)
        return p, unit(n), faces[:, ::-1].copy()
    if space == "meters":
        p = positions * np.array([INV_METERS, -INV_METERS, INV_METERS], dtype=np.float64)
        n = normals * np.array([1.0, -1.0, 1.0], dtype=np.float64)
        return p, unit(n), faces[:, ::-1].copy()
    raise ValueError(f"Unknown import space: {space}")


def _resolve_material(raw_name, material, default_material, palette):
    if material is not None:
        if material not in palette:
            raise ValueError(f"Unknown material: {material}")
        return material
    if raw_name and raw_name in palette:
        return raw_name
    if default_material not in palette:
        raise ValueError(f"Unknown default material: {default_material}")
    return default_material


def _append_surface(
    scene,
    name,
    mat_name,
    positions,
    normals,
    uv,
    faces,
    *,
    space="gltf",
    paint=1.0,
    palette=PALETTE,
    scale=1.0,
    offset=(0.0, 0.0, 0.0),
    rot=None,
):
    if len(positions) == 0 or len(faces) == 0:
        return None
    pos = np.asarray(positions, dtype=np.float64)
    fac = np.asarray(faces, dtype=np.int32)
    if normals is None or len(normals) != len(pos):
        nrm = _compute_normals(pos, fac).astype(np.float64)
    else:
        nrm = unit(np.asarray(normals, dtype=np.float64))
    pos, nrm, fac = _apply_space(pos, nrm, fac, space)
    if uv is None or len(uv) != len(pos):
        uv_arr = np.zeros((len(pos), 2), dtype=np.float32)
    else:
        uv_arr = np.asarray(uv, dtype=np.float32).copy()
        mat = palette[mat_name]
        if space == "gltf" and mat.textile:
            uv_arr[:, 0] *= mat.tile[0]
            uv_arr[:, 1] *= mat.tile[1]
    if np.ndim(paint) == 0:
        paint_arr = np.full(len(pos), float(paint), dtype=np.float32)
    else:
        paint_arr = np.asarray(paint, dtype=np.float32)
    verts = np.empty((len(pos), 9), dtype=np.float32)
    verts[:, :3] = pos
    verts[:, 3:6] = nrm
    verts[:, 6:8] = uv_arr
    verts[:, 8] = paint_arr
    tan = _compute_tangents(nrm)
    if not np.isfinite(verts).all():
        raise ValueError(f"Non-finite vertex data in imported mesh {name}")
    start = len(scene.parts)
    surf = Surface(name, mat_name, verts, fac, tan)
    scene.parts.append(surf)
    if (
        rot is not None
        or np.any(np.asarray(offset, float) != 0)
        or np.any(np.asarray(scale, float) != 1)
    ):
        scene.transform(start, rot, scale=scale, offset=offset)
    return surf


def import_obj(
    scene,
    path,
    *,
    material=None,
    default_material="collar",
    name=None,
    space="gltf",
    paint=1.0,
    palette=PALETTE,
    scale=1.0,
    offset=(0.0, 0.0, 0.0),
    rot=None,
):
    """Load a Wavefront OBJ file into scene."""
    src = Path(path)
    positions, uvs, normals = [], [], []
    groups = {}
    cur_obj = name or src.stem
    cur_mtl = None

    for raw in src.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag == "vt" and len(parts) >= 3:
            uvs.append((float(parts[1]), float(parts[2])))
        elif tag == "vn" and len(parts) >= 4:
            normals.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif tag in ("o", "g") and len(parts) >= 2:
            cur_obj = " ".join(parts[1:]) if name is None else name
        elif tag == "usemtl" and len(parts) >= 2:
            cur_mtl = parts[1]
        elif tag == "f" and len(parts) >= 4:
            verts = []
            for tok in parts[1:]:
                pieces = tok.split("/")
                vi = int(pieces[0])
                vi = vi - 1 if vi > 0 else len(positions) + vi
                ti = None
                if len(pieces) > 1 and pieces[1]:
                    ti = int(pieces[1])
                    ti = ti - 1 if ti > 0 else len(uvs) + ti
                ni = None
                if len(pieces) > 2 and pieces[2]:
                    ni = int(pieces[2])
                    ni = ni - 1 if ni > 0 else len(normals) + ni
                verts.append((vi, ti, ni))
            bucket = groups.setdefault((cur_obj, cur_mtl), [])
            for k in range(1, len(verts) - 1):
                bucket.append((verts[0], verts[k], verts[k + 1]))

    if not groups:
        raise ValueError(f"No faces found in OBJ: {src}")

    added = []
    for (gname, mtl_name), tris in groups.items():
        vmap = {}
        out_p, out_n, out_uv, out_f = [], [], [], []
        has_n = True
        has_uv = True
        for tri in tris:
            face_idx = []
            for key in tri:
                idx = vmap.get(key)
                if idx is None:
                    vi, ti, ni = key
                    if not 0 <= vi < len(positions):
                        raise ValueError(f"OBJ vertex index out of range in {src}")
                    idx = len(out_p)
                    vmap[key] = idx
                    out_p.append(positions[vi])
                    if ti is not None and 0 <= ti < len(uvs):
                        out_uv.append(uvs[ti])
                    else:
                        has_uv = False
                        out_uv.append((0.0, 0.0))
                    if ni is not None and 0 <= ni < len(normals):
                        out_n.append(normals[ni])
                    else:
                        has_n = False
                        out_n.append((0.0, 0.0, 0.0))
                face_idx.append(idx)
            out_f.append(face_idx)
        mat = _resolve_material(mtl_name, material, default_material, palette)
        surf = _append_surface(
            scene,
            gname,
            mat,
            np.asarray(out_p, dtype=np.float64),
            np.asarray(out_n, dtype=np.float64) if has_n else None,
            np.asarray(out_uv, dtype=np.float32) if has_uv else None,
            np.asarray(out_f, dtype=np.int32),
            space=space,
            paint=paint,
            palette=palette,
            scale=scale,
            offset=offset,
            rot=rot,
        )
        if surf is not None:
            added.append(surf)
    return added


def _quat_to_mat(q):
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _node_matrix(node):
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4, dtype=np.float64)
    rot = _quat_to_mat(node["rotation"]) if "rotation" in node else np.eye(3, dtype=np.float64)
    sc = np.asarray(node.get("scale", (1.0, 1.0, 1.0)), dtype=np.float64)
    m[:3, :3] = rot * sc[None, :]
    if "translation" in node:
        m[:3, 3] = np.asarray(node["translation"], dtype=np.float64)
    return m


def _load_gltf_buffers(doc, base_dir, bin_chunk):
    buffers = []
    for i, buf in enumerate(doc.get("buffers", [])):
        uri = buf.get("uri")
        if uri is None:
            if i == 0 and bin_chunk is not None:
                buffers.append(bin_chunk)
            else:
                raise ValueError("Missing buffer URI in glTF")
        elif uri.startswith("data:"):
            _, b64 = uri.split(",", 1)
            buffers.append(base64.b64decode(b64))
        else:
            p = (base_dir / uri).resolve()
            buffers.append(p.read_bytes())
    return buffers


def _read_accessor(doc, buffers, index):
    acc = doc["accessors"][index]
    bv = doc["bufferViews"][acc["bufferView"]]
    buf = buffers[bv["buffer"]]
    dtype = _COMP_DTYPE[acc["componentType"]]
    count = int(acc["count"])
    ncomp = _TYPE_COUNT[acc["type"]]
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0))
    elem_bytes = dtype.itemsize * ncomp
    if stride and stride != elem_bytes:
        raw = np.frombuffer(buf, dtype=np.uint8, count=stride * (count - 1) + elem_bytes, offset=offset)
        rows = np.lib.stride_tricks.as_strided(raw, shape=(count, elem_bytes), strides=(stride, 1))
        arr = np.ascontiguousarray(rows).view(dtype).reshape(count, ncomp)
    else:
        arr = np.frombuffer(buf, dtype=dtype, count=count * ncomp, offset=offset)
        arr = arr.reshape(count, ncomp) if ncomp > 1 else arr.reshape(count)
    if acc.get("normalized") and acc["componentType"] in _COMP_MAX:
        arr = np.clip(arr.astype(np.float32) / _COMP_MAX[acc["componentType"]], -1.0, 1.0)
    return arr.copy()


def import_gltf(
    scene,
    path,
    *,
    material=None,
    default_material="collar",
    name=None,
    space="gltf",
    paint=1.0,
    palette=PALETTE,
    scale=1.0,
    offset=(0.0, 0.0, 0.0),
    rot=None,
):
    """Load a glTF 2.0 (.gltf or .glb) file into scene."""
    src = Path(path)
    raw_bytes = src.read_bytes()
    bin_chunk = None
    if src.suffix.lower() == ".glb" or raw_bytes[:4] == b"glTF":
        if len(raw_bytes) < 20 or raw_bytes[:4] != b"glTF":
            raise ValueError(f"Invalid GLB header in {src}")
        _, version, total_len = struct.unpack_from("<4sII", raw_bytes, 0)
        if version != 2 or total_len > len(raw_bytes):
            raise ValueError(f"Unsupported GLB version or truncated file: {src}")
        pos = 12
        doc = None
        while pos + 8 <= total_len:
            clen, ctype = struct.unpack_from("<II", raw_bytes, pos)
            pos += 8
            chunk = raw_bytes[pos : pos + clen]
            pos += clen
            if ctype == 0x4E4F534A:  # JSON
                doc = json.loads(chunk.decode("utf-8"))
            elif ctype == 0x004E4942:  # BIN
                bin_chunk = chunk
        if doc is None:
            raise ValueError(f"GLB missing JSON chunk: {src}")
    else:
        doc = json.loads(raw_bytes.decode("utf-8"))

    buffers = _load_gltf_buffers(doc, src.parent, bin_chunk)
    materials = doc.get("materials", [])
    meshes = doc.get("meshes", [])
    nodes = doc.get("nodes", [])

    # Collect (mesh_index, world_matrix, node_name) pairs.
    instances = []

    def walk(node_idx, parent_mat):
        node = nodes[node_idx]
        world = parent_mat @ _node_matrix(node)
        if "mesh" in node:
            instances.append((node["mesh"], world, node.get("name")))
        for child in node.get("children", []):
            walk(child, world)

    if nodes:
        scenes = doc.get("scenes", [])
        if scenes:
            s_idx = doc.get("scene", 0)
            roots = scenes[s_idx].get("nodes", [])
        else:
            children = {c for n in nodes for c in n.get("children", [])}
            roots = [i for i in range(len(nodes)) if i not in children]
        for r in roots:
            walk(r, np.eye(4, dtype=np.float64))
    else:
        for i in range(len(meshes)):
            instances.append((i, np.eye(4, dtype=np.float64), None))

    added = []
    for mesh_idx, world, node_name in instances:
        mesh = meshes[mesh_idx]
        base_name = name or mesh.get("name") or node_name or src.stem
        lin = world[:3, :3]
        trans = world[:3, 3]
        try:
            nrm_mat = np.linalg.inv(lin).T
        except np.linalg.LinAlgError:
            nrm_mat = np.eye(3, dtype=np.float64)
        flip_wind = np.linalg.det(lin) < 0
        for p_idx, prim in enumerate(mesh.get("primitives", [])):
            mode = prim.get("mode", 4)
            if mode != 4:
                continue  # TRIANGLES only
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos = _read_accessor(doc, buffers, attrs["POSITION"]).astype(np.float64)
            pos = pos @ lin.T + trans
            if "indices" in prim:
                idx = _read_accessor(doc, buffers, prim["indices"]).astype(np.int32).ravel()
            else:
                idx = np.arange(len(pos), dtype=np.int32)
            if len(idx) < 3:
                continue
            faces = idx[: (len(idx) // 3) * 3].reshape(-1, 3)
            if flip_wind:
                faces = faces[:, ::-1].copy()
            if "NORMAL" in attrs:
                nrm = _read_accessor(doc, buffers, attrs["NORMAL"]).astype(np.float64)
                nrm = unit(nrm @ nrm_mat.T)
            else:
                nrm = None
            uv = (
                _read_accessor(doc, buffers, attrs["TEXCOORD_0"]).astype(np.float32)
                if "TEXCOORD_0" in attrs
                else None
            )
            p_val = paint
            if "COLOR_0" in attrs:
                col = _read_accessor(doc, buffers, attrs["COLOR_0"]).astype(np.float32)
                rgb = col[:, :3]
                p_val = np.clip(rgb.mean(axis=1), 0.0, 1.0) ** (1.0 / 2.2) * float(paint)
            mtl_name = None
            if "material" in prim and 0 <= prim["material"] < len(materials):
                mtl_name = materials[prim["material"]].get("name")
            mat = _resolve_material(mtl_name, material, default_material, palette)
            part_name = base_name if len(mesh.get("primitives", [])) == 1 else f"{base_name}_{p_idx}"
            surf = _append_surface(
                scene,
                part_name,
                mat,
                pos,
                nrm,
                uv,
                faces,
                space=space,
                paint=p_val,
                palette=palette,
                scale=scale,
                offset=offset,
                rot=rot,
            )
            if surf is not None:
                added.append(surf)
    if not added:
        raise ValueError(f"No triangle primitives found in glTF: {src}")
    return added


def import_mesh(scene, path, **kwargs):
    """Import an OBJ, glTF 2.0, or GLB mesh into scene by file extension."""
    ext = Path(path).suffix.lower()
    if ext == ".obj":
        return import_obj(scene, path, **kwargs)
    if ext in (".gltf", ".glb"):
        return import_gltf(scene, path, **kwargs)
    raise ValueError(f"Unsupported mesh format: {ext} (expected .obj, .gltf, or .glb)")
