"""One JSON document on stdout, diagnostics on stderr."""

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from .recipe import Recipe, merge, number, only, read_json
from .render import ROOT, library

PASSES = {"Beauty": "beauty", "InkLineOnly": "ink", "Normal": "normal", "Mask": "alpha"}


def parser():
    root = argparse.ArgumentParser(
        prog="python -m forge",
        description="Asset Forge · headless parametric modelling and ink rendering",
    )
    tasks = root.add_subparsers(dest="task", required=True)
    tasks.add_parser("build", help="compile and load the CPU renderer")
    verify = tasks.add_parser("verify", help="read back Forge OBJ, glTF or MP4 assets")
    verify.add_argument("paths", type=Path, nargs="+")
    qa = tasks.add_parser("qa", help="run reference-free geometry and silhouette QA")
    qa.add_argument("--config", type=Path, required=True, help="version 1 JSON recipe")
    qa.add_argument("--silhouette", action="store_true", help="render quick 3-view silhouette checks")
    qa.add_argument("--out", type=Path, help="optional path to write qa.json")
    for name, help_text in [
        ("render", "render a recipe from a free camera"),
        ("hero", "posed figure with a folded paper umbrella"),
        ("audit", "compare three full-length views"),
        ("face_audit", "compare three 444-pixel head views"),
        ("score", "run both audits and score the six views"),
        ("export", "write static, skinned or animated OBJ / glTF 2.0 with materials"),
        ("lod", "decimate a scene via QEM and export LOD OBJ / glTF 2.0"),
        ("viewer", "generate a self-contained offline interactive HTML/WebGL viewer"),
        ("turntable", "encode one seamless orbit with ffmpeg"),
        ("animate", "render a declarative animation clip to MP4 or PNG sequence"),
        ("batch", "render or score recipe variants from a manifest"),
    ]:
        p = tasks.add_parser(name, help=help_text, description=help_text)
        if name == "batch":
            p.add_argument("manifest", type=Path, help="JSON with base recipe and named variants")
            p.add_argument(
                "--sheet",
                type=Path,
                help="render task only, save a contact sheet of equal-sized jobs",
            )
            p.add_argument("--columns", type=int, default=3, help="contact sheet columns")
        else:
            p.add_argument("--config", type=Path, help="version 1 JSON recipe")
        p.add_argument("--out", type=Path, required=True, help="destination file or directory")
        if name not in ("export", "lod", "viewer"):
            p.add_argument(
                "--ss",
                type=int,
                default=2 if name in ("turntable", "animate") else 3,
                choices=range(1, 9),
                help="samples per axis; use 3 for published scores",
            )
        if name in ("render", "hero", "turntable", "animate"):
            p.add_argument("--size", metavar="WIDTHxHEIGHT")
            for name_arg in ("yaw", "pitch", "roll", "scale", "fov", "distance", "near"):
                p.add_argument("--" + name_arg, type=float)
            p.add_argument("--center", type=float, nargs=3, metavar=("X", "Y", "Z"))
            p.add_argument(
                "--shadow", type=int, default=1536, help="width of the two square shadow maps"
            )
        if name in ("render", "hero"):
            p.add_argument("--pass", choices=(*PASSES, "all"), dest="channel", default="Beauty")
        elif name in ("audit", "face_audit", "score"):
            p.add_argument(
                "--require", type=float, metavar="SCORE", help="exit 3 below this unrounded score"
            )
        elif name in ("export", "lod"):
            p.add_argument("--format", choices=["both", "obj", "gltf"], default="both")
            p.add_argument("--name", help="portable output stem, defaults to subject")
            p.add_argument(
                "--check", action="store_true", help="read and validate the exported package"
            )
            if name == "lod":
                p.add_argument("--ratio", type=float, default=0.5, help="target triangle ratio in (0, 1]")
                p.add_argument("--target-triangles", type=int, help="optional absolute target triangle count")
                p.add_argument(
                    "--no-preserve-boundary",
                    action="store_true",
                    help="allow boundary edges to collapse freely",
                )
        elif name == "turntable":
            p.add_argument("--duo", action="store_true", help="side-by-side full and head cameras")
            p.add_argument("--fps", type=int, default=30)
            p.add_argument("--seconds", type=float, default=8)
            p.add_argument("--sheet", type=Path, help="also save eight equally spaced views")
        elif name == "animate":
            p.add_argument("--clip", help="animation clip name (defaults to first clip)")
            p.add_argument("--fps", type=int, help="override animation fps")
            p.add_argument("--seconds", type=float, help="override clip duration in seconds")
            p.add_argument("--sheet", type=Path, help="also save an 8-frame contact sheet PNG")
        elif name == "viewer":
            p.add_argument("--clip", help="optional animation clip name for timeline playback")
            p.add_argument("--title", help="custom HTML page title")
    return root


def camera_args(args):
    options = {
        k: getattr(args, k)
        for k in ("yaw", "pitch", "roll", "scale", "center", "fov", "distance", "near")
    }
    if args.size:
        size = re.fullmatch(r"([1-9]\d*)[xX]([1-9]\d*)", args.size)
        if not size:
            raise ValueError("Expected --size WIDTHxHEIGHT")
        options["width"], options["height"] = map(int, size.groups())
    from .recipe import camera_settings

    return camera_settings({k: v for k, v in options.items() if v is not None})


def still(recipe, out, ss, view=None, channel="Beauty", shadow=1536):
    cam = recipe.view(**(view or {}))
    frame = recipe.renderer().draw(cam, ss, shadow)
    files = {}
    for name, attribute in PASSES.items():
        if channel not in ("all", name):
            continue
        dest = out / f"{name}.png" if channel == "all" else out
        if dest.suffix.lower() != ".png":
            raise ValueError("A single render needs a .png destination")
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(getattr(frame, attribute)).save(dest)
        files[name] = str(dest)
    return {"files": files, "camera": asdict(cam), "coverage": int(frame.mask.sum())}


def measurements(recipe, out, task, ss):
    from .audit import audit, both

    if recipe.subject != "woman" or recipe.stage != "paper":
        raise ValueError("Milestone A comparisons require subject woman and stage paper")
    renderer = recipe.renderer()
    report = (
        both(renderer, out, ss)
        if task == "score"
        else audit(renderer, out, head=task == "face_audit", ss=ss)
    )
    return {"path": str(out / "score.json"), **report}


def batch(manifest, out, ss, sheet=None, columns=3):
    obj = read_json(manifest)
    only(obj, ("base", "task", "variants"), "manifest")
    base = obj.get("base", {})
    if isinstance(base, str):
        base = read_json(manifest.parent / base)
    if not isinstance(base, dict):
        raise ValueError("Expected base recipe object or JSON filename")
    action = obj.get("task", "render")
    if action not in ("render", "score", "face_audit", "audit"):
        raise ValueError("Unsupported batch task")
    variants = obj.get("variants")
    if not isinstance(variants, dict) or not variants:
        raise ValueError("Expected a non-empty variants object")
    jobs = []
    for key, change in variants.items():
        if not re.fullmatch("[A-Za-z0-9_-]+", key) or not isinstance(change, dict):
            raise ValueError("Expected portable variant names and JSON objects")
        raw = merge(base, change)
        jobs.append((key, raw, Recipe.parse(raw, base_dir=manifest.parent)))
    if sheet:
        if action != "render" or sheet.suffix.lower() != ".png" or columns < 1:
            raise ValueError("Specify a PNG sheet and positive column count for a render batch")
        sizes = {(recipe.view().width, recipe.view().height) for _, _, recipe in jobs}
        if len(sizes) != 1:
            raise ValueError("All views in a sheet must have the same size")
        w, h = sizes.pop()
        if w * h * len(jobs) > 90_000_000:
            raise ValueError("Use fewer or smaller images in the sheet")
    results = []
    for key, raw, recipe in jobs:
        dest = out / key
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "recipe.json").write_text(json.dumps(raw, indent=2) + "\n")
        if action == "render":
            result = still(recipe, dest / "Beauty.png", ss)
        else:
            detail = measurements(recipe, dest, action, ss)
            result = {k: detail[k] for k in ("score", "strict", "path")}
        results.append({"id": key, **result})
    if action != "render":
        results.sort(key=lambda r: (-r["score"], -r["strict"]))
    report = {"task": action, "results": results}
    if sheet:
        from .proofs import contact

        images = []
        for item in results:
            with Image.open(item["files"]["Beauty"]) as im:
                images.append(im.convert("RGB"))
        report["sheet"] = contact(images, sheet, columns)
    (out / "index.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def run(args):
    task = args.task
    if task == "build":
        return {"renderer": str(library()._name)}
    if task == "verify":
        from .check import verify

        return verify(args.paths)
    if task == "qa":
        from .qa import audit_scene

        raw = read_json(args.config)
        recipe = Recipe.parse(raw, base_dir=args.config.parent)
        report = audit_scene(
            recipe.scene(),
            palette=recipe.palette,
            check_silhouette=args.silhouette,
            fog=recipe.fog,
            base_dir=recipe.base_dir,
        )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            report["path"] = str(args.out)
        return report
    out = args.out
    if task == "batch":
        return batch(args.manifest, out, args.ss, args.sheet, args.columns)
    raw = read_json(args.config) if args.config else {}
    base_dir = args.config.parent if args.config else None
    if task == "hero":
        raw = merge(read_json(ROOT / "config/hero.json"), raw)
        raw["subject"] = "hero"
    recipe = Recipe.parse(raw, base_dir=base_dir)
    if task in ("render", "hero"):
        return still(recipe, out, args.ss, camera_args(args), args.channel, args.shadow)
    if task == "turntable":
        from .movie import turntable

        return turntable(
            recipe,
            out,
            args.ss,
            camera_args(args),
            args.shadow,
            args.fps,
            args.seconds,
            args.sheet,
            args.duo,
        )
    if task == "animate":
        from .movie import animate_clip

        return animate_clip(
            recipe,
            out,
            args.ss,
            camera_args(args),
            args.shadow,
            clip_name=args.clip,
            fps=args.fps,
            seconds=args.seconds,
            sheet=args.sheet,
        )
    if task == "viewer":
        from .viewer import build_viewer_html

        return build_viewer_html(recipe, out, clip_name=args.clip, title=args.title)
    if task == "lod":
        from .export import export
        from .lod import decimate_scene

        scene = recipe.scene()
        stats = decimate_scene(
            scene,
            target_ratio=args.ratio,
            target_triangles=args.target_triangles,
            preserve_boundary=not args.no_preserve_boundary,
        )
        result = export(
            scene,
            out,
            name=args.name or f"{recipe.subject}_lod",
            fmt=args.format,
            palette=recipe.palette,
        )
        result["lod"] = stats
        if args.check:
            from .check import verify

            result["verified"] = verify(result["paths"])
        return result
    if task == "export":
        from .anim import clip_to_gltf_animation, parse_animation_spec
        from .dsl import build_scene_with_rig
        from .export import export

        skeleton = binding = animations = None
        if recipe.subject == "scene":
            has_anim = recipe.animation is not None
            scene, skeleton, binding = build_scene_with_rig(
                recipe.scene_spec,
                palette=recipe.palette,
                base_dir=recipe.base_dir,
                apply_pose=not has_anim,
            )
            if has_anim and skeleton is not None:
                anim_fps, clips = parse_animation_spec(recipe.animation)
                animations = [
                    clip_to_gltf_animation(clip, skeleton, fps=anim_fps) for clip in clips.values()
                ]
        else:
            scene = recipe.scene()
        result = export(
            scene,
            out,
            name=args.name or recipe.subject,
            fmt=args.format,
            palette=recipe.palette,
            skeleton=skeleton,
            binding=binding,
            animations=animations,
        )
        if args.check:
            from .check import verify

            result["verified"] = verify(result["paths"])
        return result
    if args.require is not None:
        number(args.require, 0, 100, "require")
    result = measurements(recipe, out, task, args.ss)
    if args.require is not None:
        result["passed"] = result["score"] >= args.require
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 3 if result.get("passed") is False else 0
    except (
        ValueError,
        OSError,
        KeyError,
        IndexError,
        MemoryError,
        subprocess.CalledProcessError,
    ) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
