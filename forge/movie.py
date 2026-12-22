"""In-process camera animation. Only the final RGB stream goes to ffmpeg."""

import json
import struct
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .recipe import number
from .render import Camera


def orbit_angle(initial, index, count):
    """A closed orbit with no duplicate of frame zero at the end."""
    return initial + 360 * (index % count) / count


def box(data, key):
    """Read one direct ISO BMFF child, for checks of our single-track files."""
    i = 0
    while i + 8 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, i)
        length = 8
        if size == 1:
            if i + 16 > len(data):
                break
            size = struct.unpack_from(">Q", data, i + 8)[0]
            length = 16
        if size < length or i + size > len(data):
            break
        if kind == key:
            return data[i + length : i + size]
        i += size
    raise ValueError(f"Missing or truncated MP4 box {key!r}")


def inspect_mp4(path):
    """Validate actual track timing, sample table and coded size after encoding."""
    try:
        return _inspect(memoryview(Path(path).read_bytes()))
    except (struct.error, IndexError) as exc:
        raise ValueError("Invalid MP4 metadata") from exc


def _inspect(data):
    mdat = box(data, b"mdat")
    mdia = box(box(box(data, b"moov"), b"trak"), b"mdia")
    header = box(mdia, b"mdhd")
    ticks = struct.unpack_from(">I", header, 20 if header[0] else 12)[0]
    samples = box(box(mdia, b"minf"), b"stbl")
    times = box(samples, b"stts")
    n = struct.unpack_from(">I", times, 4)[0]
    if n == 0 or len(times) != 8 + 8 * n:
        raise ValueError("Truncated timing table")
    frames = duration = 0
    for count, step in struct.iter_unpack(">II", times[8 : 8 + 8 * n]):
        if count == 0 or step == 0:
            raise ValueError("Empty MP4 time segment")
        frames += count
        duration += count * step
    sizes = box(samples, b"stsz")
    size, num = struct.unpack_from(">II", sizes, 4)
    if len(sizes) != (12 if size else 12 + 4 * num):
        raise ValueError("Truncated sample table")
    payload = size * num if size else sum(v[0] for v in struct.iter_unpack(">I", sizes[12:]))
    if num != frames or not duration or not ticks or payload != len(mdat) or payload == 0:
        raise ValueError("Invalid MP4 sample table")
    header = box(box(samples, b"stsd")[8:], b"avc1")
    width, height = struct.unpack_from(">HH", header, 24)
    if min(width, height) < 1:
        raise ValueError("Invalid coded size")
    return dict(
        width=width,
        height=height,
        frames=frames,
        fps=frames * ticks / duration,
        seconds=duration / ticks,
        codec="H.264",
        bytes=len(data),
    )


def encode(out, width, height, fps, count, generate, *, sheet=None, crf=16):
    """Write a checked, atomic MP4 and optional proof sheet of actual source frames."""
    out = Path(out)
    if out.suffix.lower() != ".mp4" or (sheet and Path(sheet).suffix.lower() != ".png"):
        raise ValueError("Expected an MP4 and an optional PNG proof sheet")
    if width % 2 or height % 2 or min(width, height) < 16 or width * height > 33_177_600:
        raise ValueError("Use even dimensions of at least 16 pixels and at most 33 MP")
    if not 1 <= fps <= 120 or not 1 <= count <= 36000:
        raise ValueError("Expected fps 1–120 and 1–36000 frames")
    exe = which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg with libx264 is required for MP4 encoding")
    out.parent.mkdir(exist_ok=True, parents=True)
    chosen = {k * count // min(8, count) for k in range(min(8, count))}
    snapshots = []
    begin = time.monotonic()
    with TemporaryDirectory(dir=out.parent) as work:
        tmp = Path(work).resolve() / "encode.mp4"
        cmd = [
            exe,
            "-v",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "medium",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                for i in range(count):
                    rgb = generate(i)
                    if rgb.dtype != np.uint8 or rgb.shape != (height, width, 3):
                        raise ValueError(f"Invalid RGB frame {i}")
                    proc.stdin.write(np.ascontiguousarray(rgb).data)
                    if sheet and i in chosen:
                        im = Image.fromarray(rgb)
                        im.thumbnail((540, 680), Image.Resampling.LANCZOS)
                        snapshots.append(im.copy())
                    if i == 0 or i + 1 == count or (i + 1) % max(1, count // 16) == 0:
                        print(
                            json.dumps(
                                {
                                    "frame": i + 1,
                                    "total": count,
                                    "elapsed": round(time.monotonic() - begin, 2),
                                }
                            ),
                            file=sys.stderr,
                            flush=True,
                        )
            except BaseException:
                proc.kill()
                raise
            finally:
                proc.stdin.close()
        if proc.returncode:
            raise OSError(f"ffmpeg failed with exit code {proc.returncode}")
        result = inspect_mp4(tmp)
        if any(
            result[k] != v
            for k, v in dict(width=width, height=height, frames=count, fps=fps).items()
        ):
            raise ValueError("Encoded movie does not match job parameters")
        if sheet:
            from .proofs import contact

            result["sheet"] = contact(snapshots, sheet, columns=4, gap=3)
        tmp.replace(out)
    result.update(path=str(out), elapsed=round(time.monotonic() - begin, 2))
    return result


def turntable(recipe, out, ss, view, shadow, fps, seconds, sheet=None, duo=False):
    number(seconds, 0.1, 600, "seconds")
    count = round(fps * seconds)
    if count < 4:
        raise ValueError("A turntable requires at least four frames")
    settings = {
        "width": 1920 if duo else 1080,
        "height": 1080 if duo else 1440,
        "pitch": -3.25,
        **recipe.camera,
        **view,
    }
    # A freestanding screen would cross the line of sight on the far side.
    # Keep all components of the subject and the ink mark on the floor.
    recipe = replace(recipe, stage="floor")
    if recipe.subject == "wagasa" and duo:
        raise ValueError("The two-camera layout needs a figure")
    width = settings["width"]
    height = settings["height"]
    if duo:
        if width < 1.4 * height:
            raise ValueError("Use a landscape aspect ratio ≥1.4 for --duo")
        settings["width"] = int(width * 0.36)
    if recipe.subject == "hero":
        settings.setdefault("scale", min(settings["width"] / 390, height / 605))
        settings.setdefault("center", (0, 270, 0))
    cam = recipe.view(**settings)
    renderer = recipe.renderer()
    portrait = Camera(
        width - cam.width,
        height,
        min((width - cam.width) / 152, height / 151),
        center=(0, 536 - 471 * recipe.stature, -12 * recipe.width),
        pitch=cam.pitch,
    )

    def frame(index):
        yaw = orbit_angle(cam.yaw, index, count)
        full = renderer.draw(replace(cam, yaw=yaw), ss, shadow).beauty
        if not duo:
            return full
        head = renderer.draw(replace(portrait, yaw=yaw), ss, shadow).beauty
        return np.concatenate([full, head], axis=1)

    return encode(out, width, height, fps, count, frame, sheet=sheet)
