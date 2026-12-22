"""Independent, fixed-resolution six-view comparisons."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .metrics import VIEWS, reference, score
from .render import Camera, match

BODY = {
    "front": Camera(yaw=-2, shift=(0, 0)),
    "side": Camera(yaw=90, shift=(0, 0)),
    "back": Camera(yaw=180),
}
HEAD = {
    "front": Camera(444, 444, 3, yaw=-3, center=(0, 74, -6), shift=(0, 1), roll=-0.1),
    "side": Camera(444, 444, 3.55, yaw=90, roll=4.1, center=(0, 56, -6), shift=(-42, 2)),
    "back": Camera(
        444, 444, 3.84, yaw=-154.4, pitch=-6.3, center=(0, 63, -6), shift=(17, 7), roll=-0.85
    ),
}


def delta(mask, expected, valid):
    d = np.empty(mask.shape + (3,), np.uint8)
    d[:] = (250, 233, 204)
    d[mask & expected] = (62, 50, 45)
    d[mask & ~expected] = (210, 55, 33)
    d[expected & ~mask] = (38, 145, 186)
    d[~valid] = (193, 184, 175)
    return d


def summarize(results):
    return {k: float(np.mean([r[k] for r in results.values()])) for k in ("score", "strict")}


def sheet(records, report, title, out):
    w, h = records[0][1].size
    gutter, pad, top = 12, 28, 92
    width = 2 * pad + w * len(records[0][1:]) + 4 * gutter
    page = Image.new("RGB", (width, top + len(records) * (h + 55) + 50), "#2b201e")
    draw = ImageDraw.Draw(page)

    def label(x, y, text, size=16, color="#ffe4c1"):
        draw.text((x, y), text, font=ImageFont.load_default(size=size), fill=color)

    label(pad, 17, "ASSET FORGE    /    " + title, 25)
    label(
        width - 360,
        18,
        f"Score  {report['score']:.2f}     Strict  {report['strict']:.2f}",
        21,
        "#ffae70",
    )
    for i, header in enumerate(("Reference", "Beauty", "InkLineOnly", "Normal", "SilhouetteDiff")):
        label(pad + i * (w + gutter), 59, header)
    for n, (name, *cols) in enumerate(records):
        y = top + (h + 55) * n
        for i, im in enumerate(cols):
            page.paste(im, (pad + i * (w + gutter), y))
        a = report["views"][name]
        label(
            pad,
            y + h + 12,
            f"{name.upper()}      {a['score']:.2f} / 100        "
            f"IoU {a['iou']:.3f}      Tolerant IoU {a['tolerant_iou']:.3f}      "
            f"Color {a['local_color']:.3f}      Ink {a['ink']:.3f}      "
            f"F1 (2 px) {a['edge_f1_2px']:.3f}",
        )
    label(
        pad,
        page.height - 39,
        "RED  extra      BLUE  missing      GRAY  excluded"
        "       /       Reference appears for inspection only.   Scoring v1",
        15,
        "#ffae70",
    )
    page.save(out)


def audit(renderer, directory, head=False, ss=3):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    results, records = {}, []
    for name in VIEWS:
        frame = renderer.draw((HEAD if head else BODY)[name], ss)
        ref, expected, valid = reference(name, head)
        results[name] = score(ref, frame.beauty, frame.mask, expected, valid, match=match)
        images = [
            Image.fromarray(a)
            for a in (
                ref,
                frame.beauty,
                frame.ink,
                frame.normal,
                delta(frame.mask, expected, valid),
            )
        ]
        records.append((name, *images))
        for im, p in zip(
            images[1:], ("Beauty", "InkLineOnly", "Normal", "SilhouetteDiff"), strict=True
        ):
            im.save(directory / f"{name}_{p}.png")
    report = dict(version=1, ss=ss, views=results, **summarize(results))
    sheet(records, report, "HEAD" if head else "FIGURE", directory / "sheet.png")
    (directory / "score.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def both(renderer, out, ss=3):
    out = Path(out)
    items = {
        folder: audit(renderer, out / folder, head, ss)
        for folder, head in [("body", False), ("face", True)]
    }
    report = {**summarize(items), **items}
    (out / "score.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
