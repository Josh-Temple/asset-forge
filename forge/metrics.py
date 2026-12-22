"""Isolated reference-side measurement. No model or rendering imports."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
PAPER = np.array([254, 206, 169], np.float32)
VIEWS = ("front", "side", "back")


def reference(view, head=False):
    if view not in VIEWS:
        raise ValueError("Unknown view")
    name = f"face_{view}_hi" if head else view
    with Image.open(ROOT / "ref" / "crops" / f"{name}.png") as im:
        image = np.array(im.convert("RGB"))
    h, w = image.shape[:2]
    if (w, h) != ((444, 444) if head else (280, 544)):
        raise ValueError(f"Unexpected crop dimensions for {name}")
    y, x = np.ogrid[:h, :w]
    valid = np.ones((h, w), bool)
    if head and view == "side":
        valid &= ~((x >= 280) & (y < 90) & ((x >= 320) | (y < 55))) & (y < 369)
    elif head and view == "back":
        valid &= (x >= 42) & (x < 390) & ~((x < 150) & (y < 36)) & ~((x < 200) & (y < 19))
    elif not head:
        valid &= (y < 530) | (np.abs(x - 140) < 33)
    fg = (np.linalg.norm(image - PAPER, axis=2) > 42) & valid
    # Mirror the lower edge to close the neckline at the edge of a portrait.
    if head:
        stop = 369 if view == "side" else 444
        fg[:stop] = ndi.binary_fill_holes(np.concatenate([fg[:stop], fg[:stop][::-1]]))[:stop]
    else:
        fg = ndi.binary_fill_holes(fg)
    groups, _ = ndi.label(fg, structure=np.ones((3, 3)))
    return image, fg & (np.bincount(groups.ravel())[groups] >= 8), valid


def edges(image, valid):
    lum = image.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    gx = ndi.gaussian_filter(lum, 0.95, order=(0, 1))
    gy = ndi.gaussian_filter(lum, 0.95, order=(1, 0))
    g = np.hypot(gx, gy)
    y, x = np.nonzero((g >= 13) & ndi.binary_erosion(valid, iterations=2))
    v = g[y, x]
    dx, dy = gx[y, x] / v, gy[y, x] / v
    peak = (v >= ndi.map_coordinates(g, (y + dy, x + dx), order=1)) & (
        v > ndi.map_coordinates(g, (y - dy, x - dx), order=1)
    )
    result = np.zeros_like(valid)
    result[y[peak], x[peak]] = True
    return result


def _matches(a, b, ma, mb, radius):
    # Evaluate just the disk, using integer L1 in RGB and no texture resampling.
    h, w = ma.shape
    a, b = a.astype(np.int16), b.astype(np.int16)
    best = np.full(ma.shape, 765, np.int16)
    for j in range(-radius, radius + 1):
        for i in range(-radius, radius + 1):
            if i * i + j * j > radius * radius or abs(i) >= w or abs(j) >= h:
                continue
            src = np.s_[max(0, j) : min(h, h + j), max(0, i) : min(w, w + i)]
            dst = np.s_[max(0, -j) : min(h, h - j), max(0, -i) : min(w, w - i)]
            d = np.abs(a[src] - b[dst])
            np.minimum(
                best[src], d[:, :, 0] + d[:, :, 1] + d[:, :, 2], where=mb[dst], out=best[src]
            )
    return 1 - float(np.maximum(0, best[ma] - 18).mean()) / 747


def score(ref, rendered, mask, expected, valid, *, match=_matches):
    if (
        valid.ndim != 2
        or any(a.shape != valid.shape or a.dtype != np.bool_ for a in (mask, expected, valid))
        or any(a.shape != valid.shape + (3,) or a.dtype != np.uint8 for a in (ref, rendered))
    ):
        raise ValueError("Expected matching uint8 RGB images and boolean masks")
    h = valid.shape[0]
    m1, m2 = expected & valid, mask & valid
    union = m1 | m2
    if not m1.any() or not m2.any():
        raise ValueError("Empty foreground")
    iou = float((m1 & m2).sum() / union.sum())
    error = (ndi.distance_transform_edt(~m1) > h * 0.01) | (
        ndi.distance_transform_edt(~m2) > h * 0.01
    )
    tolerant = 1 - float((union & error).sum() / union.sum())
    radius = round(0.015 * h)
    color = 0.5 * (match(ref, rendered, m1, m2, radius) + match(rendered, ref, m2, m1, radius))
    exact = 1 - float(np.abs(ref[union].astype(float) - rendered[union]).mean()) / 255
    e1, e2 = edges(ref, valid), edges(rendered, valid)
    ink = f1 = 0.0
    if e1.any() and e2.any():
        d1 = ndi.distance_transform_edt(~e2)[e1]
        d2 = ndi.distance_transform_edt(~e1)[e2]
        p, r = float((d2 <= 2).mean()), float((d1 <= 2).mean())
        f1 = 2 * p * r / (p + r) if p + r else 0.0

        def loss(d):
            return float(np.mean(np.clip((d / h - 0.0075) / 0.0525, 0.0, 1.0) ** 2))

        ink = 1 - 0.5 * (loss(d1) + loss(d2))
    return dict(
        score=10 * iou + 30 * (tolerant + color + ink),
        strict=40 * iou + 30 * (exact + f1),
        iou=iou,
        tolerant_iou=tolerant,
        local_color=color,
        ink=ink,
        aligned_color=exact,
        edge_f1_2px=f1,
        reference_edges=int(e1.sum()),
        render_edges=int(e2.sum()),
    )
