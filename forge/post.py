"""Deterministic CPU NPR post-processing: emissive bloom, washi paper grain, grade, vignette, ink bleed."""

import math

import numpy as np
from scipy.ndimage import gaussian_filter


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


def _vec3(x, low, high, name):
    if not isinstance(x, (list, tuple)) or len(x) != 3:
        raise ValueError(f"{name} requires 3 numbers")
    return tuple(_num(v, low, high, name) for v in x)


def post_settings(raw):
    """Validate and normalize a declarative recipe 'post' block."""
    if raw is None:
        return None
    _only(raw, ("bloom", "paper_grain", "vignette", "grade", "ink_bleed"), "post")
    out = {}
    if "bloom" in raw and raw["bloom"] is not None:
        b = raw["bloom"]
        _only(b, ("strength", "threshold", "radius", "tint"), "post.bloom")
        out["bloom"] = {
            "strength": _num(b.get("strength", 0.45), 0.0, 3.0, "post.bloom.strength"),
            "threshold": _num(b.get("threshold", 0.78), 0.0, 1.0, "post.bloom.threshold"),
            "radius": _num(b.get("radius", 6.0), 0.5, 64.0, "post.bloom.radius"),
            "tint": _vec3(b.get("tint", (1.0, 0.94, 0.82)), 0.0, 2.0, "post.bloom.tint"),
        }
    if "paper_grain" in raw and raw["paper_grain"] is not None:
        g = raw["paper_grain"]
        if type(g) in (int, float):
            out["paper_grain"] = {"strength": _num(g, 0.0, 1.0, "post.paper_grain"), "scale": 1.0}
        else:
            _only(g, ("strength", "scale"), "post.paper_grain")
            out["paper_grain"] = {
                "strength": _num(g.get("strength", 0.08), 0.0, 1.0, "post.paper_grain.strength"),
                "scale": _num(g.get("scale", 1.0), 0.2, 8.0, "post.paper_grain.scale"),
            }
    if "vignette" in raw and raw["vignette"] is not None:
        v = raw["vignette"]
        if type(v) in (int, float):
            out["vignette"] = {"strength": _num(v, 0.0, 1.0, "post.vignette"), "softness": 0.45}
        else:
            _only(v, ("strength", "softness"), "post.vignette")
            out["vignette"] = {
                "strength": _num(v.get("strength", 0.25), 0.0, 1.0, "post.vignette.strength"),
                "softness": _num(v.get("softness", 0.45), 0.05, 1.0, "post.vignette.softness"),
            }
    if "grade" in raw and raw["grade"] is not None:
        gr = raw["grade"]
        _only(gr, ("exposure", "contrast", "saturation", "tint"), "post.grade")
        out["grade"] = {
            "exposure": _num(gr.get("exposure", 1.0), 0.1, 4.0, "post.grade.exposure"),
            "contrast": _num(gr.get("contrast", 1.0), 0.2, 3.0, "post.grade.contrast"),
            "saturation": _num(gr.get("saturation", 1.0), 0.0, 3.0, "post.grade.saturation"),
            "tint": _vec3(gr.get("tint", (1.0, 1.0, 1.0)), 0.2, 2.0, "post.grade.tint"),
        }
    if "ink_bleed" in raw and raw["ink_bleed"] is not None:
        ib = raw["ink_bleed"]
        if type(ib) in (int, float):
            out["ink_bleed"] = {"strength": _num(ib, 0.0, 1.0, "post.ink_bleed"), "radius": 1.2}
        else:
            _only(ib, ("strength", "radius"), "post.ink_bleed")
            out["ink_bleed"] = {
                "strength": _num(ib.get("strength", 0.2), 0.0, 1.0, "post.ink_bleed.strength"),
                "radius": _num(ib.get("radius", 1.2), 0.3, 8.0, "post.ink_bleed.radius"),
            }
    return out


def _deterministic_paper_noise(h, w, scale=1.0):
    """Deterministic multi-octave washi fiber texture in [-1, 1]."""
    y = np.arange(h, dtype=np.float32)[:, None] * (0.18 / scale)
    x = np.arange(w, dtype=np.float32)[None, :] * (0.18 / scale)
    # Deterministic integer hash grid + smooth fiber bands.
    yi = np.arange(h, dtype=np.uint32)[:, None]
    xi = np.arange(w, dtype=np.uint32)[None, :]
    k = xi * np.uint32(172553233) + yi * np.uint32(837914507)
    k ^= k >> np.uint32(16)
    k *= np.uint32(0x7FEB352D)
    k ^= k >> np.uint32(15)
    fine = (k.astype(np.float32) / 4294967296.0) * 2.0 - 1.0
    fiber = 0.5 * np.sin(y * 1.7 + np.sin(x * 0.45)) + 0.5 * np.cos(x * 1.3 + np.cos(y * 0.38))
    return 0.65 * fine + 0.35 * fiber


def apply_post(frame, post):
    """Apply deterministic CPU NPR post-processing to a Frame and return a new Frame."""
    if not post:
        return frame
    from .render import Frame

    img = frame.beauty.astype(np.float32) / 255.0
    h, w, _ = img.shape

    if "bloom" in post and post["bloom"]["strength"] > 0.0:
        b = post["bloom"]
        lum = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
        thr = b["threshold"]
        fg = frame.alpha.astype(np.float32) / 255.0
        mask = np.clip((lum - thr) / max(1e-4, 1.0 - thr), 0.0, 1.0) * fg
        bright = img * mask[..., None]
        rad = b["radius"]
        glow = np.empty_like(bright)
        for ch in range(3):
            g1 = gaussian_filter(bright[..., ch], sigma=rad * 0.5)
            g2 = gaussian_filter(bright[..., ch], sigma=rad * 1.6)
            glow[..., ch] = 0.55 * g1 + 0.45 * g2
        tint = np.asarray(b["tint"], dtype=np.float32)[None, None, :]
        img = img + glow * tint * b["strength"]

    if "ink_bleed" in post and post["ink_bleed"]["strength"] > 0.0:
        ib = post["ink_bleed"]
        ink_mask = 1.0 - (frame.ink.astype(np.float32) / 255.0)
        soft_ink = gaussian_filter(ink_mask, sigma=ib["radius"])
        bleed = np.clip(soft_ink - ink_mask * 0.5, 0.0, 1.0) * ib["strength"]
        ink_col = np.array([30.0 / 255.0, 17.0 / 255.0, 12.0 / 255.0], dtype=np.float32)
        img = img * (1.0 - bleed[..., None]) + ink_col[None, None, :] * bleed[..., None]

    if "grade" in post:
        gr = post["grade"]
        img = img * gr["exposure"]
        img = (img - 0.5) * gr["contrast"] + 0.5
        gray = (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2])[..., None]
        img = gray + (img - gray) * gr["saturation"]
        img = img * np.asarray(gr["tint"], dtype=np.float32)[None, None, :]

    if "paper_grain" in post and post["paper_grain"]["strength"] > 0.0:
        pg = post["paper_grain"]
        n = _deterministic_paper_noise(h, w, scale=pg["scale"])
        warm = np.array([0.85, 1.0, 1.0], dtype=np.float32)[None, None, :]
        img = img + n[..., None] * warm * (pg["strength"] * 0.14)

    if "vignette" in post and post["vignette"]["strength"] > 0.0:
        vg = post["vignette"]
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        r = np.sqrt(xx * xx + yy * yy)
        edge = np.clip((r - (1.0 - vg["softness"])) / max(1e-4, vg["softness"]), 0.0, 1.0)
        edge = edge * edge * (3.0 - 2.0 * edge)
        img = img * (1.0 - vg["strength"] * edge[..., None])

    beauty_u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
    return Frame(beauty_u8, frame.ink, frame.normal, frame.alpha)
