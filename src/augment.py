"""Training-time image variation (numpy + Pillow only, so it is easy to test).

Photometric changes (brightness, contrast, saturation, blur) touch the photo only. Geometric
changes (small rotation, scale, shift) move photo and mask together; the mask uses nearest-
neighbour resampling so it stays 0/1. No flips: left-right anatomy matters.
If a geometric change would push too much of the labelled organ out of the frame, it is skipped.
"""
import math

import numpy as np
from PIL import Image, ImageFilter

from src.preprocess import blank_rows_from


def photometric(img, rng, brightness=0.2, contrast=0.2, saturation=0.2, blur_prob=0.3):
    """img: (H, W, 3) float32 in [0, 1]. Returns a new array in [0, 1]."""
    out = img.astype(np.float32).copy()
    out = out * rng.uniform(1 - brightness, 1 + brightness)
    mean = out.mean()
    out = (out - mean) * rng.uniform(1 - contrast, 1 + contrast) + mean
    gray = out.mean(axis=2, keepdims=True)
    out = gray + (out - gray) * rng.uniform(1 - saturation, 1 + saturation)
    out = np.clip(out, 0.0, 1.0)
    if rng.random() < blur_prob:
        pil = Image.fromarray((out * 255).astype(np.uint8))
        pil = pil.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.5)))
        out = np.asarray(pil, dtype=np.float32) / 255.0
    return out


def geometric(img, mask, angle_deg=0.0, scale=1.0, tx=0.0, ty=0.0):
    """Rotate by angle_deg and scale about the centre, then shift by (tx, ty) pixels.
    img: (H, W, 3) float [0, 1]; mask: (H, W) float 0/1. Empty areas become black / 0."""
    h, w = mask.shape
    cx, cy = w / 2.0, h / 2.0
    th = math.radians(angle_deg)
    cos, sin = math.cos(th), math.sin(th)
    # PIL wants the INVERSE map: for each output pixel, where to read from in the input
    a, b = cos / scale, sin / scale
    d, e = -sin / scale, cos / scale
    c = cx - (cos * (cx + tx) + sin * (cy + ty)) / scale
    f = cy - (-sin * (cx + tx) + cos * (cy + ty)) / scale
    data = (a, b, c, d, e, f)
    pil_img = Image.fromarray((img * 255).round().astype(np.uint8))
    pil_msk = Image.fromarray((mask * 255).round().astype(np.uint8))
    img2 = pil_img.transform((w, h), Image.AFFINE, data, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    msk2 = pil_msk.transform((w, h), Image.AFFINE, data, resample=Image.NEAREST, fillcolor=0)
    return (np.asarray(img2, dtype=np.float32) / 255.0,
            (np.asarray(msk2, dtype=np.float32) > 127).astype(np.float32))


def augment(img, mask, rng, cfg, blank_from_row=None):
    """Photometric -> re-blank the strip -> geometric (with a keep-the-organ check).
    Returns (img, mask, geometry_applied)."""
    img = photometric(img, rng, cfg.get("brightness", 0.2), cfg.get("contrast", 0.2),
                      cfg.get("saturation", 0.2), cfg.get("blur_prob", 0.3))
    img = blank_rows_from(img, blank_from_row)          # contrast changes must not un-black the strip
    applied = False
    if rng.random() < cfg.get("geo_prob", 0.8):
        ang = rng.uniform(-cfg.get("rotate", 10.0), cfg.get("rotate", 10.0))
        scl = rng.uniform(1 - cfg.get("scale", 0.1), 1 + cfg.get("scale", 0.1))
        h, w = mask.shape
        sh = cfg.get("shift", 0.05)
        tx, ty = rng.uniform(-sh, sh) * w, rng.uniform(-sh, sh) * h
        img2, mask2 = geometric(img, mask, ang, scl, tx, ty)
        before, after = mask.sum(), mask2.sum()
        if before == 0 or after >= cfg.get("keep_min_area", 0.6) * before:
            img, mask, applied = img2, mask2, True
    return img, mask, applied
