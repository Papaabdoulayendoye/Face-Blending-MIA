import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .landmarks import LandmarkDetector
from ..utils.common import (
    ensure_dir,
    face_mask_from_landmarks,
    get_delaunay_triangles,
    load_image_rgb,
    save_image_rgb,
    set_seed,
    warp_triangle,
)


def sample_weights(k: int, mode: str = "uniform") -> List[float]:
    if mode == "uniform":
        w = np.ones(k, dtype=np.float32)
    elif mode == "dominant":
        # one dominant contributor
        idx = random.randrange(k)
        w = np.full(k, 0.3 / (k - 1), dtype=np.float32)
        w[idx] = 0.7
    elif mode == "dirichlet":
        alpha = np.ones(k, dtype=np.float32)
        w = np.random.dirichlet(alpha)
    else:
        raise ValueError(f"Unknown weight mode: {mode}")
    w = w / np.sum(w)
    return w.tolist()


def resize_with_aspect(img: np.ndarray, size: int = 224) -> np.ndarray:
    h, w = img.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    # center pad
    out = np.zeros((size, size, 3), dtype=img.dtype)
    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    out[y0:y0+new_h, x0:x0+new_w] = img_resized
    return out


def blend_k_images(
    img_paths: List[str],
    detector: LandmarkDetector,
    image_size: int = 224,
    weights: Optional[List[float]] = None,
    method: str = "multiband",  # "alpha" | "multiband"
    multiband_levels: int = 4,
    color_correction: bool = True,
) -> Tuple[np.ndarray, Dict]:
    """
    Returns (img_rgb_uint8, metadata)
    """
    assert len(img_paths) >= 2
    imgs = []
    lms = []

    for p in img_paths:
        img = load_image_rgb(p)
        img = resize_with_aspect(img, image_size)
        lm = detector.get_landmarks(img)
        if lm is None:
            raise RuntimeError(f"Landmarks not found for {p}")
        imgs.append(img.astype(np.float32) / 255.0)
        lms.append(lm)

    k = len(imgs)
    if weights is None:
        weights = sample_weights(k, mode="uniform")

    weights = np.array(weights, dtype=np.float32)
    weights = weights / weights.sum()

    # average (weighted) shape as target
    target_pts = np.zeros_like(lms[0], dtype=np.float32)
    for i in range(k):
        target_pts += weights[i] * lms[i]

    h, w = image_size, image_size
    tris = get_delaunay_triangles(target_pts, w, h)

    # warp all donors to target geometry first
    warped_imgs = []
    for i in range(k):
        warp_img = np.zeros((h, w, 3), dtype=np.float32)
        for (a, b, c) in tris:
            t_dst = np.array([target_pts[a], target_pts[b], target_pts[c]], dtype=np.float32)
            t_src = np.array([lms[i][a], lms[i][b], lms[i][c]], dtype=np.float32)
            warp_triangle(imgs[i], warp_img, t_src, t_dst)
        warped_imgs.append(warp_img)

    # optional simple photometric color correction per donor (match to weighted reference)
    mask = face_mask_from_landmarks((w, h), target_pts)
    if color_correction:
        ref = np.zeros_like(warped_imgs[0])
        for i in range(k):
            ref += weights[i] * warped_imgs[i]
        ref_mean = np.maximum(1e-6, (ref * mask).sum(axis=(0, 1)) / np.maximum(1e-6, mask.sum(axis=(0, 1))))
        ref_std = np.sqrt(np.maximum(1e-6, (((ref - ref_mean) * mask) ** 2).sum(axis=(0, 1)) / np.maximum(1e-6, mask.sum(axis=(0, 1)))))
        for i in range(k):
            cur = warped_imgs[i]
            cur_mean = np.maximum(1e-6, (cur * mask).sum(axis=(0, 1)) / np.maximum(1e-6, mask.sum(axis=(0, 1))))
            cur_std = np.sqrt(np.maximum(1e-6, (((cur - cur_mean) * mask) ** 2).sum(axis=(0, 1)) / np.maximum(1e-6, mask.sum(axis=(0, 1)))))
            warped_imgs[i] = (cur - cur_mean) * (ref_std / cur_std) + ref_mean
            warped_imgs[i] = np.clip(warped_imgs[i], 0.0, 1.0)

    # blend
    if method == "multiband":
        from ..utils.common import multiband_blend_k
        out = multiband_blend_k(warped_imgs, weights, mask, levels=max(2, multiband_levels))
    elif method == "alpha":
        out = np.zeros((h, w, 3), dtype=np.float32)
        for i in range(k):
            out += weights[i] * warped_imgs[i]
        out = out * mask
    else:
        raise ValueError(f"Unknown blending method: {method}")

    out_img = np.clip(out * 255.0, 0, 255).astype(np.uint8)

    meta = {
        "donors": [str(Path(p).name) for p in img_paths],
        "weights": weights.tolist(),
        "image_size": image_size,
        "triangles": len(tris),
        "method": method,
        "multiband_levels": int(multiband_levels),
        "color_correction": bool(color_correction),
    }
    return out_img, meta
