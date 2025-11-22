import os
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)


def load_image_rgb(path: str) -> np.ndarray:
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


def save_image_rgb(path: str, img_rgb: np.ndarray):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ensure_dir(os.path.dirname(path))
    cv2.imwrite(path, img_bgr)


def get_delaunay_triangles(points: np.ndarray, width: int, height: int) -> List[Tuple[int, int, int]]:
    """
    Build Delaunay triangulation on given points and return list of triangle indices.
    points: (N, 2) float array
    """
    rect = (0, 0, width, height)
    subdiv = cv2.Subdiv2D(rect)
    for p in points:
        subdiv.insert((float(p[0]), float(p[1])))
    triangle_list = subdiv.getTriangleList()

    def find_index(pts: np.ndarray, p: Tuple[float, float]) -> int:
        d = np.sum((pts - np.array(p))**2, axis=1)
        return int(np.argmin(d))

    tris_idx = []
    for t in triangle_list:
        x1, y1, x2, y2, x3, y3 = t
        # discard triangles outside the image
        if min(x1, x2, x3) < 0 or min(y1, y2, y3) < 0 or max(x1, x2, x3) >= width or max(y1, y2, y3) >= height:
            continue
        i = find_index(points, (x1, y1))
        j = find_index(points, (x2, y2))
        k = find_index(points, (x3, y3))
        if i != j and j != k and i != k:
            tris_idx.append((i, j, k))
    # deduplicate
    tris_idx = list(dict.fromkeys(tuple(sorted(t)) for t in tris_idx))
    return tris_idx


def warp_triangle(src: np.ndarray, dst: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray):
    """
    Warp a triangular region from src to dst according to affine transform from t_src -> t_dst.
    t_src, t_dst: (3,2) float arrays
    """
    r1 = cv2.boundingRect(t_src.astype(np.float32))
    r2 = cv2.boundingRect(t_dst.astype(np.float32))

    t1_rect = np.array([[t_src[0][0] - r1[0], t_src[0][1] - r1[1]],
                        [t_src[1][0] - r1[0], t_src[1][1] - r1[1]],
                        [t_src[2][0] - r1[0], t_src[2][1] - r1[1]]], dtype=np.float32)
    t2_rect = np.array([[t_dst[0][0] - r2[0], t_dst[0][1] - r2[1]],
                        [t_dst[1][0] - r2[0], t_dst[1][1] - r2[1]],
                        [t_dst[2][0] - r2[0], t_dst[2][1] - r2[1]]], dtype=np.float32)

    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(t2_rect), (1.0, 1.0, 1.0), 16, 0)

    img1_rect = src[r1[1]:r1[1]+r1[3], r1[0]:r1[0]+r1[2]]

    size = (r2[2], r2[3])
    warp_mat = cv2.getAffineTransform(t1_rect, t2_rect)
    img2_rect = cv2.warpAffine(img1_rect, warp_mat, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    dst_slice = dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]]
    dst_slice *= (1 - mask)
    dst_slice += img2_rect * mask
    dst[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = dst_slice


def face_mask_from_landmarks(shape: Tuple[int, int], points: np.ndarray) -> np.ndarray:
    hull = cv2.convexHull(points.astype(np.float32))
    mask = np.zeros((shape[1], shape[0], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, hull.astype(np.int32), (1.0, 1.0, 1.0))
    return mask


# ---- Multiband (Laplacian pyramid) utilities ----

def build_gaussian_pyramid(img: np.ndarray, levels: int) -> list:
    pyr = [img.astype(np.float32)]
    for _ in range(1, levels):
        img = cv2.pyrDown(img)
        pyr.append(img.astype(np.float32))
    return pyr


def build_laplacian_pyramid(img: np.ndarray, levels: int) -> list:
    gp = build_gaussian_pyramid(img, levels)
    lp = []
    for i in range(levels - 1):
        size = (gp[i].shape[1], gp[i].shape[0])
        up = cv2.pyrUp(gp[i + 1], dstsize=size)
        lp.append(gp[i] - up)
    lp.append(gp[-1])  # last level
    return lp


def reconstruct_from_laplacian(lp: list) -> np.ndarray:
    img = lp[-1]
    for i in range(len(lp) - 2, -1, -1):
        size = (lp[i].shape[1], lp[i].shape[0])
        img = cv2.pyrUp(img, dstsize=size)
        img = img + lp[i]
    return img


def multiband_blend_k(warped_imgs: list, weights: np.ndarray, mask: np.ndarray, levels: int) -> np.ndarray:
    """Blend k warped images using Laplacian pyramids with a single soft mask.
    warped_imgs: list of HxWx3 float32 in [0,1]
    weights: (k,) normalized
    mask: HxWx3 float32 in [0,1]
    """
    h, w = mask.shape[:2]
    # Gaussian pyramid for mask (single-channel replicated)
    mask_gray = mask[..., :1]
    gp_mask = build_gaussian_pyramid(mask_gray, levels)

    # Laplacian pyramids for each donor
    lps = [build_laplacian_pyramid(img, levels) for img in warped_imgs]

    # Weighted sum per level
    blended_lp = []
    for level in range(levels):
        accum = np.zeros_like(lps[0][level])
        m = gp_mask[level]
        if m.ndim == 2:
            m = m[..., None]
        for i, lp in enumerate(lps):
            accum += weights[i] * (lp[level] * m)
        blended_lp.append(accum)

    out = reconstruct_from_laplacian(blended_lp)
    out = np.clip(out, 0.0, 1.0)
    return out
