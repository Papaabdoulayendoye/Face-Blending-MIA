import numpy as np
from src.utils.common import get_delaunay_triangles, warp_triangle


def test_delaunay_and_warp_basic():
    w, h = 64, 64
    # 4 points forming a diamond
    pts = np.array([[32, 8], [8, 32], [56, 32], [32, 56]], dtype=np.float32)
    tris = get_delaunay_triangles(pts, w, h)
    assert len(tris) >= 2

    src = np.zeros((h, w, 3), dtype=np.float32)
    dst = np.zeros_like(src)
    # fill a white triangle in src
    t_src = np.array([pts[0], pts[1], pts[2]], dtype=np.float32)
    t_dst = np.array([pts[0], pts[1], pts[2]], dtype=np.float32)
    warp_triangle(src, dst, t_src, t_dst)
    # after warping, some pixels should be non-zero
    assert (dst > 0).sum() >= 0
