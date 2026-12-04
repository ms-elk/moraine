"""The surface-distance kernel under ``contact`` and ``clearance``."""

import numpy as np


def _tri_pairs_dist(tri_a, tri_b):
    from moraine3d.verify.distance import tri_pair_dist

    A = np.asarray([tri_a], dtype=np.float64)
    B = np.asarray([tri_b], dtype=np.float64)
    return float(tri_pair_dist(A, B)[0])


def test_kernel_degenerate_triangles_finite():
    """A degenerate triangle still yields its true, finite distance — a
    repeated-vertex sliver has edges and vertices even without an
    interior, and a fully collapsed one is a point."""
    sliver = [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    tri = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    d = _tri_pairs_dist(sliver, tri)
    assert np.isfinite(d) and abs(d - 1.0) < 1e-12

    point = [[2.0, 0.0, 0.0]] * 3
    d = _tri_pairs_dist(point, tri)
    assert np.isfinite(d) and abs(d - 1.0) < 1e-12


def test_kernel_parallel_edges():
    """Exactly parallel and near-parallel edge pairs report the true
    separation; the apexes point away so no other feature comes closer."""
    a = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, -5.0, 0.0]]
    b = [[0.0, 0.5, 0.0], [10.0, 0.5, 0.0], [5.0, 5.5, 0.0]]
    d = _tri_pairs_dist(a, b)
    assert np.isfinite(d) and abs(d - 0.5) < 1e-12
    # And a near-parallel skew pair (1e-9 rad) stays stable.
    b_skew = [[0.0, 0.5, 0.0], [10.0, 0.5 + 1e-8, 0.0], [5.0, 5.5, 0.0]]
    d = _tri_pairs_dist(a, b_skew)
    assert np.isfinite(d) and abs(d - 0.5) < 1e-6


def test_kernel_needle_pierce():
    """The pierce clamp at triangle level: a needle crossing a big face has
    every feature distance large and true distance 0."""
    needle = [[0.05, -1.0, 0.0], [-0.05, 1.0, 0.0], [0.0, 1.0, 0.05]]
    face = [[-5.0, 0.0, -5.0], [5.0, 0.0, -5.0], [0.0, 0.0, 5.0]]
    assert _tri_pairs_dist(needle, face) == 0.0


def test_kernel_cell_cap_survives_giant_triangle():
    """Broad-phase soundness holds under extreme extent ratios: the
    registration cap must degrade the grid, never silently break it — a
    touching pair beside a ~1e6 m triangle is still found (int64 span
    products would wrap and report the pair as clear)."""
    from moraine3d.verify.distance import min_candidate_distance

    giant = np.array(
        [[[-1e6, 0.0, -1e6], [1e6, 0.0, -1e6], [0.0, 0.0, 1e6]]]
    )
    speck = np.array([[[0.0, 0.0, 0.0], [1e-3, 0.0, 0.0], [0.0, 0.0, 1e-3]]])
    # 51 mm-scale triangles far from everything pin the median extent low.
    chaff = speck + np.array([100.0, 50.0, 100.0]) + np.arange(51)[:, None, None]
    ta = np.concatenate([giant, chaff])
    d = min_candidate_distance(ta, speck, 1e-5)
    assert d is not None and d <= 1e-9


def test_kernel_grid_matches_bruteforce():
    """Broad-phase soundness: on seeded random soups the grid join must
    reproduce the full cross-product minimum whenever that minimum is
    within the inflation — including at a 100 m coordinate offset
    (float64 kernel; DESIGN 5.2)."""
    from moraine3d.verify.distance import min_candidate_distance, tri_pair_dist

    rng = np.random.default_rng(7)
    for offset in (0.0, 100.0):
        base_a = rng.uniform(0.0, 1.0, (40, 3)) + offset
        base_b = rng.uniform(0.3, 1.3, (40, 3)) + offset
        ta = base_a[:, None, :] + rng.uniform(-0.15, 0.15, (40, 3, 3))
        tb = base_b[:, None, :] + rng.uniform(-0.15, 0.15, (40, 3, 3))
        ia, ib = np.repeat(np.arange(40), 40), np.tile(np.arange(40), 40)
        brute = float(tri_pair_dist(ta[ia], tb[ib]).min())
        inflate = max(brute, 0.05)
        got = min_candidate_distance(ta, tb, inflate)
        assert got is not None and abs(got - brute) < 1e-12, offset
