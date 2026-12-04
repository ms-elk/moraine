"""The penetration-depth measure the overlap guard and ``embedded``
share (DESIGN 5.2).
"""

import numpy as np


def test_overlap_depth_is_the_plain_measure_on_a_clean_solid():
    """The depth measure (DESIGN 5.2) reads a residue-free solid's plain
    2V/A: no pass between the geometry and the number, so a band edge
    holds at equality."""
    import manifold3d

    from moraine3d.verify.depth import overlap_depth
    from moraine3d.verify.solids import manifold_measures

    slab = manifold3d.Manifold.cube([1.0, 1.0, 0.01])
    vol, area = manifold_measures(slab)
    assert abs(overlap_depth(slab, vol, area) - 2.0 * vol / area) < 1e-12


def test_overlap_depth_does_not_depend_on_where_or_how_large_the_solid_is():
    """The depth measure (DESIGN 5.2) is the same number for a solid at
    the origin and a hundred meters out, at half a meter and at a
    kilometer: no length in it is near the kernel's resolution, so no
    position or size reaches it."""
    import manifold3d

    from moraine3d.verify.depth import overlap_depth
    from moraine3d.verify.solids import manifold_measures

    box = manifold3d.Manifold.cube([0.4, 0.1, 0.1])
    ell = box + box.rotate([0, 0, 90]).translate([0.1, 0.0, 0.0])
    for shift, scale in [
        ([0.0, 0.0, 0.0], 1.0), ([106.8, 20.1, 123.5], 1.0),
        ([0.0, 0.0, 0.0], 100.0), ([0.0, 0.0, 0.0], 2000.0), ([400.0, 20.0, 450.0], 2000.0),
    ]:
        solid = ell.scale([scale, scale, scale]).translate(shift)
        vol, area = manifold_measures(solid)
        assert abs(overlap_depth(solid, vol, area) / (2.0 * vol / area) - 1.0) < 1e-9, (shift, scale)


def test_overlapping_copy_pairs_matches_brute_force():
    """The chunked copy-pair broad phase returns every unordered pair whose
    boxes come within `inflate` on all axes, i < j, in row-major order —
    identical to the dense formulation it replaces (DESIGN 5.2)."""
    from moraine3d.verify.pairs import overlapping_copy_pairs

    rng = np.random.default_rng(3)
    k = 60
    lo = rng.uniform(0.0, 10.0, size=(k, 3))
    hi = lo + rng.uniform(0.1, 1.5, size=(k, 3))
    for inflate in (0.0, 0.3):
        total, ii, jj = overlapping_copy_pairs(lo, hi, inflate=inflate)
        assert total == k * (k - 1) // 2
        dense = np.all(
            (lo[:, None, :] - inflate <= hi[None, :, :]) & (lo[None, :, :] <= hi[:, None, :] + inflate),
            axis=2,
        )
        ei, ej = np.nonzero(np.triu(dense, k=1))
        assert np.array_equal(ii, ei) and np.array_equal(jj, ej)
