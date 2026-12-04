"""Golden-mesh tests for the ``grid`` operator (DESIGN 5, 10)."""

import numpy as np

from moraine3d.ops import grid
from support.meshes import watertight


def test_grid_golden():
    """``grid``: a flat XZ rectangle at y = 0 facing +Y, vertices shared,
    normals all +Y, open by design as the base for ``extrude``."""
    m = grid.evaluate([], {"size": [2.0, 3.0], "segments": [2, 3]}, None)
    assert len(m.vertices) == 3 * 4
    assert len(m.faces) == 2 * 2 * 3
    s = m.stats()
    assert s["bounds"]["min"] == [-1.0, 0.0, -1.5]
    assert s["bounds"]["max"] == [1.0, 0.0, 1.5]
    assert np.all(m.normals == [0.0, 1.0, 0.0])
    assert not watertight(m)  # open sheet by design
