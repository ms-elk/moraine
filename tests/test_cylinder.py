"""Golden-mesh tests for the ``cylinder`` operator (DESIGN 5, 10)."""

import numpy as np
import pytest

from moraine3d.ops import cylinder
from support.meshes import volume, watertight


def test_cylinder_golden():
    """``cylinder``: a Y-axis cylinder centered at the origin, smooth
    shared-ring sides and hard fan-closed caps, so the vertex and face
    counts, the bounds, and the exact prism volume of the inscribed
    32-gon follow from the semantics."""
    m = cylinder.evaluate([], {"radius": 0.5, "height": 2.0, "segments": 32}, None)
    assert len(m.vertices) == 2 * 32 + 2 * (32 + 1)
    assert len(m.faces) == 2 * 32 + 2 * 32
    s = m.stats()
    assert s["bounds"]["min"] == [-0.5, -1.0, -0.5]
    assert s["bounds"]["max"] == [0.5, 1.0, 0.5]
    # Exact prism volume of the inscribed 32-gon.
    expected = 0.5 * 32 * 0.5**2 * np.sin(2 * np.pi / 32) * 2.0
    assert volume(m) == pytest.approx(expected, rel=1e-5)
    assert watertight(m)
