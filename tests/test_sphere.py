"""Golden-mesh tests for the ``sphere`` operator (DESIGN 5, 10)."""

import numpy as np
import pytest

from moraine3d.ops import sphere
from support.meshes import volume, watertight


def test_sphere_golden():
    """Semantics: a UV sphere of ``segments`` longitude and ``rings``
    latitude divisions with pole fans and quad bands — every cross
    section is the inscribed polygon and every band a frustum of the
    inscribed pyramid, so the volume is exact, not an approximation of
    4/3 pi r^3."""
    radius, seg, rings = 0.5, 32, 16
    m = sphere.evaluate([], {"radius": radius, "segments": seg, "rings": rings}, None)
    assert len(m.vertices) == (rings - 1) * seg + 2
    assert len(m.faces) == 2 * seg + (rings - 2) * 2 * seg
    lat = np.arange(rings + 1) * (np.pi / rings)
    r, y = radius * np.sin(lat), radius * np.cos(lat)
    h = y[:-1] - y[1:]
    frusta = np.sum(h / 3.0 * (r[:-1] ** 2 + r[:-1] * r[1:] + r[1:] ** 2))
    polygon_factor = 0.5 * seg * np.sin(2.0 * np.pi / seg)
    assert volume(m) == pytest.approx(polygon_factor * frusta, rel=1e-5)
    assert watertight(m)
    # Smooth shading: normals equal normalized positions.
    n = m.vertices / np.linalg.norm(m.vertices, axis=1, keepdims=True)
    assert np.allclose(n, m.normals, atol=1e-6)
