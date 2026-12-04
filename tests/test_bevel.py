"""Golden-mesh tests for the ``bevel`` operator (DESIGN 5, 10)."""

import numpy as np
import pytest
import trimesh

from moraine3d.core.mesh import degenerate_tri_count, Mesh, tri_cross
from moraine3d.errors import OpError
from moraine3d.ops import bevel, boolean, box, cylinder, transform
from support.meshes import volume, watertight


def test_bevel_chamfers_box():
    """Semantics: width is the distance cut back along each adjacent
    face, and corners resolve as the intersection of their edges'
    chamfer planes. On the unit box at width 0.1 that fixes every
    vertex: the 24 face vertices keep one coordinate at +-0.5 and sit at
    +-(0.5 - width) on the other two; the 8 apexes sit at
    +-(0.5 - width / 2) on all three. The removed volume is the twelve
    edge prisms less what the corner apexes give back."""
    b = box.evaluate([], {}, None)
    width = 0.1
    m = bevel.evaluate([b], {"width": width}, None)
    tm = trimesh.Trimesh(vertices=m.vertices, faces=m.faces, process=False)
    tm.merge_vertices()
    # Edge-plane chamfer: 3 face verts + 1 plane-intersection apex per
    # corner (see bevel docstring) -> 8 * 4 = 32 welded vertices.
    assert len(tm.vertices) == 32
    assert tm.is_watertight
    v = np.asarray(tm.vertices)
    on_face = np.isclose(np.abs(v), 0.5).sum(axis=1)
    assert np.bincount(on_face, minlength=2).tolist() == [8, 24]
    face_verts = np.sort(np.abs(v[on_face == 1]), axis=1)
    assert np.allclose(face_verts, [0.5 - width, 0.5 - width, 0.5], atol=1e-6)
    assert np.allclose(np.abs(v[on_face == 0]), 0.5 - width / 2, atol=1e-6)
    assert tm.volume == pytest.approx(0.946, rel=1e-3)
    s = m.stats()
    assert s["bounds"]["min"] == pytest.approx([-0.5, -0.5, -0.5])


def test_bevel_rejects_multi_segment():
    """``bevel``: ``segments > 1`` is refused as ``not_implemented`` until
    a multi-segment kernel lands behind the same signature (DESIGN 5)."""
    b = box.evaluate([], {}, None)
    with pytest.raises(OpError) as exc:
        bevel.evaluate([b], {"width": 0.05, "segments": 3}, None)
    assert exc.value.code == "not_implemented"


def test_bevel_no_sharp_edge_is_loud():
    """A bevel matching no edge is an actionable error, never a silent
    pass-through (bevel semantics): a wrong angle_min_deg must not read
    as success. The message carries the sharpest convex edge angle — the
    shortest path to the fix."""
    b = box.evaluate([], {}, None)
    with pytest.raises(OpError) as e:
        bevel.evaluate([b], {"width": 0.05, "angle_min_deg": 120.0}, None)
    assert e.value.code == "no_effect"
    assert "90.0" in e.value.message  # box edges meet at 90 deg


def test_bevel_nonconvex_broken_result_is_loud():
    """Post-conditions gate the result (bevel semantics): on non-convex
    input a global half-space trim slices unrelated geometry — the
    volume budget catches it and bevel fails actionably instead of
    emitting a silently broken mesh."""
    # Tall column + long slab in an L: the slab's front-top chamfer
    # plane, extended globally, shears off almost the whole column.
    column = transform.evaluate(
        [box.evaluate([], {"size": [0.3, 10.0, 0.3]}, None)],
        {"translate": [0.15, 5.0, 0.15]},
        None,
    )
    slab = transform.evaluate(
        [box.evaluate([], {"size": [3.0, 0.3, 0.3]}, None)],
        {"translate": [1.5, 0.15, 0.15]},
        None,
    )
    l_shape = boolean.evaluate([column, slab], {"mode": "union"}, None)
    with pytest.raises(OpError) as e:
        bevel.evaluate([l_shape], {"width": 0.03}, None)
    assert e.value.code == "broken_result"
    assert "convex" in e.value.message


def test_bevel_knife_edge_is_loud():
    """A knife edge (adjacent faces meeting at ~180 deg) has no defined
    chamfer plane; bevel must fail actionably instead of cutting with a
    NaN/garbage plane that guts the solid."""
    # Flat tetrahedron: closed, combinatorially manifold (passes the
    # watertight gate), zero volume — every inner edge folds back 180 deg.
    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 0, 1], [0.3, 0, 0.3]], dtype=np.float32
    )
    faces = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]], dtype=np.int32)
    with pytest.raises(OpError) as e:
        bevel.evaluate([Mesh(vertices=verts, faces=faces)], {"width": 0.01}, None)
    assert e.value.code == "degenerate_edge"


def test_bevel_cylinder_rim_with_side_edges_chamfered():
    """Golden cylinder rim (bevel semantics): with angle_min_deg below the
    facet angle 360/segments the side edges are chamfered too and the
    rim chamfers close — watertight, the expected face count, and the
    removed volume inside the chamfer budget."""
    c = cylinder.evaluate([], {"segments": 32}, None)
    width = 0.02
    m = bevel.evaluate([c], {"width": width, "angle_min_deg": 10.0}, None)
    assert len(m.faces) == 548
    assert watertight(m)
    vol_in = 0.5 * 32 * 0.5**2 * np.sin(2 * np.pi / 32) * 1.0
    removed = vol_in - volume(m)
    rim_len = 2 * 32 * 2 * 0.5 * np.sin(np.pi / 32)
    assert removed > width**2 / 2 * rim_len  # at least the two rim chamfers
    assert removed < 4.0 * width**2 * (rim_len + 32 * 1.0)  # the op's budget


def test_bevel_cylinder_rim_at_default_angle_chamfers_rims_only():
    """Golden cylinder rim (bevel semantics): at the default
    angle_min_deg a cylinder keeps its side edges and only the rims are
    chamfered — watertight, the expected face count, the bounds
    unchanged, and the removed volume that of the two rim wedges."""
    c = cylinder.evaluate([], {"segments": 32}, None)
    width = 0.02
    m = bevel.evaluate([c], {"width": width}, None)
    assert len(m.faces) == 334
    assert watertight(m)
    assert degenerate_tri_count(m.vertices, m.faces) == 0
    bounds = m.stats()["bounds"]
    assert bounds["min"] == pytest.approx([-0.5, -0.5, -0.5])
    assert bounds["max"] == pytest.approx([0.5, 0.5, 0.5])
    vol_in = 0.5 * 32 * 0.5**2 * np.sin(2 * np.pi / 32) * 1.0
    rim_len = 2 * 32 * 2 * 0.5 * np.sin(np.pi / 32)
    assert vol_in - volume(m) == pytest.approx(width**2 / 2 * rim_len, rel=0.05)


@pytest.mark.parametrize("width", [0.01, 0.015, 0.02, 0.03])
def test_bevel_chamfers_flat_box_at_any_small_width(width):
    """Exact for convex solids and small widths (bevel semantics): a
    box chamfers at every width below half its shortest edge. Where
    trims meet, edges of no length are collapsed, which moves no
    surface: the result is closed, holds no degenerate triangle, lies
    on the 6 faces and 12 chamfer planes, and removes the twelve edge
    prisms less what the corner apexes give back."""
    size = np.array([1.22, 0.44, 0.25])
    m = bevel.evaluate([box.evaluate([], {"size": size.tolist()}, None)], {"width": width}, None)
    assert watertight(m)
    assert degenerate_tri_count(m.vertices, m.faces) == 0
    normals = tri_cross(m.vertices[m.faces].astype(np.float64))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    assert len(np.unique(np.round(normals, 3), axis=0)) == 18
    removed = width**2 / 2 * 4 * size.sum() - 6 * width**3
    assert volume(m) == pytest.approx(size.prod() - removed, rel=1e-5)
    bounds = m.stats()["bounds"]
    assert bounds["min"] == pytest.approx((-size / 2).tolist())
    assert bounds["max"] == pytest.approx((size / 2).tolist())
