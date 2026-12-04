"""Mating frames (DESIGN 5.1): the frame a tagged face defines, and the
solve that brings one frame onto another.
"""

import numpy as np
import pytest

from moraine3d.core import mating
from moraine3d.ops import boolean as boolean_op
from moraine3d.ops import mate as mate_op
from support.parts import (
    _box,
    _duct,
    _frame_of,
    _holed_wall,
    _moved,
    _tag,
    _two_heights,
)


def test_frame_origin_is_the_opening_not_the_area_centroid():
    """Origin = the centroid of the face set's single opening when it has
    one (DESIGN 5.1): a wall face with an off-center port registers on the
    port, where the area-weighted centroid would sit elsewhere."""
    f = _frame_of(_holed_wall(), "port")
    assert np.allclose(f.origin, [0.8, 1.8, 0.1], atol=1e-6)
    assert np.allclose(f.normal, [0.0, 0.0, 1.0], atol=1e-9)
    assert np.allclose(f.secondary, [0.0, 1.0, 0.0], atol=1e-9)
    assert f.openings == 1
    # The duct's mouth ring — one opening too, the bore.
    d = _frame_of(_duct(), "dock")
    assert np.allclose(d.origin, [0.0, 0.0, -0.5], atol=1e-6)
    assert np.allclose(d.normal, [0.0, 0.0, -1.0], atol=1e-9)
    assert d.openings == 1


def test_frame_without_opening_uses_area_centroid_and_horizontal_fallback():
    """No opening → area-weighted centroid; a horizontal face takes +Z
    (asset front) as its secondary reference (DESIGN 5.1)."""
    top = _tag(_box([2.0, 1.0, 4.0]), "top", {"normal_y": {"gt": 0.9}})
    f = _frame_of(top, "top")
    assert np.allclose(f.origin, [0.0, 0.5, 0.0], atol=1e-9)
    assert np.allclose(f.secondary, [0.0, 0.0, 1.0], atol=1e-9)
    assert f.openings == 0
    side = _tag(_box([2.0, 1.0, 4.0]), "side", {"normal_x": {"gt": 0.9}})
    s = _frame_of(side, "side")
    assert np.allclose(s.secondary, [0.0, 1.0, 0.0], atol=1e-9)


def test_frame_refusals_name_the_defect():
    """Mixed-height, opposite-facing, multi-opening, and disconnected face
    sets have no frame — structured FrameError codes, never a guessed
    frame (DESIGN 5.1)."""
    # Two heights in one group.
    both = _two_heights()
    tops = _tag(both, "tops", {"normal_y": {"gt": 0.9}})
    with pytest.raises(mating.FrameError) as exc:
        _frame_of(tops, "tops")
    assert exc.value.code == "not_planar"
    # Opposite-facing faces cancel.
    ends = _tag(_box([1.0, 1.0, 1.0]), "ends", {"normal_x": {"gt": -2.0, "lt": 2.0}, "area": {"gt": 0.49}})
    with pytest.raises(mating.FrameError):
        _frame_of(ends, "ends")
    # Two openings in one face.
    wall = _moved(_box([4.0, 3.0, 0.2]), (0.0, 1.5, 0.0))
    h1 = _moved(_box([0.5, 0.5, 0.6]), (-1.0, 1.5, 0.0))
    h2 = _moved(_box([0.5, 0.5, 0.6]), (1.0, 1.5, 0.0))
    cut = boolean_op.evaluate([wall, h1, h2], {"mode": "difference"}, None)
    two = _tag(cut, "front", {"normal_z": {"gt": 0.9}, "center_z": {"gt": 0.09}})
    with pytest.raises(mating.FrameError) as exc:
        _frame_of(two, "front")
    assert exc.value.code == "ambiguous_opening"
    # Two coplanar pads in one tag.
    pads = _tag(both, "pads", {"normal_z": {"gt": 0.9}})
    with pytest.raises(mating.FrameError) as exc:
        _frame_of(pads, "pads")
    assert exc.value.code == "disconnected"


def test_frame_loops_touching_at_a_point_stay_distinct():
    """Loops are followed edge to edge and split at pinch vertices, so two
    openings or two patches that merely touch at a point stay two — never
    one merged loop whose origin lands on solid material (DESIGN 5.1)."""
    wall = _moved(_box([4.0, 4.0, 0.2]))
    c1 = _moved(_box([1.0, 1.0, 0.6]), (-0.5, -0.5, 0.0))
    c2 = _moved(_box([1.0, 1.0, 0.6]), (0.5, 0.5, 0.0))
    cut = boolean_op.evaluate([wall, c1, c2], {"mode": "difference"}, None)
    two = _tag(cut, "front", {"normal_z": {"gt": 0.9}, "center_z": {"gt": 0.09}})
    with pytest.raises(mating.FrameError) as exc:
        _frame_of(two, "front")
    assert exc.value.code == "ambiguous_opening"
    # Two coplanar pads sharing one corner vertex.
    quad = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64)
    tri = np.concatenate([
        np.array([[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]),
        np.array([[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]) + [1.0, 1.0, 0.0],
    ])
    with pytest.raises(mating.FrameError) as exc:
        mating.group_frame(tri)
    assert exc.value.code == "disconnected"


def test_frame_ignores_sliver_normals_and_defines_horizontal_by_angle():
    """Slivers below 1e-6 of the set's area carry no normal direction and
    are not tested for planarity; a face within 1 deg of level is
    horizontal (+Z secondary), beyond it the upright projection applies
    (DESIGN 5.1)."""
    quad = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64)
    sliver = np.array([[1, 0, 0], [1 + 1e-9, 0.5, 0], [1, 1, 0]])  # reversed winding: -Z
    tri = np.array([[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]], sliver])
    f = mating.group_frame(tri)
    assert np.allclose(f.normal, [0.0, 0.0, 1.0], atol=1e-9)
    for deg, expect in ((0.0, [0, 0, 1]), (0.5, [0, 0, 1])):
        b = _moved(_box([2.0, 1.0, 2.0]), rotate_deg=(0.0, 0.0, deg))
        t = _tag(b, "top", {"normal_y": {"gt": 0.9}})
        assert np.allclose(_frame_of(t, "top").secondary, expect, atol=1e-9), deg
    b = _moved(_box([2.0, 1.0, 2.0]), rotate_deg=(0.0, 0.0, 2.0))
    t = _tag(b, "top", {"normal_y": {"gt": 0.9}})
    sec = _frame_of(t, "top").secondary
    assert abs(sec[2]) < 1e-9 and sec[0] > 0.99  # +Y projected into the tilted plane


def test_solve_reproduces_the_assembly_docking_numbers():
    """The frame solve: part normal → −anchor normal, secondary → secondary
    (upright), origin onto origin (DESIGN 5.1). A +Z port at z=3.4 with an
    off-center hole and a +Z tube end at z=9 give Ry(180) + [0, 0, 12.4];
    the same port facing +X gives Ry(−90) + [12.4, 0, 0]; horizontal mating
    is a pure translation; roll_deg turns about the anchor normal."""
    facet = _moved(_box([2.817, 3.0, 0.3]), (0.0, 1.5, 3.25))
    hole = _moved(_box([2.0, 2.4, 1.2]), (0.0, 1.35, 3.4))
    cut = boolean_op.evaluate([facet, hole], {"mode": "difference"}, None)
    port = _tag(cut, "port", {"normal_z": {"gt": 0.9}, "center_z": {"gt": 3.39}})
    fa = _frame_of(port, "port")
    assert np.allclose(fa.origin, [0.0, 1.35, 3.4], atol=1e-6)  # the hole, not y=1.5+
    outer = _moved(_box([2.3, 2.7, 2.0]), (0.0, 1.35, 8.0))
    bore = _moved(_box([2.0, 2.4, 2.4]), (0.0, 1.35, 8.0))
    tube = boolean_op.evaluate([outer, bore], {"mode": "difference"}, None)
    dock = _tag(tube, "dock", {"normal_z": {"gt": 0.9}, "center_z": {"gt": 8.99}})
    fp = _frame_of(dock, "dock")
    m = mating.solve(fp, fa)
    assert np.allclose(m[:3, :3], np.diag([-1.0, 1.0, -1.0]), atol=1e-9)
    assert np.allclose(m[:3, 3], [0.0, 0.0, 12.4], atol=1e-6)
    port_x = _tag(
        _moved(cut, rotate_deg=(0.0, 90.0, 0.0)),
        "port", {"normal_x": {"gt": 0.9}, "center_x": {"gt": 3.39}},
    )
    mx = mating.solve(fp, _frame_of(port_x, "port"))
    assert np.allclose(mx[:3, :3], [[0, 0, -1], [0, 1, 0], [1, 0, 0]], atol=1e-9)
    assert np.allclose(mx[:3, 3], [12.4, 0.0, 0.0], atol=1e-6)
    top = _frame_of(_tag(_box([2.0, 1.0, 2.0]), "top", {"normal_y": {"gt": 0.9}}), "top")
    bottom = _frame_of(
        _tag(_moved(_box([0.5, 0.5, 0.5]), (3.0, 3.0, 3.0)), "b", {"normal_y": {"lt": -0.9}}),
        "b",
    )
    mh = mating.solve(bottom, top)
    assert np.allclose(mh[:3, :3], np.eye(3), atol=1e-12)
    assert np.allclose(mh[:3, 3], [-3.0, -2.25, -3.0], atol=1e-9)
    mr = mating.solve(bottom, top, 90.0)
    assert np.allclose(mr[:3, :3], [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], atol=1e-12)


def _cell_quads(n: int, removed: set) -> np.ndarray:
    """An n x n planar quad sheet in the XY plane (+Z facing, CCW) with the
    listed (column, row) cells removed, as (m, 3, 3) triangles."""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    keep = np.array([(int(a), int(b)) not in removed for a, b in zip(i.ravel(), j.ravel())])
    i, j = i.ravel()[keep].astype(np.float64), j.ravel()[keep].astype(np.float64)
    z = np.zeros_like(i)
    a = np.stack([i, j, z], axis=1)
    b = np.stack([i + 1, j, z], axis=1)
    c = np.stack([i + 1, j + 1, z], axis=1)
    d = np.stack([i, j + 1, z], axis=1)
    return np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])


def test_frame_refuses_openings_pinched_at_two_vertices():
    """A boundary chain that leaves one pinch vertex and ends at another
    does not close, so the openings cannot be told apart — the set is
    refused as ambiguous_opening (never a guessed count or a wrong
    disconnected verdict), while a plain ring and a single-hole face keep
    their frames (DESIGN 5.1)."""
    with pytest.raises(mating.FrameError) as exc:
        mating.group_frame(_cell_quads(7, {(1, 3), (2, 2), (3, 1)}))
    assert exc.value.code == "ambiguous_opening"
    assert "pinch" in exc.value.message
    assert mating.REMEDY["ambiguous_opening"] == "tag the faces around one opening"
    one_hole = mating.group_frame(_cell_quads(7, {(3, 3)}))
    assert one_hole.openings == 1
    assert np.allclose(one_hole.origin, [3.5, 3.5, 0.0], atol=1e-9)
    ring = mating.group_frame(_cell_quads(3, {(1, 1)}))
    assert ring.openings == 1 and np.allclose(ring.origin, [1.5, 1.5, 0.0], atol=1e-9)
    assert mating.group_frame(_cell_quads(4, set())).openings == 0
    assert mate_op.OP_IMPL_VERSION == 1  # refusal only: no legal output changed


def test_frame_planarity_test_always_keeps_the_largest_faces(monkeypatch):
    """The sliver floor never empties the planarity test set: the largest
    face(s) are always tested, so a set of many equal faces (each under
    the relative floor) yields a frame instead of a raw reduction error
    (DESIGN 5.1)."""
    monkeypatch.setattr(mating, "SLIVER_AREA_FRACTION", 0.5)  # every quarter is "a sliver"
    f = mating.group_frame(_cell_quads(2, set()))
    assert f.openings == 0 and np.allclose(f.normal, [0.0, 0.0, 1.0], atol=1e-9)
    flipped = _cell_quads(2, set())
    flipped[-1] = flipped[-1, ::-1]  # one equal-area face wound the other way: still tested
    with pytest.raises(mating.FrameError) as exc:
        mating.group_frame(flipped)
    assert exc.value.code == "not_planar"
