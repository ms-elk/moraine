"""The ``place`` operator (DESIGN 5.1): a part anchored to a tagged face."""

import numpy as np
import pytest

from moraine3d.core.mesh import Mesh
from moraine3d.errors import OpError
from moraine3d.ops import place as place_op
from moraine3d.ops import tag as tag_op
from support.parts import _box, _tag


def test_place_on_top_contract():
    base = _tag(_box([2.0, 1.0, 2.0]))
    part = _box([0.5, 0.4, 0.5])
    placed = place_op.evaluate([base, part], {"anchor": "top"}, None)
    lo, hi = placed.bounds()
    # Rests on the anchor plane (base top at y = 0.5), centered on x/z.
    assert abs(float(lo[1]) - 0.5) < 1e-6
    assert abs(float(lo[0] + hi[0])) < 1e-6
    assert abs(float(lo[2] + hi[2])) < 1e-6
    assert np.array_equal(placed.faces, part.faces)
    assert np.array_equal(placed.normals, part.normals)  # pure translation


def test_place_offset_and_errors():
    base = _tag(_box([2.0, 1.0, 2.0]))
    part = _box([0.5, 0.5, 0.5])
    shifted = place_op.evaluate(
        [base, part], {"anchor": "top", "offset": [0.3, 0.1, 0.0]}, None
    )
    lo, hi = shifted.bounds()
    assert abs(float(lo[1]) - 0.6) < 1e-6
    assert abs(float(lo[0] + hi[0]) / 2 - 0.3) < 1e-6

    with pytest.raises(OpError) as exc:
        place_op.evaluate([base, part], {"anchor": "roof"}, None)
    assert exc.value.code == "unknown_anchor"
    assert "top" in exc.value.message  # lists what IS available

    with pytest.raises(OpError) as exc:
        place_op.evaluate([_box([1, 1, 1]), part], {"anchor": "top"}, None)
    assert exc.value.code == "unknown_anchor"  # no tags at all -> hint

    down = tag_op.evaluate(
        [_box([1, 1, 1])], {"name": "under", "select": {"normal_y": {"lt": -0.9}}}, None
    )
    with pytest.raises(OpError) as exc:
        place_op.evaluate([down, part], {"anchor": "under"}, None)
    assert exc.value.code == "anchor_not_upward"

    hollow = _tag(_box([1, 1, 1]), name="none",
                  select={"center_y": {"gt": 99.0}}, expect="any")
    with pytest.raises(OpError) as exc:
        place_op.evaluate([hollow, part], {"anchor": "none"}, None)
    assert exc.value.code == "empty_anchor"


def test_place_non_coplanar_anchor_rejected():
    # Two upward faces at different heights in one tag: the centroid would
    # sit between the surfaces and rest the part over empty space —
    # rejected, never guessed around.
    v = np.array(
        [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0],
            [2.0, 0.5, 0.0], [3.0, 0.5, 0.0], [3.0, 0.5, 1.0], [2.0, 0.5, 1.0],
        ],
        np.float32,
    )
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 6, 5], [4, 7, 6]], np.int32)
    part = _box([0.5, 0.5, 0.5])

    base = Mesh(vertices=v, faces=f, face_groups={"pads": np.arange(4, dtype=np.int64)})
    with pytest.raises(OpError) as exc:
        place_op.evaluate([base, part], {"anchor": "pads"}, None)
    assert exc.value.code == "anchor_not_coplanar"
    assert "different heights" in exc.value.message

    # The same tag restricted to one surface is a valid anchor.
    one = Mesh(vertices=v, faces=f, face_groups={"pads": np.array([2, 3], np.int64)})
    placed = place_op.evaluate([one, part], {"anchor": "pads"}, None)
    assert np.isclose(placed.bounds()[0][1], 0.5)


def test_place_instance_anchor():
    """Per-instance anchoring (DESIGN §5.1): an instanced anchor plus
    'instance' selects one copy's world-space frame; the on_top contract
    holds unchanged against that frame."""
    from moraine3d.ops import array

    base = _tag(_box([2.0, 1.0, 2.0]))
    row = array.evaluate(
        [base], {"count": 3, "step_translate": [3.0, 0.0, 0.0]}, None
    )
    part = _box([0.5, 0.4, 0.5])
    placed = place_op.evaluate([row, part], {"anchor": "top", "instance": 2}, None)
    lo, hi = placed.bounds()
    # Copy 2 sits at x = 6; its top plane is still y = 0.5.
    assert abs(float(lo[1]) - 0.5) < 1e-6
    assert abs(float(lo[0] + hi[0]) / 2 - 6.0) < 1e-6
    assert abs(float(lo[2] + hi[2])) < 1e-6
    assert np.array_equal(placed.faces, part.faces)  # pure translation


def test_place_instance_rotated_copy():
    """The instance frame is world-space: a rotated copy's anchor centroid
    moves with the rotation (docs contract)."""
    from moraine3d.ops import array
    from moraine3d.ops import transform as transform_op

    # Anchor centroid off the rotation axis: box shifted to x = 1.
    shifted = transform_op.evaluate(
        [_box([2.0, 1.0, 2.0])], {"translate": [1.0, 0.5, 0.0]}, None
    )
    row = array.evaluate(
        [_tag(shifted)], {"count": 2, "step_rotate_deg": [0.0, 90.0, 0.0]}, None
    )
    part = _box([0.4, 0.4, 0.4])
    placed = place_op.evaluate([row, part], {"anchor": "top", "instance": 1}, None)
    lo, hi = placed.bounds()
    # Ry(90) maps the top centroid (1, 1, 0) to (0, 1, -1); plane y stays 1.
    assert abs(float(lo[1]) - 1.0) < 1e-6
    assert abs(float(lo[0] + hi[0]) / 2 - 0.0) < 1e-6
    assert abs(float(lo[2] + hi[2]) / 2 - (-1.0)) < 1e-6


def test_place_instance_errors():
    from moraine3d.ops import array

    base = _tag(_box([2.0, 1.0, 2.0]))
    row = array.evaluate(
        [base], {"count": 2, "step_translate": [3.0, 0.0, 0.0]}, None
    )
    part = _box([0.5, 0.5, 0.5])
    # Instanced anchor without 'instance': the copy is never guessed.
    with pytest.raises(OpError) as exc:
        place_op.evaluate([row, part], {"anchor": "top"}, None)
    assert exc.value.code == "missing_instance"
    assert "0..1" in exc.value.message
    # Out of range errors instead of going stale.
    with pytest.raises(OpError) as exc:
        place_op.evaluate([row, part], {"anchor": "top", "instance": 5}, None)
    assert exc.value.code == "bad_param"
    # 'instance' on a plain-mesh anchor is a mistake, not a no-op.
    with pytest.raises(OpError) as exc:
        place_op.evaluate([base, part], {"anchor": "top", "instance": 0}, None)
    assert exc.value.code == "bad_param"
    # The part input stays mesh-only.
    inst_part = array.evaluate([part], {"count": 2}, None)
    with pytest.raises(OpError) as exc:
        place_op.evaluate([base, inst_part], {"anchor": "top"}, None)
    assert exc.value.code == "bad_input"
