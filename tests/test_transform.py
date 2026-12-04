"""Golden-mesh tests for the ``transform`` operator (DESIGN 5, 10)."""

import numpy as np
import pytest

from moraine3d import ops
from moraine3d.core.mesh import Instances
from moraine3d.errors import OpError
from moraine3d.ops import array, box, transform
from moraine3d.ops import transform as transform_op
from support.meshes import volume


def test_transform_trs():
    """``transform``: a mesh maps through ``M = T @ Rz @ Ry @ Rx @ S``, so
    a 90-degree yaw of a [1, 2, 3] box swaps its X and Z extents around
    the translation and keeps its volume."""
    b = box.evaluate([], {"size": [1.0, 2.0, 3.0]}, None)
    m = transform.evaluate(
        [b], {"translate": [10.0, 0.0, 0.0], "rotate_deg": [0.0, 90.0, 0.0]}, None
    )
    s = m.stats()
    # 90 deg about Y maps [1,2,3] extents to [3,2,1] around x=10.
    assert s["bounds"]["min"] == pytest.approx([8.5, -1.0, -0.5], abs=1e-5)
    assert s["bounds"]["max"] == pytest.approx([11.5, 1.0, 0.5], abs=1e-5)
    assert volume(m) == pytest.approx(6.0, rel=1e-6)


def test_transform_rotates_about_x_then_y_then_z():
    """transform semantics: ``rotate_deg`` is applied extrinsically in
    X, Y, Z order, ``M = T @ Rz @ Ry @ Rx @ S``. A quarter turn about X
    then one about Y carries +Y to +Z and on to +X; the reverse order
    would leave it at +Z. One about Y then one about Z carries +X to
    -Z and leaves it there; the reverse order would end at +Y.
    ``array``'s step is the same matrix."""
    m = transform.matrix({"rotate_deg": [90.0, 90.0, 0.0]})
    assert np.allclose(m[:3, :3] @ [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], atol=1e-12)
    m = transform.matrix({"rotate_deg": [0.0, 90.0, 90.0]})
    assert np.allclose(m[:3, :3] @ [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], atol=1e-12)
    row = array.evaluate(
        [box.evaluate([], {}, None)],
        {"count": 2, "step_rotate_deg": [90.0, 90.0, 0.0]}, None,
    )
    assert np.allclose(row.transforms[1][:3, :3] @ [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], atol=1e-12)


def test_transform_mirror_keeps_outward_winding():
    """``transform``: a negative-determinant scale flips winding to keep
    faces CCW-outward (DESIGN 4.3), so a mirrored box keeps a positive
    volume."""
    b = box.evaluate([], {}, None)
    m = transform.evaluate([b], {"scale": [-1.0, 1.0, 1.0]}, None)
    assert volume(m) == pytest.approx(1.0, rel=1e-6)  # positive => still CCW outward


def test_transform_on_instances_moves_the_set():
    """``transform`` on Instances: M pre-multiplies every instance
    transform, so the whole set moves rigidly and stays instanced
    (Day-One Invariant 6)."""
    b = box.evaluate([], {}, None)
    inst = array.evaluate([b], {"count": 2, "step_translate": [2.0, 0.0, 0.0]}, None)
    moved = transform.evaluate([inst], {"translate": [0.0, 5.0, 0.0]}, None)
    assert isinstance(moved, Instances)
    lo, hi = moved.bounds()
    assert lo[1] == pytest.approx(4.5)
    assert hi[0] == pytest.approx(2.5)


def test_transform_mirror_on_instances_rejected():
    proto = ops.get("box").evaluate([], {}, None)
    inst = ops.get("array").evaluate([proto], {"count": 2}, None)
    with pytest.raises(OpError) as exc:
        transform_op.evaluate([inst], {"scale": [-1.0, 1.0, 1.0]}, None)
    assert exc.value.code == "bad_input"
    # The same mirror on a plain mesh stays legal (winding is flipped there).
    transform_op.evaluate([proto], {"scale": [-1.0, 1.0, 1.0]}, None)
