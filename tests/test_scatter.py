"""Golden-mesh tests for the ``scatter`` operator (DESIGN 5, 10)."""

import numpy as np
import pytest

from moraine3d import ops
from moraine3d.engine.evaluator import OpContext
from moraine3d.errors import OpError
from moraine3d.ops import box, grid, scatter, sphere


def test_scatter_deterministic_and_on_surface():
    """``scatter``: points lie on the target surface, and streams derive
    as hash(seed, node_id, index) (DESIGN 4.4), so a node reproduces
    exactly, two nodes with equal params decorrelate, and the seed
    selects the stream."""
    proto = box.evaluate([], {"size": [0.1, 0.1, 0.1]}, None)
    target = grid.evaluate([], {"size": [2.0, 2.0]}, None)
    i1 = scatter.evaluate([target, proto], {"count": 20, "seed": 1}, OpContext("sc01"))
    i2 = scatter.evaluate([target, proto], {"count": 20, "seed": 1}, OpContext("sc01"))
    assert np.array_equal(i1.transforms, i2.transforms)
    pos = i1.transforms[:, :3, 3]
    assert np.all(np.abs(pos[:, 0]) <= 1.0) and np.all(np.abs(pos[:, 2]) <= 1.0)
    assert np.all(pos[:, 1] == 0.0)
    # Same params, different node id -> decorrelated stream (DESIGN 4.4).
    i3 = scatter.evaluate([target, proto], {"count": 20, "seed": 1}, OpContext("sc02"))
    assert not np.array_equal(i1.transforms, i3.transforms)
    # Same node id, different seed -> a different placement (DESIGN 4.4:
    # every stochastic op takes an explicit seed that selects the stream).
    i4 = scatter.evaluate([target, proto], {"count": 20, "seed": 2}, OpContext("sc01"))
    assert i1.result_hash() != i4.result_hash()


def test_scatter_count_appends_copies():
    """scatter semantics: a copy's draws depend on its own index alone,
    never on ``count``, so raising ``count`` appends copies and leaves
    the earlier ones where they were, position, yaw, and scale alike."""
    proto = box.evaluate([], {"size": [0.1, 0.1, 0.1]}, None)
    target = sphere.evaluate([], {}, None)
    params = {"seed": 4, "align_normal": True, "rand_yaw": True, "scale_jitter": [0.5, 2.0]}
    ten = scatter.evaluate([target, proto], {**params, "count": 10}, OpContext("sc01"))
    eleven = scatter.evaluate([target, proto], {**params, "count": 11}, OpContext("sc01"))
    assert np.array_equal(eleven.transforms[:10], ten.transforms)
    assert not np.array_equal(eleven.transforms[10], ten.transforms[9])


def test_scatter_align_normal_level_target_keeps_yaw():
    """Semantics: with align_normal, instance +Y aligns to the surface
    normal and a level target leaves the copy's yaw unchanged — the
    frame is the identity where the normal is +Y, so a prototype whose
    front faces +Z (DESIGN 4.3) is scattered still facing +Z."""
    proto = box.evaluate([], {"size": [0.1, 0.1, 0.1]}, None)
    target = grid.evaluate([], {"size": [2.0, 2.0]}, None)
    inst = scatter.evaluate(
        [target, proto],
        {"count": 12, "seed": 5, "align_normal": True, "rand_yaw": False},
        OpContext("sc01"),
    )
    lin = inst.transforms[:, :3, :3]
    assert np.allclose(lin, np.eye(3), atol=1e-12)
    # On a curved target the frame is still an aligned, right-handed
    # rotation: column y is the face normal, columns orthonormal.
    curved = scatter.evaluate(
        [sphere.evaluate([], {}, None), proto],
        {"count": 12, "seed": 5, "align_normal": True},
        OpContext("sc01"),
    )
    lin = curved.transforms[:, :3, :3]
    assert np.allclose(lin @ np.transpose(lin, (0, 2, 1)), np.eye(3), atol=1e-9)
    assert np.allclose(np.linalg.det(lin), 1.0, atol=1e-9)
    up = lin[:, :, 1]
    pos = curved.transforms[:, :3, 3]
    # A UV sphere's face normals point outward, within the facet angle.
    assert np.all(np.einsum("ij,ij->i", up, pos / np.linalg.norm(pos, axis=1, keepdims=True)) > 0.9)


def test_scatter_align_and_jitter_stay_deterministic():
    """``scatter``: ``align_normal``, ``rand_yaw``, and ``scale_jitter``
    draw from the same node-salted streams (DESIGN 4.4), so the
    placement reproduces and every frame stays right-handed."""
    proto = box.evaluate([], {"size": [0.1, 0.1, 0.1]}, None)
    target = sphere.evaluate([], {}, None)
    params = {
        "count": 8, "seed": 3, "align_normal": True, "rand_yaw": True,
        "scale_jitter": [0.5, 1.5],
    }
    i1 = scatter.evaluate([target, proto], params, OpContext("sc01"))
    i2 = scatter.evaluate([target, proto], params, OpContext("sc01"))
    assert np.array_equal(i1.transforms, i2.transforms)
    dets = np.linalg.det(i1.transforms[:, :3, :3])
    assert np.all(dets > 0)  # right-handed frames, no mirroring


def test_scatter_bool_params_strict():
    proto = ops.get("box").evaluate([], {}, None)
    target = ops.get("grid").evaluate([], {}, None)
    with pytest.raises(OpError) as exc:
        ops.get("scatter").evaluate(
            [proto, target], {"count": 2, "align_normal": "false"}, None
        )
    assert exc.value.detail["param"] == "align_normal"
