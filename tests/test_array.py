"""Golden-mesh tests for the ``array`` operator (DESIGN 5, 10)."""

import numpy as np
import pytest

from moraine3d import ops
from moraine3d.core.mesh import Instances
from moraine3d.errors import OpError
from moraine3d.ops import array, box


def test_array_linear():
    """``array``: a mesh input becomes Instances of that prototype with
    ``count`` transforms, copy i at M^i, emitted as prototype +
    transforms and never as baked geometry."""
    b = box.evaluate([], {}, None)
    inst = array.evaluate([b], {"count": 3, "step_translate": [2.0, 0.0, 0.0]}, None)
    assert isinstance(inst, Instances)
    assert inst.transforms.shape == (3, 4, 4)
    xs = inst.transforms[:, 0, 3]
    assert xs == pytest.approx([0.0, 2.0, 4.0])
    assert inst.stats()["instances"] == 3


def test_array_nested_makes_grid():
    """``array`` on Instances: each step matrix is applied to every
    existing instance, so nested arrays form grids without merging
    (Day-One Invariant 6)."""
    b = box.evaluate([], {}, None)
    row = array.evaluate([b], {"count": 3, "step_translate": [1.0, 0.0, 0.0]}, None)
    grid_inst = array.evaluate([row], {"count": 2, "step_translate": [0.0, 1.0, 0.0]}, None)
    assert grid_inst.transforms.shape == (6, 4, 4)
    pts = {(round(float(t[0, 3]), 6), round(float(t[1, 3]), 6)) for t in grid_inst.transforms}
    assert pts == {(x, y) for x in (0.0, 1.0, 2.0) for y in (0.0, 1.0)}


def test_array_nested_numbers_copies_outer_first():
    """Over an input of k copies, copy i is this array's step i // k of
    the input's copy i % k (array semantics): the index a report prints
    as name[i] is computable from the two counts."""
    b = box.evaluate([], {}, None)
    row = array.evaluate([b], {"count": 3, "step_translate": [1.0, 0.0, 0.0]}, None)
    grid_inst = array.evaluate([row], {"count": 2, "step_translate": [0.0, 1.0, 0.0]}, None)
    i = np.arange(6)
    assert grid_inst.transforms[:, 0, 3] == pytest.approx(i % 3)
    assert grid_inst.transforms[:, 1, 3] == pytest.approx(i // 3)


def test_array_negative_step_scale_rejected():
    proto = ops.get("box").evaluate([], {}, None)
    with pytest.raises(OpError) as exc:
        ops.get("array").evaluate([proto], {"count": 3, "step_scale": -1.0}, None)
    assert exc.value.detail["param"] == "step_scale"
