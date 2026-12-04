"""Golden-mesh tests for the ``boolean`` operator (DESIGN 5, 10)."""

import pytest

from moraine3d.errors import OpError
from moraine3d.ops import boolean, box, grid, transform
from support.meshes import volume, watertight


def _two_boxes():
    a = box.evaluate([], {}, None)
    b = transform.evaluate(
        [box.evaluate([], {}, None)], {"translate": [0.5, 0.0, 0.0]}, None
    )
    return a, b


@pytest.mark.parametrize(
    "mode,expected", [("union", 1.5), ("difference", 0.5), ("intersection", 0.5)]
)
def test_boolean_volumes(mode, expected):
    """``boolean``: union, difference (input 0 minus the rest), and
    intersection of watertight inputs, each a watertight solid of the
    expected volume."""
    a, b = _two_boxes()
    m = boolean.evaluate([a, b], {"mode": mode}, None)
    assert volume(m) == pytest.approx(expected, rel=1e-5)
    assert watertight(m)


def test_boolean_rejects_open_input():
    """``boolean``: a non-watertight input is an actionable error
    (``not_watertight``), not a silent repair."""
    a = box.evaluate([], {}, None)
    g = grid.evaluate([], {}, None)
    with pytest.raises(OpError) as exc:
        boolean.evaluate([a, g], {"mode": "union"}, None)
    assert exc.value.code == "not_watertight"
