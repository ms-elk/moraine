"""The ``tag`` operator (DESIGN 5.1): a selection fixed into the graph as
a named face group.
"""

import numpy as np
import pytest

from moraine3d.core import mating
from moraine3d.core.mesh import Instances
from moraine3d.errors import MoraineError, OpError
from moraine3d.ops import array as array_op
from moraine3d.ops import boolean as boolean_op
from moraine3d.ops import mate as mate_op
from moraine3d.ops import tag as tag_op
from support.parts import _box, _holed_wall, _tag


def test_tag_fixes_selection_and_preserves_geometry():
    m = _box([1.0, 2.0, 3.0])
    t = _tag(m)
    assert np.array_equal(t.vertices, m.vertices)
    assert np.array_equal(t.faces, m.faces)
    assert list(t.face_groups) == ["top"]
    assert t.face_groups["top"].tolist() == [4, 5]  # +Y face triangles, ascending
    assert t.stats()["groups"] == {"top": 2}
    # The tag is a semantic change downstream must see.
    assert t.result_hash() != m.result_hash()


def test_tag_stacks_and_rejects_collision():
    t = _tag(_box([1.0, 1.0, 1.0]))
    t2 = tag_op.evaluate(
        [t], {"name": "bottom", "select": {"normal_y": {"lt": -0.9}}}, None
    )
    assert sorted(t2.face_groups) == ["bottom", "top"]
    with pytest.raises(OpError) as exc:
        _tag(t2)  # "top" again
    assert exc.value.code == "group_exists"


def test_tag_cardinality_gates():
    m = _box([1.0, 1.0, 1.0])
    with pytest.raises(MoraineError) as exc:
        _tag(m, select={"center_y": {"gt": 99.0}})
    assert exc.value.code == "empty_selection"
    with pytest.raises(MoraineError) as exc:
        _tag(m, expect="exactly_one")
    assert exc.value.code == "ambiguous_selection"
    # expect: "any" admits an empty selection.
    t = _tag(m, select={"center_y": {"gt": 99.0}}, expect="any")
    assert t.face_groups["top"].tolist() == []


def test_tag_on_instanced_input_tags_the_prototype():
    """tag on an instanced input tags the prototype and passes the copies
    through — a consumer tags a received instanced output at the point of
    use, then mates one copy's face (DESIGN 5.1)."""
    tube = boolean_op.evaluate(
        [_box([0.6, 0.8, 1.0]), _box([0.5, 0.7, 1.4])], {"mode": "difference"}, None
    )
    row = array_op.evaluate([tube], {"count": 3, "step_translate": [0.0, 0.0, 1.0]}, None)
    tagged = tag_op.evaluate(
        [row], {"name": "dock", "select": {"normal_z": {"gt": 0.9}, "center_z": {"gt": 0.49}}}, None
    )
    assert isinstance(tagged, Instances)
    assert "dock" in tagged.prototype.face_groups
    assert tagged.transforms is row.transforms
    assert tagged.prototype.face_groups["dock"].size == 8
    out = mate_op.evaluate(
        [_holed_wall(), tagged], {"anchor": "port", "face": "dock", "face_instance": 2}, None
    )
    f = mating.group_frame(mating.group_triangles(
        out.prototype, out.prototype.face_groups["dock"], out.transforms[2]))
    assert np.allclose(f.origin, [0.8, 1.8, 0.1], atol=1e-6)
    assert np.allclose(f.normal, [0.0, 0.0, -1.0], atol=1e-9)
