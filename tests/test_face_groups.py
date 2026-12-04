"""Face groups through the graph (DESIGN 5.1): propagation, the cache,
the drop warning, and baking.
"""

import numpy as np
import pytest

from moraine3d.core import asset as asset_mod
from moraine3d.engine import walks
from moraine3d.ops import bake_instances
from moraine3d.ops import array as array_op
from support.assert_assets import TAGGED_ASSET
from support.engine import evaluate_records
from support.parts import _box, _holed_wall, _tag


def test_groups_ride_cache_and_survive_transform(tmp_path, monkeypatch):
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    sc = asset_mod.loads(TAGGED_ASSET)
    recs = evaluate_records(sc)
    # transform after tag: group propagated by the evaluator.
    assert recs["base"].stats["groups"] == {"top": 2}
    # placed crate rests on the moved base's top plane, centered at x=1.
    lo, hi = recs["crate"].value().bounds()
    assert abs(float(lo[1]) - 1.0) < 1e-6
    assert abs(float(lo[0] + hi[0]) / 2 - 1.0) < 1e-6

    # Cold reload from cache: groups round-trip through npz.
    recs2 = evaluate_records(asset_mod.loads(TAGGED_ASSET))
    assert recs2["base"].key == recs["base"].key
    v = recs2["base"].value()
    assert v.face_groups["top"].tolist() == [4, 5]


def test_topology_rebuild_drops_groups_with_warning(tmp_path, monkeypatch):
    from support.engine import Evaluation

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    sc = asset_mod.loads(
        """{
"build_version": "fixture",
"nodes": [
{"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
{"id": "t1", "op": "tag", "inputs": ["b1"], "params": {"name": "top", "select": {"normal_y": {"gt": 0.9}}}},
{"id": "s1", "op": "smooth_normals", "inputs": ["t1"], "params": {}}
],
"outputs": {"main": "s1"}
}
"""
    )
    ev = Evaluation(sc)
    recs = ev.records()
    assert "groups" not in recs["main"].stats
    warnings = walks.attribute_drop_warnings(ev)
    drops = [w for w in warnings if w["warning"] == "groups_dropped"]
    assert len(drops) == 1 and drops[0]["groups"] == ["top"]


def test_bake_instances_tiles_groups():
    from moraine3d.ops import array

    proto = _tag(_box([1.0, 1.0, 1.0]))
    inst = array.evaluate(
        [proto], {"count": 3, "step_translate": [2.0, 0.0, 0.0]}, None
    )
    baked = bake_instances.evaluate([inst], {}, None)
    # 12 faces per copy; the +Y pair repeats at each copy's offset.
    assert baked.face_groups["top"].tolist() == [4, 5, 16, 17, 28, 29]


def test_face_group_resolver_is_shared():
    """place, mate, and mated address a tagged face the same way — one
    resolver (predicates.resolve_face_group): tags ride the prototype, a
    copy index is required on an instanced value and refused on a mesh,
    unknown tags list what is available (DESIGN 5.1)."""
    from moraine3d.core.predicates import FaceGroupError, resolve_face_group

    wall = _holed_wall()
    tf = resolve_face_group(wall, "port", None, subject="x")
    assert tf.matrix is None and tf.copies is None and len(tf.faces) == 8
    row = array_op.evaluate([wall], {"count": 2, "step_translate": [0.0, 0.0, 1.0]}, None)
    tf = resolve_face_group(row, "port", 1, subject="x")
    assert tf.copies == 2 and np.allclose(tf.matrix[2, 3], 1.0)
    for value, name, inst, code, needle in [
        (wall, "roof", None, "unknown_group", "port"),
        (_box([1, 1, 1]), "roof", None, "unknown_group", "carries no tags"),
        (row, "port", None, "missing_instance", "0..1"),
        (row, "port", 5, "bad_instance", "out of range"),
        (row, "port", True, "bad_instance", "integer"),
        (wall, "port", 0, "bad_instance", "drop the copy index"),
    ]:
        with pytest.raises(FaceGroupError) as exc:
            resolve_face_group(value, name, inst, subject="x")
        assert exc.value.code == code and needle in exc.value.message
