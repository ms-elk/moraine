"""Rules the operators share (DESIGN 5): the parameter domains and the
refusals every operator words the same way.
"""

import json

import numpy as np
import pytest

from moraine3d import ops
from moraine3d.core import asset as asset_mod
from moraine3d.engine.evaluator import OpContext
from moraine3d.errors import AssetError, OpError
from moraine3d.ops import (
    array,
    boolean,
    box,
    cylinder,
    extrude,
    grid,
    noise_displace,
    scatter,
    sphere,
    transform,
)
from moraine3d.ops import transform as transform_op
from support.engine import evaluate_records
from support.ir import _asset, BOX


def test_vec3_scalar_only_for_scale_like_params():
    """Only scale-like params accept a scalar (transform / box / array
    semantics): a bare number for translate, rotate_deg, offset, or
    direction is rejected as bad_param naming the param, never broadcast
    into a wrong-but-valid evaluation."""
    b = box.evaluate([], {}, None)
    for op, params, name in (
        (transform, {"translate": 1}, "translate"),
        (transform, {"rotate_deg": 90}, "rotate_deg"),
        (array, {"step_translate": 1.0}, "step_translate"),
        (array, {"step_rotate_deg": 45}, "step_rotate_deg"),
    ):
        with pytest.raises(OpError) as e:
            op.evaluate([b], params, None)
        assert e.value.code == "bad_param" and e.value.detail["param"] == name
        assert "3 finite numbers" in e.value.message
    # extrude direction and place offset share the rule.
    g = grid.evaluate([], {}, None)
    with pytest.raises(OpError) as e:
        extrude.evaluate([g], {"direction": 1}, None)
    assert e.value.code == "bad_param" and e.value.detail["param"] == "direction"
    # The three scale-like params broadcast.
    cube = box.evaluate([], {"size": 2.0}, None)
    assert cube.stats()["bounds"]["max"] == pytest.approx([1.0, 1.0, 1.0])
    scaled = transform.evaluate([b], {"scale": 2}, None)
    assert scaled.stats()["bounds"]["max"] == pytest.approx([1.0, 1.0, 1.0])
    inst = array.evaluate([b], {"count": 2, "step_scale": 2}, None)
    assert np.allclose(np.diag(inst.transforms[1])[:3], [2.0, 2.0, 2.0])


def test_array_step_params_validated_under_their_own_names():
    """An array step-param error names the param the author wrote
    (step_translate / step_rotate_deg / step_scale), never the transform
    op's internal names."""
    b = box.evaluate([], {}, None)
    for params, name in (
        ({"step_translate": [1, 2]}, "step_translate"),
        ({"step_rotate_deg": [0, "x", 0]}, "step_rotate_deg"),
        ({"step_scale": [1, 0, 1]}, "step_scale"),
    ):
        with pytest.raises(OpError) as e:
            array.evaluate([b], params, None)
        assert e.value.code == "bad_param"
        assert e.value.detail["param"] == name
        assert f"'{name}'" in e.value.message


@pytest.mark.parametrize(
    "op,inputs,params,needle",
    [
        (cylinder, [], {"segments": 4097}, "<= 4096"),
        (sphere, [], {"segments": 4097}, "<= 4096"),
        (sphere, [], {"rings": 4097}, "<= 4096"),
        (grid, [], {"segments": [1, 4097]}, "1..4096"),
        (array, ["box"], {"count": 1_000_001}, "<= 1000000"),
        (scatter, ["box", "grid"], {"count": 1_000_001}, "<= 1000000"),
        (noise_displace, ["grid"], {"octaves": 11}, "<= 10"),
    ],
)
def test_count_params_have_documented_ceilings(op, inputs, params, needle):
    """Count-like integer params have a documented ceiling (each op's
    semantics ranges): beyond it the op refuses with bad_param naming the
    ceiling, instead of surfacing a raw allocation failure or unbounded
    time."""
    made = {
        "box": lambda: box.evaluate([], {"size": [0.1, 0.1, 0.1]}, None),
        "grid": lambda: grid.evaluate([], {}, None),
    }
    with pytest.raises(OpError) as e:
        op.evaluate([made[k]() for k in inputs], params, OpContext("n01"))
    assert e.value.code == "bad_param"
    assert needle in e.value.message


def test_instanced_input_remedy_names_bake_where_baking_is_the_path():
    """A boolean cutter, a scatter target, or a placed part that arrives
    instanced is refused with the bake_instances remedy (the inputs that
    consume the whole instance set), while base/prototype inputs keep the
    apply-to-the-prototype advice."""
    from moraine3d.ops import place, tag

    b = box.evaluate([], {}, None)
    inst = array.evaluate([b], {"count": 2, "step_translate": [3.0, 0.0, 0.0]}, None)
    bake = "insert a bake_instances node between the array/scatter node and this input"
    with pytest.raises(OpError) as e:
        boolean.evaluate([b, inst], {"mode": "difference"}, None)
    assert e.value.code == "bad_input" and bake in e.value.message
    with pytest.raises(OpError) as e:
        scatter.evaluate([inst, b], {"count": 3}, OpContext("sc01"))
    assert e.value.code == "bad_input" and bake in e.value.message
    base = tag.evaluate([b], {"name": "top", "select": {"normal_y": {"gt": 0.9}}}, None)
    with pytest.raises(OpError) as e:
        place.evaluate([base, inst], {"anchor": "top"}, None)
    assert e.value.code == "bad_input" and bake in e.value.message
    with pytest.raises(OpError) as e:
        extrude.evaluate([inst], {}, None)
    assert "apply extrude to the prototype" in e.value.message


def test_unknown_param_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    sc = _asset([{"id": "bx01", "op": "box", "params": {"siez": [2.0, 2.0, 2.0]}}], {"o": "bx01"})
    with pytest.raises(OpError) as exc:
        evaluate_records(sc)
    assert exc.value.code == "unknown_param"
    assert "siez" in exc.value.message and "size" in exc.value.message


def test_unknown_param_in_sub_asset_names_its_asset(tmp_path, monkeypatch):
    """DESIGN 4.6 / 8.2: node ids are per file, so an evaluation error in
    a referenced asset locates its asset as well as its node —
    unknown_param like unknown_op and bad_inputs."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    proj = tmp_path / "proj"
    (proj / "subassets").mkdir(parents=True)
    (proj / "subassets" / "part.mora").write_text(json.dumps({
        "build_version": "fixture",
        "nodes": [{"id": "bx01", "op": "box", "params": {"siez": [1.0, 1.0, 1.0]}}],
        "outputs": {"main": "bx01"},
    }), encoding="utf-8")
    (proj / "proj.mora").write_text(json.dumps({
        "build_version": "fixture",
        "nodes": [{"id": "rf01", "op": "asset_ref", "params": {
            "asset": "subassets/part.mora", "output": "main"}}],
        "outputs": {"o": "rf01"},
    }), encoding="utf-8")
    with pytest.raises(OpError) as exc:
        evaluate_records(asset_mod.load(proj / "proj.mora"))
    assert exc.value.code == "unknown_param"
    assert exc.value.detail["node"] == "bx01"
    assert exc.value.detail["asset"] == "subassets/part.mora"


def test_unknown_op_and_bad_inputs_name_the_node(tmp_path, monkeypatch):
    """Every evaluation error locates its node (DESIGN 8.2 actionable
    errors): unknown_op and bad_inputs carry the node id like
    unknown_param does."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    with pytest.raises(OpError) as exc:
        evaluate_records(_asset([{"id": "t1", "op": "torus", "params": {}}], {"o": "t1"}))
    assert exc.value.code == "unknown_op" and exc.value.detail["node"] == "t1"
    with pytest.raises(OpError) as exc:
        evaluate_records(_asset(
            [BOX, {"id": "x1", "op": "extrude", "inputs": ["bx01", "bx01"], "params": {}}],
            {"o": "x1"},
        ))
    assert exc.value.code == "bad_inputs" and exc.value.detail["node"] == "x1"


def test_nonfinite_json_literal_rejected():
    text = ('{"build_version": "fixture", "nodes": [{"id": "b", "op": "box", '
            '"params": {"size": [NaN, 1.0, 1.0]}}], "outputs": {"o": "b"}}')
    with pytest.raises(AssetError) as exc:
        asset_mod.loads(text)
    assert exc.value.code == "bad_json"


def test_nonfinite_param_rejected():
    with pytest.raises(OpError):
        transform_op.matrix({"translate": [float("nan"), 0.0, 0.0]})
    with pytest.raises(OpError):
        transform_op.matrix({"scale": float("inf")})
    with pytest.raises(OpError):
        ops.get("box").evaluate([], {"size": [float("inf"), 1.0, 1.0]}, None)


def test_geometry_ops_reject_image_inputs():
    # An Image reaching a geometry op must be an actionable OpError,
    # never a raw AttributeError or an Instances value wrapping a texture.
    img = ops.get("checker_texture").evaluate([], {"size": 8}, None)
    proto = ops.get("box").evaluate([], {}, None)
    target = ops.get("grid").evaluate([], {}, None)
    cases = [
        ("transform", [img]),
        ("array", [img]),
        ("scatter", [img, target]),
        ("scatter", [proto, img]),
    ]
    for op_name, inputs in cases:
        with pytest.raises(OpError) as exc:
            ops.get(op_name).evaluate(inputs, {}, None)
        assert exc.value.code == "bad_input", op_name


def test_seed_ceiling_is_actionable():
    # scatter/noise_displace previously took seed via common.integer with
    # no ceiling; 2**100 reached rand.py as a raw OverflowError.
    proto = ops.get("box").evaluate([], {}, None)
    target = ops.get("grid").evaluate([], {}, None)
    for op_name, inputs in [("scatter", [proto, target]), ("noise_displace", [target])]:
        with pytest.raises(OpError) as exc:
            ops.get(op_name).evaluate(inputs, {"seed": 2**100}, None)
        assert exc.value.detail["param"] == "seed", op_name
