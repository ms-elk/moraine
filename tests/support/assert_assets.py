"""IR fixtures for the assert tests, and the readers of their reports."""

import json

from moraine3d.core import asset as asset_mod
from moraine3d.verify.validate import validate_outputs
from support.engine import evaluate_records


TAGGED_ASSET = """{
"build_version": "fixture",
"nodes": [
{"id": "b1", "op": "box", "params": {"size": [2.0, 1.0, 2.0]}},
{"id": "g1", "op": "transform", "inputs": ["b1"], "params": {"translate": [0.0, 0.5, 0.0]}},
{"id": "t1", "op": "tag", "inputs": ["g1"], "params": {"name": "top", "select": {"normal_y": {"gt": 0.9}}}},
{"id": "m1", "op": "transform", "inputs": ["t1"], "params": {"translate": [1.0, 0.0, 0.0]}},
{"id": "b2", "op": "box", "params": {"size": [0.5, 0.4, 0.5]}},
{"id": "p1", "op": "place", "inputs": ["m1", "b2"], "params": {"anchor": "top"}}
],
"outputs": {"base": "m1", "crate": "p1"}
}
"""


def _guard(report: dict) -> dict:
    return next(e for e in report["asserts"] if e.get("builtin"))


def _entry(report: dict, aid: str) -> dict:
    return next(e for e in report["asserts"] if e["assert"] == aid)


def _flush_wall_asset(embed: float) -> str:
    """Two 4 m x 1 m slabs stacked with `embed` meters of interpenetration
    over the full 4 m^2 contact face — the interpenetrating wall-section
    class, guarded by the built-in overlap guard alone."""
    return json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "b1", "op": "box", "params": {"size": [4.0, 1.0, 1.0]}},
                {"id": "g1", "op": "transform", "inputs": ["b1"],
                 "params": {"translate": [0.0, 0.5, 0.0]}},
                {"id": "b2", "op": "box", "params": {"size": [4.0, 1.0, 1.0]}},
                {"id": "g2", "op": "transform", "inputs": ["b2"],
                 "params": {"translate": [0.0, 1.5 - embed, 0.0]}},
            ],
            "outputs": {"lower": "g1", "upper": "g2"},
        }
    )


def _run_asserts(asset_json: str) -> dict:
    sc = asset_mod.loads(asset_json)
    recs = evaluate_records(sc)
    return validate_outputs(
        {n: r.value() for n, r in recs.items()},
        checks_policy=sc.checks, asserts=sc.asserts,
    )


def _row_asset(step: float) -> str:
    """One instanced row of unit boxes, no authored asserts; step < 1.0
    interpenetrates copies."""
    return json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g1", "op": "transform", "inputs": ["b1"],
                 "params": {"translate": [0.0, 0.5, 0.0]}},
                {"id": "a1", "op": "array", "inputs": ["g1"],
                 "params": {"count": 3, "step_translate": [step, 0.0, 0.0]}},
            ],
            "outputs": {"row": "a1"},
        }
    )


def _row_asset_with(step: float, asserts: list[dict]) -> str:
    doc = json.loads(_row_asset(step))
    doc["asserts"] = asserts
    return json.dumps(doc)


def _parse_asset() -> str:
    # The stacked-box geometry with one legal authored entry to mutate.
    return _dist_asset(1.3, [
        {"id": "seam", "kind": "embedded", "outputs": ["lower", "upper"],
         "owner": "human"},
    ])


def _dist_asset(dy: float, entries: list[dict]) -> str:
    """The stacked-box geometry of `_assert_asset`, with caller-chosen
    assert entries: dy=1.5 is exactly touching, larger is a gap of
    dy - 1.5, smaller an interpenetration."""
    return json.dumps(
        {
            "build_version": "fixture",
            "nodes": [
                {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g1", "op": "transform", "inputs": ["b1"],
                 "params": {"translate": [0.0, 0.5, 0.0]}},
                {"id": "b2", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
                {"id": "g2", "op": "transform", "inputs": ["b2"],
                 "params": {"translate": [0.0, dy, 0.0]}},
            ],
            "outputs": {"lower": "g1", "upper": "g2"},
            "asserts": entries,
        }
    )


def _dim(entries: list[dict]) -> dict:
    # The stacked boxes at dy=2.0: lower spans y 0..1, upper y 1.5..2.5,
    # both 1 m wide in x and z.
    return _run_asserts(_dist_asset(2.0, entries))
