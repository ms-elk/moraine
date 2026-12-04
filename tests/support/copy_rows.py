"""The IR fixture of the per-copy quantifiers: a row of copies and a probe."""

import json


def _row_asset(entries: list[dict], probe_x: float = 1.0, count: int = 3) -> str:
    """A row of `count` unit boxes (x = 0, 1, 2 ...) on the ground and a
    slab under the row; a probe box touching only the copy at probe_x."""
    return json.dumps({
        "build_version": "fixture",
        "nodes": [
            {"id": "b1", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
            {"id": "g1", "op": "transform", "inputs": ["b1"], "params": {"translate": [0.0, 0.5, 0.0]}},
            {"id": "a1", "op": "array", "inputs": ["g1"],
             "params": {"count": count, "step_translate": [1.0, 0.0, 0.0]}},
            {"id": "p1", "op": "box", "params": {"size": [0.5, 0.5, 0.5]}},
            {"id": "p2", "op": "transform", "inputs": ["p1"],
             "params": {"translate": [probe_x, 1.25, 0.0]}},
        ],
        "outputs": {"row": "a1", "probe": "p2"},
        "asserts": entries,
    })
