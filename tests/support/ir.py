"""IR fixtures written by hand (DESIGN 4.1)."""

from __future__ import annotations

import json

from moraine3d.core import asset as asset_mod


def with_knob_values(doc: dict) -> dict:
    """``doc`` with each params entry that names a node param carrying
    that param's value, as the build records it (DESIGN 4.1). A fixture
    states the binding once and the value follows the node."""
    nodes = {n["id"]: n for n in doc.get("nodes", [])}
    for decl in doc.get("params") or []:
        if "value" not in decl and "node" in decl:
            decl["value"] = nodes[decl["node"]]["params"][decl["param"]]
    return doc


def _asset(nodes: list[dict], outputs: dict[str, str]) -> "asset_mod.Asset":
    return asset_mod.loads(
        json.dumps({"build_version": "fixture", "nodes": nodes, "outputs": outputs})
    )


BOX = {"id": "bx01", "op": "box", "params": {}}
