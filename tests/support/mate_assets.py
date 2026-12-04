"""IR fixtures of a duct mated into a wall's opening."""

import json


def _asset(nodes: list[dict], outputs: dict, asserts: list[dict], checks=None) -> str:
    doc = {"build_version": "fixture", "nodes": nodes, "outputs": outputs}
    if checks:
        doc["checks"] = checks
    doc["asserts"] = asserts
    return json.dumps(doc)


_WALL_NODES = [
    {"id": "wl01", "op": "box", "params": {"size": [4.0, 3.0, 0.2]}},
    {"id": "wl02", "op": "transform", "inputs": ["wl01"], "params": {"translate": [0.0, 1.5, 0.0]}},
    {"id": "pt01", "op": "box", "params": {"size": [0.5, 0.7, 0.6]}},
    {"id": "pt02", "op": "transform", "inputs": ["pt01"], "params": {"translate": [0.8, 1.8, 0.0]}},
    {"id": "wl03", "op": "boolean", "inputs": ["wl02", "pt02"], "params": {"mode": "difference"}},
    {"id": "wl04", "op": "tag", "inputs": ["wl03"],
     "params": {"name": "port", "select": {"normal_z": {"gt": 0.9}, "center_z": {"gt": 0.09}}}},
    {"id": "dt01", "op": "box", "params": {"size": [0.6, 0.8, 1.0]}},
    {"id": "dt02", "op": "box", "params": {"size": [0.5, 0.7, 1.4]}},
    {"id": "dt03", "op": "boolean", "inputs": ["dt01", "dt02"], "params": {"mode": "difference"}},
    {"id": "dt04", "op": "tag", "inputs": ["dt03"],
     "params": {"name": "dock", "select": {"normal_z": {"lt": -0.9}, "center_z": {"lt": -0.49}}}},
]


_MATE_NODE = {"id": "dt05", "op": "mate", "inputs": ["wl04", "dt04"],
              "params": {"anchor": "port", "face": "dock"}}


# The built-in overlap guard covers interpenetration; contact is the
# authored other half of the resting-contact idiom.
_GUARDS = [
    {"id": "duct_meets_wall", "kind": "contact", "outputs": ["wall", "duct"], "owner": "agent"},
]


_MATED = {"id": "duct_mated", "kind": "mated", "faces": [["wall", "port"], ["duct", "dock"]],
          "owner": "human"}


def _duct_asset(placer: dict, asserts: list[dict]) -> str:
    return _asset(
        _WALL_NODES + [placer], {"wall": "wl04", "duct": "dt05"}, asserts,
    )
