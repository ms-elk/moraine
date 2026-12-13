"""Asset-level aggregate over per-output stats: the one derivation the
``stats`` report and the viewer HUD both read (DESIGN 6, 7.2).

Per-value ``stats()`` (core.mesh) describes one output; this rolls the
set up into the asset numbers a human budgets against.
"""

from __future__ import annotations

import itertools

import numpy as np

from ..core.mesh import NEUTRAL_MATERIAL_NAME, stat_num, stat_vec
from ..core.placement import Tree


def asset_rollup(
    stats_by_name: dict[str, dict], node_count: int,
    parents: dict[str, dict] | None = None,
) -> dict:
    """Asset-level aggregate over per-output stats (token economy, DESIGN 8.2).

    ``verts``/``tris`` are rendered totals (instance counts multiplied
    in) — the asset-budget number — where the per-output entries report
    the prototype. ``parts`` counts exportable parts by the DESIGN 4.1
    budget vocabulary: mesh outputs, an instanced output as one part, an
    image output as none. Under ``parents`` (the asset's root object,
    DESIGN 4.1) an output counts once for each placement, in ``parts``
    and in the rendered totals alike, and ``bounds`` holds each
    placement's box where its parents put it: the box of the unplaced
    box's corners, which a turn other than a quarter turn makes larger
    than the placed part. Image outputs carry no geometry and are
    excluded from the geometry aggregates. ``materials`` lists the
    material identities the asset ships (every mesh output,
    reference-borne identities included — the budget's scope, DESIGN
    4.1) by name, from cached stats alone — no value loads (DESIGN 8.2
    tiering); an unmaterialed part ships the neutral default, so it
    counts as one. Content identity (the budget gate and the uniqueness
    gate) is validate's job — the two counts agree whenever the
    uniqueness gate is green.
    """
    meshes = {n: s for n, s in stats_by_name.items() if s.get("kind") != "image"}
    tree = Tree(parents, meshes) if parents else None
    placed = {n: 1 if tree is None else tree.count(n) for n in meshes}
    roll: dict = {
        "outputs": len(stats_by_name),
        "parts": sum(placed.values()),
        "nodes": node_count,
        "instances": sum(
            s["instances"] * placed[n] for n, s in meshes.items() if "instances" in s
        ),
        "verts": sum(
            s["verts"] * s.get("instances", 1) * placed[n] for n, s in meshes.items()
        ),
        "tris": sum(
            s["tris"] * s.get("instances", 1) * placed[n] for n, s in meshes.items()
        ),
    }
    if meshes:
        by_name: dict[str, list[str]] = {}
        for n, s in meshes.items():
            by_name.setdefault(s.get("material") or NEUTRAL_MATERIAL_NAME, []).append(n)
        roll["materials"] = {
            "count": len(by_name),
            "identities": [
                {"name": k, "outputs": v} for k, v in sorted(by_name.items())
            ],
        }
        boxes = [
            box for n, s in meshes.items()
            for box in _placed_boxes(s["bounds"], tree, n)
        ]
        mins = [lo for lo, _ in boxes]
        maxs = [hi for _, hi in boxes]
        # A null component (non-finite geometry, JSON-safe per mesh.stats)
        # makes that axis of the union null too — never a number that
        # pretends the overflowed output is not there.
        lo = [_axis_extreme(v, min) for v in zip(*mins)]
        hi = [_axis_extreme(v, max) for v in zip(*maxs)]
        roll["bounds"] = {
            "min": lo,
            "max": hi,
            "size": [
                None if a is None or b is None else stat_num(b - a)
                for a, b in zip(lo, hi)
            ],
        }
    return roll


def _axis_extreme(values, pick):
    return None if any(v is None for v in values) else pick(values)


def _placed_boxes(bounds: dict, tree: Tree | None, name: str) -> list[tuple[list, list]]:
    """An output's box once for each placement, where the parents on
    its path put it. With no parent above it, the box as it is."""
    box = (bounds["min"], bounds["max"])
    if tree is None:
        return [box]
    return [
        box if len(unit.path) == 1 else _moved(*box, unit.leaves[0].matrix())
        for unit in tree.units(name)
    ]


def _moved(lo: list, hi: list, m: np.ndarray) -> tuple[list, list]:
    """A box under a placement's matrix. A null component (non-finite
    geometry) stays null on its own axis under a move alone, and a
    turn carries it to every axis."""
    if np.array_equal(m[:3, :3], np.eye(3)):
        def move(vec):
            return [
                None if v is None else stat_num(v + t)
                for v, t in zip(vec, m[:3, 3])
            ]
        return move(lo), move(hi)
    if any(v is None for v in (*lo, *hi)):
        return [None] * 3, [None] * 3
    corners = np.array(list(itertools.product(*zip(lo, hi))))
    at = corners @ m[:3, :3].T + m[:3, 3]
    return stat_vec(at.min(axis=0)), stat_vec(at.max(axis=0))
