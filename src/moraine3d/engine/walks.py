"""Read-only walks over an evaluated asset (DESIGN 4.1, 5.1, 9.1): the
advisory warnings, the frame provenance and the material origins a
report carries. Each takes the ``Evaluation`` and evaluates nothing.

The warnings cover root-asset nodes only: a warning names an edit
site, and a node inside a referenced asset is one the consumer cannot
edit — the producer's own validate reports it. The walks still cross
references where the root's surface arrives through one.
"""

from __future__ import annotations

from .. import ops
from ..cache.records import stats_attributes
from ..core.mesh import Image, no_copies, proto_of
from ..ops import smooth_normals
from .evaluator import Evaluation, _carried_refs, _material_policy


def _downstream_maps(ev: Evaluation) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Root-asset carried adjacency (input -> evaluated consumers) and
    output node -> output names — built once per warning pass."""
    down: dict[str, list[str]] = {}
    for nid, node in ev.root.nodes.items():
        if ev.root_record(nid) is None:
            continue
        for ref in _carried_refs(node):
            down.setdefault(ref, []).append(nid)
    by_node: dict[str, list[str]] = {}
    for name, nid in ev.root.outputs.items():
        by_node.setdefault(nid, []).append(name)
    return down, by_node


def _reached_outputs(node_id: str, down: dict, by_node: dict) -> list[str]:
    """Root output names whose surface the node's value flows into
    (downstream along carried inputs); empty for a value that only
    anchors, targets, or cuts and never itself ships."""
    reached: list[str] = []
    seen: set[str] = set()
    stack = [node_id]
    while stack:
        nid = stack.pop()
        if nid in seen:
            continue
        seen.add(nid)
        reached.extend(by_node.get(nid, []))
        stack.extend(down.get(nid, []))
    return sorted(reached)


def attribute_drop_warnings(ev: Evaluation) -> list[dict]:
    """Advisory findings: root-asset nodes whose op drops attribute
    slots, face groups, or a bound material present on an input
    (``ATTRIBUTE_POLICY`` / ``MATERIAL_POLICY`` contracts — never
    silent, DESIGN P6), restricted to losses that reach an output:
    the dropped slot, group, or material is still absent at some
    root output the node's value flows into. A loss re-authored
    downstream (``unwrap`` after the boolean, the material re-bound
    as the part's last node) never ships, and a value that only cuts
    or anchors reaches no output — neither is reported. Only
    meaningful after ``records()``/``results()``.
    """
    warnings: list[dict] = []
    down, by_node = _downstream_maps(ev)
    for node_id, node in ev.root.nodes.items():
        if ev.root_record(node_id) is None:
            continue
        op = ops.get(node.op)
        attr_drops = getattr(op, "ATTRIBUTE_POLICY", "preserved") == "dropped"
        mat_drops = _material_policy(op) == "dropped"
        if not attr_drops and not mat_drops:
            continue
        dropped: set[str] = set()
        materials: set[str] = set()
        groups: set[str] = set()
        for ref in node.inputs:
            up = ev.root_record(ref)
            if up is None:
                continue
            if attr_drops:
                dropped.update(stats_attributes(up.stats))
                groups.update(up.stats.get("groups", {}))
            if mat_drops and "material" in up.stats:
                materials.add(up.stats["material"])
        if not (dropped or groups or materials):
            continue
        reached = _reached_outputs(node_id, down, by_node)
        if not reached:
            continue
        at_output = {
            name: ev.root_record(ev.root.outputs[name]).stats for name in reached
        }
        # An output without copies is absent (DESIGN 4.1): nothing
        # of it ships, so no loss reaches it.
        at_output = {n: st for n, st in at_output.items() if not no_copies(st)}
        if not at_output:
            continue
        lost_attrs = sorted(
            s for s in dropped
            if any(s not in stats_attributes(st) for st in at_output.values())
        )
        lost_groups = sorted(
            g for g in groups
            if any(g not in st.get("groups", {}) for st in at_output.values())
        )
        bare = sorted(name for name, st in at_output.items() if "material" not in st)
        if lost_attrs:
            outs = sorted(
                name for name, st in at_output.items()
                if any(s not in stats_attributes(st) for s in lost_attrs)
            )
            warnings.append(
                {
                    "warning": "attributes_dropped",
                    "node": node_id,
                    "op": node.op,
                    "dropped": lost_attrs,
                    "outputs": outs,
                    "note": f"{node.op} rebuilds topology and drops these input "
                    f"slots (semantics contract), and nothing downstream "
                    f"re-authors them before the outputs named; unwrap after "
                    f"{node.op} if they are needed",
                }
            )
        if lost_groups:
            outs = sorted(
                name for name, st in at_output.items()
                if any(g not in st.get("groups", {}) for g in lost_groups)
            )
            warnings.append(
                {
                    "warning": "groups_dropped",
                    "node": node_id,
                    "op": node.op,
                    "groups": lost_groups,
                    "outputs": outs,
                    "note": f"{node.op} rebuilds topology and drops these face "
                    f"groups (semantics contract), and the outputs named "
                    f"ship without them; re-apply tag after {node.op} if a "
                    f"consumer places against them",
                }
            )
        if materials and bare:
            warnings.append(
                {
                    "warning": "material_dropped",
                    "node": node_id,
                    "op": node.op,
                    "materials": sorted(materials),
                    "outputs": bare,
                    "note": f"{node.op} rebuilds its result and drops the input "
                    f"material (semantics contract), and the outputs named "
                    f"ship with no material; re-apply the material node "
                    f"after {node.op}",
                }
            )
    return ev.sited(warnings)


def _curved(ev: Evaluation, key: tuple) -> bool:
    """Whether the flat-shaded value at ``key`` has curved surface to
    restore (``smooth_normals.would_smooth`` at the default threshold)."""
    value = ev.record_at(key).value()
    mesh = proto_of(value) if not isinstance(value, Image) else None
    return mesh is not None and smooth_normals.would_smooth(mesh)


def shading_warnings(ev: Evaluation) -> list[dict]:
    """Advisory findings: a ``boolean`` output with curved surface
    reaching a root-asset ``material`` node with its flat shading
    intact — no shading-replacing op in between — so the bound
    surface loses curved shading. Fires per material node (the edit
    site is that node's input chain), crosses ``asset_ref``
    boundaries via the reference aliases (a boolean from another
    asset is labeled ``asset:id`` — node ids are per-file), follows
    only surface-carrying inputs (``CARRIED_INPUTS``), and stops at
    ``SHADING_POLICY: "replaced"`` ops, whose output shading is
    independent of the input's. Gated on face-normal spread: an
    all-planar boolean output (a box minus a box) shades identically
    flat or smooth, so ``smooth_normals`` would change nothing and
    nothing is reported. Only meaningful after
    ``records()``/``results()``.
    """
    warnings: list[dict] = []
    path, token = ev.root.path, ""
    curved_memo: dict[tuple, bool] = {}

    def curved(key: tuple) -> bool:
        # Several materials may reach one boolean: one mesh load per
        # boolean, not per material.
        if key not in curved_memo:
            curved_memo[key] = _curved(ev, key)
        return curved_memo[key]

    for node_id, node in ev.root.nodes.items():
        if node.op != "material" or ev.root_record(node_id) is None:
            continue
        booleans: set[str] = set()
        seen_keys: set[tuple] = set()
        stack = [(path, token, ref) for ref in node.inputs]
        while stack:
            cur = stack.pop()
            if cur in seen_keys or ev.record_at(cur) is None:
                continue
            seen_keys.add(cur)
            cpath, ctoken, cid = cur
            csc = ev.instance(cpath, ctoken)
            if csc is None:
                continue
            cnode = csc.nodes[cid]
            cop = ops.get(cnode.op)
            if getattr(cop, "SHADING_POLICY", "preserved") == "replaced":
                # A shading-replacing op ends the causal chain:
                # nothing upstream reaches the material's surface.
                # Whether its own flat output warrants the warning
                # is the op's declaration (FLAT_SHADING_SOURCE),
                # like every other fact this walk consumes.
                if getattr(cop, "FLAT_SHADING_SOURCE", False) and curved(cur):
                    booleans.add(
                        cid if cpath == path
                        else f"{ev.rel(cpath)}:{cid}"
                    )
                continue
            if getattr(cop, "IS_REFERENCE", False):
                alias = ev.ref_aliases.get(cur)
                if alias is not None:
                    stack.append(alias)
                continue
            stack.extend((cpath, ctoken, r) for r in _carried_refs(cnode))
        if booleans:
            warnings.append(
                {
                    "warning": "flat_shading",
                    "node": node_id,
                    "op": "material",
                    "booleans": sorted(booleans),
                    "note": "a boolean output with curved surface reaches "
                    "this material without smooth_normals in between; "
                    "boolean output is flat-shaded - insert smooth_normals "
                    "after the boolean to restore curved-surface shading",
                }
            )
    return ev.sited(warnings)


def mate_frames(ev: Evaluation) -> list[dict]:
    """Frame provenance of every evaluated root-asset node whose op
    declares ``frame_provenance`` (``mate``): one row per node with
    the origin word per role (``opening`` / ``centroid``, DESIGN
    5.1). The op's own report of a fact its execution never
    surfaces — the area-centroid fallback is silent, and the paired
    ``mated`` shares the frame and passes — carried by ``validate``
    under ``mates``. Only meaningful after ``records()``/``results()``.
    """
    rows: list[dict] = []
    for node_id, node in ev.root.nodes.items():
        if ev.root_record(node_id) is None:
            continue
        provenance = getattr(ops.get(node.op), "frame_provenance", None)
        if provenance is None:
            continue
        inputs = [ev.root_record(ref).value() for ref in node.inputs]
        rows.append({"node": node_id, **provenance(inputs, node.params)})
    return ev.sited(rows)


def material_origins(ev: Evaluation) -> dict[str, dict]:
    """Which references each root output's material arrives through
    (DESIGN 9.1).

    Per output: ``refs`` — the reference node ids the output's
    material arrives through when nothing local authors an identity
    (the fix target for a name collision the consumer cannot
    otherwise repair: ``material_rename`` on that node); empty when
    this asset authors the identity (``authors_material`` — a local
    ``material`` node, or a ``asset_ref`` carrying
    ``material_rename``: the consumer named it) or the carried
    closure crosses no reference. The walk follows
    ``CARRIED_INPUTS`` only (a scatter target or a place anchor
    base never reaches the output's surface, so neither its
    material nor its references count — the same rule the shading
    walk uses) and is op-trait-driven (``IS_REFERENCE`` /
    ``authors_material``), never module identity. Asset structure
    only — no values are loaded.
    """
    sc = ev.root
    origins: dict[str, dict] = {}
    for name, root_id in sc.outputs.items():
        local = False
        ref_ids: list[str] = []
        seen: set[str] = set()
        stack = [root_id]
        while stack:
            nid = stack.pop()
            if nid in seen:
                continue
            seen.add(nid)
            node = sc.nodes[nid]
            op = ops.get(node.op)
            if getattr(op, "IS_REFERENCE", False):
                ref_ids.append(nid)
            authors = getattr(op, "authors_material", None)
            if authors is not None and authors(node.params):
                local = True
            stack.extend(_carried_refs(node))
        origins[name] = {"refs": [] if local else sorted(ref_ids)}
    return origins
