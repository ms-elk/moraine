"""Parents through the export (DESIGN 9.1): the declared hierarchy as
nodes, each output's mesh written once, and the counts that take an
output once for each placement (DESIGN 4.1, 6)."""

import json

import numpy as np
import pytest

from moraine3d.app.cli import main
from moraine3d.core import asset as asset_mod
from moraine3d.core.glb import build_glb
from moraine3d.core.placement import Tree
from moraine3d.engine import validation
from moraine3d.engine.export import in_export_order
from moraine3d.engine.stats import asset_rollup
from moraine3d.ops import array, box, transform
from support.engine import Evaluation, export_asset
from support.recipes import build_recipe
from tests.test_export import parse_glb, read_accessor

# One tire and one rim, built once around the origin with the axle
# along X, and placed by four parents. The checks still read an
# output's unplaced form, which sits half under the ground.
CAR = '''R = 0.3
tire = mo.cylinder(id = "tire_outer", radius = R, height = 0.2, segments = 24)
bore = mo.cylinder(id = "tire_bore", radius = 0.2, height = 0.3, segments = 24)
tire = mo.boolean(tire, bore, id = "tire_ring", mode = "difference")
tire = mo.transform(tire, id = "tire_axis", rotate_deg = [0, 0, 90])
rim = mo.cylinder(id = "rim_disc", radius = 0.19, height = 0.16, segments = 24)
rim = mo.transform(rim, id = "rim_axis", rotate_deg = [0, 0, 90])
body = mo.transform(mo.box(id = "body_box", size = [1.2, 0.4, 2.4]), id = "body_up", translate = [0, 0.5, 0])
mo.output("tire", tire)
mo.output("rim", rim)
mo.output("body", body)
mo.waive("tire", "not_sunk")
mo.waive("rim", "not_sunk")
'''
WHEELS = '''mo.parent("wheel_fl", ["tire", "rim"], translate = [0.75, R, 0.8])
mo.parent("wheel_fr", ["tire", "rim"], translate = [-0.75, R, 0.8])
mo.parent("wheel_rl", ["tire", "rim"], translate = [0.75, R, -0.8])
mo.parent("wheel_rr", ["tire", "rim"], translate = [-0.75, R, -0.8])
'''
WHEEL_AT = {
    "wheel_fl": [0.75, 0.3, 0.8], "wheel_fr": [-0.75, 0.3, 0.8],
    "wheel_rl": [0.75, 0.3, -0.8], "wheel_rr": [-0.75, 0.3, -0.8],
}

# A slab standing on the ground, 2 x 2 x 1 with a corner at (1, 2, 0.5).
SLAB = '''slab = mo.transform(mo.box(id = "slab_box", size = [2, 2, 1]), id = "slab_up", translate = [0, 1, 0])
mo.output("slab", slab)
'''


def _built(tmp_path, monkeypatch, text, **files):
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    return build_recipe(tmp_path / "car", text, name="car", files=files).target.asset


def _exported(tmp_path, monkeypatch, text, **files):
    """The export's report with the GLB it wrote, parsed."""
    sc = _built(tmp_path, monkeypatch, text, **files)
    report = export_asset(sc, profile="gltf", out_dir=tmp_path / "exports")
    assert report["ok"] is True, report
    doc, binary = parse_glb((tmp_path / "exports" / "car.glb").read_bytes())
    return report, doc, binary


def _turn(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _scene(doc) -> dict[str, tuple[np.ndarray, dict]]:
    """Every node by its path, with its matrix in the scene, as a glTF
    reader composes one: translation times rotation, down the tree."""
    found: dict[str, tuple[np.ndarray, dict]] = {}

    def walk(index, above, path):
        node = doc["nodes"][index]
        m = np.eye(4)
        m[:3, :3] = _turn(node.get("rotation", [0.0, 0.0, 0.0, 1.0]))
        m[:3, 3] = node.get("translation", [0.0, 0.0, 0.0])
        m = above @ m
        path = path + (node["name"],)
        assert "/".join(path) not in found
        found["/".join(path)] = (m, node)
        for child in node.get("children", []):
            walk(child, m, path)

    for root in doc["scenes"][0]["nodes"]:
        walk(root, np.eye(4), ())
    assert len(found) == len(doc["nodes"])
    return found


def _points(doc, binary, node) -> np.ndarray:
    mesh = doc["meshes"][node["mesh"]]
    return read_accessor(doc, binary, mesh["primitives"][0]["attributes"]["POSITION"])


def _placed(doc, binary, path) -> np.ndarray:
    m, node = _scene(doc)[path]
    pts = _points(doc, binary, node).astype(np.float64)
    return pts @ m[:3, :3].T + m[:3, 3]


# -- the wheels ------------------------------------------------------------------


def test_the_wheels_export_as_the_declared_tree(tmp_path, monkeypatch):
    """DESIGN 9.1: each output is one mesh, written once; a parent is a
    node of its name carrying its `translate`; an output parents hold
    is drawn by a node under each and none at the root; meshes and the
    nodes of each level come in the order of their names."""
    _, doc, _ = _exported(tmp_path, monkeypatch, CAR + WHEELS)
    assert [m["name"] for m in doc["meshes"]] == ["body", "rim", "tire"]
    nodes = doc["nodes"]
    roots = [nodes[i] for i in doc["scenes"][0]["nodes"]]
    assert [n["name"] for n in roots] == ["body", *sorted(WHEEL_AT)]
    assert roots[0] == {"name": "body", "mesh": 0}
    for wheel in roots[1:]:
        assert set(wheel) == {"name", "translation", "children"}
        assert wheel["translation"] == WHEEL_AT[wheel["name"]]
        # A part built around the origin has its node at the parent's.
        assert [nodes[i] for i in wheel["children"]] == [
            {"name": "rim", "mesh": 1}, {"name": "tire", "mesh": 2},
        ]
    assert len(nodes) == 1 + 4 * 3
    assert "extensionsUsed" not in doc


def test_a_wheel_lands_where_its_parent_puts_it(tmp_path, monkeypatch):
    """DESIGN 9.1: the nodes down a path multiply to the placement's
    matrix (DESIGN 4.1), so the one tire mesh, a ring of radius 0.3 and
    width 0.2 about the origin, stands on the ground at each wheel."""
    _, doc, binary = _exported(tmp_path, monkeypatch, CAR + WHEELS)
    for wheel, at in WHEEL_AT.items():
        pts = _placed(doc, binary, f"{wheel}/tire")
        assert pts.min(axis=0) == pytest.approx(np.array(at) - [0.1, 0.3, 0.3], abs=1e-6)
        assert pts.max(axis=0) == pytest.approx(np.array(at) + [0.1, 0.3, 0.3], abs=1e-6)
        assert _placed(doc, binary, f"{wheel}/rim").max(axis=0) == pytest.approx(
            np.array(at) + [0.08, 0.19, 0.19], abs=1e-6
        )


def test_the_report_and_the_manifest_list_the_placements(tmp_path, monkeypatch):
    """DESIGN 6: `outputs` is the per-output record the manifest holds,
    an output parents hold listing the paths of its `placements`."""
    report, _, _ = _exported(tmp_path, monkeypatch, CAR + WHEELS)
    manifest = json.loads(
        (tmp_path / "exports" / "car.manifest.json").read_text(encoding="utf-8")
    )
    assert report["outputs"] == manifest["outputs"]
    assert report["outputs"]["tire"]["placements"] == [
        f"{wheel}/tire" for wheel in sorted(WHEEL_AT)
    ]
    assert "placements" not in report["outputs"]["body"]


def test_the_budgets_count_each_placement(tmp_path, monkeypatch, capsys):
    """DESIGN 4.1: `triangles` and `parts` count an output once for
    each placement, the mesh being shared and each placement drawn, and
    a parent is no part itself. DESIGN 6: `stats` rolls up the same
    counts, and lists the placements on the output."""
    over = "mo.budget(triangles = 100000, parts = 8)\n"
    sc = _built(tmp_path, monkeypatch, CAR + WHEELS, **{"car.requirements.star": over})
    report, _ = validation.report(sc, Evaluation(sc))
    by_key = {e["budget"]: e for e in report["budgets"]}
    capsys.readouterr()
    assert main(["stats", str(tmp_path / "car")]) == 0
    stats = json.loads(capsys.readouterr().out)
    each = {n: stats["outputs"][n]["tris"] for n in ("tire", "rim", "body")}

    assert by_key["parts"]["count"] == 9 and by_key["parts"]["ok"] is False
    assert "an output parents hold as one for each placement" in by_key["parts"]["fix"]
    assert by_key["triangles"]["count"] == 4 * (each["tire"] + each["rim"]) + each["body"]
    assert stats["asset"]["parts"] == 9
    assert stats["asset"]["tris"] == by_key["triangles"]["count"]
    assert stats["outputs"]["rim"]["placements"] == [
        f"{wheel}/rim" for wheel in sorted(WHEEL_AT)
    ]
    # The asset's box holds the wheels where they stand.
    assert stats["asset"]["bounds"] == {
        "min": [-0.85, 0.0, -1.2], "max": [0.85, 0.7, 1.2], "size": [1.7, 0.7, 2.4],
    }


# -- pivots and nesting ----------------------------------------------------------


NESTED = SLAB + '''mo.parent("hatch", ["slab"], pivot = [0, 1, 0], rotate_deg = [90, 0, 0])
mo.parent("car", ["hatch"], pivot = [0.5, 0, 0], translate = [1, 0, 0], rotate_deg = [0, 90, 0])
'''


def test_a_nested_parent_starts_from_the_pivot_above_it(tmp_path, monkeypatch):
    """DESIGN 9.1: a parent's node carries its `translate` and its
    turn; an output's node carries `-pivot` alone, and a held parent's
    its own `translate` less the pivot of the parent above it."""
    _, doc, _ = _exported(tmp_path, monkeypatch, NESTED)
    nodes = _scene(doc)
    half = np.sqrt(0.5)
    car, hatch, slab = (nodes[p][1] for p in ("car", "car/hatch", "car/hatch/slab"))
    assert car["translation"] == [1.0, 0.0, 0.0]
    assert car["rotation"] == pytest.approx([0.0, half, 0.0, half])
    assert hatch["translation"] == [-0.5, 1.0, 0.0]  # [0, 1, 0] - [0.5, 0, 0]
    assert hatch["rotation"] == pytest.approx([half, 0.0, 0.0, half])
    assert slab == {"name": "slab", "mesh": 0, "translation": [0.0, -1.0, 0.0]}
    assert doc["scenes"][0]["nodes"] == [0] and len(doc["nodes"]) == 3


def test_a_nested_vertex_lands_where_the_parents_put_it(tmp_path, monkeypatch):
    """DESIGN 4.1: a placement's matrix is the product of its parents,
    outermost first, each `T(translate) R T(-pivot)`. The slab's
    corner (1, 2, 0.5) turns a quarter about X at (0, 1, 0), reaching
    (1, 0.5, 1), then a quarter about Y at (0.5, 0, 0), reaching
    (1, 0.5, -0.5), and moves by (1, 0, 0) with the pivot."""
    _, doc, binary = _exported(tmp_path, monkeypatch, NESTED)
    unplaced = _points(doc, binary, _scene(doc)["car/hatch/slab"][1])
    corner = int(np.argmin(np.abs(unplaced - [1.0, 2.0, 0.5]).sum(axis=1)))
    assert unplaced[corner] == pytest.approx([1.0, 2.0, 0.5])
    placed = _placed(doc, binary, "car/hatch/slab")
    assert placed[corner] == pytest.approx([2.0, 0.5, -0.5], abs=1e-6)


def test_a_parent_that_moves_nothing_stays_a_node(tmp_path, monkeypatch):
    """DESIGN 9.1: the writer keeps a parent that holds one child and
    moves nothing, and a node states no transform it does not have."""
    _, doc, _ = _exported(tmp_path, monkeypatch, SLAB + 'mo.parent("unit", ["slab"])\n')
    assert doc["nodes"] == [
        {"name": "unit", "children": [1]}, {"name": "slab", "mesh": 0},
    ]
    assert doc["scenes"][0]["nodes"] == [0]


def test_the_declared_order_moves_no_byte(tmp_path, monkeypatch):
    """DESIGN 9.1: the nodes of each level are written in the order of
    their names, so the order a recipe declares its parents and their
    children in moves no byte of the export."""
    turned = "".join(reversed(WHEELS.splitlines(keepends=True))).replace(
        '["tire", "rim"]', '["rim", "tire"]'
    )
    _exported(tmp_path / "a", monkeypatch, CAR + WHEELS)
    _exported(tmp_path / "b", monkeypatch, CAR + turned)
    first, second = (
        (tmp_path / side / "exports" / "car.glb").read_bytes() for side in "ab"
    )
    assert first == second


def test_a_deep_hierarchy_exports(tmp_path, monkeypatch):
    """DESIGN 4.1: a parent is held by one parent at most, at any
    depth, so a hierarchy deeper than the interpreter's stack is still
    the declared tree to the export, the budgets, and `stats`
    (DESIGN 9.1, 6)."""
    depth = 1500
    step = {"pivot": [0.0, 0.0, 0.0], "translate": [0.0, 0.0, 0.5], "rotate_deg": [0.0, 0.0, 0.0]}
    parents = {"p0": {"children": ["part"], **step}}
    for level in range(1, depth):
        parents[f"p{level}"] = {"children": [f"p{level - 1}"], **step}
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    path = tmp_path / "deep.mora"
    path.write_text(json.dumps({
        "build_version": "fixture",
        "nodes": [
            {"id": "b", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
            {"id": "up", "op": "transform", "inputs": ["b"], "params": {"translate": [0.0, 0.5, 0.0]}},
        ],
        "outputs": {"part": "up"},
        "parents": parents,
        "budgets": {"parts": 1},
    }), encoding="utf-8", newline="\n")
    sc = asset_mod.load(path)
    report = export_asset(sc, profile="gltf", out_dir=tmp_path / "exports")
    assert report["ok"] is True, report
    assert report["outputs"]["part"]["placements"][0].count("/") == depth
    doc, _ = parse_glb((tmp_path / "exports" / "deep.glb").read_bytes())
    nodes = doc["nodes"]
    assert len(nodes) == depth + 1 and doc["scenes"][0]["nodes"] == [0]
    assert nodes[0]["name"] == f"p{depth - 1}"
    assert all(nodes[i]["children"] == [i + 1] for i in range(depth))
    assert nodes[depth] == {"name": "part", "mesh": 0}
    stats = {n: r.stats for n, r in Evaluation(sc).records().items()}
    roll = asset_rollup(stats, len(sc.nodes), sc.parents)
    assert roll["parts"] == 1
    assert roll["bounds"]["min"] == [-0.5, 0.0, depth * 0.5 - 0.5]


# -- copies and absence ----------------------------------------------------------


ROW = '''block = mo.transform(mo.box(id = "block_box", size = [0.2, 0.2, 0.2]), id = "block_up", translate = [0, 0.1, 0])
count = mo.param("count", 3, min = 0, max = 8)
mo.output("blocks", mo.array(block, id = "block_row", count = count, step_translate = [0.5, 0, 0]))
mo.output("slab", mo.transform(mo.box(id = "slab_box", size = [1, 0.1, 1]), id = "slab_up", translate = [0, 0.05, -2]))
mo.parent("near", ["blocks"], pivot = [0.5, 0, 0], translate = [0, 0, 1])
mo.parent("far", ["blocks", "slab"], translate = [0, 0, 3])
'''


def test_an_instanced_output_keeps_its_copies_under_each_parent(tmp_path, monkeypatch):
    """DESIGN 9.1: an instanced output parents hold keeps its copies
    under each, every node that draws it carrying the extension over
    the same accessors, on one mesh. DESIGN 4.1: 12 triangles in 3
    copies under 2 parents are 2 parts and 72 triangles."""
    report, doc, binary = _exported(tmp_path, monkeypatch, ROW)
    nodes = _scene(doc)
    near, far = nodes["near/blocks"][1], nodes["far/blocks"][1]
    assert near["mesh"] == far["mesh"] and len(doc["meshes"]) == 2
    assert near["extensions"] == far["extensions"]
    assert near["translation"] == [-0.5, 0.0, 0.0] and "translation" not in far
    assert doc["extensionsRequired"] == ["EXT_mesh_gpu_instancing"]
    copies = read_accessor(
        doc, binary, near["extensions"]["EXT_mesh_gpu_instancing"]["attributes"]["TRANSLATION"]
    )
    assert copies[:, 0] == pytest.approx([0.0, 0.5, 1.0])
    assert report["outputs"]["blocks"]["instances"] == 3

    sc = _built(tmp_path, monkeypatch, ROW)
    stats = {n: r.stats for n, r in Evaluation(sc).records().items() if n == "blocks"}
    roll = asset_rollup(stats, 0, sc.parents)
    assert (roll["parts"], roll["tris"], roll["instances"]) == (2, 72, 6)


def test_an_absent_child_has_no_node(tmp_path, monkeypatch):
    """DESIGN 4.1: a parent skips a child that is absent, and is absent
    itself when every child is. DESIGN 9.1: a parent that is not
    absent is a node."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    sc = build_recipe(
        tmp_path / "car", ROW, name="car", offered={"count": 0}, write=False,
    ).target.asset
    report = export_asset(sc, profile="gltf", out_dir=tmp_path / "exports")
    assert report["ok"] is True, report
    doc, _ = parse_glb((tmp_path / "exports" / "car.glb").read_bytes())
    assert sorted(_scene(doc)) == ["far", "far/slab"]


# -- a lone root -----------------------------------------------------------------


def _warnings(tmp_path, monkeypatch, text) -> list[dict]:
    report, _, _ = _exported(tmp_path, monkeypatch, text)
    return [
        w for w in report.get("warnings", []) if w["warning"] == "root_parent_placed"
    ]


@pytest.mark.parametrize("parent", [
    'mo.parent("door", ["slab"], translate = [0, 0, 2])\n',
    'mo.parent("door", ["slab"], rotate_deg = [0, 30, 0])\n',
    # A pivot alone moves nothing, and its node sits at the pivot.
    'mo.parent("door", ["slab"], pivot = [1, 0, 0])\n',
])
def test_a_lone_root_parent_with_a_transform_is_reported(tmp_path, monkeypatch, parent):
    """DESIGN 9.1: where the export's one root node is a parent written
    with a transform, the profile says so in a `root_parent_placed`
    row that gates nothing, whose fix holds the parent under an outer
    one left at its defaults."""
    (row,) = _warnings(tmp_path, monkeypatch, SLAB + parent)
    assert row["parent"] == "door"
    assert 'mo.parent("door_unit", ["door"])' in row["fix"]


@pytest.mark.parametrize("parents", [
    # The fix: the lone root carries no transform.
    'mo.parent("door", ["slab"], translate = [0, 0, 2])\nmo.parent("door_unit", ["door"])\n',
    'mo.parent("door", ["slab"])\n',
    "",
], ids=["held", "unmoved", "none"])
def test_a_lone_root_without_a_transform_is_not(tmp_path, monkeypatch, parents):
    """DESIGN 9.1: the row's test is the writer's own test of whether
    it writes the root node a transform."""
    assert _warnings(tmp_path, monkeypatch, SLAB + parents) == []


def test_two_roots_draw_no_row(tmp_path, monkeypatch):
    """DESIGN 9.1: the row is for the export's one root node."""
    text = SLAB + (
        'mo.output("post", mo.transform(mo.box(id = "post_box", size = [0.1, 1, 0.1]),'
        ' id = "post_up", translate = [3, 0.5, 0]))\n'
        'mo.parent("door", ["slab"], translate = [0, 0, 2])\n'
    )
    assert _warnings(tmp_path, monkeypatch, text) == []


def test_the_row_is_the_profiles(tmp_path, monkeypatch, capsys):
    """DESIGN 9.1: `root_parent_placed` is one of the profile's own
    checks, so `validate --profile gltf` states it and plain `validate`
    does not, and neither turns red on it."""
    _built(tmp_path, monkeypatch, SLAB + 'mo.parent("door", ["slab"], translate = [0, 0, 2])\n')
    capsys.readouterr()

    def rows(*flags):
        assert main(["validate", str(tmp_path / "car"), *flags]) == 0
        report = json.loads(capsys.readouterr().out)
        return [w["warning"] for w in report.get("warnings", [])]

    assert "root_parent_placed" in rows("--profile", "gltf")
    assert "root_parent_placed" not in rows()


# -- without parents -------------------------------------------------------------


def _box_at(x: float):
    return transform.evaluate(
        [box.evaluate([], {"size": [1.0, 1.0, 1.0]}, None)],
        {"translate": [x, 0.5, 0.0]}, None,
    )


def test_outputs_no_parent_holds_are_written_as_before():
    """DESIGN 9.1: an output no parent holds is a root node of its
    name with no transform, in the order of the names, so an asset
    that declares no parent exports the bytes the flat writer wrote."""
    row = array.evaluate([_box_at(3.0)], {"count": 3, "step_translate": [2.0, 0.0, 0.0]}, None)
    values = in_export_order({"slab": _box_at(0.0), "Row": row, "lone": _box_at(-3.0)})
    flat, _ = build_glb(values, "test")
    held_by_none, _ = build_glb(values, "test", Tree(None, values).nodes())
    assert held_by_none == flat


def test_a_turned_placement_is_boxed_by_its_corners():
    """DESIGN 6: `asset.bounds` holds each placement where its parents
    put it, as the box of the unplaced box's corners: exact under a
    move or a quarter turn, and a box that holds the part under any
    other turn."""
    stats = {"bar": {"verts": 8, "tris": 12, "bounds": {
        "min": [-1.0, 0.0, -0.1], "max": [1.0, 0.2, 0.1],
    }}}

    def bounds(**placement):
        entry = {"children": ["bar"], "pivot": [0.0, 0.0, 0.0],
                 "translate": [0.0, 0.0, 0.0], "rotate_deg": [0.0, 0.0, 0.0], **placement}
        return asset_rollup(stats, 1, {"arm": entry})["bounds"]

    assert bounds(translate=[2.0, 1.0, 0.0])["min"] == [1.0, 1.0, -0.1]
    assert bounds(rotate_deg=[0.0, 90.0, 0.0]) == {
        "min": [-0.1, 0.0, -1.0], "max": [0.1, 0.2, 1.0], "size": [0.2, 0.2, 2.0],
    }
    eighth = bounds(rotate_deg=[0.0, 45.0, 0.0])
    reach = round((1.0 + 0.1) * np.sqrt(0.5), 6)
    assert eighth["max"] == [reach, 0.2, reach]


def test_a_span_no_number_holds_is_null():
    """DESIGN 8.2: a report is standard JSON, so an axis whose
    placements lie further apart than a number holds has a null
    `size`, as a non-finite bound is null, and the axes beside it keep
    theirs."""
    stats = {"bar": {"verts": 8, "tris": 12, "bounds": {
        "min": [-1.0, 0.0, -0.1], "max": [1.0, 0.2, 0.1],
    }}}
    far = {"children": ["bar"], "pivot": [0.0, 0.0, 0.0], "rotate_deg": [0.0, 0.0, 0.0]}
    roll = asset_rollup(stats, 1, {
        "left": {**far, "translate": [-1e308, 0.0, 0.0]},
        "right": {**far, "translate": [1e308, 0.0, 0.0]},
    })
    assert roll["bounds"] == {
        "min": [-1e308, 0.0, -0.1], "max": [1e308, 0.2, 0.1], "size": [None, 0.2, 0.2],
    }
    json.dumps(roll, allow_nan=False)
