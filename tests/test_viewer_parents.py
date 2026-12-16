"""Parents on the viewer protocol (DESIGN 7.2): the hierarchy a display
client places the GLBs by, the screenshot's framing, and the placement
a pin points into."""

import asyncio
import json

import numpy as np
import pytest

from moraine3d.app import camera as camera_mod
from moraine3d.app import screenshot as screenshot_mod
from moraine3d.app.cli import main
from moraine3d.app.server import ClientState, MoraineServer
from moraine3d.core.placement import Tree
from support.recipes import write_files
from support.servers import _Request, _StubWS
from tests.test_cli import _mock_pins_server, _write_project
from tests.test_export_parents import (
    CAR, NESTED, ROW, WHEEL_AT, WHEELS, _exported, _scene, _turn,
)
from tests.test_server_screenshot import (
    _PNG_B64, _png_values, _shoot, headless_shot,
)

# The front wheels steer by a knob a parent reads.
STEERED = CAR + '''steer = mo.param("steer", 0.0, min = -40.0, max = 40.0)
mo.parent("wheel_fl", ["tire", "rim"], translate = [0.75, R, 0.8], rotate_deg = [0, steer, 0])
mo.parent("wheel_fr", ["tire", "rim"], translate = [-0.75, R, 0.8], rotate_deg = [0, steer, 0])
mo.parent("wheel_rl", ["tire", "rim"], translate = [0.75, R, -0.8])
mo.parent("wheel_rr", ["tire", "rim"], translate = [-0.75, R, -0.8])
'''


def _serve(tmp_path, monkeypatch, text) -> MoraineServer:
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    write_files(tmp_path / "car", {"car.star": text})
    server = MoraineServer(tmp_path / "car" / "car.star")
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    assert server.last_error is None, server.last_error
    return server


def _composed(hierarchy) -> dict[str, np.ndarray]:
    """Every node of a ``hierarchy`` by its path, with its matrix in
    the asset's frame, as a display client composes one: translation
    times rotation, down the tree."""
    found: dict[str, np.ndarray] = {}
    nodes = hierarchy["nodes"]
    stack = [(i, np.eye(4), ()) for i in hierarchy["roots"]]
    while stack:
        i, above, path = stack.pop()
        node = nodes[i]
        m = np.eye(4)
        m[:3, :3] = _turn(node.get("rotation", [0.0, 0.0, 0.0, 1.0]))
        m[:3, 3] = node.get("translation", [0.0, 0.0, 0.0])
        m = above @ m
        path = path + (node.get("parent", node.get("output")),)
        found["/".join(path)] = m
        stack.extend((c, m, path) for c in node.get("children", []))
    return found


def _pin(server, **body) -> dict:
    resp = asyncio.run(server.pinboard.api(_Request(body)))
    answer = json.loads(resp.body)
    return answer["pin"] if resp.status == 200 else answer["error"]


# -- the hierarchy -----------------------------------------------------------


@pytest.mark.parametrize("text", [CAR + WHEELS, NESTED, ROW])
def test_the_hierarchy_is_the_nodes_the_export_writes(tmp_path, monkeypatch, text):
    """DESIGN 7.2: `asset_updated` carries the hierarchy as the nodes
    the export writes (9.1), under the indices it writes them at and
    each with the transform keys it is written with, so a display
    places an output where the exported GLB has it."""
    server = _serve(tmp_path, monkeypatch, text)
    _, doc, _ = _exported(tmp_path / "x", monkeypatch, text)
    hierarchy = server.asset_payload["hierarchy"]
    assert hierarchy == {
        "nodes": [
            {
                ("output" if "mesh" in n else "parent"): n["name"],
                **{k: n[k] for k in ("translation", "rotation", "children") if k in n},
            }
            for n in doc["nodes"]
        ],
        "roots": doc["scenes"][0]["nodes"],
    }
    # Every output the hierarchy draws has its GLB, and each GLB is
    # there once however often it is drawn.
    drawn = {n["output"] for n in hierarchy["nodes"] if "output" in n}
    assert drawn == set(server.asset_payload["glb_urls"])
    placed = _composed(hierarchy)
    for path, (m, _) in _scene(doc).items():
        assert placed[path] == pytest.approx(m, abs=1e-12)


def test_the_hierarchy_multiplies_to_each_placements_matrix(tmp_path, monkeypatch):
    """DESIGN 4.1: a placement's matrix is the product of its parents,
    outermost first. The nodes down a path of the hierarchy multiply to
    it, a parent in a parent included."""
    server = _serve(tmp_path, monkeypatch, NESTED)
    sc = server._file_opened.asset
    placed = _composed(server.asset_payload["hierarchy"])
    (slab,) = Tree(sc.parents, sc.outputs).placements
    assert slab.path == ("car", "hatch", "slab")
    assert placed["car/hatch/slab"] == pytest.approx(slab.matrix(), abs=1e-12)


def test_an_asset_without_parents_says_nothing_of_a_hierarchy(tmp_path, monkeypatch):
    """DESIGN 7.2: the hierarchy is carried where the asset declares
    parents, so an asset without them is drawn and pointed into as it
    was: no key on `asset_updated` or `screenshot_request`, none on a
    pin's record."""
    server = _serve(tmp_path, monkeypatch, CAR)
    assert list(server.asset_payload) == [
        "type", "project", "outputs", "glb_urls", "image_urls", "stats", "asset",
    ]
    req, status, _ = _shoot(server, {"view": "iso", "size": [64, 64]}, monkeypatch)
    assert status == 200 and "hierarchy" not in req
    assert "placement" not in _pin(server, output="body", face=0)


def test_a_deep_hierarchy_reaches_the_client(tmp_path, monkeypatch):
    """DESIGN 7.2: the hierarchy is flat on the wire, so a tree deeper
    than a serializer nests (4.1: the depth is the author's) is sent
    whole, on `asset_updated` and on `screenshot_request`."""
    depth = 3000
    step = {"pivot": [0.0, 0.0, 0.0], "translate": [0.0, 0.0, 0.001], "rotate_deg": [0.0, 0.0, 0.0]}
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "deep").mkdir()
    path = tmp_path / "deep" / "deep.mora"
    path.write_text(json.dumps({
        "build_version": "fixture",
        "nodes": [
            {"id": "b", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
            {"id": "up", "op": "transform", "inputs": ["b"], "params": {"translate": [0.0, 0.5, 0.0]}},
        ],
        "outputs": {"part": "up"},
        "parents": {
            f"p{k}": {"children": [f"p{k + 1}" if k + 1 < depth else "part"], **step}
            for k in range(depth)
        },
    }), encoding="utf-8", newline="\n")
    server = MoraineServer(path)
    ws = _StubWS()
    server.clients[ws] = ClientState()

    async def go():
        await server._reload_and_broadcast(trigger="startup")
        shot = asyncio.ensure_future(server.shots.handle(_Request({"size": [64, 64]})))
        while not server.shots.pending and not shot.done():
            await asyncio.sleep(0)
        for request_id in list(server.shots.pending):
            server.shots.deliver({
                "request_id": request_id, "png": _PNG_B64,
                "protocol": screenshot_mod._SCREENSHOT_PROTOCOL,
            })
        return (await shot).status

    status = asyncio.run(go())
    assert server.last_error is None, server.last_error
    sent = {m["type"]: m for m in ws.messages()}
    assert status == 200
    for message in (sent["asset_updated"], sent["screenshot_request"]):
        nodes = message["hierarchy"]["nodes"]
        assert message["hierarchy"]["roots"] == [0] and len(nodes) == depth + 1
        assert all(nodes[k] == {
            "parent": f"p{k}", "translation": [0.0, 0.0, 0.001], "children": [k + 1],
        } for k in range(depth))
        assert nodes[depth] == {"output": "part"}


# -- a knob a parent reads -----------------------------------------------------


def test_a_pose_knob_previews_by_one_evaluation(tmp_path, monkeypatch):
    """DESIGN 7.2: a knob a parent reads reaches the graph through a
    rebuild, so its tier is `evaluation`. Its preview answers the
    overlaying client with the pair, the hierarchy moved and every GLB
    the file state's, and the shared payload stays the file's."""
    server = _serve(tmp_path, monkeypatch, STEERED)
    (knob,) = server.param_payload["params"]
    assert (knob["param_id"], knob["bound"], knob["tier"]) == ("steer", "build", "evaluation")
    file_state = json.loads(json.dumps(server.asset_payload))
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"params": {"steer": 30.0}}))
    asset, schema = ws.messages()
    assert (asset["type"], schema["type"]) == ("asset_updated", "param_schema")
    assert schema["overridden"] == ["steer"]
    assert asset["glb_urls"] == file_state["glb_urls"]
    turned = _composed(asset["hierarchy"])
    straight = _composed(file_state["hierarchy"])
    half = np.deg2rad(30.0)
    about_y = np.array([
        [np.cos(half), 0.0, np.sin(half)], [0.0, 1.0, 0.0],
        [-np.sin(half), 0.0, np.cos(half)],
    ])
    for wheel in ("wheel_fl", "wheel_fr"):
        assert turned[f"{wheel}/tire"][:3, :3] == pytest.approx(about_y, abs=1e-12)
        assert turned[f"{wheel}/tire"][:3, 3] == pytest.approx(WHEEL_AT[wheel])
    for wheel in ("wheel_rl", "wheel_rr"):
        assert turned[f"{wheel}/tire"] == pytest.approx(straight[f"{wheel}/tire"])
    assert server.asset_payload == file_state


# -- the screenshot ------------------------------------------------------------


def test_a_shot_frames_the_asset_where_its_parents_place_it(tmp_path, monkeypatch):
    """DESIGN 7.2: the screenshot request carries the hierarchy with
    the GLB urls, and the camera frames the bounds the `stats` rollup
    reports (6), each placement where its parents put it."""
    server = _serve(tmp_path, monkeypatch, NESTED)
    req, status, payload = _shoot(server, {"view": "front", "size": [64, 64]}, monkeypatch)
    assert status == 200
    assert req["hierarchy"] == server.asset_payload["hierarchy"]
    assert req["glb_urls"] == server.asset_payload["glb_urls"]
    box = server.asset_payload["asset"]["bounds"]
    center = [(lo + hi) / 2 for lo, hi in zip(box["min"], box["max"])]
    # The slab is built around (0, 1, 0). The hatch lays it flat about
    # (0, 1, 0) and the car turns and moves it: x 0..2, y 0.5..1.5,
    # z -0.5..1.5.
    assert center == pytest.approx([1.0, 1.0, 0.5])
    assert payload["meta"]["camera"]["target"] == pytest.approx(center)


def test_a_tab_draws_an_output_where_its_parent_places_it(tmp_path):
    """DESIGN 7.2: the client places the GLBs by the hierarchy. The
    camera frames a box its parent carries 40 m off: the shot holds the
    lit box, where a client that drew it unplaced would shoot an empty
    frame of a handful of values."""
    text = '''box = mo.transform(mo.box(id = "bx", size = [1, 1, 1]), id = "up", translate = [0, 0.5, 0])
mo.output("box", box)
mo.parent("far", ["box"], translate = [40, 0, 0])
'''
    project = write_files(tmp_path / "far", {"far.star": text})
    shot = {"view": "iso", "size": [320, 240]}
    assert _png_values(headless_shot(tmp_path, project, shot)) > 16
    # The frame of the same camera with nothing in it.
    empty = {**shot, "target": [-40.0, 0.5, 0.0], "distance": 3.0}
    (tmp_path / "again").mkdir()
    assert _png_values(headless_shot(tmp_path / "again", project, empty)) <= 16


def test_the_framing_takes_an_output_once_for_each_placement():
    """DESIGN 6: the bounds hold each placement where its parents put
    it, and an output no parent holds where it is."""
    unit = {"bounds": {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]}}
    stats = {"part": unit, "free": unit}

    def parent(x):
        return {
            "children": ["part"], "pivot": [0.0, 0.0, 0.0],
            "translate": [x, 0.0, 0.0], "rotate_deg": [0.0, 0.0, 0.0],
        }

    assert camera_mod.asset_bounds(stats) == ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    assert camera_mod.asset_bounds(stats, {"a": parent(-5.0), "b": parent(7.0)}) == (
        [-5.0, 0.0, 0.0], [8.0, 1.0, 1.0],
    )


# -- pins ----------------------------------------------------------------------


def test_a_click_pin_records_the_placement_it_points_into(tmp_path, monkeypatch):
    """DESIGN 7.2: a pin into an output parents hold carries the
    placement's path. The click's spot arrives in the unplaced output's
    frame, so where the client displayed the placement, a preview that
    moves its parent included, has no part in the record: `bary` is the
    spot on the face, `position` is that spot where the file state
    places it, and the face fields stay in the frame of the unplaced
    output, the one `tag` and `query` read."""
    server = _serve(tmp_path, monkeypatch, CAR + WHEELS)
    clicks = _clicks(server, monkeypatch)
    unplaced = _pin(server, output="body", face=0)  # the frame of reference
    value = server._file_eval[2].records(only="tire")["tire"].value()
    tri = value.vertices[value.faces[5]].astype(np.float64)
    spot = np.array([0.5, 0.3, 0.2]) @ tri
    held = {
        wheel: clicks(
            output="tire", face=5, placement=f"{wheel}/tire", position=spot.tolist(),
        )
        for wheel in ("wheel_rl", "wheel_fr")
    }
    rl, fr = held["wheel_rl"], held["wheel_fr"]
    assert (rl["output"], rl["placement"]) == ("tire", "wheel_rl/tire")
    assert fr["placement"] == "wheel_fr/tire"
    assert "placement" not in unplaced
    # The same face of the one tire: the fields of the unplaced output
    # agree, and the spots differ by where the two wheels stand.
    for key in ("face", "groups", "face_center", "face_normal", "area", "bary"):
        assert rl[key] == fr[key]
    assert rl["bary"] == pytest.approx([0.5, 0.3, 0.2], abs=1e-6)
    for wheel, pin in held.items():
        assert pin["position"] == pytest.approx(spot + WHEEL_AT[wheel], abs=1e-6)


def _clicks(server, monkeypatch):
    """A viewer's click on ``server``: sends a `select` and returns the
    record it made."""
    sent: list[dict] = []

    async def record(msg):
        sent.append(msg)

    monkeypatch.setattr(server, "_broadcast", record)
    ws = _StubWS()
    server.clients[ws] = ClientState()

    def click(**body) -> dict:
        asyncio.run(server.pinboard.select(ws, {"type": "select", "action": "pin", **body}))
        return sent[-1]["pins"][-1]

    return click


def test_a_pin_into_a_copy_under_a_turned_parent(tmp_path, monkeypatch):
    """DESIGN 7.2: an instanced output parents hold is pointed into by
    placement and copy. The spot is the copy's transform applied, then
    the placement's matrix (DESIGN 4.1)."""
    text = ROW.replace(
        'mo.parent("far", ["blocks", "slab"], translate = [0, 0, 3])',
        'mo.parent("far", ["blocks", "slab"], pivot = [0.5, 0, 0], '
        'translate = [0, 2, 3], rotate_deg = [0, 90, 0])\nmo.waive_asset("grounded")',
    )
    server = _serve(tmp_path, monkeypatch, text)
    pin = _pin(server, output="blocks", face=0, instance=2, placement="far/blocks")
    assert (pin["placement"], pin["instance"]) == ("far/blocks", 2)
    sc = server._file_opened.asset
    far = next(
        p for p in Tree(sc.parents, sc.outputs).placements
        if p.path == ("far", "blocks")
    )
    local = np.array(pin["face_center"]) + [1.0, 0.0, 0.0]  # copy 2 steps 0.5 twice
    expected = far.matrix() @ np.append(local, 1.0)
    assert pin["position"] == pytest.approx(expected[:3], abs=1e-6)
    # A quarter turn about Y at the pivot carries +X to -Z.
    assert expected[:3] == pytest.approx(
        [local[2], 2.0 + local[1], 3.0 - (local[0] - 0.5)], abs=1e-9
    )
    # A click's spot is in the unplaced output's frame, the copy where
    # the unplaced output has it: the record's spot is the same point.
    value = server._file_eval[2].records(only="blocks")["blocks"].value()
    proto = value.prototype
    tri = proto.vertices[proto.faces[0]].astype(np.float64)
    spot = np.array([0.2, 0.2, 0.6]) @ tri + [1.0, 0.0, 0.0]
    clicked = _clicks(server, monkeypatch)(
        output="blocks", face=0, instance=2, placement="far/blocks",
        position=spot.tolist(),
    )
    assert clicked["bary"] == pytest.approx([0.2, 0.2, 0.6], abs=1e-6)
    assert clicked["position"] == pytest.approx(
        (far.matrix() @ np.append(spot, 1.0))[:3], abs=1e-6
    )


def test_a_predicate_pin_lands_in_the_named_placement(tmp_path, monkeypatch):
    """DESIGN 7.2: the predicate form takes the placement too. Its
    centroid is placed, and its summary stays the unplaced output's."""
    server = _serve(tmp_path, monkeypatch, CAR + WHEELS)
    select = {"normal_x": {"gt": 0.9}}
    pins = {
        wheel: _pin(server, output="rim", predicate=select, placement=f"{wheel}/rim")
        for wheel in ("wheel_fl", "wheel_rr")
    }
    fl, rr = pins["wheel_fl"], pins["wheel_rr"]
    assert fl["summary"] == rr["summary"]
    assert fl["position"] == pytest.approx(np.array(WHEEL_AT["wheel_fl"]) + [0.08, 0, 0], abs=1e-6)
    assert rr["position"] == pytest.approx(np.array(WHEEL_AT["wheel_rr"]) + [0.08, 0, 0], abs=1e-6)


def test_a_placement_is_never_guessed(tmp_path, monkeypatch):
    """DESIGN 7.2: the path is required where parents hold the output
    more than once, and the refusal names the placements. One that is
    not the output's is refused the same way."""
    server = _serve(tmp_path, monkeypatch, CAR + WHEELS)
    paths = [f"{wheel}/tire" for wheel in sorted(WHEEL_AT)]
    missing = _pin(server, output="tire", face=0)
    assert missing["code"] == "missing_placement"
    assert all(p in missing["message"] for p in paths)
    for wrong in ("wheel_fl/rim", "tire", "wheel_xx/tire"):
        unknown = _pin(server, output="tire", face=0, placement=wrong)
        assert unknown["code"] == "bad_placement" and paths[0] in unknown["message"]
    assert _pin(server, output="tire", face=0, placement=["wheel_fl", "tire"])["code"] == "pin_invalid"
    # An output no parent holds has the path of its name (DESIGN 4.1).
    assert "placement" not in _pin(server, output="body", face=0, placement="body")
    assert _pin(server, output="body", face=0, placement="wheel_fl/body")["code"] == "bad_placement"
    assert server.pinboard.pins and all(p["output"] == "body" for p in server.pinboard.pins)


def test_an_output_held_once_is_pointed_into_by_its_name(tmp_path, monkeypatch):
    """DESIGN 7.2: with one placement there is nothing to guess, so a
    pin without a path resolves into it, and the record names it."""
    server = _serve(tmp_path, monkeypatch, NESTED)
    pin = _pin(server, output="slab", face=0)
    assert pin["placement"] == "car/hatch/slab"
    assert pin == {**_pin(server, output="slab", face=0, placement="car/hatch/slab"),
                   "id": pin["id"], "t": pin["t"]}


def test_pins_add_sends_the_placement(tmp_path, monkeypatch, capsys):
    """DESIGN 6: `pins add --placement PATH` names the placement the
    pin points into."""
    proj = _write_project(tmp_path)
    monkeypatch.chdir(proj)
    calls = _mock_pins_server(monkeypatch, {"pin": {}, "pins": 1})
    assert main([
        "pins", "add", "--output", "tire", "--face", "0",
        "--placement", "wheel_fl/tire",
    ]) == 0
    assert calls[-1][2]["placement"] == "wheel_fl/tire"
    assert main(["pins", "add", "--output", "tire", "--face", "0"]) == 0
    assert "placement" not in calls[-1][2]
    capsys.readouterr()
