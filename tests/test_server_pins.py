"""Deixis pins on the server (DESIGN 7.2): pointing, resolving, the pin
store, and the pins API.
"""

import asyncio
import json

import pytest

from moraine3d.app import pins as pins_mod
from moraine3d.app.server import ClientState, MoraineServer
from moraine3d.cache import records as records_mod
from support.servers import (
    _ASSET,
    _capture_broadcasts,
    _pin_server,
    _ref_param_server,
    _Request,
    _StubWS,
    _ws_server,
)


def test_pins_answer_only_for_the_displayed_project(tmp_path, monkeypatch):
    """Pins are gestures in what the human sees (DESIGN 7.2): addressed
    to a project the viewer does not display, `list` is empty and names
    the displayed one, and a pin into it is refused (`not_displayed`)
    rather than resolved against the displayed asset."""
    server = _ws_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    resp = asyncio.run(server.pinboard.api(_Request({}, method="GET", query={"project": "beta"})))
    assert json.loads(resp.body) == {"project": "beta", "displayed": "alpha", "pins": []}
    resp = asyncio.run(server.pinboard.api(_Request({"project": "beta", "output": "main", "face": 0})))
    assert resp.status == 409
    assert json.loads(resp.body)["error"]["code"] == "not_displayed"
    resp = asyncio.run(server.pinboard.api(_Request({}, method="DELETE", query={"project": "beta"})))
    assert resp.status == 409
    resp = asyncio.run(server.pinboard.api(_Request({}, method="GET", query={"project": "alpha"})))
    assert json.loads(resp.body)["project"] == "alpha" and "displayed" not in json.loads(resp.body)
    resp = asyncio.run(server.pinboard.api(_Request({}, method="GET", query={"project": "zeta"})))
    assert resp.status == 400 and json.loads(resp.body)["error"]["code"] == "unknown_project"


_ARRAY_ASSET = """{
"build_version": "fixture",
"nodes": [
{"id": "bx", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
{"id": "ar", "op": "array", "inputs": ["bx"],
 "params": {"count": 3, "step_translate": [2.0, 0.0, 0.0]}}
],
"outputs": {"row": "ar"}
}
"""


def test_select_pin_resolves_and_broadcasts(tmp_path, monkeypatch):
    """A viewer pin resolves against file state into structural vocabulary
    — {output, instance, face set, position} — and the full pin state is
    broadcast to every client (DESIGN 7.2); the clicked world position
    wins over the face centroid."""
    server = _pin_server(tmp_path, monkeypatch)
    sent = _capture_broadcasts(server, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server.pinboard.select(ws, {
        "type": "select", "action": "pin", "output": "main", "face": 4,
        "position": [0.1, 1.0, 0.2],
    }))
    pins_msgs = [m for m in sent if m["type"] == "pins"]
    assert pins_msgs and len(pins_msgs[-1]["pins"]) == 1
    pin = pins_msgs[-1]["pins"][0]
    assert pin["id"] == 1
    assert pin["output"] == "main" and pin["node_id"] == "tg"
    assert pin["instance"] is None and pin["face"] == 4
    assert pin["groups"] == ["top"]
    # The click, re-expressed on the file-state face (never the raw
    # possibly-preview-space point): it stays on the top plane.
    assert pin["position"][1] == 1.0
    assert "bary" in pin and abs(sum(pin["bary"]) - 1.0) < 1e-6
    assert pin["face_center"][1] == 1.0
    assert pin["source"] == "viewer"
    assert len(pin["asset_hash"]) == 24
    assert ws.sent == []  # success answers through the broadcast alone


def test_select_pin_instanced_requires_instance(tmp_path, monkeypatch):
    """On an instanced output the pin carries the raycast's copy index —
    required, never guessed — and the failure answers the pointing
    client only, leaving the store untouched (DESIGN 7.2)."""
    server = _pin_server(tmp_path, monkeypatch, _ARRAY_ASSET)
    sent = _capture_broadcasts(server, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server.pinboard.select(ws, {
        "type": "select", "action": "pin", "output": "row", "face": 0,
    }))
    assert server.pinboard.pins == []
    assert [m for m in sent if m["type"] == "pins"] == []
    err = ws.messages()[-1]
    assert err["type"] == "asset_error"
    assert err["error"]["code"] == "missing_instance"
    asyncio.run(server.pinboard.select(ws, {
        "type": "select", "action": "pin", "output": "row", "face": 0,
        "instance": 2,
    }))
    assert server.pinboard.pins[-1]["instance"] == 2


def test_select_errors_answer_the_pointing_client(tmp_path, monkeypatch):
    """Malformed and unresolvable selects are structured errors to the
    pointing client, never a broadcast, a silent pick, or a dead socket
    (DESIGN 7.2)."""
    server = _pin_server(tmp_path, monkeypatch)
    sent = _capture_broadcasts(server, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    cases = [
        ({"action": "pin", "output": "nope", "face": 0}, "unknown_output"),
        ({"action": "pin", "output": "main", "face": 9999}, "bad_face"),
        ({"action": "pin", "output": "main", "face": 0, "position": [1.0]}, "pin_invalid"),
        ({"action": "pin", "output": 7, "face": 0}, "pin_invalid"),
        ({"action": "unpin", "id": 42}, "unknown_pin"),
        ({"action": "warp"}, "select_invalid"),
    ]
    for data, code in cases:
        asyncio.run(server.pinboard.select(ws, {"type": "select", **data}))
        assert ws.messages()[-1]["error"]["code"] == code, data
    assert server.pinboard.pins == []
    assert [m for m in sent if m["type"] == "pins"] == []


def test_select_replace_is_atomic_sole_selection(tmp_path, monkeypatch):
    """A replace select makes the newly resolved pin the sole selection
    in one mutation — a single pins broadcast, and the store is cleared
    only after a successful resolution, so a failed replace never wipes
    the selection (DESIGN 7.2)."""
    server = _pin_server(tmp_path, monkeypatch)
    sent = _capture_broadcasts(server, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server.pinboard.select(ws, {
        "type": "select", "action": "pin", "output": "main", "face": 0}))
    asyncio.run(server.pinboard.select(ws, {
        "type": "select", "action": "pin", "output": "main", "face": 2}))
    before = len(sent)
    asyncio.run(server.pinboard.select(ws, {
        "type": "select", "action": "replace", "output": "main", "face": 4}))
    assert [p["face"] for p in server.pinboard.pins] == [4]
    replace_msgs = [m for m in sent[before:] if m["type"] == "pins"]
    assert len(replace_msgs) == 1  # one atomic mutation, one broadcast
    asyncio.run(server.pinboard.select(ws, {
        "type": "select", "action": "replace", "output": "nope", "face": 0}))
    assert [p["face"] for p in server.pinboard.pins] == [4]  # failure wiped nothing
    assert ws.messages()[-1]["error"]["code"] == "unknown_output"


def test_pin_hash_matches_server_revision_with_refs(tmp_path, monkeypatch):
    """A pin's asset_hash is framed over the full watched file set — the
    same framing as the reload stamp — so a pin on one output is not
    marked stale merely because another output pulls in an asset_ref
    (DESIGN 7.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    proj = tmp_path / "proj"
    (proj / "subassets").mkdir(parents=True)
    (proj / "subassets" / "part.mora").write_text(_ASSET, encoding="utf-8")
    (proj / "proj.mora").write_text("""{
"build_version": "fixture",
"nodes": [
{"id": "bx", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
{"id": "rf", "op": "asset_ref", "params": {"asset": "subassets/part.mora", "output": "main"}}
],
"outputs": {"local": "bx", "ref": "rf"}
}
""", encoding="utf-8")
    server = MoraineServer(proj / "proj.mora")
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    pin = asyncio.run(server.pinboard.add("local", face=0, source="viewer"))
    assert pin["asset_hash"] == server.asset_hash


def test_pin_resolves_against_the_held_file_state(tmp_path, monkeypatch):
    """A pin reads the records the last reload holds, stamped with that
    revision: no build stands between a click and its pin (DESIGN
    7.2)."""
    server = _pin_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))

    def no_open(*args, **kwargs):
        raise AssertionError("a pin must not rebuild the asset")

    monkeypatch.setattr(server, "_open", no_open)
    pin = asyncio.run(server.pinboard.add("main", face=4, source="viewer"))
    assert pin["output"] == "main" and pin["groups"] == ["top"]
    assert pin["asset_hash"] == server.asset_hash


def test_pin_rebuilds_when_the_held_record_is_evicted(tmp_path, monkeypatch):
    """A record evicted from under the held evaluation does not fail the
    pin: resolution falls back to a fresh file-state pass (DESIGN
    7.2)."""
    server = _pin_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    _, _, ev = server._file_eval
    rec = ev.records(only="main")["main"]
    rec._value = None  # the value was never loaded into memory
    records_mod.record_paths(rec.key)[0].unlink()
    opens = []
    real_open = server._open
    monkeypatch.setattr(
        server, "_open", lambda *a, **k: opens.append(a) or real_open(*a, **k)
    )
    pin = asyncio.run(server.pinboard.add("main", face=4, source="viewer"))
    assert pin["groups"] == ["top"] and len(opens) == 1


def test_pin_after_a_re_root_never_reads_the_old_project(tmp_path, monkeypatch):
    """A re-root swaps the asset before its reload lands: a pin in that
    window resolves the displayed asset afresh, never the previous
    project's held evaluation (DESIGN 7.2)."""
    server = _ws_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    assert server._file_eval is not None
    disc = server.workspace
    server._bind_asset(disc.resolve_asset("beta"), "beta")
    opens = []
    real_open = server._open
    monkeypatch.setattr(
        server, "_open", lambda *a, **k: opens.append(a) or real_open(*a, **k)
    )
    pin = asyncio.run(server.pinboard.add("main", face=0, source="viewer"))
    assert len(opens) == 1
    # Face 0 is an x-facing side: beta's box spans 2 m along x.
    assert abs(pin["face_center"][0]) == pytest.approx(1.0)


def test_pins_cap_evicts_fifo(tmp_path, monkeypatch):
    """Pins are a gesture stream, not storage: past the cap the oldest is
    evicted FIFO instead of erroring, and ids are never reused
    (DESIGN 7.2)."""
    from moraine3d.app import server as server_mod

    monkeypatch.setattr(pins_mod, "_PINS_MAX", 3)
    server = _pin_server(tmp_path, monkeypatch)
    for _ in range(4):
        asyncio.run(server.pinboard.add("main", face=4, source="viewer"))
    assert [p["id"] for p in server.pinboard.pins] == [2, 3, 4]


def test_pins_survive_reload_die_on_set_asset(tmp_path, monkeypatch):
    """Pins survive file reloads — the agent's fix must not erase the
    gesture that asked for it; each pin names the revision it was
    resolved against so staleness is derivable — and a re-root clears
    them with the asset they pointed into, told to every client as an
    empty pins broadcast (DESIGN 7.2)."""
    server = _ws_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    sent = _capture_broadcasts(server, monkeypatch)
    asyncio.run(server.pinboard.add("main", face=0, source="viewer"))
    placed_hash = server.pinboard.pins[0]["asset_hash"]
    asyncio.run(server._reload_and_broadcast(drop_overrides=True))
    assert len(server.pinboard.pins) == 1 and server.pinboard.pins[0]["asset_hash"] == placed_hash
    asyncio.run(server._set_asset({"type": "set_asset", "project": "beta"}))
    assert server.pinboard.pins == []
    empty = [m for m in sent if m["type"] == "pins"][-1]
    assert empty["pins"] == [] and empty["project"] == "beta"


def test_snapshot_replays_pins_after_state_pair(tmp_path, monkeypatch):
    """A connecting tab replays existing pins after the state pair —
    markers need the asset they point into — and an empty store replays
    nothing (DESIGN 7.2)."""
    server = _pin_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    stub = _StubWS()
    asyncio.run(server._send_snapshot(stub))
    assert [m["type"] for m in stub.messages()] == ["asset_updated", "param_schema"]
    asyncio.run(server.pinboard.add("main", face=4, source="viewer"))
    late = _StubWS()
    asyncio.run(server._send_snapshot(late))
    assert [m["type"] for m in late.messages()] == [
        "asset_updated", "param_schema", "pins",
    ]


def test_predicate_pin_resolves_to_weighted_centroid(tmp_path, monkeypatch):
    """An agent-placed predicate pin resolves to the area-weighted
    centroid of the matched faces and stores the predicate with its
    selection summary; an empty match is the standard empty_selection
    error, never a silent pick (DESIGN 7.2)."""
    import pytest
    from moraine3d.errors import MoraineError

    server = _pin_server(tmp_path, monkeypatch)
    pin = asyncio.run(server.pinboard.add(
        "main", predicate={"normal_y": {"gt": 0.9}}, source="api"
    ))
    assert pin["source"] == "api"
    assert pin["predicate"] == {"normal_y": {"gt": 0.9}}
    assert pin["summary"]["matched"] == 2
    assert pin["position"][1] == 1.0  # the 2 m box's top plane
    assert abs(pin["position"][0]) < 1e-6 and abs(pin["position"][2]) < 1e-6
    with pytest.raises(MoraineError) as exc:
        asyncio.run(server.pinboard.add("main", predicate={"area": {"lt": 0.0}}, source="api"))
    assert exc.value.code == "empty_selection"
    assert len(server.pinboard.pins) == 1


def test_pins_api_roundtrip(tmp_path, monkeypatch):
    """The agent's pin surface (DESIGN 6): GET reads the active project's
    pins with the revision hash, POST places by predicate or face with
    no viewer tab connected, DELETE removes by id or clears — every
    mutation broadcasting full pin state to the viewers."""
    server = _pin_server(tmp_path, monkeypatch)
    sent = _capture_broadcasts(server, monkeypatch)

    resp = asyncio.run(server.pinboard.api(_Request({}, method="GET")))
    assert resp.status == 200
    assert json.loads(resp.body)["pins"] == []

    resp = asyncio.run(server.pinboard.api(_Request(
        {"output": "main", "predicate": {"normal_y": {"gt": 0.9}}}
    )))
    assert resp.status == 200
    out = json.loads(resp.body)
    assert out["pin"]["source"] == "api" and out["pins"] == 1
    assert out["pin"]["summary"]["matched"] == 2
    # The matched-face list is a display-only field: it rides the pins
    # broadcast for the highlight, never the agent's textual surfaces.
    assert "faces" not in out["pin"]
    broadcast = [m for m in sent if m["type"] == "pins"][-1]
    assert broadcast["pins"][0]["faces"] == [4, 5]

    resp = asyncio.run(server.pinboard.api(_Request({"output": "main", "face": 4})))
    assert resp.status == 200
    face_pin = json.loads(resp.body)["pin"]
    assert face_pin["groups"] == ["top"] and face_pin["face"] == 4

    report = json.loads(asyncio.run(server.pinboard.api(_Request({}, method="GET"))).body)
    assert [p["id"] for p in report["pins"]] == [1, 2]
    assert all("faces" not in p for p in report["pins"])
    assert report["project"] == server.project

    resp = asyncio.run(server.pinboard.api(
        _Request({}, method="DELETE", query={"id": "1"})
    ))
    assert json.loads(resp.body) == {"cleared": 1}
    assert [p["id"] for p in server.pinboard.pins] == [2]
    resp = asyncio.run(server.pinboard.api(_Request({}, method="DELETE")))
    assert json.loads(resp.body) == {"cleared": 1}
    assert server.pinboard.pins == []
    assert [m for m in sent if m["type"] == "pins"]  # mutations broadcast


def test_pins_api_rejects_bad_requests(tmp_path, monkeypatch):
    """Pin placement failures are structured, client-fixable errors: a
    body without exactly one of predicate/face, an empty predicate
    match, an unknown id — and the endpoint shares the screenshot
    channel's origin gate (DESIGN 6, 7.2)."""
    server = _pin_server(tmp_path, monkeypatch)
    _capture_broadcasts(server, monkeypatch)
    cases = [
        ({"output": "main"}, "pin_invalid"),
        ({"output": "main", "face": 0, "predicate": {"area": {"gt": 0}}}, "pin_invalid"),
        ({"output": "main", "predicate": {"area": {"lt": 0.0}}}, "empty_selection"),
        ({"output": "main", "predicate": {"bogus": {"gt": 0}}}, "bad_predicate"),
    ]
    for body, code in cases:
        resp = asyncio.run(server.pinboard.api(_Request(body)))
        assert resp.status == 400, body
        assert json.loads(resp.body)["error"]["code"] == code, body
    resp = asyncio.run(server.pinboard.api(
        _Request({}, method="DELETE", query={"id": "9"})
    ))
    assert resp.status == 400
    assert json.loads(resp.body)["error"]["code"] == "unknown_pin"
    resp = asyncio.run(server.pinboard.api(_Request(
        {"output": "main", "face": 4},
        headers={"Origin": "http://evil.example"},
    )))
    assert resp.status == 403
    assert server.pinboard.pins == []


def test_pin_resolves_while_another_outputs_ref_dangles(tmp_path, monkeypatch):
    """The watched set legitimately holds a dangling reference target
    (kept so re-creating it hot-reloads); a pin on a healthy output
    still resolves there, stamped over the readable files — the same
    sanctioned skip the reload stamp uses (DESIGN 7.2)."""
    server = _ref_param_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    (tmp_path / "proj" / "subassets" / "part.mora").unlink()
    asyncio.run(server._reload_and_broadcast())  # fails, keeps last good state
    pin = asyncio.run(server.pinboard.add("local", face=0, source="viewer"))
    assert pin["output"] == "local" and pin["asset_hash"]
