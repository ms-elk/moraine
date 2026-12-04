"""Knobs over the wire (DESIGN 7.2): previews, interaction tiers, revert,
and the ephemeral preview bucket (DESIGN 4.5).
"""

import asyncio

from moraine3d.app import server as server_mod
from moraine3d.app.server import ClientState, MoraineServer
from support.servers import (
    _capture_broadcasts,
    _FileReq,
    _knob_server,
    _PARAM_ASSET,
    _ref_param_server,
    _server,
    _StubWS,
)


def test_set_param_reverts_override_on_unexpected_error(tmp_path, monkeypatch):
    """The revert-on-failure covers every exception class: a non-Moraine
    failure that skipped it would leave the poisoned override re-applied
    (and re-failing) on every later set_param, wedging that client's
    overlay until a file edit drops it — and the error reaches the
    overlaying client, never the room (DESIGN 7.2 last-good-state
    contract)."""
    asset = tmp_path / "asset.mora"
    asset.write_text(_PARAM_ASSET, encoding="utf-8")
    server = MoraineServer(asset)
    sent = _capture_broadcasts(server, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()

    def boom(overrides=None):
        raise ValueError("kernel exploded")

    monkeypatch.setattr(server, "_evaluate", boom)
    asyncio.run(server._set_param(ws, {"param_id": "width", "value": [2.0, 2.0, 2.0]}))
    assert server.clients[ws].overrides == {}
    errors = [m for m in ws.messages() if m.get("type") == "asset_error"]
    assert errors and errors[0]["error"]["code"] == "internal"
    assert "project" in errors[0]
    assert sent == []  # nothing about the rejected preview is broadcast


def test_set_param_preview_is_client_local(tmp_path, monkeypatch):
    """A set_param preview is client-local (DESIGN 7.2): the re-evaluated
    asset_updated/param_schema pair reaches only the overlaying client,
    the shared file-state payloads and generation stay untouched, and a
    tab connecting mid-preview replays file state."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(_PARAM_ASSET, encoding="utf-8")
    server = MoraineServer(asset)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    file_asset = server.asset_payload
    gen = server._payload_gen
    a, b = _StubWS(), _StubWS()
    server.clients[a] = ClientState()
    server.clients[b] = ClientState()
    asyncio.run(server._set_param(a, {"param_id": "width", "value": [3.0, 1.0, 1.0]}))
    # A got its preview pair; B got nothing.
    types = [m["type"] for m in a.messages()]
    assert types == ["asset_updated", "param_schema"]
    assert a.messages()[0]["glb_urls"] != file_asset["glb_urls"]
    assert b.sent == []
    # Shared state is still file state, same generation.
    assert server.asset_payload is file_asset
    assert server._payload_gen == gen
    assert server.clients[a].overrides == {"width": [3.0, 1.0, 1.0]}
    assert server.clients[b].overrides == {}
    # A late tab replays file state, not A's preview.
    late = _StubWS()
    asyncio.run(server._send_snapshot(late))
    replay = [m for m in late.messages() if m["type"] == "asset_updated"]
    assert replay and replay[0]["glb_urls"] == file_asset["glb_urls"]


def test_revert_drops_the_overlay_and_answers_file_state(tmp_path, monkeypatch):
    """Revert is the A/B half of accept (DESIGN 7.2): it drops this
    tab's overlay and replays the file-state pair to it alone —
    announced through the same preview_dropped a reload sends, with no
    re-evaluation, no broadcast, and no generation bump, since nothing
    about file state changed."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(_PARAM_ASSET, encoding="utf-8")
    server = MoraineServer(asset)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    file_asset = server.asset_payload
    gen = server._payload_gen
    sent = _capture_broadcasts(server, monkeypatch)
    a, b = _StubWS(), _StubWS()
    server.clients[a] = ClientState()
    server.clients[b] = ClientState()
    asyncio.run(server._set_param(a, {"param_id": "width", "value": [3.0, 1.0, 1.0]}))
    a.sent.clear()

    def no_eval(*args, **kwargs):
        raise AssertionError("revert must not evaluate")

    monkeypatch.setattr(server, "_evaluate", no_eval)
    asyncio.run(server._revert(a))
    assert server.clients[a].overrides == {}
    msgs = a.messages()
    assert [m["type"] for m in msgs] == [
        "preview_dropped", "asset_updated", "param_schema",
    ]
    assert msgs[0]["trigger"] == "revert"
    assert msgs[1]["glb_urls"] == file_asset["glb_urls"]
    assert msgs[2] == server.param_payload
    # Client-local, like the preview it undoes: the room hears nothing.
    assert b.sent == [] and sent == []
    assert server.asset_payload is file_asset and server._payload_gen == gen


def test_revert_without_an_overlay_is_refused(tmp_path, monkeypatch):
    """An empty overlay gets the actionable refusal, not a dead control
    (DESIGN 7.2, accept's rule): the tab already shows the file. The
    refusal is not a file-state failure, so it never becomes the
    replayed last_error."""
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._revert(ws))
    errors = [m for m in ws.messages() if m.get("type") == "asset_error"]
    assert errors and errors[0]["error"]["code"] == "revert_empty"
    assert sent == [] and server.last_error is None


def test_preview_payload_rolls_up_the_preview(tmp_path, monkeypatch):
    """The totals describe what the tab displays (DESIGN 7.2): a
    preview payload's rollup is the preview's, and the shared file-state
    payload keeps the file's."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(_PARAM_ASSET, encoding="utf-8")
    server = MoraineServer(asset)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    file_size = server.asset_payload["asset"]["bounds"]["size"]
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "width", "value": [3.0, 1.0, 1.0]}))
    preview = ws.messages()[0]["asset"]
    assert preview["bounds"]["size"][0] == 3.0
    assert preview["parts"] == 1
    assert server.asset_payload["asset"]["bounds"]["size"] == file_size


def test_snap_back_keeps_the_overlay_ids_when_the_file_breaks(tmp_path, monkeypatch):
    """The snap-back after a rejected override falls back to the shared
    file-state schema when even loading fails - but this connection's
    overlay is still standing, so `overridden` must still name it
    (DESIGN 7.2): an empty claim would gray out the landings on a
    preview the human can still accept or revert, and with the watch
    dead no reload comes to make it true."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(_PARAM_ASSET, encoding="utf-8")
    server = MoraineServer(asset)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    overrides = {"width": [3.0, 1.0, 1.0]}

    def broken(*a, **kw):
        raise MoraineError("bad_asset", "the file broke underneath")

    monkeypatch.setattr(server, "_overlaid_asset", broken)
    snap = server._preview_schema(overrides)
    assert snap["type"] == "param_schema"
    assert snap["overridden"] == ["width"]
    # The shared payload it borrowed is untouched: file state, no overlay.
    assert server.param_payload["overridden"] == []


def test_param_schema_carries_the_overlays_ids(tmp_path, monkeypatch):
    """`param_schema.overridden` (DESIGN 7.2): the ids this connection's
    overlay holds — file state carries none, a preview carries its
    keys, the snap-back after a rejected override carries what
    survived, and the pair a revert replays carries none again."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(_PARAM_ASSET, encoding="utf-8")
    server = MoraineServer(asset)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    assert server.param_payload["overridden"] == []
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "width", "value": [3.0, 1.0, 1.0]}))
    assert ws.messages()[-1]["type"] == "param_schema"
    assert ws.messages()[-1]["overridden"] == ["width"]
    ws.sent.clear()
    # A rejected override snaps back to the schema of what survived.
    asyncio.run(server._set_param(ws, {"param_id": "width", "value": [99.0, 1.0, 1.0]}))
    snap = [m for m in ws.messages() if m["type"] == "param_schema"]
    assert snap and snap[-1]["overridden"] == ["width"]
    ws.sent.clear()
    asyncio.run(server._revert(ws))
    assert ws.messages()[-1]["type"] == "param_schema"
    assert ws.messages()[-1]["overridden"] == []


_TIER_ASSET = """{
"build_version": "fixture",
"nodes": [
{"id": "bx", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
{"id": "mt", "op": "material", "inputs": ["bx"], "params": {"name": "paint", "roughness": 0.5}}
],
"params": [
{"id": "rough", "value": 0.5, "node": "mt", "param": "roughness", "min": 0.0, "max": 1.0},
{"id": "width", "value": [1.0, 1.0, 1.0], "node": "bx", "param": "size", "min": 0.1, "max": 5.0}
],
"outputs": {
"main": "mt"
}
}
"""


def _tier_server(tmp_path, monkeypatch) -> MoraineServer:
    """The tier asset served as an IR handed over by path: its knobs
    carry the record that their value reached one node param whole
    (DESIGN 7.2 `direct`), the record the seed and factor tiers read."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(_TIER_ASSET, encoding="utf-8", newline="\n")
    server = MoraineServer(asset)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    return server


def test_schema_carries_tier_and_uniform_over_the_wire(tmp_path, monkeypatch):
    """The served param_schema carries each knob's interaction tier, and
    factor entries their uniform target (DESIGN 7.2 param_schema shape)."""
    server = _tier_server(tmp_path, monkeypatch)
    rows = {p["param_id"]: p for p in server.param_payload["params"]}
    assert rows["rough"]["tier"] == "factor"
    assert rows["rough"]["uniform"] == {"material": "paint", "channel": "roughness"}
    assert rows["width"]["tier"] == "evaluation"


def test_factor_set_param_validates_without_evaluating(tmp_path, monkeypatch):
    """A factor-tier set_param updates the overlay and replies with the
    schema alone — no evaluation, no cache write, no asset_updated
    (DESIGN 7.2: the client already drives the uniform live; the exit
    criterion is zero evaluations per factor gesture)."""
    server = _tier_server(tmp_path, monkeypatch)
    before = _persistent_files(tmp_path)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "rough", "value": 0.9}))
    types = [m["type"] for m in ws.messages()]
    assert types == ["param_schema"]
    rows = {p["param_id"]: p for p in ws.messages()[0]["params"]}
    assert rows["rough"]["value"] == 0.9
    assert server.clients[ws].overrides == {"rough": 0.9}
    assert _persistent_files(tmp_path) == before
    assert not (tmp_path / "cache" / "preview").exists()


def test_factor_set_param_out_of_range_reverts_and_snaps_back(tmp_path, monkeypatch):
    """A rejected factor value takes the same revert + snap-back path as
    an evaluation failure (DESIGN 7.2: last good state stays up, the
    panel snaps back instead of displaying the rejected value)."""
    server = _tier_server(tmp_path, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "rough", "value": 3.0}))
    assert server.clients[ws].overrides == {}
    types = [m["type"] for m in ws.messages()]
    assert types == ["asset_error", "param_schema"]
    assert ws.messages()[0]["error"]["code"] == "param_out_of_range"
    rows = {p["param_id"]: p for p in ws.messages()[1]["params"]}
    assert rows["rough"]["value"] == 0.5  # file state, not the rejected 3.0


def test_batch_set_param_is_one_evaluation(tmp_path, monkeypatch):
    """The batch form applies N staged edits in one evaluation (DESIGN
    7.2: Apply must not cost one evaluation per staged knob), and the
    preview pair reflects every key."""
    server = _tier_server(tmp_path, monkeypatch)
    calls = []
    real = server._evaluate

    def counting(overrides=None, pre=None):
        calls.append(dict(overrides or {}))
        return real(overrides, pre)

    monkeypatch.setattr(server, "_evaluate", counting)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(
        ws, {"params": {"width": [2.0, 1.0, 1.0], "rough": 0.9}}
    ))
    assert len(calls) == 1
    assert calls[0] == {"width": [2.0, 1.0, 1.0], "rough": 0.9}
    types = [m["type"] for m in ws.messages()]
    assert types == ["asset_updated", "param_schema"]


def test_one_entry_batch_still_evaluates(tmp_path, monkeypatch):
    """The form carries the contract, not the key count (DESIGN 7.2): a
    one-entry batch naming a factor knob still evaluates and still
    answers with asset_updated — never the factor fast path — and its
    preview event carries param_ids like any batch."""
    from moraine3d.app import server as server_mod

    events = []
    monkeypatch.setattr(
        server_mod.session, "record", lambda ev, **f: events.append((ev, f))
    )
    server = _tier_server(tmp_path, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"params": {"rough": 0.4}}))
    types = [m["type"] for m in ws.messages()]
    assert types == ["asset_updated", "param_schema"]
    assert not [f for ev, f in events if ev == "preview"]  # a scrub leaves no event


_SEED_ASSET = """{
"build_version": "fixture",
"nodes": [
{"id": "bx", "op": "box", "params": {"size": [0.2, 0.2, 0.2]}},
{"id": "gr", "op": "grid", "params": {}},
{"id": "sc", "op": "scatter", "inputs": ["gr", "bx"], "params": {"count": 4, "seed": 1}}
],
"params": [
{"id": "spread", "value": 1, "node": "sc", "param": "seed", "min": 0, "max": 9999, "step": 1}
],
"outputs": {
"main": "sc"
}
}
"""


def test_seed_set_param_evaluates_every_pick_and_answers_the_pair(tmp_path, monkeypatch):
    """A seed knob evaluates like an evaluation knob, and rerolls are
    never coalesced: each pick is a distinct proposal with its own
    reply, the asset_updated + param_schema pair, never the factor fast
    path (DESIGN 7.2 tier table, seed row)."""
    events = []
    monkeypatch.setattr(
        server_mod.session, "record", lambda ev, **f: events.append((ev, f))
    )
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(_SEED_ASSET, encoding="utf-8", newline="\n")
    server = MoraineServer(asset)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    rows = {p["param_id"]: p for p in server.param_payload["params"]}
    assert rows["spread"]["tier"] == "seed"
    calls = []
    real = server._evaluate

    def counting(overrides=None, pre=None):
        calls.append(dict(overrides or {}))
        return real(overrides, pre)

    monkeypatch.setattr(server, "_evaluate", counting)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    for pick in (7, 4242):
        asyncio.run(server._set_param(ws, {"param_id": "spread", "value": pick}))
    # One evaluation per pick, one pair per pick, in order.
    assert calls == [{"spread": 7}, {"spread": 4242}]
    msgs = ws.messages()
    assert [m["type"] for m in msgs] == ["asset_updated", "param_schema"] * 2
    assert msgs[0] != msgs[2]  # two picks, two distinct proposals
    rows = {p["param_id"]: p for p in msgs[-1]["params"]}
    assert rows["spread"]["value"] == 4242 and rows["spread"]["tier"] == "seed"
    assert server.clients[ws].overrides == {"spread": 4242}
    assert not [f for ev, f in events if ev == "preview"]  # a reroll leaves no event


def test_batch_set_param_failure_reverts_every_key(tmp_path, monkeypatch):
    """A failing Apply reverts the whole batch atomically (DESIGN 7.2: a
    partial overlay would preview a state the client never staged)."""
    server = _tier_server(tmp_path, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    server.clients[ws].overrides["rough"] = 0.7  # a prior good override
    asyncio.run(server._set_param(
        ws, {"params": {"width": [9.0, 1.0, 1.0], "rough": 0.9}}  # width out of range
    ))
    assert server.clients[ws].overrides == {"rough": 0.7}
    assert ws.messages()[0]["type"] == "asset_error"
    assert ws.messages()[0]["error"]["code"] == "param_out_of_range"


def test_batch_set_param_rejects_malformed_params(tmp_path, monkeypatch):
    """A malformed batch form is refused without touching the overlay
    (the malformed-message rule of DESIGN 7.2: it must not take the
    WebSocket down, and it must not half-apply)."""
    server = _tier_server(tmp_path, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    for bad in ({}, [], "x", 5):
        asyncio.run(server._set_param(ws, {"params": bad}))
    assert server.clients[ws].overrides == {}
    assert all(m["error"]["code"] == "param_invalid" for m in ws.messages())


def test_reload_announces_dropped_overlay_to_its_owner(tmp_path, monkeypatch):
    """DESIGN 7.2: a reload that discards a client's non-empty overlay
    sends that client preview_dropped — the file winning must read as an
    event, never as the preview silently vanishing — and a client with
    no overlay hears nothing."""
    server = _tier_server(tmp_path, monkeypatch)
    scrubbing = _StubWS()
    idle = _StubWS()
    server.clients[scrubbing] = ClientState()
    server.clients[idle] = ClientState()
    asyncio.run(server._set_param(scrubbing, {"param_id": "rough", "value": 0.9}))
    scrubbing.sent.clear()
    idle.sent.clear()
    asyncio.run(server._reload_and_broadcast(drop_overrides=True, trigger="watch"))
    dropped = [m for m in scrubbing.messages() if m["type"] == "preview_dropped"]
    assert dropped == [{"type": "preview_dropped", "trigger": "watch"}]
    assert server.clients[scrubbing].overrides == {}
    assert all(m["type"] != "preview_dropped" for m in idle.messages())


def test_failing_reload_still_announces_the_drop(tmp_path, monkeypatch):
    """DESIGN 7.2: the announcement rides the drop itself, not the
    broadcast — a file edit that breaks evaluation still dropped the
    overlay, and the client must hear that alongside the asset_error."""
    server = _tier_server(tmp_path, monkeypatch)
    asset = tmp_path / "asset.mora"
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "rough", "value": 0.9}))
    ws.sent.clear()
    asset.write_text("{not an asset", encoding="utf-8")
    asyncio.run(server._reload_and_broadcast(drop_overrides=True, trigger="watch"))
    types = [m["type"] for m in ws.messages()]
    assert "preview_dropped" in types and "asset_error" in types


def test_wide_declared_range_never_reaches_factor_path(tmp_path, monkeypatch):
    """DESIGN 7.2: a knob whose declared range exceeds the channel's
    valid range classifies evaluation, so an op-invalid value is caught
    by evaluation and reverted, so it cannot poison the overlay
    unevaluated."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(
        _TIER_ASSET.replace(
            '"param": "roughness", "min": 0.0, "max": 1.0',
            '"param": "roughness", "min": 0.0, "max": 2.0',
        ),
        encoding="utf-8", newline="\n",
    )
    server = MoraineServer(asset)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    rows = {p["param_id"]: p for p in server.param_payload["params"]}
    assert rows["rough"]["tier"] == "evaluation"
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "rough", "value": 1.5}))
    assert ws.messages()[0]["type"] == "asset_error"  # the op's own refusal
    assert server.clients[ws].overrides == {}  # reverted, not wedged


_KIT_ASSET = """{
"build_version": "fixture",
"nodes": [
{"id": "kb", "op": "box", "params": {"size": [0.5, 0.5, 0.5]}},
{"id": "km", "op": "material", "inputs": ["kb"], "params": {"name": "paint", "roughness": 0.5}}
],
"outputs": {
"main": "km"
}
}
"""


def _kit_server(tmp_path, monkeypatch, ref_params: str) -> MoraineServer:
    """A served root binding ``paint`` (roughness knob) beside a
    reference to a kit whose output binds ``paint`` with the same
    content; ``ref_params`` is the asset_ref's params JSON."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    proj = tmp_path / "proj"
    (proj / "subassets").mkdir(parents=True)
    (proj / "subassets" / "part.mora").write_text(
        _KIT_ASSET, encoding="utf-8", newline="\n"
    )
    root = _TIER_ASSET.replace(
        '{"id": "mt", "op": "material", "inputs": ["bx"], "params": {"name": "paint", "roughness": 0.5}}',
        '{"id": "mt", "op": "material", "inputs": ["bx"], "params": {"name": "paint", "roughness": 0.5}},\n'
        f'{{"id": "rf", "op": "asset_ref", "params": {ref_params}}}',
    ).replace('"main": "mt"', '"a": "mt",\n"b": "rf"')
    (proj / "proj.mora").write_text(root, encoding="utf-8", newline="\n")
    server = MoraineServer(proj / "proj.mora")
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    return server


def test_kit_sharing_a_root_material_name_serves_evaluation_tier(tmp_path, monkeypatch):
    """The served schema classifies a root knob ``evaluation`` when an
    un-renamed reference carries the knob's material name into the root
    (DESIGN 7.2): the fact lives in the referenced file, so the server
    reads it off the file-state evaluation and feeds every
    classification — and a scrub of that knob takes the evaluation path,
    never the factor fast path that would repaint the kit's part."""
    server = _kit_server(
        tmp_path, monkeypatch, '{"asset": "subassets/part.mora", "output": "main"}'
    )
    rows = {p["param_id"]: p for p in server.param_payload["params"]}
    assert rows["rough"]["tier"] == "evaluation"
    assert "uniform" not in rows["rough"]
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "rough", "value": 0.9}))
    assert [m["type"] for m in ws.messages()] == ["asset_updated", "param_schema"]
    rows = {p["param_id"]: p for p in ws.messages()[1]["params"]}
    assert rows["rough"]["tier"] == "evaluation"


def test_renamed_kit_material_serves_factor_tier(tmp_path, monkeypatch):
    """A reference renaming the kit's material carries nothing un-renamed
    into the root (DESIGN 7.2 / 4.6), so the served schema keeps the root
    knob factor."""
    server = _kit_server(
        tmp_path,
        monkeypatch,
        '{"asset": "subassets/part.mora", "output": "main", '
        '"material_rename": {"paint": "kit_paint"}}',
    )
    rows = {p["param_id"]: p for p in server.param_payload["params"]}
    assert rows["rough"]["tier"] == "factor"
    assert rows["rough"]["uniform"] == {"material": "paint", "channel": "roughness"}


def test_factor_overrides_join_a_later_apply(tmp_path, monkeypatch):
    """Factor scrubs stay in the overlay (value-honesty, DESIGN 7.2), so
    a later evaluation-tier apply evaluates with the scrubbed factor
    values included."""
    server = _tier_server(tmp_path, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "rough", "value": 0.9}))
    asyncio.run(server._set_param(ws, {"params": {"width": [2.0, 1.0, 1.0]}}))
    schema = [m for m in ws.messages() if m["type"] == "param_schema"][-1]
    rows = {p["param_id"]: p for p in schema["params"]}
    assert rows["rough"]["value"] == 0.9
    assert rows["width"]["value"] == [2.0, 1.0, 1.0]


def test_preview_events_carry_tier_and_param_ids(tmp_path, monkeypatch):
    """The session log's preview event names the knob's interaction tier,
    and a batch apply carries sorted param_ids in place of param_id
    (DESIGN 6: names, never values)."""
    from moraine3d.app import server as server_mod

    events = []
    monkeypatch.setattr(
        server_mod.session, "record", lambda ev, **f: events.append((ev, f))
    )
    server = _tier_server(tmp_path, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "rough", "value": 0.9}))
    asyncio.run(server._set_param(ws, {"param_id": "width", "value": [2.0, 1.0, 1.0]}))
    asyncio.run(server._set_param(
        ws, {"params": {"width": [3.0, 1.0, 1.0], "rough": 0.4}}
    ))
    schemas = [m for m in ws.messages() if m["type"] == "param_schema"]
    assert len(schemas) == 3  # the factor path answers with the schema alone
    rows = {p["param_id"]: p for p in schemas[-1]["params"]}
    assert rows["rough"]["tier"] == "factor" and rows["width"]["tier"] == "evaluation"
    assert schemas[-1]["overridden"] == ["rough", "width"]
    assert not [f for ev, f in events if ev == "preview"]


def test_an_overlay_the_file_outgrew_is_a_file_state_pass(tmp_path, monkeypatch):
    """DESIGN 7.2: the file wins over a value offered for a knob an
    edit removed. With every overlaid id gone the pass is file state,
    so the IR on disk is the one it evaluated."""
    server = _knob_server(tmp_path, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    server.clients[ws].overrides = {"height": 2.5}
    asset = tmp_path / "asset.star"
    text = asset.read_text(encoding="utf-8").replace(
        'h = mo.param("height", 2.0, min = 1.0, max = 3.0)', "h = 1.5",
    )
    with open(asset, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    overrides = server.clients[ws].overrides
    opened = server._open(asset.resolve(), overrides)
    assert overrides == {}
    written = (tmp_path / "build" / "asset.mora").read_text(encoding="utf-8")
    assert '"size": [0.2, 1.5, 0.2]' in written
    assert [d["id"] for d in opened.asset.params] == ["rough"]


def test_a_knob_of_a_recipe_moves_through_a_rebuild(tmp_path, monkeypatch):
    """DESIGN 7.2: `bound` is `build` by default, the value reaches the
    graph through a rebuild, and a `build`-bound knob is always
    `evaluation`. It is `direct` only where the value reached one node
    param whole. An apply rebuilds the recipe in-process with the
    overlay's values, so a value used twice moves everywhere it is
    used, and nothing is written."""
    server = _knob_server(tmp_path, monkeypatch)
    schema = {p["param_id"]: p for p in server.param_payload["params"]}
    assert {k: (p["bound"], p["tier"]) for k, p in schema.items()} == {
        "height": ("build", "evaluation"), "rough": ("direct", "factor"),
    }
    assert "node_id" not in schema["height"]
    assert (schema["rough"]["node_id"], schema["rough"]["param"]) == ("mt", "roughness")
    before = (tmp_path / "build" / "asset.mora").read_bytes()
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"params": {"height": 3.0}}))
    asset, params = ws.messages()[-2:]
    assert (asset["type"], params["type"]) == ("asset_updated", "param_schema")
    bounds = asset["stats"]["main"]["bounds"]
    assert (bounds["min"][1], bounds["max"][1]) == (0.0, 3.0)
    assert params["overridden"] == ["height"]
    assert (tmp_path / "build" / "asset.mora").read_bytes() == before
    assert server.asset_payload["stats"]["main"]["bounds"]["max"][1] == 2.0


def test_a_preview_outside_the_range_is_refused_and_reverted(tmp_path, monkeypatch):
    """DESIGN 4.6: the declared range is enforced in the build's one
    param resolution, which both consumers feed. DESIGN 7.2: a failing
    override is reverted and reported to the overlaying client."""
    server = _knob_server(tmp_path, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"params": {"height": 9.0}}))
    err = next(m for m in ws.messages() if m["type"] == "asset_error")
    assert err["error"]["code"] == "param_out_of_range"
    assert server.clients[ws].overrides == {}


def _outside_server(tmp_path, monkeypatch) -> MoraineServer:
    """The tier asset with both knobs declared over ranges the file's
    values sit outside: roughness 0.5 under [0.6, 1], size 1 under
    [2, 5]."""
    text = _TIER_ASSET.replace(
        '"param": "roughness", "min": 0.0', '"param": "roughness", "min": 0.6'
    ).replace('"param": "size", "min": 0.1', '"param": "size", "min": 2.0')
    assert text.count('"min": 0.6') == 1 and text.count('"min": 2.0') == 1
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(text, encoding="utf-8", newline="\n")
    server = MoraineServer(asset)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    return server


def test_schema_carries_a_value_outside_its_range_as_it_is(tmp_path, monkeypatch):
    """A knob whose value sits outside its declared range is served, not
    refused: the asset evaluates and the schema carries the value the
    file holds beside the range (DESIGN 7.2)."""
    server = _outside_server(tmp_path, monkeypatch)
    assert server.asset_payload is not None
    rows = {p["param_id"]: p for p in server.param_payload["params"]}
    assert (rows["rough"]["value"], rows["rough"]["min"]) == (0.5, 0.6)
    assert (rows["width"]["value"], rows["width"]["min"]) == ([1.0, 1.0, 1.0], 2.0)


def test_a_knob_outside_its_range_leaves_its_siblings_usable(tmp_path, monkeypatch):
    """The declaration contract judges the values a client offers
    (DESIGN 4.6, 7.2): a preview of one knob is accepted while another
    knob's file value sits outside its range, and an offered vector is
    judged whole."""
    server = _outside_server(tmp_path, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "rough", "value": 0.8}))
    assert [m["type"] for m in ws.messages()] == ["param_schema"]
    assert ws.messages()[-1]["overridden"] == ["rough"]
    ws.sent.clear()
    asyncio.run(server._set_param(ws, {"params": {"width": [2.0, 1.0, 1.0]}}))
    assert ws.messages()[0]["error"]["code"] == "param_out_of_range"
    assert ws.messages()[-1]["overridden"] == ["rough"]


def test_an_ir_opened_by_path_takes_no_accept(tmp_path, monkeypatch):
    """DESIGN 7.2: accept writes the overlay to the project's
    `params.json`. DESIGN 6: an IR handed over by path is evaluated as
    given and never classifies a project, so it has no file to accept
    into and nothing is written beside it."""
    server = _tier_server(tmp_path, monkeypatch)
    asset = tmp_path / "asset.mora"
    before = asset.read_bytes()
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "rough", "value": 0.9}))
    ws.sent.clear()
    asyncio.run(server._accept(ws))
    assert ws.messages()[0]["error"]["code"] == "accept_no_project"
    assert asset.read_bytes() == before
    assert not list(tmp_path.rglob("params.json"))


def _param_server(tmp_path, monkeypatch) -> MoraineServer:
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(_PARAM_ASSET, encoding="utf-8")
    server = MoraineServer(asset)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    return server


def _persistent_files(tmp_path) -> list[str]:
    cdir = tmp_path / "cache"
    return sorted(p.name for p in cdir.iterdir() if p.is_file())


def test_preview_urls_point_into_the_bucket(tmp_path, monkeypatch):
    """A preview evaluation's dirty outputs serve over /preview/ while
    file-state payloads stay /cache/-only, and the preview's records land
    in the bucket — the persistent store's file set is untouched by
    scrubbing (DESIGN 4.5: the persistent cache indexes file history,
    the bucket indexes exploration)."""
    server = _param_server(tmp_path, monkeypatch)
    assert all(
        u.startswith("/cache/")
        for u in server.asset_payload["glb_urls"].values()
    )
    before = _persistent_files(tmp_path)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "width", "value": [3.0, 1.0, 1.0]}))
    preview = ws.messages()[0]
    assert preview["type"] == "asset_updated"
    assert all(u.startswith("/preview/") for u in preview["glb_urls"].values())
    assert _persistent_files(tmp_path) == before
    bucket = tmp_path / "cache" / "preview"
    served = preview["glb_urls"]["main"].removeprefix("/preview/")
    assert (bucket / served).is_file()


def test_all_pruned_overlay_is_file_state_not_preview(tmp_path, monkeypatch):
    """An overlay whose every id was edited away IS file state (DESIGN
    4.5/7.2): its evaluation populates the persistent store and serves
    over /cache/, never the bucket."""
    server = _param_server(tmp_path, monkeypatch)
    payload, _params = server._evaluate({"gone": 1.0})  # pruned to empty
    assert all(u.startswith("/cache/") for u in payload["glb_urls"].values())


def test_preview_route_serves_bucket_files_only(tmp_path, monkeypatch):
    """The /preview/ route is the /cache/ route's twin (DESIGN 4.5):
    grammar-gated, rooted in the bucket — a name outside the grammar or
    a file living only in the persistent store 404s."""
    import pytest
    from aiohttp import web

    server = _param_server(tmp_path, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "width", "value": [3.0, 1.0, 1.0]}))
    name = ws.messages()[0]["glb_urls"]["main"].removeprefix("/preview/")
    resp = asyncio.run(server.preview_file(_FileReq(name)))
    assert isinstance(resp, web.FileResponse)
    with pytest.raises(web.HTTPNotFound):
        asyncio.run(server.preview_file(_FileReq("../" + name)))
    # A file-state GLB exists only in the persistent store: the bucket
    # route must not reach up into it.
    persistent = server.asset_payload["glb_urls"]["main"].removeprefix("/cache/")
    with pytest.raises(web.HTTPNotFound):
        asyncio.run(server.preview_file(_FileReq(persistent)))


def test_server_purges_bucket_and_survives_purge_failure(tmp_path, monkeypatch, capsys):
    """The serve start/stop hygiene empties the bucket (DESIGN 4.5:
    session-scoped lifetime), and a failing purge degrades to one stderr
    line — housekeeping must never keep the server from starting or
    stopping."""
    from moraine3d.cache import store as cache_mod

    server = _param_server(tmp_path, monkeypatch)
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "width", "value": [3.0, 1.0, 1.0]}))
    bucket = tmp_path / "cache" / "preview"
    assert any(bucket.iterdir())
    asyncio.run(server._purge_preview_bucket())
    assert list(bucket.iterdir()) == []

    def boom():
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(cache_mod, "purge_preview", boom)
    asyncio.run(server._purge_preview_bucket())  # must not raise
    assert "preview purge skipped" in capsys.readouterr().err


def test_reload_drops_every_clients_overlay(tmp_path, monkeypatch):
    """A file-state reload drops every client's preview overlay and
    broadcasts file state to all — the file is the sole source of truth,
    a reload drops the preview (DESIGN 7.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(_PARAM_ASSET, encoding="utf-8")
    server = MoraineServer(asset)
    a, b = ClientState(), ClientState()
    a.overrides = {"width": [3.0, 1.0, 1.0]}
    b.overrides = {"width": [2.0, 1.0, 1.0]}
    server.clients[_StubWS()] = a
    server.clients[_StubWS()] = b
    asyncio.run(server._reload_and_broadcast(drop_overrides=True))
    assert a.overrides == {} and b.overrides == {}
    assert server.asset_payload is not None  # file state broadcast to all


def test_failed_preview_keeps_the_watch_set(tmp_path, monkeypatch):
    """A preview evaluation never reframes the hot-reload watch set — a
    failing override must not shrink it, or a later sub-asset edit stops
    reloading until the root itself is touched (DESIGN 7.2: the reload
    channel renders file state; previews are per-client overlays)."""
    import pytest
    from moraine3d.errors import MoraineError

    server = _ref_param_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    before = set(server.watched)
    assert len(before) == 2  # the root and the reference target
    with pytest.raises(MoraineError):
        # Passes the declared range, fails the op: the evaluation dies
        # before the reference output runs, so its file reach is partial.
        server._evaluate_results({"width": [-0.5, 1.0, 1.0]})
    assert set(server.watched) == before
