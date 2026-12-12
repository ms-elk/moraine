"""Server-side Viewer Protocol behavior (DESIGN 7.2): reloads and the
snapshot, the liveness of the watch and the listener, and multi-asset
serve (set_asset / workspace roster / project identity). Handler-level
tests — no sockets, no app lifecycle (startup would evaluate the
asset and start the file watcher). Screenshots, pins, the timeline,
and knobs have their own ``test_server_*`` files.
"""

import asyncio
import json
from pathlib import PurePosixPath

import aiohttp
import pytest

from moraine3d.app import server as server_mod
from moraine3d.app import session as session_mod
from moraine3d.app import supervise as supervise_mod
from moraine3d.app.server import ClientState, MoraineServer
from moraine3d.recipe import target as target_mod
from support import projects
from support.recipes import folds_case, write_files
from support.servers import (
    _ASSET,
    _capture_broadcasts,
    _FileReq,
    _knob_server,
    _PARAM_ASSET,
    _post_screenshot,
    _Request,
    _server,
    _StubWS,
    _ws_server,
    served,
)


def test_asset_content_hash_names_the_revision(tmp_path):
    """The asset content hash is 24-hex (cache-key convention), covers
    every contributing file, and changes when any file's bytes change or
    a file moves — byte identity is content identity for machine-written
    .mora files (DESIGN 6)."""
    from moraine3d.core.asset import content_hash as _asset_content_hash

    root = tmp_path
    a = root / "alpha" / "alpha.star"
    b = root / "beta" / "beta.star"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_text(_ASSET, encoding="utf-8")
    b.write_text(_ASSET.replace("1.0", "2.0"), encoding="utf-8")

    h1 = _asset_content_hash({a, b}, root)
    assert len(h1) == 24 and int(h1, 16) >= 0
    # Set iteration order must not matter (sorted inside).
    assert _asset_content_hash({b, a}, root) == h1
    # Any byte change is a new revision.
    b.write_text(_ASSET.replace("1.0", "3.0"), encoding="utf-8")
    h2 = _asset_content_hash({a, b}, root)
    assert h2 != h1
    # Same bytes at a different path is a different asset set.
    c = root / "gamma" / "gamma.mora"
    c.parent.mkdir()
    c.write_text(a.read_text(encoding="utf-8"), encoding="utf-8")
    assert _asset_content_hash({c, b}, root) != h2


def test_what_the_build_reads_is_watched_whatever_the_case_of_its_name():
    """DESIGN 4.2: the watcher follows the files as the build finds
    them. A requirements file or a `params.json` first written under
    another spelling than the build named is an edit, and so is a
    second entry beside a recipe file that differs from it only in
    case, which the build refuses."""
    yard = PurePosixPath("/w/yard")
    watched = {
        yard / "yard.star", yard / "yard.requirements.star",
        yard / "params.json", yard / "lib/parts.star", yard / "build/yard.mora",
    }
    assert server_mod._watches(watched, yard / "yard.star")
    assert server_mod._watches(watched, yard / "Yard.Requirements.star")
    assert server_mod._watches(watched, yard / "Params.JSON")
    assert server_mod._watches(watched, yard / "Yard.star")
    assert server_mod._watches(watched, yard / "lib/Parts.STAR")
    assert not server_mod._watches(watched, yard / "lib/params.json")
    assert not server_mod._watches(watched, yard / "lib/other.star")
    assert not server_mod._watches(watched, yard / "build/Yard.mora")


async def _next(ws, kind: str, within: float) -> dict | None:
    """The next message of ``kind`` a tab receives, or None once
    ``within`` seconds pass without one."""
    try:
        async with asyncio.timeout(within):
            async for frame in ws:
                message = json.loads(frame.data)
                if message.get("type") == kind:
                    return message
    except TimeoutError:
        pass
    return None


def test_a_served_recipe_follows_a_twin_added_beside_it_and_removed(tmp_path):
    """DESIGN 4.2, 7.2: the build and the watcher follow one rule. A
    recipe file written beside a served one, differing from it only in
    case, is reported to the tab as the build's refusal, and removing
    it brings the asset back with no other edit."""
    if folds_case(tmp_path):
        pytest.skip("this volume holds one of the two names")
    part = 'mo.output("p", mo.box(id = "b", size = [1, 1, 1]))\n'
    project = write_files(tmp_path / "yard", {
        "yard.star": 'mo.output("a", mo.asset_ref("subassets/Part.star", "p", id = "a"))\n',
        "subassets/Part.star": part,
    })
    twin = project / "subassets" / "part.star"

    async def round_trip(url: str) -> tuple[dict | None, dict | None, dict | None]:
        async with aiohttp.ClientSession() as http, http.ws_connect(url + "ws") as ws:
            first = await _next(ws, "asset_updated", 60)
            refused = None
            # The watcher arms a moment after the socket answers, so an
            # edit it missed is written again.
            for _ in range(12):
                twin.write_text(part, encoding="utf-8", newline="\n")
                refused = await _next(ws, "asset_error", 5)
                if refused is not None:
                    break
            twin.unlink()
            return first, refused, await _next(ws, "asset_updated", 60)

    with served(project, tmp_path / "serve.log") as url:
        first, refused, back = asyncio.run(round_trip(url))
    assert first is not None
    assert refused is not None and refused["error"]["code"] == "ambiguous_name"
    assert refused["error"]["detail"]["names"] == ["Part.star", "part.star"]
    assert back is not None


def test_watch_death_is_reported(tmp_path, monkeypatch):
    """Watch death is detected and reported instead of serving stale
    pixels silently (DESIGN 7.2): the flag is set, the failure is
    broadcast once per outage and logged every time, and the message
    says the watch re-arms (the display may be stale meanwhile)."""
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    asyncio.run(server.liveness.mark_watch_dead(RuntimeError("inotify limit")))
    assert server.liveness.watch_dead is not None
    assert server.liveness.watch_dead["code"] == "watch_dead"
    assert "re-arms" in server.liveness.watch_dead["message"]
    assert "RuntimeError" in server.liveness.watch_dead["message"]
    assert sent == [{"type": "watch_dead", "error": server.liveness.watch_dead}]
    # A re-arm attempt that dies at birth is the same outage: no flap.
    asyncio.run(server.liveness.mark_watch_dead(RuntimeError("still exhausted")))
    assert len(sent) == 1
    events = [e for e in session_mod.read_events(tmp_path / "log") if e["event"] == "watch_dead"]
    assert len(events) == 1 and events[0]["root"] == str(server.watch_root)


def test_run_watch_reports_death_and_returns_it(tmp_path, monkeypatch):
    """Per-event reload failures are retried in the loop, so the one
    failure mode run_watch cannot retry through is awatch itself dying
    (root deleted, OS watch resources exhausted) — reported through the
    death callback and returned as True so the caller re-arms; shutdown
    cancellation is not a death (False, no flag, no broadcast)."""

    async def _dying(_root):
        raise RuntimeError("ReadDirectoryChangesW exhausted")
        yield  # pragma: no cover - makes this an async generator

    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    monkeypatch.setattr("moraine3d.app.supervise.awatch", _dying)

    async def noop(_changes):
        pass

    died = asyncio.run(supervise_mod.run_watch(
        server.watch_root, noop, server.liveness.mark_watch_dead, tag="watch_error",
    ))
    assert died is True and server.liveness.watch_dead is not None
    assert [m["type"] for m in sent] == ["watch_dead"]

    async def _cancelled(_root):
        raise asyncio.CancelledError()
        yield  # pragma: no cover

    server2 = _server(tmp_path)
    sent2 = _capture_broadcasts(server2, monkeypatch)
    monkeypatch.setattr("moraine3d.app.supervise.awatch", _cancelled)
    died = asyncio.run(supervise_mod.run_watch(
        server2.watch_root, noop, server2.liveness.mark_watch_dead, tag="watch_error",
    ))
    assert died is False and server2.liveness.watch_dead is None and sent2 == []


def test_watch_rearms_after_death(tmp_path, monkeypatch):
    """The file watch re-arms on death (DESIGN 7.2): a dead watch is
    retried with backoff; an attempt that dies at birth stays the same
    outage (no second watch_dead), and one that outlives the birth
    window is armed — `watch_alive` clears the sticky flag, the re-arm
    is logged, and one catch-up reload re-derives the display from the
    file for the edits that landed while dead."""
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    monkeypatch.setattr(supervise_mod, "_REARM_S", 0.01)
    monkeypatch.setattr(supervise_mod, "_BIRTH_S", 0.05)
    reloads: list[dict] = []

    async def reload(**kw):
        reloads.append(kw)

    monkeypatch.setattr(server, "_reload_and_broadcast", reload)
    attempts: list[int] = []

    async def flaky(_root):
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError("exhausted")  # dies at birth, twice
        await asyncio.sleep(0.2)  # outlives the birth window: armed
        raise asyncio.CancelledError()  # the test's shutdown
        yield  # pragma: no cover

    monkeypatch.setattr(supervise_mod, "awatch", flaky)
    asyncio.run(server._watch(None))
    assert len(attempts) == 3
    assert [m["type"] for m in sent] == ["watch_dead", "watch_alive"]
    assert server.liveness.watch_dead is None
    assert reloads == [{"drop_overrides": True, "trigger": "watch"}]
    kinds = [e["event"] for e in session_mod.read_events(tmp_path / "log")
             if e["event"].startswith("watch_")]
    assert kinds == ["watch_dead", "watch_alive"]


def test_watch_batches_route_by_reachability(tmp_path, monkeypatch):
    """The one fixed watch root is narrowed per event (DESIGN 7.2): a
    change to an asset the displayed project reaches reloads once, and
    that reload drops every client's preview overlay (the file is the
    sole source of truth); a change to another roster project's asset
    reloads nothing and marks that project changed-since-displayed in
    one workspace broadcast; non-asset churn under the root (an export)
    neither reloads nor broadcasts."""
    server = _ws_server(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    sent = _capture_broadcasts(server, monkeypatch)
    client = _StubWS()
    server.clients[client] = ClientState()
    server.clients[client].overrides = {"width": [3.0, 1.0, 1.0]}
    real_reload = server._reload_and_broadcast
    reloads: list[dict] = []

    async def reload(**kw):
        reloads.append({
            "drop_overrides": kw.get("drop_overrides", False),
            "trigger": kw.get("trigger", "watch"),
            "changed_at_reload": sorted(server.changed),
        })
        await real_reload(**kw)

    monkeypatch.setattr(server, "_reload_and_broadcast", reload)
    batches = [
        [("modified", str(server.asset_path))],
        [("modified", str(ws / "beta" / "beta.star"))],
        [("modified", str(ws / "exports" / "x.glb"))],
    ]

    async def feed(_root):
        for batch in batches:
            yield batch

    monkeypatch.setattr(supervise_mod, "awatch", feed)
    asyncio.run(server._watch(None))
    # One reload, for the displayed asset, before the sibling was marked.
    assert reloads == [
        {"drop_overrides": True, "trigger": "watch", "changed_at_reload": []}
    ]
    assert server.clients[client].overrides == {}
    kinds = [m["type"] for m in client.messages()]
    assert kinds[:2] == ["preview_dropped", "asset_updated"]
    assert kinds.count("preview_dropped") == 1
    # One workspace broadcast, for the sibling; nothing for the export.
    assert sent == [{
        "type": "workspace", "projects": ["alpha", "beta"], "changed": ["beta"],
    }]
    assert server.changed == {"beta"}


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_listener_half_death_is_probed_reported_and_rearmed(tmp_path, monkeypatch):
    """A listener that stops accepting while its sockets keep streaming
    (DESIGN 7.2 `listen_dead`) is found by the loopback probe, reported
    once per outage (broadcast, session log), re-bound in place, and
    announced alive only once a probe passes through the new socket;
    the re-arm count reaches the status contract."""
    from aiohttp import web

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(supervise_mod, "_LISTEN_PROBE_S", 0.05)
    monkeypatch.setattr(supervise_mod, "_LISTEN_PROBE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(supervise_mod, "_REARM_S", 0.05)
    monkeypatch.setattr(supervise_mod, "_BIRTH_S", 0.05)
    server = _server(tmp_path)
    server.open_browser = False
    port = _free_port()
    server.port = port
    sent = _capture_broadcasts(server, monkeypatch)

    async def go():
        runner = web.AppRunner(server.build_app(), access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", port)
        await site.start()
        server.liveness.site = site
        watchdog = asyncio.create_task(supervise_mod.rearm_forever(
            lambda: server.liveness.run_listen(runner, port), server.liveness.mark_listen_alive,
        ))
        try:
            assert supervise_mod.site_listening(site) and await supervise_mod.listen_probe(port)
            # The proactor's failure mode: the listening socket closes,
            # the process and every accepted connection live on.
            site._server.close()
            assert not supervise_mod.site_listening(site)
            for _ in range(100):
                await asyncio.sleep(0.05)
                if server.liveness.listen_rearmed:
                    break
            assert server.liveness.listen_rearmed == 1 and server.liveness.listen_dead is None
            assert server.liveness.site is not None and server.liveness.site is not site
            assert await supervise_mod.listen_probe(port)
            status = json.loads((await server.status_api(_Request({}, method="GET"))).body)
            assert status["listen"] == "alive" and status["listen_rearmed"] == 1
        finally:
            watchdog.cancel()
            await runner.cleanup()

    asyncio.run(go())
    kinds = [m["type"] for m in sent if m["type"].startswith("listen_")]
    assert kinds == ["listen_dead", "listen_alive"]
    events = [e["event"] for e in session_mod.read_events(tmp_path / "log")
              if e["event"].startswith("listen_")]
    assert events == ["listen_dead", "listen_alive"]


def test_listen_probe_budget_is_wall_time_off_the_loop(tmp_path, monkeypatch):
    """The loopback probe's budget is wall time in a worker thread
    (DESIGN 7.2 `listen_dead`): an evaluation blocking the event loop
    for longer than the budget delays the verdict but never turns a
    completed handshake into a timeout, so a healthy listener is never
    declared dead by a slow asset; a closed port still reads False."""
    import socket
    import time

    monkeypatch.setattr(supervise_mod, "_LISTEN_PROBE_TIMEOUT_S", 0.2)
    server = _server(tmp_path)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]

        async def stalled():
            probe = asyncio.create_task(supervise_mod.listen_probe(port))
            await asyncio.sleep(0)  # the probe's thread is under way
            time.sleep(0.5)  # a loop-side evaluation, longer than the budget
            return await probe

        assert asyncio.run(stalled()) is True
    assert asyncio.run(supervise_mod.listen_probe(port)) is False


def test_rebind_refused_by_a_foreign_listener_is_a_death(tmp_path, monkeypatch):
    """Only a site this server bound counts (DESIGN 7.2 `listen_dead`):
    when another process holds the port, the re-bind is refused and the
    attempt dies — no probe against the foreign listener can announce a
    re-arm, so the server never reports alive on a port it does not
    own."""
    import socket

    from aiohttp import web

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    server.open_browser = False
    sent = _capture_broadcasts(server, monkeypatch)
    with socket.socket() as foreign:
        foreign.bind(("127.0.0.1", 0))
        foreign.listen()
        port = foreign.getsockname()[1]
        server.port = port

        async def go():
            runner = web.AppRunner(server.build_app(), access_log=None)
            await runner.setup()
            try:
                return await server.liveness.run_listen(runner, port)
            finally:
                await runner.cleanup()

        assert asyncio.run(go()) is True  # died at birth: retry later
    assert server.liveness.site is None and server.liveness.listen_rearmed == 0
    assert server.liveness.listen_dead is not None and "re-bind failed" in server.liveness.listen_dead["message"]
    assert [m["type"] for m in sent if m["type"].startswith("listen_")] == ["listen_dead"]


def test_serve_stop_is_recorded_at_shutdown(tmp_path, monkeypatch):
    """The session log carries the server's lifetime from the server
    itself (DESIGN 6): one `serve_start` at startup and one `serve_stop`
    at shutdown, both naming the same root and port."""
    from aiohttp import web

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    server.open_browser = False
    server.port = 8642

    async def go():
        runner = web.AppRunner(server.build_app(), access_log=None)
        await runner.setup()  # on_startup: the initial build, serve_start
        await runner.cleanup()  # on_shutdown: serve_stop

    asyncio.run(go())
    events = [e for e in session_mod.read_events(tmp_path / "log")
              if e["event"].startswith("serve_")]
    assert [e["event"] for e in events] == ["serve_start", "serve_stop"]
    start, stop = events
    assert start["root"] == stop["root"] == str(server.watch_root)
    assert start["port"] == stop["port"] == 8642
    assert start["project"] == server.project
    assert start["asset_hash"] == server.asset_hash
    assert "projects" not in start  # single-project serve names no roster


def test_status_api_reports_root_project_and_watch(tmp_path, monkeypatch):
    """`GET /api/status` answers the CLI's liveness probe from memory
    (DESIGN 6): the served root and project, the revision, and whether
    the file watch is armed — `validate`/`stats` carry it as `serve`."""
    server = _server(tmp_path)
    _capture_broadcasts(server, monkeypatch)
    resp = asyncio.run(server.status_api(_Request({}, method="GET")))
    assert resp.status == 200
    body = json.loads(resp.body)
    assert body["root"] == str(server.watch_root) and body["watch"] == "alive"
    assert body["project"] == server.project and body["asset"] == "asset.star"
    assert set(body) == {
        "root", "project", "asset", "asset_hash", "port", "watch",
        "listen", "listen_rearmed",
    }
    assert body["listen"] == "alive" and body["listen_rearmed"] == 0
    asyncio.run(server.liveness.mark_watch_dead(RuntimeError("gone")))
    body = json.loads(asyncio.run(server.status_api(_Request({}, method="GET"))).body)
    assert body["watch"] == "dead"
    resp = asyncio.run(server.status_api(
        _Request({}, method="GET", headers={"Origin": "http://evil.example"})
    ))
    assert resp.status == 403


def test_snapshot_replays_watch_dead(tmp_path, monkeypatch):
    """watch_dead is sticky and replayed on connect, after the state
    payloads: a tab opened after the watch died must still learn its
    display will not update (DESIGN 7.2)."""

    class _Stub:
        def __init__(self):
            self.sent: list[str] = []

        async def send_str(self, text):
            self.sent.append(text)

    server = _ws_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast())
    _capture_broadcasts(server, monkeypatch)
    asyncio.run(server.liveness.mark_watch_dead(RuntimeError("gone")))
    stub = _Stub()
    asyncio.run(server._send_snapshot(stub))
    types = [json.loads(t)["type"] for t in stub.sent]
    assert types == ["workspace", "asset_updated", "param_schema", "watch_dead"]


def test_snapshot_never_replays_listen_dead(tmp_path, monkeypatch):
    """listen_dead is never replayed: a new connection is itself the
    proof the listener accepts, so a tab clears it on connect and the
    snapshot omits it — while watch_dead, an outage the new tab cannot
    see for itself, is still replayed (DESIGN 7.2 `listen_dead`)."""

    class _FakeWS:
        def __init__(self):
            self.sent: list[str] = []

        async def prepare(self, req):
            pass

        async def send_str(self, text):
            self.sent.append(text)

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

    server = _ws_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast())
    sent = _capture_broadcasts(server, monkeypatch)
    asyncio.run(server.liveness.mark_listen_dead("the listening socket is closed"))
    asyncio.run(server.liveness.mark_watch_dead(RuntimeError("gone")))
    # Both outages were told to the tabs connected at the time.
    assert [m["type"] for m in sent] == ["listen_dead", "watch_dead"]
    fake = _FakeWS()
    monkeypatch.setattr("moraine3d.app.server.web.WebSocketResponse", lambda **kw: fake)
    asyncio.run(server.ws_handler(_Request({})))
    types = [json.loads(t)["type"] for t in fake.sent]
    assert types == ["workspace", "asset_updated", "param_schema", "watch_dead"]
    assert "listen_dead" not in types
    # The omission is the snapshot's, not a server-side clear: the
    # outage stays marked until the listener re-arms.
    assert server.liveness.listen_dead is not None


def test_asset_updated_carries_project_identity(tmp_path, monkeypatch):
    """`asset_updated` carries the active project's identity in both
    modes (DESIGN 7.2, the select seam); single-asset mode has
    no workspace roster and watches the project directory."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    asset_payload, _ = server._evaluate()
    assert asset_payload["project"] == tmp_path.name
    assert server._workspace_payload() is None
    assert server.watch_root == tmp_path.resolve()


def test_workspace_server_caches_roster_and_watch_root(tmp_path, monkeypatch):
    """Workspace mode carries the discovery roster in the `workspace`
    message and watches the workspace root — one fixed awatch,
    narrowed per-event (DESIGN 7.2)."""
    server = _ws_server(tmp_path, monkeypatch)
    assert server._workspace_payload() == {
        "type": "workspace", "projects": ["alpha", "beta"],
        "changed": [],
    }
    assert server.watch_root == (tmp_path / "ws").resolve()
    assert server.project == "alpha"


def test_single_asset_serve_of_workspace_member_watches_workspace(tmp_path, monkeypatch):
    """Single-asset serve of a project inside a workspace watches the
    workspace root, so sibling asset files reached by cross-project refs
    (DESIGN 4.6) sit inside the awatch tree and hot-reload; the mode
    stays single-asset (no roster, no picker)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    ws = tmp_path / "ws"
    (ws / ".moraine").mkdir(parents=True)
    projects.write_project(
        ws / "alpha",
        {
            "build_version": "fixture",
            "nodes": [
                {
                    "id": "rf01",
                    "op": "asset_ref",
                    "params": {"project": "beta", "output": "main"},
                }
            ],
            "outputs": {"main": "rf01"},
        },
        name="alpha",
    )
    projects.write_project(ws / "beta", _ASSET, name="beta")
    server = MoraineServer(ws / "alpha" / "alpha.star")
    assert server._workspace_payload() is None
    assert server.watch_root == ws.resolve()
    server._evaluate()
    assert (ws / "beta" / "beta.star").resolve() in server.watched


def test_snapshot_replay_order(tmp_path, monkeypatch):
    """On connect the snapshot replays workspace -> asset_updated ->
    param_schema: the picker must exist client-side before asset_updated
    names the active project to select in it (DESIGN 7.2)."""

    class _Stub:
        def __init__(self):
            self.sent: list[str] = []

        async def send_str(self, text):
            self.sent.append(text)

    server = _ws_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast())
    stub = _Stub()
    asyncio.run(server._send_snapshot(stub))
    types = [json.loads(t)["type"] for t in stub.sent]
    assert types == ["workspace", "asset_updated", "param_schema"]


def test_set_asset_switches_active_project(tmp_path, monkeypatch):
    """`set_asset` re-roots the single active asset: identity, watched
    set, and payloads move to the target; every client's set_param
    overlay is dropped (asset-scoped preview, DESIGN 7.2)."""
    server = _ws_server(tmp_path, monkeypatch)
    state = ClientState()
    state.overrides = {"stale": 1}
    server.clients[_StubWS()] = state
    asyncio.run(server._set_asset({"type": "set_asset", "project": "beta"}))
    assert server.project == "beta"
    assert server.asset_path.parent.name == "beta"
    assert server.asset_path in server.watched
    assert state.overrides == {}
    assert server.asset_payload["project"] == "beta"
    # The switch is a real re-root, not a relabel: beta's box is 2 m wide.
    assert server.asset_payload["stats"]["main"]["bounds"]["max"][0] == 1.0


def test_set_asset_rejects_unknown_project(tmp_path, monkeypatch):
    """A target no project directory answers to is refused with the
    valid names and no state change (DESIGN 7.2: name-based
    restriction)."""
    server = _ws_server(tmp_path, monkeypatch)
    sent = _capture_broadcasts(server, monkeypatch)
    asyncio.run(server._set_asset({"type": "set_asset", "project": "gamma"}))
    err = sent[-1]["error"]
    assert err["code"] == "unknown_project"
    assert err["detail"]["projects"] == ["alpha", "beta"]
    assert server.project == "alpha"
    assert server.asset_payload is None  # nothing evaluated


def _add_project(ws, name, sx="3.0"):
    projects.write_project(
        ws / name, _ASSET.replace("[1.0, 1.0, 1.0]", f"[{sx}, 1.0, 1.0]"), name=name,
    )


def test_set_asset_admits_a_project_created_after_startup(tmp_path, monkeypatch):
    """The roster is re-read from disk by a message that resolves a
    name (DESIGN 7.2): a project directory created after start-up is a
    valid `set_asset` target, and the picker learns of it through a
    fresh `workspace` broadcast before the switch lands."""
    server = _ws_server(tmp_path, monkeypatch)
    sent = _capture_broadcasts(server, monkeypatch)
    _add_project(tmp_path / "ws", "gamma")
    asyncio.run(server._set_asset({"type": "set_asset", "project": "gamma"}))
    assert server.project == "gamma"
    assert server.workspace.projects == ("alpha", "beta", "gamma")
    # The roster lands before anything the switch sends.
    assert sent[0]["type"] == "workspace"
    assert sent[0]["projects"] == ["alpha", "beta", "gamma"]


def test_screenshot_and_pins_admit_a_late_project(tmp_path, monkeypatch):
    """The HTTP channels re-read the roster the same way (DESIGN 7.2):
    a screenshot or a pins read addressed to a project created after
    start-up resolves instead of answering `unknown_project`."""
    server = _ws_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    _add_project(tmp_path / "ws", "gamma")
    status, payload = _post_screenshot(server, {"project": "gamma"})
    assert status == 503 and payload["error"]["code"] == "no_viewer"  # resolved
    resp = asyncio.run(server.pinboard.api(_Request({}, method="GET", query={"project": "gamma"})))
    assert json.loads(resp.body) == {"project": "gamma", "displayed": "alpha", "pins": []}
    assert server.workspace.projects == ("alpha", "beta", "gamma")


def test_watch_rescans_the_roster_for_a_new_or_removed_project(tmp_path, monkeypatch):
    """The watch re-reads the roster when a batch touches an asset file
    directly under a root child the roster does not list, or deletes
    one under a child it does (DESIGN 7.2, 4.2): the picker grows and
    shrinks without a message, and `changed` never names a project
    that is gone."""
    server = _ws_server(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    touched = server._roster_touched
    assert touched([("added", str(ws / "gamma" / "gamma.star"))])
    assert touched([("deleted", str(ws / "beta" / "beta.star"))])
    assert not touched([("modified", str(ws / "alpha" / "alpha.star"))])
    # A directory renamed arrives as its old name deleted and its new
    # name added, with no asset file in the batch.
    assert touched([("deleted", str(ws / "alpha")), ("added", str(ws / "gamma"))])
    assert touched([("added", str(ws / "gamma"))])
    assert not touched([("modified", str(ws / "alpha"))])
    (ws / "AGENTS.md").write_text("# rules\n", encoding="utf-8")
    assert not touched([("modified", str(ws / "AGENTS.md"))])
    assert not touched([("added", str(ws / "gamma" / "gamma.requirements.star"))])
    assert not touched([("added", str(ws / "gamma" / "subassets" / "x.star"))])
    assert not touched([("added", str(ws / "lib" / "x.star"))])
    assert not touched([("added", str(ws / ".git" / "x.star"))])
    sent = _capture_broadcasts(server, monkeypatch)
    _add_project(ws, "gamma")
    assert asyncio.run(server._refresh_roster()) is True
    assert sent[-1] == {
        "type": "workspace", "projects": ["alpha", "beta", "gamma"], "changed": [],
    }
    assert asyncio.run(server._refresh_roster()) is False  # unchanged: no broadcast
    server.changed.add("gamma")
    (ws / "gamma" / "gamma.star").unlink()
    assert asyncio.run(server._refresh_roster()) is True
    assert server.workspace.projects == ("alpha", "beta")
    assert server.changed == set()
    assert sent[-1]["projects"] == ["alpha", "beta"]
    # A project renamed on disk: the new name is served, the old is gone.
    import shutil
    shutil.rmtree(ws / "gamma")
    (ws / "beta").rename(ws / "delta")
    (ws / "delta" / "beta.star").rename(ws / "delta" / "delta.star")
    assert asyncio.run(server._refresh_roster()) is True
    assert server.workspace.projects == ("alpha", "delta")


def test_roster_rescan_failure_keeps_the_last_roster(tmp_path, monkeypatch):
    """A re-scan that the discovery sweep refuses (a reserved name
    holding an asset, DESIGN 4.2) keeps the last roster and surfaces
    as the message's own error (DESIGN 7.2)."""
    server = _ws_server(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    _add_project(ws, "lib")
    sent = _capture_broadcasts(server, monkeypatch)
    asyncio.run(server._set_asset({"type": "set_asset", "project": "beta"}))
    assert sent[-1]["type"] == "asset_error"
    assert sent[-1]["error"]["code"] == "reserved_project_name"
    assert server.project == "alpha"
    assert server.workspace.projects == ("alpha", "beta")
    status, payload = _post_screenshot(server, {"project": "beta"})
    assert status == 400 and payload["error"]["code"] == "reserved_project_name"


def test_set_asset_rejected_in_single_mode(tmp_path, monkeypatch):
    """Single-asset serve has no valid set_asset targets; the error
    names the fix (restart with the workspace root) — DESIGN 7.2."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    asyncio.run(server._set_asset({"type": "set_asset", "project": "proj"}))
    err = sent[-1]["error"]
    assert err["code"] == "unknown_project"
    assert "workspace-root" in err["message"]
    assert server.asset_path == (tmp_path / "asset.star").resolve()


def test_set_asset_malformed_is_socket_safe(tmp_path, monkeypatch):
    """A malformed set_asset must not take the WebSocket down: it is
    reported as asset_error, never raised (same rule as set_param)."""
    server = _ws_server(tmp_path, monkeypatch)
    sent = _capture_broadcasts(server, monkeypatch)
    for data in ({"type": "set_asset", "project": 5}, {"type": "set_asset"}):
        asyncio.run(server._set_asset(data))
        assert sent[-1]["error"]["code"] == "set_asset_invalid"
    assert server.project == "alpha"


def test_set_asset_resolve_failure_keeps_state(tmp_path, monkeypatch):
    """An unresolvable target swaps nothing — there is nothing to
    watch; the underlying resolution error reaches the client
    (DESIGN 7.2 failure asymmetry)."""
    server = _ws_server(tmp_path, monkeypatch)
    projects.write_project(tmp_path / "ws" / "beta", _ASSET, name="extra")
    sent = _capture_broadcasts(server, monkeypatch)
    asyncio.run(server._set_asset({"type": "set_asset", "project": "beta"}))
    assert sent[-1]["error"]["code"] == "ambiguous_asset"
    assert server.project == "alpha"
    assert server.asset_path.parent.name == "alpha"


def test_set_asset_eval_failure_swaps_but_keeps_last_good(tmp_path, monkeypatch):
    """A resolvable-but-broken target DOES swap: the display keeps the
    last good state (DESIGN 8.1) while the new asset joins the watched
    set, so fixing its file completes the switch via hot reload — and
    asset_error reports the post-swap active project so the client's
    picker follows the server instead of snapping back (DESIGN 7.2
    failure asymmetry)."""
    server = _ws_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast())
    beta_asset = tmp_path / "ws" / "beta" / "beta.star"
    beta_asset.write_text("{not a recipe", encoding="utf-8")
    sent = _capture_broadcasts(server, monkeypatch)
    asyncio.run(server._set_asset({"type": "set_asset", "project": "beta"}))
    err = next(m for m in sent if m["type"] == "asset_error")
    assert err["project"] == "beta"  # the swap is reported
    assert server.asset_payload["project"] == "alpha"  # last good display
    assert server.project == "beta"
    assert beta_asset.resolve() in server.watched


def test_rejected_set_asset_reports_unmoved_project(tmp_path, monkeypatch):
    """A rejected switch reports the unchanged active project on
    asset_error, so the client's picker snaps back only when the server
    really did not move (DESIGN 7.2)."""
    server = _ws_server(tmp_path, monkeypatch)
    sent = _capture_broadcasts(server, monkeypatch)
    asyncio.run(server._set_asset({"type": "set_asset", "project": "gamma"}))
    assert sent[-1]["project"] == "alpha"


def test_broadcast_aborts_on_newer_generation(tmp_path, monkeypatch):
    """A send loop suspended on a slow socket must not deliver an older
    asset_updated after a newer evaluation broadcast: the generation
    check aborts the stale loop (DESIGN 7.2 — clients never settle on a
    stale asset)."""
    server = _ws_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast())

    stale_sent: list[str] = []
    fast_sent: list[str] = []

    class _Bumping:
        async def send_str(self, text):
            server._payload_gen += 1  # a switch completes mid-send
            stale_sent.append(text)

    class _Fast:
        async def send_str(self, text):
            fast_sent.append(text)

    # Dict insertion order keeps the iteration deterministic (the code
    # copies the keys via list(self.clients) either way).
    server.clients = {_Bumping(): ClientState(), _Fast(): ClientState()}
    asyncio.run(server._broadcast_state())
    assert stale_sent  # the first client began receiving
    assert fast_sent == []  # aborted before the second client


def test_set_asset_recovers_from_broken_startup(tmp_path, monkeypatch):
    """When the initial project fails at startup (no payloads), the
    picker is the recovery path: a set_asset to a healthy sibling
    populates the first good state (DESIGN 8.1)."""
    server = _ws_server(tmp_path, monkeypatch)
    (tmp_path / "ws" / "alpha" / "alpha.star").write_text("{not a recipe", encoding="utf-8")
    asyncio.run(server._reload_and_broadcast())
    assert server.asset_payload is None
    asyncio.run(server._set_asset({"type": "set_asset", "project": "beta"}))
    assert server.asset_payload["project"] == "beta"


def test_maybe_evict_debounce_and_gates(tmp_path, monkeypatch):
    """serve runs the post-growth eviction check debounced to at most
    every 10 minutes, only after a re-eval that wrote cache bytes, and
    never when the cap is 0 (DESIGN 4.5)."""
    from moraine3d.cache import store as cache_mod

    # Isolate: note_write stamps CACHEDIR.TAG into the active cache dir,
    # which must never be the developer's real cache during tests.
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    calls: list[int] = []
    monkeypatch.setattr(cache_mod, "evict", lambda: calls.append(1) or {"evicted": 0})

    # cap 0 (pinned by conftest): never checks, even after writes.
    cache_mod.note_write(100)
    asyncio.run(server._maybe_evict())
    assert calls == []

    monkeypatch.setenv("MORAINE_CACHE_MAX_BYTES", "1000")
    # Zero-write session: no check.
    cache_mod.take_wrote()
    asyncio.run(server._maybe_evict())
    assert calls == []

    # Wrote bytes + cap active: checks once and consumes the counter...
    cache_mod.note_write(100)
    asyncio.run(server._maybe_evict())
    assert calls == [1]
    assert cache_mod.session_wrote() == 0

    # ...then debounces: another write within 10 minutes does not check.
    cache_mod.note_write(100)
    asyncio.run(server._maybe_evict())
    assert calls == [1]

    # Past the window it checks again.
    server._last_evict -= 601.0
    asyncio.run(server._maybe_evict())
    assert calls == [1, 1]


def test_maybe_evict_survives_bad_cap_env(tmp_path, monkeypatch, capsys):
    """A malformed MORAINE_CACHE_MAX_BYTES must never take down serve:
    housekeeping reports through the error channel, it does not kill the
    watch task or the WebSocket handler it runs under."""
    from moraine3d.cache import store as cache_mod

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("MORAINE_CACHE_MAX_BYTES", "4GB")
    server = _server(tmp_path)
    cache_mod.note_write(100)
    asyncio.run(server._maybe_evict())  # must not raise
    assert "evict_error" in capsys.readouterr().out


def test_asset_updated_carries_the_stats_asset_rollup(tmp_path, monkeypatch):
    """The viewer HUD's totals and `moraine stats` are one derivation
    (DESIGN 7.2): asset_updated carries the CLI report's asset rollup,
    field for field."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(_PARAM_ASSET, encoding="utf-8")
    server = MoraineServer(asset)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    from moraine3d.app.cli import _stats_report

    assert server.asset_payload["asset"] == _stats_report(asset)["asset"]


_BUDGET_ASSET = """{
"build_version": "fixture",
"nodes": [
{"id": "bx", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}}
],
"params": [
{"id": "width", "value": [1.0, 1.0, 1.0], "node": "bx", "param": "size", "min": 0.1, "max": 5.0}
],
"budgets": {"materials": 2},
"outputs": {"main": "bx"}
}
"""


def test_payload_rollup_omits_the_reports_budget_annotation(tmp_path, monkeypatch):
    """The payload carries the rollup, not the `stats` report's
    declared-budget annotation (DESIGN 7.2): that field is the CLI
    report's own, and showing budgets beside the counts is not a
    shipped display feature — the boundary is pinned so the two cannot
    drift into each other silently."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(_BUDGET_ASSET, encoding="utf-8")
    server = MoraineServer(asset)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    from moraine3d.app.cli import _stats_report

    payload = server.asset_payload["asset"]
    report = _stats_report(asset)["asset"]
    assert report["materials"]["budget"] == 2
    assert "budget" not in payload["materials"]
    report["materials"].pop("budget")
    assert payload == report


def _viewer_events(capsys) -> list[dict]:
    return [
        json.loads(line) for line in capsys.readouterr().out.splitlines()
        if line.startswith('{"event":"viewer"')
    ]


def test_serve_opens_the_browser_when_nobody_is_watching(tmp_path, monkeypatch, capsys):
    """DESIGN 7.1: once serving, `serve` opens the human's default
    browser on the viewer when no client has connected by the end of
    the grace window - the human meets the viewer when authoring
    starts, not when a screenshot first needs a tab."""
    server = _server(tmp_path)
    server.port = 8642
    server.viewer_open_grace_s = 0
    opened: list[str] = []
    monkeypatch.setattr(server_mod.webbrowser, "open", lambda url: opened.append(url) or True)
    asyncio.run(server._open_viewer())
    assert opened == ["http://127.0.0.1:8642/"]
    assert _viewer_events(capsys) == [{"event": "viewer", "state": "opened"}]


def test_serve_does_not_open_over_a_connected_tab(tmp_path, monkeypatch, capsys):
    """DESIGN 7.1: a client connected within the grace window is a tab
    already showing this server - the ordinary case after a restart,
    since tabs reconnect on their own - so no second tab is opened."""
    server = _server(tmp_path)
    server.port = 8642
    server.viewer_open_grace_s = 0
    server.clients[_StubWS()] = ClientState()

    def never(url):
        raise AssertionError("must not open a browser over a connected tab")

    monkeypatch.setattr(server_mod.webbrowser, "open", never)
    asyncio.run(server._open_viewer())
    assert _viewer_events(capsys) == [{"event": "viewer", "state": "connected"}]


def test_grace_window_is_sampled_not_checked_once(tmp_path, monkeypatch, capsys):
    """DESIGN 7.1: the window is sampled, so a tab whose reconnect the
    browser throttled still wins it - a hidden tab's retry timer can be
    seconds late, and a single check at the end would open a second tab
    over it."""
    server = _server(tmp_path)
    server.port = 8642
    server.viewer_open_grace_s = 5.0
    monkeypatch.setattr(
        server_mod, "_VIEWER_OPEN_POLL_S", 0.01, raising=True,
    )
    monkeypatch.setattr(server_mod.webbrowser, "open", lambda url: (_ for _ in ()).throw(
        AssertionError("must not open over a tab that connected late")))

    async def go():
        task = asyncio.ensure_future(server._open_viewer())
        await asyncio.sleep(0.05)  # well inside the window
        server.clients[_StubWS()] = ClientState()
        await task

    asyncio.run(go())
    assert _viewer_events(capsys) == [{"event": "viewer", "state": "connected"}]


def test_serve_without_a_browser_reports_and_carries_on(tmp_path, monkeypatch, capsys):
    """DESIGN 7.1: a host with no browser gets nothing, silently - the
    open is a convenience for a co-present human, never a requirement
    of the loop - and the event says so; a launcher that raises is the
    same case, never an exception out of the startup task."""
    server = _server(tmp_path)
    server.port = 8642
    server.viewer_open_grace_s = 0
    monkeypatch.setattr(server_mod.webbrowser, "open", lambda url: False)
    asyncio.run(server._open_viewer())
    assert _viewer_events(capsys) == [{"event": "viewer", "state": "unavailable"}]

    def boom(url):
        raise OSError("no display")

    monkeypatch.setattr(server_mod.webbrowser, "open", boom)
    asyncio.run(server._open_viewer())
    assert _viewer_events(capsys) == [{"event": "viewer", "state": "unavailable"}]


def test_open_browser_never_blocks_past_its_budget(monkeypatch):
    """`webbrowser.open` is unbounded - its generic-launcher path waits
    for the browser process to exit, so a `$BROWSER` that stays in the
    foreground would hang the caller (and, on the server, hold an
    executor thread past shutdown). The launcher runs on a daemon
    thread and a launcher still running when the budget expires counts
    as opened: the browser started, it just has not exited."""
    import threading
    import time as time_mod

    started = threading.Event()
    release = threading.Event()

    def hangs(url):
        started.set()
        release.wait(30)  # a foreground browser: never returns in time
        return True

    monkeypatch.setattr(server_mod.webbrowser, "open", hangs)
    monkeypatch.setattr(server_mod, "BROWSER_OPEN_TIMEOUT_S", 0.05)
    t0 = time_mod.perf_counter()
    assert server_mod.open_browser("http://127.0.0.1:8642/") is True
    assert time_mod.perf_counter() - t0 < 5.0
    assert started.is_set()
    release.set()


def test_single_project_server_refuses_a_foreign_project(tmp_path):
    """A single-project server answers only for the project it serves
    (DESIGN 7.2): a foreign name is `not_served`, never shot as the
    displayed asset under that name; its own name passes the gate."""
    server = _server(tmp_path)
    status, payload = _post_screenshot(server, {"project": "other"})
    assert status == 400 and payload["error"]["code"] == "not_served"
    assert "workspace root" in payload["error"]["message"]
    status, payload = _post_screenshot(server, {"project": tmp_path.name})
    assert status == 503 and payload["error"]["code"] == "no_viewer"  # accepted


def test_changed_marks_projects_edited_while_another_is_displayed(tmp_path, monkeypatch):
    """`workspace.changed` (DESIGN 7.2): an asset file changing under a
    roster project other than the displayed one marks it, the roster is
    re-sent, and displaying the project clears its mark."""
    server = _ws_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    ws = tmp_path / "ws"
    assert server._note_changed([("modified", str(ws / "alpha" / "alpha.star"))]) == set()
    assert server._note_changed([("modified", str(ws / "beta" / "notes.md"))]) == set()
    assert server._note_changed([("modified", str(ws / "beta" / "beta.star"))]) == {"beta"}
    assert server._note_changed([("modified", str(ws / "beta" / "beta.star"))]) == set()
    assert server._workspace_payload()["changed"] == ["beta"]
    sent = _capture_broadcasts(server, monkeypatch)
    asyncio.run(server._set_asset({"project": "beta"}))
    assert server.changed == set()
    rosters = [m for m in sent if m["type"] == "workspace"]
    assert rosters and rosters[-1]["changed"] == []


def test_a_reload_builds_and_watches_what_the_build_read(tmp_path, monkeypatch):
    """DESIGN 4.6: `serve` watches every reachable recipe file, every
    requirements file, every `lib/` file they load, and every
    `params.json`. The IR a reload's own build writes is never one of
    them."""
    server = _knob_server(tmp_path, monkeypatch)
    assert {p.relative_to(tmp_path.resolve()).as_posix() for p in server.watched} == {
        "asset.star", "asset.requirements.star", "lib/parts.star", "params.json",
    }
    assert (tmp_path / "build" / "asset.mora").is_file()
    assert server.asset_payload["outputs"] == {"main": "mt"}
    assert len(server.asset_hash) == 24


def test_the_viewer_and_the_cli_name_one_revision(tmp_path):
    """DESIGN 6: every writer of the hash frames a revision the same
    way, so the viewer's reload and a command name one revision by one
    hash, whatever spelling of a path reached a file."""
    if not folds_case(tmp_path):
        pytest.skip("a path in another case reaches no file on this volume")
    project = write_files(tmp_path / "yard", {
        "yard.star": 'load("lib/parts.star", "leg")\nmo.output("a", leg("a"))\n',
        "lib/Parts.star": 'def leg(id):\n    return mo.box(id = id, size = [0.1, 1, 0.1])\n',
    })
    server = MoraineServer(project / "yard.star")
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    assert server.asset_hash == target_mod.open_target(project / "yard.star").revision_hash()


def test_a_reload_names_the_revision_it_built(tmp_path, monkeypatch):
    """DESIGN 6: a `reload` carries the revision it reached; a save
    that lands while it evaluates is the next reload's."""
    from moraine3d.engine import evaluator

    server = _knob_server(tmp_path, monkeypatch)
    built = server.asset_hash
    asset = tmp_path / "asset.star"
    results = evaluator.Evaluation.results

    def saved_meanwhile(self, only=None):
        with open(asset, "a", encoding="utf-8", newline="\n") as f:
            f.write("x = 1\n")
        return results(self, only)

    monkeypatch.setattr(evaluator.Evaluation, "results", saved_meanwhile)
    asyncio.run(server._reload_and_broadcast(trigger="watch"))
    assert server.asset_hash == built
    monkeypatch.setattr(evaluator.Evaluation, "results", results)
    asyncio.run(server._reload_and_broadcast(trigger="watch"))
    assert server.asset_hash != built


def test_a_file_written_while_a_reload_evaluates_is_the_next_revision(tmp_path, monkeypatch):
    """DESIGN 6: the hash is over what the build found, so a
    requirements file that was not there when it looked joins the next
    revision."""
    from moraine3d.engine import evaluator

    server = _knob_server(tmp_path, monkeypatch)
    requirements = tmp_path / "asset.requirements.star"
    text = requirements.read_text(encoding="utf-8")
    requirements.unlink()
    asyncio.run(server._reload_and_broadcast(trigger="watch"))
    built = server.asset_hash
    results = evaluator.Evaluation.results

    def written_meanwhile(self, only=None):
        with open(requirements, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        return results(self, only)

    monkeypatch.setattr(evaluator.Evaluation, "results", written_meanwhile)
    asyncio.run(server._reload_and_broadcast(trigger="watch"))
    assert server.asset_hash == built
    monkeypatch.setattr(evaluator.Evaluation, "results", results)
    asyncio.run(server._reload_and_broadcast(trigger="watch"))
    assert server.asset_hash != built


def test_a_reload_that_breaks_names_what_the_disk_holds(tmp_path, monkeypatch):
    """DESIGN 6: a `reload` carries the revision it reached; one that
    failed before its build read a file names the file as it is on
    disk, never as an earlier reload read it."""
    from moraine3d.core import asset as asset_mod

    server = _knob_server(tmp_path, monkeypatch)
    built = server.asset_hash
    with open(tmp_path / "asset.star", "a", encoding="utf-8", newline="\n") as f:
        f.write("x = 1\n")

    def broken(*a, **k):
        raise RuntimeError("no build")

    monkeypatch.setattr(server, "_open", broken)
    asyncio.run(server._reload_and_broadcast(trigger="watch"))
    assert server.asset_hash != built
    assert server.asset_hash == asset_mod.content_hash_of_bytes(
        {f: f.read_bytes() for f in server.watched if f.exists()},
        server.watch_root,
    )


def test_a_requirements_file_not_yet_written_is_watched(tmp_path, monkeypatch):
    """DESIGN 4.6: `serve` watches every requirements file of the
    closure, so the file the human writes later reloads the asset and
    its first failing requirement reaches the report."""
    server = _knob_server(tmp_path, monkeypatch)
    (tmp_path / "asset.requirements.star").unlink()
    asyncio.run(server._reload_and_broadcast(trigger="watch"))
    assert (tmp_path / "asset.requirements.star").resolve() in server.watched
    assert server.asset_hash is not None


def test_a_broken_recipe_keeps_the_last_good_state_and_the_watch(tmp_path, monkeypatch):
    """DESIGN 8.1: a build failure takes the path of an evaluation
    failure, its error naming the recipe file and line, and the viewer
    keeps the last good state. The files the failed build had named
    stay watched, so fixing the one that broke reloads."""
    server = _knob_server(tmp_path, monkeypatch)
    sent = _capture_broadcasts(server, monkeypatch)
    good = server.asset_payload
    (tmp_path / "lib" / "parts.star").write_text(
        'def post(id, h):\n    while h:\n        pass\n', encoding="utf-8",
    )
    asyncio.run(server._reload_and_broadcast(trigger="watch"))
    err = next(m for m in sent if m["type"] == "asset_error")
    assert err["error"]["code"] == "unsupported_syntax"
    assert err["error"]["detail"]["site"] == "lib/parts.star:2"
    assert server.asset_payload is good
    assert (tmp_path / "lib" / "parts.star").resolve() in server.watched


def test_reload_reports_unexpected_errors_instead_of_raising(tmp_path, monkeypatch):
    """Failures are reported, never silent (DESIGN 8.2): a raw
    PermissionError from an editor holding the asset file mid-save must
    become an asset_error broadcast, not an exception that kills the
    watch task for the rest of the session."""
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)

    def locked():
        raise PermissionError(13, "asset.mora held by editor")

    monkeypatch.setattr(server, "_evaluate", locked)
    asyncio.run(server._reload_and_broadcast())
    errors = [m for m in sent if m.get("type") == "asset_error"]
    assert errors and errors[0]["error"]["code"] == "internal"
    assert "PermissionError" in errors[0]["error"]["message"]


def test_snapshot_replays_last_asset_error(tmp_path, monkeypatch):
    """DESIGN 7.2: a tab opened after a failed file-state evaluation
    receives the last asset_error after the state pair (the display is
    the last good state, the error says why it is not the file); a
    successful evaluation clears it, and the last-good asset_updated is
    never relabeled or dropped across a failed switch."""

    class _Stub:
        def __init__(self):
            self.sent: list[str] = []

        async def send_str(self, text):
            self.sent.append(text)

    server = _ws_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast())
    _capture_broadcasts(server, monkeypatch)
    beta_asset = tmp_path / "ws" / "beta" / "beta.star"
    beta_asset.write_text("{not a recipe", encoding="utf-8")
    asyncio.run(server._set_asset({"type": "set_asset", "project": "beta"}))
    stub = _Stub()
    asyncio.run(server._send_snapshot(stub))
    msgs = [json.loads(t) for t in stub.sent]
    assert [m["type"] for m in msgs] == [
        "workspace", "asset_updated", "param_schema", "asset_error",
    ]
    assert msgs[1]["project"] == "alpha"  # last good, untouched
    assert msgs[3]["project"] == "beta" and msgs[3]["error"]["code"] == "recipe_error"
    assert msgs[3]["error"]["detail"]["site"] == "beta/beta.star:1"
    # A rejected set_param leaves the display current: not replayed.
    asyncio.run(server._set_asset({"type": "set_asset", "project": "alpha"}))
    ws = _StubWS()
    server.clients[ws] = ClientState()
    asyncio.run(server._set_param(ws, {"param_id": "nope", "value": 1}))
    stub = _Stub()
    asyncio.run(server._send_snapshot(stub))
    assert [json.loads(t)["type"] for t in stub.sent] == [
        "workspace", "asset_updated", "param_schema",
    ]


def test_ws_door_checks_origin(tmp_path, monkeypatch):
    """DESIGN 7.2 security boundary: `set_asset` rests on WebSocket
    `Origin` checking, so a browser page opens /ws only from this
    server's own origin. A foreign host, another loopback port, or
    another scheme is refused at the door (403, no handshake, no
    snapshot, no client), while the server's own origin and a missing
    Origin (the CLI, tools) complete the handshake and get the
    snapshot."""
    import pytest
    from aiohttp import web

    class _FakeWS:
        def __init__(self):
            self.prepared = False
            self.sent: list[str] = []

        async def prepare(self, req):
            self.prepared = True

        async def send_str(self, text):
            self.sent.append(text)

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

    server = _server(tmp_path)
    server.port = 8642
    server.asset_payload = {"type": "asset_updated"}
    for origin in (
        "http://evil.example", "http://127.0.0.1:8643", "https://localhost:8642",
    ):
        fake = _FakeWS()
        monkeypatch.setattr(
            "moraine3d.app.server.web.WebSocketResponse", lambda _f=fake, **kw: _f
        )
        with pytest.raises(web.HTTPForbidden) as info:
            asyncio.run(server.ws_handler(_Request({}, headers={"Origin": origin})))
        assert info.value.status == 403 and "cross-origin" in info.value.text, origin
        assert not fake.prepared and fake.sent == [] and server.clients == {}, origin
    for headers in (
        {}, {"Origin": "http://127.0.0.1:8642"}, {"Origin": "http://localhost:8642"},
    ):
        fake = _FakeWS()
        monkeypatch.setattr(
            "moraine3d.app.server.web.WebSocketResponse", lambda _f=fake, **kw: _f
        )
        ws = asyncio.run(server.ws_handler(_Request({}, headers=headers)))
        assert ws is fake and fake.prepared, headers
        assert [json.loads(t)["type"] for t in fake.sent] == ["asset_updated"], headers


def test_ws_client_dying_mid_snapshot_leaves_no_client(tmp_path, monkeypatch):
    """A socket that dies while the connect snapshot is sent leaves no
    client registered: the client roster is what the screenshot
    endpoint's no-viewer fail-fast consults (DESIGN 7.2), and a phantom
    entry would turn ``no_viewer`` into a render timeout."""
    import pytest

    class _DeadWS:
        async def prepare(self, req):
            pass

        async def send_str(self, text):
            raise ConnectionResetError("gone")

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

    dead = _DeadWS()
    monkeypatch.setattr("moraine3d.app.server.web.WebSocketResponse", lambda **kw: dead)
    server = _server(tmp_path)
    server.asset_payload = {"type": "asset_updated"}
    with pytest.raises(ConnectionResetError):
        asyncio.run(server.ws_handler(_Request({})))
    assert dead not in server.clients


def test_ws_non_object_messages_are_ignored(tmp_path, monkeypatch):
    """A valid-JSON non-object WebSocket frame ([1,2], null) is skipped,
    never an AttributeError that closes that client's socket."""
    from aiohttp import WSMsgType

    class _Msg:
        def __init__(self, data):
            self.type = WSMsgType.TEXT
            self.data = data

    class _FakeWS:
        def __init__(self, frames):
            self._frames = frames
            self.sent: list[str] = []

        async def prepare(self, req):
            pass

        async def send_str(self, text):
            self.sent.append(text)

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self._frames:
                raise StopAsyncIteration
            return _Msg(self._frames.pop(0))

    frames = ["[1, 2]", "null", '"set_param"', "{not json",
              '{"type": "set_asset", "project": 7}']
    fake = _FakeWS(frames)
    monkeypatch.setattr("moraine3d.app.server.web.WebSocketResponse", lambda **kw: fake)
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    ws = asyncio.run(server.ws_handler(_Request({})))
    assert ws is fake
    # Only the well-formed-but-invalid set_asset produced a report.
    assert [m["error"]["code"] for m in sent] == ["set_asset_invalid"]
    assert fake not in server.clients  # the handler ran to its end and cleaned up


def test_watch_forever_keeps_backoff_across_a_late_death(tmp_path, monkeypatch):
    """The shared re-arm discipline (DESIGN 7.2): a watch that dies after
    the birth window is announced dead again, and because it did not
    hold for the stable period the backoff keeps doubling rather than
    resetting — no flapping every few seconds; a watch that held for
    the stable period resets it."""
    server = _server(tmp_path)
    monkeypatch.setattr(supervise_mod, "_REARM_S", 0.01)
    monkeypatch.setattr(supervise_mod, "_BIRTH_S", 0.02)
    monkeypatch.setattr(supervise_mod, "_STABLE_S", 10.0)
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(d):
        sleeps.append(d)
        await real_sleep(0)

    monkeypatch.setattr(server_mod.asyncio, "sleep", fake_sleep)
    events: list[str] = []

    async def on_dead(e):
        events.append("dead")

    async def on_alive():
        events.append("alive")

    async def noop(_changes):
        pass

    attempts: list[int] = []

    async def flaky(_root):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("first death")
        if len(attempts) == 2:
            await real_sleep(0.05)  # outlives the birth window, then dies late
            raise RuntimeError("late death")
        await real_sleep(0.05)
        raise asyncio.CancelledError()
        yield  # pragma: no cover

    monkeypatch.setattr(supervise_mod, "awatch", flaky)
    asyncio.run(supervise_mod.watch_forever(
        server.watch_root, noop, on_dead, on_alive, tag="t",
    ))
    assert events == ["dead", "alive", "dead", "alive"]
    # Two waits: the first at the base delay, the second doubled — the
    # late death did not reset the schedule.
    assert sleeps == [0.01, 0.02]


def test_cache_control_never_caches_a_miss():
    """Cache and preview-bucket entries are content-addressed and served
    immutable; a miss on those paths is never cacheable (DESIGN 7.2): a
    404 cached under the very name a re-evaluation restores stranded a
    tab across reconnects and restarts on one origin. Viewer files
    revalidate every load."""
    assert server_mod.cache_control("/cache/abc.glb", 200) == "public, max-age=31536000, immutable"
    assert server_mod.cache_control("/preview/abc.glb", 200) == "public, max-age=31536000, immutable"
    assert server_mod.cache_control("/cache/abc.glb", 404) == "no-store"
    assert server_mod.cache_control("/preview/abc.glb", 404) == "no-store"
    # A served body stays cacheable when revalidated or partial: a
    # no-store on the 304 would evict the stored copy it confirms.
    for status in (206, 304):
        assert server_mod.cache_control("/cache/abc.glb", status).endswith("immutable")
    assert server_mod.cache_control("/viewer/app.js", 200) == "no-cache"
    assert server_mod.cache_control("/", 200) == "no-cache"


def test_cache_miss_on_a_served_record_rematerializes(tmp_path, monkeypatch):
    """A 404 on a record the server is serving means the cache was
    emptied under it (DESIGN 7.2): one file-state reload (trigger
    `cache_lost`) rebuilds the record under its content-addressed name
    and re-broadcasts — one reload per outage, and a name the payload
    does not reference heals nothing."""
    import pytest
    from aiohttp import web

    from moraine3d.app.server import cache_dir
    from moraine3d.cache.store import unlink_cache_file

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    recorded: list[dict] = []
    monkeypatch.setattr(
        session_mod, "record", lambda kind, **kw: recorded.append({"kind": kind, **kw})
    )
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    name = server.asset_payload["glb_urls"]["main"].removeprefix("/cache/")
    path = cache_dir() / name
    key = name.split("-")[0]
    for p in (path, cache_dir() / f"{key}.meta.json", cache_dir() / f"{key}.npz"):
        unlink_cache_file(p)
    assert not path.exists()
    tab = _StubWS()  # a tab holding the now-dangling urls
    server.clients[tab] = ClientState()
    scrubbing = _StubWS()  # a tab mid-preview: the heal drops and says so
    server.clients[scrubbing] = ClientState()
    server.clients[scrubbing].overrides["k"] = 1.0

    async def scenario():
        with pytest.raises(web.HTTPNotFound):
            await server.cache_file(_FileReq(name))
        task = server._heal_task
        assert task is not None
        # A second miss during the reload is the same outage.
        with pytest.raises(web.HTTPNotFound):
            await server.cache_file(_FileReq(name))
        assert server._heal_task is task
        await task
        assert path.exists()
        resp = await server.cache_file(_FileReq(name))
        assert isinstance(resp, web.FileResponse)
        # An unreferenced name is not this server's record to rebuild.
        with pytest.raises(web.HTTPNotFound):
            await server.cache_file(_FileReq("0" * 24 + "-g4-other.glb"))
        assert server._heal_task is task

    asyncio.run(scenario())
    updates = [m for m in tab.messages() if m["type"] == "asset_updated"]
    assert len(updates) == 1 and updates[0]["glb_urls"]["main"] == f"/cache/{name}"
    assert [r["trigger"] for r in recorded if r["kind"] == "reload"] == ["startup", "cache_lost"]
    # A file-state reload like any other: the overlay is dropped on the
    # server and announced to the tab that held it, never left behind.
    assert {"type": "preview_dropped", "trigger": "cache_lost"} in scrubbing.messages()
    assert server.clients[scrubbing].overrides == {}
    assert all(m["type"] != "preview_dropped" for m in tab.messages())


def test_viewer_renderers_share_the_calibrated_exposure():
    """DESIGN 7.1: one lighting rig for the interactive view and the
    screenshot scene alike, rendered through one fixed linear exposure -
    every WebGLRenderer the viewer constructs is calibrated by the same
    call, so an evidence render cannot drift from what the human sees."""
    import re
    from pathlib import Path

    import moraine3d

    src = (Path(moraine3d.__file__).parent / "app" / "viewer" / "app.js").read_text(encoding="utf-8")
    constructions = [m.start() for m in re.finditer(r"new THREE\.WebGLRenderer\(", src)]
    assert len(constructions) == 2
    for at in constructions:
        window = src[at:at + 400]
        assert "calibrateExposure(" in window, src[at:at + 120]
    assert "r.toneMapping = THREE.LinearToneMapping" in src
    assert re.search(r"const RIG_EXPOSURE = 0\.\d+;", src)


def test_viewer_ground_plate_is_diffuse_and_off_until_asked_for():
    """DESIGN 7.1: the ground plate is diffuse-only, so it renders as
    one tone, and the interactive view holds it behind a toggle that is
    off unless the browser remembers it on."""
    from pathlib import Path

    import moraine3d

    src = (Path(moraine3d.__file__).parent / "app" / "viewer" / "app.js").read_text(encoding="utf-8")
    # The asset's materials come from the loader; the viewer's own
    # surfaces carry no specular term.
    assert "MeshStandardMaterial" not in src
    assert "new THREE.MeshLambertMaterial(" in src
    assert "mainRig.shown = localStorage.getItem(GROUND_PREF) === '1';" in src



def test_channels_refuse_a_request_sent_for_another_root(tmp_path, monkeypatch):
    """A channel request names the root it speaks for, and a server of
    another root refuses it (DESIGN 6) before resolving the project,
    where a project of the same name would be shot or pinned in the
    caller's place; the server's own root passes the gate."""
    import urllib.parse

    from moraine3d.app.server import ROOT_HEADER

    server = _ws_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    other = {ROOT_HEADER: urllib.parse.quote(str(tmp_path / "elsewhere"))}
    resp = asyncio.run(server.shots.handle(_Request({"project": "alpha"}, headers=other)))
    payload = json.loads(resp.body)
    assert resp.status == 400 and payload["error"]["code"] == "wrong_workspace"
    assert payload["error"]["detail"]["serves"] == str(server.watch_root)
    resp = asyncio.run(server.pinboard.api(
        _Request({}, method="GET", query={"project": "alpha"}, headers=other)
    ))
    assert resp.status == 400
    assert json.loads(resp.body)["error"]["code"] == "wrong_workspace"
    own = {ROOT_HEADER: urllib.parse.quote(str(tmp_path / "ws"))}
    resp = asyncio.run(server.pinboard.api(
        _Request({}, method="GET", query={"project": "alpha"}, headers=own)
    ))
    assert resp.status == 200


def test_a_wrong_root_above_the_server_is_told_to_name_the_project(tmp_path, monkeypatch):
    """DESIGN 8.2: a refusal names the shortest path to a fix. A caller
    whose root holds what the server serves is told to name the
    project, by a path a command resolves to this server and to the
    asset it holds from any working directory, in every form a server
    is started in; a root elsewhere is told to start a server of its
    own."""
    import re
    import urllib.parse

    from moraine3d.app import cli
    from moraine3d.app.server import ROOT_HEADER
    from moraine3d.core import sources

    def refused(server, root):
        resp = server._refuse_other_root(
            _Request({}, headers={ROOT_HEADER: urllib.parse.quote(str(root))})
        )
        return json.loads(resp.body)["error"]["message"]

    def advised(server):
        [named] = re.findall(r"pass '(.+?)' as the command's project", refused(server, tmp_path))
        return named

    def ir(where, name):
        where.mkdir(parents=True, exist_ok=True)
        (where / f"{name}.mora").write_text(_ASSET, encoding="utf-8", newline="\n")
        return where / f"{name}.mora"

    root = projects.write_project(
        tmp_path / "kit" / "tower", _ASSET, name="tower", subassets={"leg": _ASSET},
    )
    (tmp_path / "yard" / ".moraine").mkdir(parents=True)
    forms = {
        "the root asset": root,
        "a sub-asset": root.parent / "subassets" / "leg.star",
        "an IR under build/": ir(root.parent / "build", "tower"),
        "an IR with no recipe": ir(tmp_path / "loose" / "crate", "crate"),
        "a workspace member": projects.write_project(tmp_path / "yard" / "shed", _ASSET, name="shed"),
    }
    served_alone = {form: MoraineServer(path) for form, path in forms.items()}
    shared = _ws_server(tmp_path, monkeypatch)
    (tmp_path / "away").mkdir()
    monkeypatch.chdir(tmp_path / "away")
    for form, server in served_alone.items():
        named = advised(server)
        project, sent_root = cli._addressed_project(named)
        assert sent_root == server.watch_root, form
        assert server._resolve_project(project)[0] == server.asset_path, form
        assert sources.resolve(named).resolve() == server.asset_path, form
    assert advised(served_alone["the root asset"]) == str(root.parent)
    named = advised(shared).replace("<project>", "beta")
    assert cli._addressed_project(named) == ("beta", shared.watch_root)
    for server in (*served_alone.values(), shared):
        message = refused(server, tmp_path / "elsewhere")
        assert "as the command's project" not in message
        assert "run 'moraine serve' on that root" in message


def test_a_root_header_the_filesystem_cannot_spell_is_a_wrong_root(tmp_path):
    """A root header that unquotes to a path the filesystem cannot
    spell (an embedded NUL) answers `wrong_workspace` like any foreign
    root (DESIGN 6) — never an unhandled 500."""
    server = _server(tmp_path)
    resp = server._refuse_other_root(
        _Request({}, headers={"X-Moraine-Root": "%00"})
    )
    assert resp is not None and resp.status == 400
    assert json.loads(resp.body)["error"]["code"] == "wrong_workspace"


def test_host_gate_names_this_server_alone():
    """DESIGN 7.2: `Host` is checked on every route — only a loopback
    host at the bound port names this server; any other value means the
    socket was reached under a foreign name (DNS rebinding) and the
    request is refused."""
    from moraine3d.app import wire

    for good in ("127.0.0.1:8642", "localhost:8642", "[::1]:8642"):
        assert wire.host_allowed(_Request({}, headers={"Host": good}), 8642), good
    for bad in (
        {"Host": "evil.example:8642"},  # foreign name on the right port
        {"Host": "127.0.0.1:9999"},     # another program's port
        {"Host": "127.0.0.1"},          # the scheme default, not this server
        {"Host": "127.0.0.1:bogus"},
        {},                             # no Host at all
    ):
        assert not wire.host_allowed(_Request({}, headers=bad), 8642), bad
    # Not yet bound: no request names this server.
    assert not wire.host_allowed(_Request({}, headers={"Host": "127.0.0.1:8642"}), None)


def test_host_gate_guards_every_route_and_bad_ws_json_costs_its_frame(tmp_path, monkeypatch):
    """DESIGN 7.2: a request that reaches the socket under a foreign
    `Host` is refused 403 on every route — API and page alike — while
    plain loopback requests (the CLI's, no Origin) pass, DELETE
    included (the local single-user contract). A WebSocket text frame
    nested past the JSON parser's depth costs that frame only, never
    the socket."""
    import aiohttp
    from aiohttp import web

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    server.open_browser = False
    port = _free_port()
    server.port = port
    base = f"http://127.0.0.1:{port}"

    async def go():
        runner = web.AppRunner(server.build_app(), access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", port)
        await site.start()
        try:
            async with aiohttp.ClientSession() as http:
                for path in ("/api/status", "/api/pins", "/"):
                    async with http.get(base + path) as resp:
                        assert resp.status == 200, path
                    async with http.get(
                        base + path, headers={"Host": f"evil.example:{port}"},
                    ) as resp:
                        assert resp.status == 403, path
                        body = await resp.json()
                        assert body["error"]["code"] == "forbidden"
                async with http.delete(base + "/api/pins") as resp:
                    assert resp.status == 200
                ws = await http.ws_connect(base + "/ws")
                while True:  # drain the snapshot; param_schema ends it
                    msg = await ws.receive(timeout=5)
                    assert msg.type == aiohttp.WSMsgType.TEXT
                    if json.loads(msg.data)["type"] == "param_schema":
                        break
                await ws.send_str("[" * 100_000)
                while True:  # broadcasts may still flow — never a close
                    try:
                        msg = await ws.receive(timeout=0.5)
                    except asyncio.TimeoutError:
                        break
                    assert msg.type == aiohttp.WSMsgType.TEXT, msg
                assert len(server.clients) == 1
                await ws.close()
        finally:
            await runner.cleanup()

    asyncio.run(go())
