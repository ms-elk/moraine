"""`moraine screenshot` on the server (DESIGN 6, 7.2): the request, the
round trip to the viewer, and the answer.
"""

import asyncio
import base64
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import pytest

from conftest import SRC_ROOT
from moraine3d.app import screenshot as screenshot_mod
from moraine3d.app import session as session_mod
from moraine3d.app.server import ClientState, MoraineServer
from support.servers import (
    _capture_broadcasts,
    _OWN_GROUP,
    _PARAM_ASSET,
    _pin_server,
    _post_screenshot,
    _Request,
    _server,
    _stop,
    _ws_server,
    local_opener,
    served,
)


def test_screenshot_no_viewer_fails_fast(tmp_path):
    status, payload = _post_screenshot(_server(tmp_path), {"view": "iso"})
    assert status == 503
    err = payload["error"]
    assert err["code"] == "no_viewer"
    # Actionable: the message names the exact URL to open.
    assert "http://127.0.0.1:8642/" in err["message"]


def test_screenshot_rejects_bad_view(tmp_path):
    status, payload = _post_screenshot(_server(tmp_path), {"view": "sideways"})
    assert status == 400
    assert payload["error"]["code"] == "bad_view"


def test_screenshot_rejects_bad_size(tmp_path):
    status, payload = _post_screenshot(
        _server(tmp_path), {"view": "iso", "size": [8192, 8192]}
    )
    assert status == 400
    assert payload["error"]["code"] == "bad_size"


_PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")


def _shoot(server, body, monkeypatch, *, reply_extra=None):
    """Drive the async screenshot path handler-level, standing in for
    ws_handler: wait for the request broadcast, resolve the pending
    future with a screenshot_result, and return
    (request_msg, status, response_payload)."""
    sent = _capture_broadcasts(server, monkeypatch)
    server.clients[object()] = ClientState()  # pass the no_viewer gate

    async def go():
        task = asyncio.ensure_future(server.shots.handle(_Request(body)))
        while not server.shots.pending and not task.done():
            await asyncio.sleep(0)
        req = next((m for m in sent if m["type"] == "screenshot_request"), None)
        if req is not None:
            reply = {
                "type": "screenshot_result",
                "request_id": req["request_id"],
                "protocol": screenshot_mod._SCREENSHOT_PROTOCOL,
                "png": _PNG_B64,
            }
            reply.update(reply_extra or {})
            server.shots.deliver(reply)
        resp = await task
        return req, resp.status, json.loads(resp.body)

    return asyncio.run(go())


def test_screenshot_result_must_be_a_base64_png_string(tmp_path, monkeypatch):
    """A viewer reply whose png is not a string, not base64, or not PNG
    bytes answers 502 `bad_screenshot` — errors are actionable (DESIGN
    8.2), never a TypeError 500, and foreign bytes never pass through
    as a render."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    for bad in (
        7, None, True,
        "@@not base64@@",
        base64.b64encode(b"GIF89a not a png").decode("ascii"),
    ):
        req, status, payload = _shoot(
            server, {}, monkeypatch, reply_extra={"png": bad}
        )
        assert status == 502, bad
        assert payload["error"]["code"] == "bad_screenshot", bad


def test_screenshot_renders_file_state_not_overrides(tmp_path, monkeypatch):
    """The dedicated render session renders the file's current state: a
    client's set_param preview overlay never reaches the shot, and the
    shot leaves the client's state — overlay included — untouched
    (DESIGN 7.2, 11)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(_PARAM_ASSET, encoding="utf-8")
    server = MoraineServer(asset)
    state = ClientState()
    state.overrides = {"width": [3.0, 1.0, 1.0]}
    server.clients[object()] = state
    file_state, *_ = server._evaluate_results()
    overridden, *_ = server._evaluate_results(dict(state.overrides))

    req, status, payload = _shoot(server, {}, monkeypatch)
    assert status == 200
    want = {n: f"/cache/{r['glb_file']}" for n, r in file_state.items() if "glb_file" in r}
    seen = {n: f"/cache/{r['glb_file']}" for n, r in overridden.items() if "glb_file" in r}
    assert req["glb_urls"] == want
    assert req["glb_urls"] != seen  # the overlay really changes the output
    assert state.overrides == {"width": [3.0, 1.0, 1.0]}
    assert server.asset_payload is None and server.param_payload is None


def test_screenshot_request_carries_camera_urls_and_meta(tmp_path, monkeypatch):
    """screenshot_request carries the renderer-neutral resolved camera and
    file-state GLB urls; the response meta names project, asset, content
    hash, version, watch liveness, and the resolved camera — a stale or
    foreign shot is detectable from the report alone (DESIGN 6)."""
    from moraine3d import dist_version
    from moraine3d.core.asset import content_hash as _asset_content_hash

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    req, status, payload = _shoot(
        server, {"view": "front", "size": [64, 64]}, monkeypatch
    )
    assert status == 200
    assert set(req["camera"]) == {"position", "target", "up", "fov"}
    assert req["glb_urls"] and all(
        u.startswith("/cache/") and u.endswith(".glb") for u in req["glb_urls"].values()
    )
    assert req["size"] == [64, 64]
    meta = payload["meta"]
    assert meta["project"] == tmp_path.name
    # Workspace-relative: reports get quoted into committed journals, so
    # the meta must never carry an absolute local path.
    assert meta["asset"] == "asset.star"
    assert meta["asset_hash"] == _asset_content_hash(
        {server.asset_path}, server.watch_root
    )
    assert meta["moraine_version"] == dist_version()
    assert meta["watch"] == "alive"
    assert meta["view"] == "front"
    assert meta["camera"]["azimuth"] == 0.0 and meta["camera"]["elevation"] == 0.0
    assert payload["png"] == _PNG_B64


def test_screenshot_free_camera_accepted(tmp_path, monkeypatch):
    """A free camera (azimuth/elevation) resolves without a named view:
    the report carries the angles and no view key (DESIGN 7.2)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    req, status, payload = _shoot(
        server, {"azimuth": 135.0, "elevation": 15.0}, monkeypatch
    )
    assert status == 200
    meta = payload["meta"]
    assert "view" not in meta
    assert meta["camera"]["azimuth"] == 135.0
    assert meta["camera"]["elevation"] == 15.0


def test_screenshot_camera_conflict_and_bad_camera(tmp_path):
    """Camera validation fails fast with the camera.py codes — before the
    no_viewer gate, like bad_view always has."""
    server = _server(tmp_path)
    status, payload = _post_screenshot(server, {"view": "front", "azimuth": 30.0})
    assert status == 400 and payload["error"]["code"] == "camera_conflict"
    status, payload = _post_screenshot(server, {"elevation": 91.0})
    assert status == 400 and payload["error"]["code"] == "bad_camera"
    status, payload = _post_screenshot(server, {"target": [1.0, 2.0]})
    assert status == 400 and payload["error"]["code"] == "bad_camera"


def test_screenshot_eval_failure_is_loud(tmp_path, monkeypatch):
    """A failing file-state evaluation is the response — never stale
    pixels (DESIGN 6): structured error, no request broadcast,
    no dangling pending shot."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    server.asset_path.write_text("{broken", encoding="utf-8")
    sent = _capture_broadcasts(server, monkeypatch)
    server.clients[object()] = ClientState()
    status, payload = _post_screenshot(server, {})
    assert status == 500
    assert payload["error"]["code"]
    assert not server.shots.pending
    assert [m for m in sent if m.get("type") == "screenshot_request"] == []


def test_screenshot_client_error_reported(tmp_path, monkeypatch):
    """A client that cannot render (GLB fetch/parse failure) reports the
    reason instead of timing out; the server relays it as
    screenshot_failed (DESIGN 2 P2: actionable errors)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    _, status, payload = _shoot(
        server, {}, monkeypatch, reply_extra={"error": "GLB fetch failed", "png": None}
    )
    assert status == 502
    assert payload["error"]["code"] == "screenshot_failed"
    assert "GLB fetch failed" in payload["error"]["message"]


def test_screenshot_stale_result_ignored_current_client_wins(tmp_path, monkeypatch):
    """A result without the current stamp comes from a pre-upgrade tab
    rendering in its own reading of the request — ignored, not
    resolved, so a current client's later reply still wins the request
    (DESIGN 7.2): one stale tab must not starve the screenshot channel.
    The stamp is the client's own statement: an earlier client, which
    answered with whatever stamp the request carried, finds none to
    answer with."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    server.clients[object()] = ClientState()

    async def go():
        task = asyncio.ensure_future(server.shots.handle(_Request({})))
        while not server.shots.pending and not task.done():
            await asyncio.sleep(0)
        req = next(m for m in sent if m["type"] == "screenshot_request")
        assert "protocol" not in req
        stale = {
            "type": "screenshot_result",
            "request_id": req["request_id"],
            "png": _PNG_B64,  # no stamp: a client that echoed the request's
        }
        for old in (stale, {**stale, "protocol": 1}):
            server.shots.deliver(old)
            assert server.shots.pending  # still waiting, not resolved
        good = {**stale, "protocol": screenshot_mod._SCREENSHOT_PROTOCOL}
        server.shots.deliver(good)
        resp = await task
        return resp.status, json.loads(resp.body)

    status, payload = asyncio.run(go())
    assert status == 200
    assert payload["png"] == _PNG_B64
    assert not server.shots.stale  # cleaned up on success


def test_screenshot_only_stale_replies_reports_stale_client(tmp_path, monkeypatch):
    """If nobody current answers within the timeout after a stale reply,
    the failure names the real problem — an old client tab — instead of
    'viewer did not respond' (DESIGN 6)."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr("moraine3d.app.screenshot.SCREENSHOT_TIMEOUT_S", 0.05)
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    server.clients[object()] = ClientState()

    async def go():
        task = asyncio.ensure_future(server.shots.handle(_Request({})))
        while not server.shots.pending and not task.done():
            await asyncio.sleep(0)
        req = next(m for m in sent if m["type"] == "screenshot_request")
        server.shots.deliver(
            {"type": "screenshot_result", "request_id": req["request_id"], "png": _PNG_B64}
        )
        resp = await task
        return resp.status, json.loads(resp.body)

    status, payload = asyncio.run(go())
    assert status == 502
    assert payload["error"]["code"] == "stale_client"
    assert "reload" in payload["error"]["message"]
    assert not server.shots.stale and not server.shots.pending  # no leak


def test_screenshot_non_dict_body_is_not_a_crash(tmp_path):
    """A valid-JSON non-object body (null, a string) must answer through
    the terse-JSON error contract, never aiohttp's HTML 500 (DESIGN 2 P2)."""
    server = _server(tmp_path)
    for body in (None, "iso", [512, 512]):
        status, payload = _post_screenshot(server, body)
        assert status == 503  # falls through to the no_viewer gate
        assert payload["error"]["code"] == "no_viewer"


def test_screenshot_meta_reports_watch_dead(tmp_path, monkeypatch):
    """With the watch dead the shot itself is still fresh (it re-evaluates
    the file), but the report must say the viewer display may be stale."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    server = _server(tmp_path)
    asyncio.run(server.liveness.mark_watch_dead(RuntimeError("gone")))
    _, status, payload = _shoot(server, {}, monkeypatch)
    assert status == 200
    assert payload["meta"]["watch"] == "dead"


def test_screenshot_addresses_the_callers_project(tmp_path, monkeypatch):
    """A screenshot renders the project the request addresses, not the
    displayed one (DESIGN 7.2): several sessions share one server and
    one tab, each shooting its own asset through it — and the foreign
    evaluation never reframes the watch set or moves the display."""
    server = _ws_server(tmp_path, monkeypatch)
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    watched = set(server.watched)
    req_a, status, shot_a = _shoot(server, {}, monkeypatch)
    assert status == 200 and shot_a["meta"]["project"] == "alpha"
    req_b, status, shot_b = _shoot(server, {"project": "beta"}, monkeypatch)
    assert status == 200
    assert shot_b["meta"]["project"] == "beta"
    assert shot_b["meta"]["asset"] == "beta/beta.star"
    assert req_b["glb_urls"] != req_a["glb_urls"]  # beta's geometry
    assert server.project == "alpha" and server.watched == watched
    status, payload = _post_screenshot(server, {"project": "zeta"})
    assert status == 400 and payload["error"]["code"] == "unknown_project"


def test_screenshot_endpoint_checks_origin(tmp_path):
    """DESIGN 7.2 single-user contract: a browser page reaches
    /api/screenshot only from this server's own origin — http, a
    loopback host, the bound port; a foreign host, another loopback
    port, another scheme, or an opaque Origin is refused with JSON 403,
    and a missing Origin (the CLI's urllib) passes through to the
    handler."""
    server = _server(tmp_path)
    server.port = 8642
    for origin in (
        "http://evil.example", "http://localhost:3000", "http://127.0.0.1:8643",
        "https://localhost:8642", "http://localhost", "null", "http://localhost:x",
    ):
        resp = asyncio.run(server.shots.handle(
            _Request({"view": "iso"}, headers={"Origin": origin})
        ))
        assert resp.status == 403, origin
        assert json.loads(resp.body)["error"]["code"] == "forbidden"
    for headers in (
        {}, {"Origin": "http://127.0.0.1:8642"}, {"Origin": "http://localhost:8642"},
        {"Origin": "http://[::1]:8642"},
    ):
        resp = asyncio.run(server.shots.handle(_Request({"view": "iso"}, headers=headers)))
        assert resp.status == 503, headers  # reached the no_viewer gate
    # A port-less Origin is the scheme's default port: admitted only when
    # that is the bound port.
    server.port = 80
    resp = asyncio.run(server.shots.handle(
        _Request({"view": "iso"}, headers={"Origin": "http://localhost"})
    ))
    assert resp.status == 503
    # Unbound (no port yet) admits no browser page.
    server.port = None
    resp = asyncio.run(server.shots.handle(
        _Request({"view": "iso"}, headers={"Origin": "http://localhost:8642"})
    ))
    assert resp.status == 403


def test_screenshot_non_utf8_body_is_not_a_crash(tmp_path):
    """A body that is not UTF-8 answers through the JSON error contract
    like a non-object body, never aiohttp's HTML 500 (DESIGN 2 P2)."""

    class _BadBody(_Request):
        async def json(self):
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    resp = asyncio.run(_server(tmp_path).shots.handle(_BadBody({})))
    assert resp.status == 503
    assert json.loads(resp.body)["error"]["code"] == "no_viewer"


def test_screenshot_result_with_unhashable_request_id_is_ignored(tmp_path, monkeypatch):
    """A malformed message never takes the WebSocket down: a
    screenshot_result whose request_id is not a string is dropped like
    any other malformed field, not raised out of the message loop
    (DESIGN 7.2)."""
    server = _pin_server(tmp_path, monkeypatch)
    server.shots.deliver(
        {"type": "screenshot_result", "request_id": ["x"]}
    )  # must not raise
    assert server.shots.pending == {}


def test_a_shot_under_given_knob_values_leaves_the_file_state_alone(tmp_path, monkeypatch):
    """DESIGN 6: `screenshot --param` shoots the asset under the values
    given for its knobs, built as a consumer's offer and evaluated into
    the preview bucket; the report names them, a value the declaration
    refuses is the offer's error, and the next plain shot is the file
    state's again. The log marks such a shot ``partial``."""
    from support.recipes import write_files

    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = (
        'w = mo.param("w", 2.0, min = 1.0, max = 3.0)\n'
        'body = mo.transform(mo.box(id = "bx", size = [w, 1, 1]), id = "up",'
        ' translate = [0, 0.5, 0])\n'
        'mo.output("main", body)\n'
    )
    project = write_files(tmp_path / "proj", {"asset.star": asset})
    server = MoraineServer(project / "asset.star")
    req, status, plain = _shoot(server, {}, monkeypatch)
    assert status == 200 and "params_given" not in plain["meta"]
    assert req["glb_urls"]["main"].startswith("/cache/")

    req_given, status, shot = _shoot(server, {"params": {"w": 1.5}}, monkeypatch)
    assert status == 200 and shot["meta"]["params_given"] == {"w": 1.5}
    assert req_given["glb_urls"]["main"].startswith("/preview/")
    assert req_given["glb_urls"]["main"].rsplit("/", 1)[1] != req["glb_urls"]["main"].rsplit("/", 1)[1]
    assert not (project / "params.json").exists()

    # Outside the declared range the asset is shot all the same, as
    # `validate --param` judges it (DESIGN 6).
    req_out, status, shot = _shoot(server, {"params": {"w": 9}}, monkeypatch)
    assert status == 200 and shot["meta"]["params_given"] == {"w": 9}
    assert req_out["glb_urls"]["main"].startswith("/preview/")
    status, refused = _post_screenshot(server, {"params": [1]})
    assert status == 400 and refused["error"]["code"] == "bad_params"
    again, status, _ = _shoot(server, {}, monkeypatch)
    assert again["glb_urls"] == req["glb_urls"]
    # The log marks the shots that showed no state of the files.
    shots = [e for e in session_mod.read_events(tmp_path / "log")
             if e["event"] == "screenshot" and e["ok"]]
    assert [e.get("partial") for e in shots] == [None, True, True, None]


_BROWSER_NAMES = (
    "google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome",
)
_BROWSER_PATHS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)


def _browser() -> str | None:
    """A Chrome or Chromium installed on this machine."""
    for name in _BROWSER_NAMES:
        found = shutil.which(name)
        if found:
            return found
    return next((p for p in _BROWSER_PATHS if Path(p).is_file()), None)


def _post_json(opener, url: str, body: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with opener.open(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _png_values(png: bytes) -> int:
    """How many distinct byte values a PNG's image data holds: a blank
    frame holds a handful."""
    data, at = b"", 8
    while at < len(png):
        size = int.from_bytes(png[at:at + 4], "big")
        if png[at + 4:at + 8] == b"IDAT":
            data += png[at + 8:at + 8 + size]
        at += size + 12
    return len(set(zlib.decompress(data)))


def headless_shot(tmp_path, project: Path, body: dict) -> bytes:
    """The PNG a headless browser tab shoots of a served ``project``
    for the screenshot request ``body``. Skips where the machine has no
    browser, and fails there on a CI runner."""
    browser = _browser()
    if browser is None:
        if os.environ.get("CI"):
            pytest.fail("no Chrome or Chromium on a CI runner")
        pytest.skip("no Chrome or Chromium on this machine")
    opener = local_opener()
    flags = [
        "--headless=new", "--enable-unsafe-swiftshader",
        f"--user-data-dir={tmp_path / 'profile'}",
    ]
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        flags.append("--no-sandbox")
    with served(project, tmp_path / "serve.log") as url:
        tab = subprocess.Popen(
            [browser, *flags, url],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **_OWN_GROUP,
        )
        try:
            deadline = time.monotonic() + 90
            while True:
                status, answer = _post_json(opener, url + "api/screenshot", body)
                waiting = status != 200 and answer["error"]["code"] == "no_viewer"
                if not waiting or time.monotonic() > deadline:
                    break
                time.sleep(0.5)
        finally:
            _stop(tab)
    assert status == 200, answer
    return base64.b64decode(answer["png"])


def test_a_headless_browser_tab_shoots(tmp_path):
    """DESIGN 7.1: a headless browser tab is a client like any other,
    and it is how a host with no display shoots."""
    project = tmp_path / "box"
    project.mkdir()
    shutil.copy(SRC_ROOT / "docs" / "examples" / "box" / "box.star", project)
    png = headless_shot(tmp_path, project, {"view": "iso", "size": [320, 240]})
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = (int.from_bytes(png[at:at + 4], "big") for at in (16, 20))
    assert (width, height) == (320, 240)
    assert _png_values(png) > 16


def test_a_shot_holds_an_asset_larger_than_the_fixed_clip_planes(tmp_path):
    """DESIGN 7.2: auto-fit frames the asset, and the client's clip
    planes hold what the camera was framed on. Two 100 m blocks 800 m
    apart put the camera past a kilometer from them: the shot holds the
    lit blocks, not an empty frame of a handful of values. They reach
    below the ground, so the plate is hidden and adds none."""
    from support.recipes import write_files

    text = '''near = mo.transform(mo.box(id = "a", size = [100, 100, 100]), id = "ta", translate = [400, 0, 0])
far = mo.transform(mo.box(id = "b", size = [100, 100, 100]), id = "tb", translate = [-400, 0, 0])
mo.output("near", near)
mo.output("far", far)
'''
    project = write_files(tmp_path / "wide", {"wide.star": text})
    png = headless_shot(tmp_path, project, {"view": "front", "size": [320, 240]})
    assert _png_values(png) > 16


def test_a_close_shot_keeps_what_is_near_in_an_asset_that_reaches_far(tmp_path):
    """DESIGN 7.2: the far plane follows the asset and the near plane
    stays where it is, so a part far away takes nothing from a close
    look. A 1 cm block shot from 2 cm, with another 3 km off, fills the
    frame."""
    from support.recipes import write_files

    text = '''here = mo.box(id = "a", size = [0.01, 0.01, 0.01])
there = mo.transform(mo.box(id = "b", size = [0.01, 0.01, 0.01]), id = "tb", translate = [3000, 0, 0])
mo.output("here", here)
mo.output("there", there)
'''
    project = write_files(tmp_path / "reach", {"reach.star": text})
    close = {"view": "iso", "target": [0.0, 0.0, 0.0], "distance": 0.02, "size": [320, 240]}
    assert _png_values(headless_shot(tmp_path, project, close)) > 16


def test_the_client_states_the_stamp_the_server_reads():
    """DESIGN 7.2: a result carries the client's own stamp, never one
    read off the request, so the viewer's constant is the server's."""
    source = (SRC_ROOT / "app" / "viewer" / "app.js").read_text(encoding="utf-8")
    stated = f"const SCREENSHOT_PROTOCOL = {screenshot_mod._SCREENSHOT_PROTOCOL};"
    assert stated in source and "msg.protocol" not in source
