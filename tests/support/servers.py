"""Servers stood up without a socket, the assets they serve, and a
real one in its own process."""

import asyncio
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from moraine3d.app.server import MoraineServer
from moraine3d.core import workspace as workspace_mod
from support import projects


_ASSET = """{
"build_version": "fixture",
"nodes": [
{"id": "bx", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}}
],
"outputs": {"main": "bx"}
}
"""


class _Request:
    def __init__(self, body: dict, host: str = "127.0.0.1:8642", headers: dict | None = None,
                 method: str = "POST", query: dict | None = None):
        self._body = body
        self.host = host
        self.headers = headers or {}
        self.method = method
        self.query = query or {}

    async def json(self):
        return self._body


def _post_screenshot(server: MoraineServer, body: dict) -> tuple[int, dict]:
    resp = asyncio.run(server.shots.handle(_Request(body)))
    return resp.status, json.loads(resp.body)


def _server(tmp_path) -> MoraineServer:
    return MoraineServer(projects.write_project(tmp_path, _ASSET, name="asset"))


def _ws_server(tmp_path, monkeypatch) -> MoraineServer:
    """Two-project workspace server (distinct box sizes so payloads are
    tellable apart). These tests evaluate for real, so the cache dir is
    isolated — conftest only pins the size cap."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    ws = tmp_path / "ws"
    (ws / ".moraine").mkdir(parents=True)
    for name, sx in (("alpha", "1.0"), ("beta", "2.0")):
        projects.write_project(
            ws / name, _ASSET.replace("[1.0, 1.0, 1.0]", f"[{sx}, 1.0, 1.0]"),
            name=name,
        )
    disc = workspace_mod.discover(ws)
    initial = disc.resolve_asset(disc.projects[0])
    return MoraineServer(initial, workspace=disc, project=disc.projects[0])


_PARAM_ASSET = """{
"build_version": "fixture",
"nodes": [
{"id": "bx", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}}
],
"params": [
{"id": "width", "value": [1.0, 1.0, 1.0], "node": "bx", "param": "size", "min": 0.1, "max": 5.0}
],
"outputs": {"main": "bx"}
}
"""


def _capture_broadcasts(server, monkeypatch) -> list[dict]:
    sent: list[dict] = []

    async def record(msg):
        sent.append(msg)

    monkeypatch.setattr(server, "_broadcast", record)
    return sent


class _StubWS:
    """A registrable fake client socket for per-client send assertions."""

    def __init__(self):
        self.sent: list[str] = []

    async def send_str(self, text):
        self.sent.append(text)

    def messages(self) -> list[dict]:
        return [json.loads(t) for t in self.sent]


def _knob_server(tmp_path, monkeypatch) -> MoraineServer:
    """A recipe with two knobs, one of them feeding two nodes."""
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "parts.star").write_text(
        'def post(id, h):\n'
        '    return mo.box(id = id, size = [0.2, h, 0.2])\n',
        encoding="utf-8", newline="\n",
    )
    (tmp_path / "asset.star").write_text(
        'load("lib/parts.star", "post")\n'
        'h = mo.param("height", 2.0, min = 1.0, max = 3.0)\n'
        'r = mo.param("rough", 0.5, min = 0.0, max = 1.0)\n'
        'body = mo.transform(post("post", h), id = "body", translate = [0, h / 2, 0])\n'
        'mo.output("main", mo.material(body, id = "mt", name = "paint", roughness = r))\n',
        encoding="utf-8", newline="\n",
    )
    (tmp_path / "asset.requirements.star").write_text(
        'mo.budget(materials = 2)\n', encoding="utf-8", newline="\n",
    )
    server = MoraineServer(tmp_path / "asset.star")
    asyncio.run(server._reload_and_broadcast(trigger="startup"))
    return server


class _FileReq:
    def __init__(self, name: str):
        self.match_info = {"filename": name}


_TAG_ASSET = """{
"build_version": "fixture",
"nodes": [
{"id": "bx", "op": "box", "params": {"size": [1.0, 2.0, 3.0]}},
{"id": "tg", "op": "tag", "inputs": ["bx"],
 "params": {"name": "top", "select": {"normal_y": {"gt": 0.9}}}}
],
"outputs": {"main": "tg"}
}
"""


def _pin_server(tmp_path, monkeypatch, asset_text=_TAG_ASSET) -> MoraineServer:
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    asset = tmp_path / "asset.mora"
    asset.write_text(asset_text, encoding="utf-8")
    return MoraineServer(asset)


_REF_PARAM_ASSET = """{
"build_version": "fixture",
"nodes": [
{"id": "bx", "op": "box", "params": {"size": [1.0, 1.0, 1.0]}},
{"id": "rf", "op": "asset_ref", "params": {"asset": "subassets/part.mora", "output": "main"}}
],
"params": [
{"id": "width", "value": [1.0, 1.0, 1.0], "node": "bx", "param": "size", "min": -1.0, "max": 5.0}
],
"outputs": {"local": "bx", "ref": "rf"}
}
"""


def _ref_param_server(tmp_path, monkeypatch) -> MoraineServer:
    monkeypatch.setenv("MORAINE_CACHE_DIR", str(tmp_path / "cache"))
    proj = tmp_path / "proj"
    (proj / "subassets").mkdir(parents=True)
    (proj / "subassets" / "part.mora").write_text(_ASSET, encoding="utf-8")
    (proj / "proj.mora").write_text(_REF_PARAM_ASSET, encoding="utf-8")
    return MoraineServer(proj / "proj.mora")


# A process started with these is the leader of its own group, so
# ``_stop`` can end what it started with it.
_OWN_GROUP = {} if os.name == "nt" else {"start_new_session": True}


def _stop(proc) -> None:
    """End a process and what it started: a browser's children hold its
    profile directory open."""
    if proc.poll() is None:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()


def local_opener():
    """An opener for a server on loopback: a proxy in the environment
    is not asked."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


@contextlib.contextmanager
def served(target: Path, log: Path):
    """``moraine serve`` on ``target`` in its own process, with the
    watcher and the socket a test of the handlers leaves out. Yields
    its URL once it answers, and ends the process on the way out."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}/"
    with open(log, "wb") as out:
        serve = subprocess.Popen(
            [sys.executable, "-m", "moraine3d", "serve", str(target),
             "--no-open", "--port", str(port)],
            stdout=out, stderr=subprocess.STDOUT, **_OWN_GROUP,
        )
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                local_opener().open(url, timeout=2).close()
                break
            except OSError:
                if serve.poll() is not None or time.monotonic() > deadline:
                    pytest.fail(log.read_text(encoding="utf-8", errors="replace"))
                time.sleep(0.2)
        yield url
    finally:
        _stop(serve)
