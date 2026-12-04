"""The entry points' side of the channel to a running ``serve`` (DESIGN
6, 7.2): one request with the shared error mapping, the status probe a
report carries, and the pin and screenshot requests.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ..errors import MoraineError
from .channel import ROOT_HEADER

# The channel speaks to 127.0.0.1 only, never through a proxy: urllib's
# default opener honors HTTP_PROXY and would route loopback through it,
# where a proxy that drops the request reads as no_server and one that
# answers could speak for the server.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def check_port(port: int) -> None:
    if not 1 <= port <= 65535:
        raise MoraineError(
            "bad_port", f"--port must be in 1..65535, got {port}"
        )


def server_request(
    port: int, path: str, *, method: str,
    body: dict | None = None, timeout_code: str, timeout: float = 60.0,
    root: Path | None = None,
) -> bytes:
    """One request against the running server, the shared error mapping
    of the CLI's server channels (pins, screenshot, status): server
    errors unwrap into their own codes, a timeout reports
    ``timeout_code``, a listener that does not speak HTTP reports
    ``stale_server``, and no server maps to ``no_server``. The caller
    decodes the 200 body — each channel's ``stale_server`` answer names
    its own contract. ``root`` names the root the caller speaks for, so
    a server of another root refuses the request (``wrong_workspace``)
    instead of answering it from its own projects."""
    check_port(port)
    no_server = (
        f"no moraine server on port {port}; run 'moraine serve', or pass "
        "--port if serve listens on another port"
    )
    if not reachable(port):
        raise MoraineError("no_server", no_server)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            **({"Content-Type": "application/json"} if body is not None else {}),
            # Percent-encoded: a header carries latin-1 only.
            **({ROOT_HEADER: urllib.parse.quote(str(root))} if root is not None else {}),
        },
        method=method,
    )
    timeout_msg = (
        f"no response within {timeout:g} s; the server may still be evaluating a "
        f"heavy asset - check the 'moraine serve' terminal on port "
        f"{port} and retry"
    )
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        payload = e.read().decode("utf-8", "replace")
        try:
            err = json.loads(payload)["error"]
            raise MoraineError(err["code"], err["message"], **err.get("detail", {}))
        except (json.JSONDecodeError, KeyError, TypeError):
            raise MoraineError("http_error", f"server returned {e.code}")
    except TimeoutError:
        # The header wait times out as a bare TimeoutError (urllib wraps
        # only the request phase in URLError), and the server can hold a
        # response through a whole evaluation — plus, on the screenshot
        # channel, the viewer wait.
        raise MoraineError(timeout_code, timeout_msg)
    except urllib.error.URLError as e:
        if isinstance(getattr(e, "reason", None), TimeoutError):
            raise MoraineError(timeout_code, timeout_msg)
        raise MoraineError("no_server", no_server)
    except http.client.HTTPException as e:
        # The response phase is not wrapped by urllib: a listener that
        # is not an HTTP server (BadStatusLine), or one whose body ends
        # early (IncompleteRead), surfaces raw.
        raise MoraineError(
            "stale_server",
            f"the listener on port {port} did not answer as a moraine server "
            f"({type(e).__name__}); check the port, or restart 'moraine serve'",
        )


# Loopback connect budget for the pre-check every server channel runs
# before its request: a listening server completes the handshake in the
# kernel, at once, even mid-evaluation, so a connect that takes longer
# means no server. Without the check, a port nobody listens on is not
# refused on every host — the Windows firewall drops the SYN, and the
# connect runs to the channel's full timeout: 2 s added to every
# `validate`/`stats` with no serve running, 30 s to a screenshot, and
# "no_server" misreported as a timeout.
_CONNECT_TIMEOUT_S = 0.5


def reachable(port: int) -> bool:
    """Whether something accepts TCP connections on the loopback port
    within ``_CONNECT_TIMEOUT_S``; the channel's request then decides
    whether it is a moraine server."""
    try:
        socket.create_connection(("127.0.0.1", port), timeout=_CONNECT_TIMEOUT_S).close()
        return True
    except OSError:
        return False


# A status probe is a loopback GET the server answers from memory; with
# the connect pre-check, no server returns at once. The budget bounds
# the wait when the server is busy in an evaluation (it answers nothing
# meanwhile), and the probe runs on a thread alongside the command's
# own work, so the wait overlaps the evaluation instead of following it.
_STATUS_TIMEOUT_S = 2.0


def status(port: int) -> dict | None:
    """What a ``moraine serve`` on the port answers to the status
    contract, its ``root`` resolved; None for no server, a foreign
    listener, or a stale build."""
    try:
        raw = server_request(
            port, "/api/status", method="GET",
            timeout_code="status_timeout", timeout=_STATUS_TIMEOUT_S,
        )
        answer = json.loads(raw.decode("utf-8"))
        if not isinstance(answer, dict) or "watch" not in answer:
            return None
        return {**answer, "root": Path(answer["root"]).resolve()}
    except (MoraineError, OSError, ValueError, KeyError, TypeError):
        return None


def serve_status(port: int, root: Path) -> dict | None:
    """The running server's watch liveness for the target's root (DESIGN
    6): ``{"port", "project", "watch"}`` when a ``moraine serve`` on the
    port answers the status contract for the same root, and ``{"port",
    "other_root"}`` when it answers for another, so a server that is
    not this root's is never taken for it. No server, a foreign
    listener, or a stale build read as "nothing known", never as an
    error: the report is about the asset, and this key is the one fact
    only the server holds (the human's display goes stale when the
    file watch dies while every agent-side check keeps passing)."""
    found = status(port)
    if found is None:
        return None
    if found["root"] != root.resolve():
        return {"port": port, "other_root": str(found["root"])}
    out = {"port": port, "project": found.get("project"), "watch": found["watch"]}
    if found.get("listen_rearmed"):
        # A listener that died and re-armed in this server's life
        # (DESIGN 7.2): the one trace a healed half-death leaves.
        out["listen_rearmed"] = found["listen_rearmed"]
    return out


class ServeProbe:
    """The status probe started before the command's own work and read
    when the report is assembled: a daemon thread carries
    ``serve_status`` so its wait overlaps the evaluation; ``result``
    joins with whatever is left of the probe's budget (measured from
    the start) and reads "nothing known" when the probe has not
    answered by then — never a stall after the report is ready."""

    def __init__(self, port: int, root: Path):
        self._result: dict | None = None
        self._deadline = time.monotonic() + _STATUS_TIMEOUT_S
        self._thread = threading.Thread(
            target=self._run, args=(port, root), daemon=True, name="moraine-status",
        )
        self._thread.start()

    def _run(self, port: int, root: Path) -> None:
        self._result = serve_status(port, root)

    def result(self) -> dict | None:
        self._thread.join(max(0.0, self._deadline - time.monotonic()))
        return None if self._thread.is_alive() else self._result


def pins_request(
    port: int, method: str, addressed: tuple[str | None, Path | None],
    query: str = "", body: dict | None = None,
) -> dict:
    """One request against the running server's pin surface (DESIGN 6),
    addressed to ``project`` (None: the displayed one), over the shared
    server-channel error mapping; a 200 that is not the pins contract
    reports `stale_server`."""
    project, root = addressed
    if project is not None:
        if body is not None:
            body = {**body, "project": project}
        else:
            sep = "&" if query else "?"
            query = f"{query}{sep}project={urllib.parse.quote(project)}"
    raw = server_request(
        port, f"/api/pins{query}", method=method, body=body,
        timeout_code="pins_timeout", root=root,
    )
    try:
        out = json.loads(raw.decode("utf-8"))
        if not isinstance(out, dict):
            raise ValueError("not an object")
    except ValueError:
        raise MoraineError(
            "stale_server",
            f"the server on port {port} did not answer the pins contract; "
            f"it likely predates this CLI - restart 'moraine serve'",
        )
    return out


def open_browser(url: str) -> bool:
    from .server import open_browser as launch

    return launch(url)


# On `no_viewer`: how long to wait for a tab that may already be on its
# way before opening one (a sibling session's recovery, or the human),
# how long to keep retrying once this command opened one, and the poll
# interval for both.
_VIEWER_JOIN_WAIT_S = 2.0
_VIEWER_OPEN_WAIT_S = 20.0
_VIEWER_OPEN_POLL_S = 1.0


def screenshot_request(port: int, body: dict, root: Path | None = None) -> bytes:
    """The shot request, with the one recovery the error text asks for
    done by the CLI itself (DESIGN 6): on `no_viewer`, open the viewer
    in the human's browser and retry while the tab connects — the tab
    was the agent's render surface and its absence blocks the visual
    tier, so the agent takes the step it would otherwise have to ask
    the human for. It waits for a tab to appear before opening one:
    sessions share the viewer, so two shots racing on an empty server
    must not each add a tab. No browser (headless host, launcher
    failure): the original error stands, actionable as before."""
    def request() -> bytes:
        return server_request(
            port, "/api/screenshot", method="POST", body=body,
            timeout_code="screenshot_timeout", root=root,
        )

    def until(deadline: float) -> bytes:
        """Retry while the answer stays `no_viewer`; the last one is
        raised once the budget is spent."""
        while True:
            try:
                return request()
            except MoraineError as e:
                if e.code != "no_viewer" or time.monotonic() >= deadline:
                    raise
            time.sleep(_VIEWER_OPEN_POLL_S)

    try:
        return until(time.monotonic() + _VIEWER_JOIN_WAIT_S)
    except MoraineError as e:
        if e.code != "no_viewer":
            raise
        first = e
    if not open_browser(f"http://127.0.0.1:{port}/"):
        raise first
    return until(time.monotonic() + _VIEWER_OPEN_WAIT_S)
