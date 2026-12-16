"""What every module of the server says the same way (DESIGN 7.2): the
event line on stdout, the origin gate of its channels, and the error a
channel answers with.
"""

from __future__ import annotations

import json
import urllib.parse

from aiohttp import web

from ..core import glb as glb_mod
from ..core.placement import Tree
from ..errors import MoraineError

# The server is a local single-user contract (DESIGN 7.2): it binds to
# 127.0.0.1, and a browser page is admitted at the WebSocket door and
# the API endpoints only from this server's own origin — scheme http, a
# loopback host, and the bound port; a page on another loopback port is
# another program's page and is refused like any foreign host.
# Non-browser clients (CLI, tools) send no Origin.
_ALLOWED_ORIGIN_HOSTS = ("127.0.0.1", "localhost", "::1")


def drawn(results: dict, parents: dict | None) -> dict:
    """What a display client draws of an evaluation's ``results``
    (DESIGN 7.2): ``glb_urls``, each mesh output's GLB in its unplaced
    form, and, where the asset declares ``parents``, the ``hierarchy``
    that places them, in the numbers the export writes (DESIGN 9.1). A
    record in the ephemeral bucket serves from ``/preview/``."""
    urls = {
        name: f"/{'preview' if r.get('bucket') else 'cache'}/{r['glb_file']}"
        for name, r in results.items()
        if "glb_file" in r
    }
    if not parents:
        return {"glb_urls": urls}
    return {
        "glb_urls": urls,
        "hierarchy": glb_mod.hierarchy(Tree(parents, urls).nodes()),
    }


def log(event: str, **fields) -> None:
    print(json.dumps({"event": event, **fields}, separators=(",", ":")), flush=True)


def host_allowed(req: web.Request, port: int | None) -> bool:
    """The ``Host`` gate on every route: the header must name this
    server itself — a loopback host at the bound port — or the request
    reached a loopback socket under another name, which is how a DNS
    rebinding page reads a local API through its own hostname. Checked
    beside the Origin gate because a plain GET carries no Origin."""
    host = req.headers.get("Host")
    if host is None or port is None:
        return False
    try:
        parts = urllib.parse.urlsplit(f"//{host}")
        host_port = parts.port
    except ValueError:
        return False
    if parts.hostname not in _ALLOWED_ORIGIN_HOSTS:
        return False
    return (80 if host_port is None else host_port) == port


def origin_allowed(req: web.Request, port: int | None) -> bool:
    """A missing Origin is allowed (the CLI's urllib sends none); a
    present one must be this server's own origin: ``http``, a loopback
    host, and ``port`` (an Origin without a port means the scheme's
    default, 80). ``port`` None — the server not yet bound — admits no
    browser page."""
    origin = req.headers.get("Origin")
    if origin is None:
        return True
    try:
        parts = urllib.parse.urlsplit(origin)
        origin_port = parts.port
    except ValueError:
        return False
    if parts.scheme != "http" or parts.hostname not in _ALLOWED_ORIGIN_HOSTS:
        return False
    return port is not None and (80 if origin_port is None else origin_port) == port


def as_error(exc: Exception, what: str = "", then: str = "") -> MoraineError:
    """``exc`` as the error a channel reports (DESIGN 8.2): itself where
    it is one of ours, else ``internal`` naming the cause, so a failure
    of another kind is still an answer and never a dead task. ``what``
    names what failed and ``then`` what the caller did about it."""
    if isinstance(exc, MoraineError):
        return exc
    cause = f"{type(exc).__name__}: {exc}"
    if not what:
        return MoraineError("internal", cause)
    return MoraineError("internal", f"{what} failed unexpectedly ({cause}){then}")


def refusal(err: MoraineError, status: int) -> web.Response:
    """The JSON body every refused request carries, on every path."""
    return web.json_response({"error": err.to_dict()}, status=status)
