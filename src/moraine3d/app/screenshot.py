"""The server's screenshot channel (DESIGN 7.2, 11).

A dedicated render session: a screenshot renders the file's *current*
state — a fresh override-free evaluation — never the tab's loaded
generation or the preview overlay, and the response names what it
rendered (project, asset content hash, camera) so a stale or foreign
shot is detectable from the report alone.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import dataclasses
import json
import time
import uuid
from pathlib import Path

from aiohttp import web

from .. import dist_version
from ..core import asset as asset_mod
from ..errors import MoraineError
from ..ops import common as ops_common
from ..recipe import target as target_mod
from . import camera as camera_mod
from . import session
from . import wire

# The wait covers the client fetching fresh file-state GLBs before it
# renders (the evaluation finishes before the request is broadcast, so
# /cache/ serving proceeds concurrently with this await).
SCREENSHOT_TIMEOUT_S = 30.0

# The version a screenshot_result must state, which the client holds as
# its own constant: a tab still running a pre-upgrade client would
# answer in its own reading of the request, and stating lets the server
# refuse that instead of returning a wrong shot with clean-looking
# provenance. The request carries no stamp, since a client that echoed
# one would pass as current whatever it drew. 2: the request carries
# the hierarchy that places the GLBs, which an earlier client would
# draw unplaced.
_SCREENSHOT_PROTOCOL = 2

_SCREENSHOT_MAX_DIM = 4096


@dataclasses.dataclass(frozen=True)
class _Order:
    """One screenshot request, admitted: what to shoot and from where."""

    size: list
    cam_args: dict
    asset_path: Path
    project: str | None
    params: dict | None


class Screenshots:
    """The render requests in flight and the endpoint that makes them.
    ``server`` is the ``MoraineServer`` whose file state is shot."""

    def __init__(self, server) -> None:
        self.server = server
        self.pending: dict[str, asyncio.Future] = {}
        # Request ids that received a reply without the current stamp (a
        # pre-upgrade tab): remembered so the timeout path can name the
        # real problem instead of "viewer did not respond".
        self.stale: set[str] = set()

    def deliver(self, data: dict) -> None:
        rid = data.get("request_id", "")
        if not isinstance(rid, str):
            # Client-supplied value used as a dict key: an unhashable
            # request_id would raise out of the message loop and take the
            # WebSocket down, which a malformed message must never do.
            return
        fut = self.pending.get(rid)
        if fut is None or fut.done():
            return
        if data.get("protocol") != _SCREENSHOT_PROTOCOL:
            # A tab loaded before an upgrade answers the new request in
            # its own reading — exactly the wrong shot this channel
            # exists to rule out. Ignore it (do not resolve) so a current
            # client can still win within the timeout; the waiter reports
            # stale_client only if nobody current answers.
            self.stale.add(rid)
            wire.log("stale_screenshot_result", request_id=rid)
            return
        self.pending.pop(rid)
        # The whole message: the waiter reads png and the error arm.
        fut.set_result(data)

    async def handle(self, req: web.Request) -> web.Response:
        # Session-log wrapper (DESIGN 6): one ``screenshot`` event per
        # render request, success or failure — the record lands in the
        # ``finally`` so even an unexpected escape leaves a trace. The
        # provenance holder is per-request: requests overlap across the
        # viewer-render await, and shared state here once let a failing
        # request record a concurrent render's provenance.
        t0 = time.perf_counter()
        shot: dict = {}
        resp: web.Response | None = None
        try:
            resp = await self._shoot(req, shot)
            return resp
        finally:
            if resp is None:
                ok, code = False, "internal"
            else:
                ok = resp.status == 200
                code = None
                if not ok:
                    try:
                        code = json.loads(resp.text or "")["error"]["code"]
                    except (ValueError, KeyError, TypeError, AttributeError):
                        code = f"http_{resp.status}"
            session.record(
                "screenshot", root=str(self.server.watch_root),
                project=shot.pop("project", self.server.project),
                ok=ok, code=code,
                ms=round((time.perf_counter() - t0) * 1000, 1), **shot,
            )

    async def _shoot(self, req: web.Request, shot: dict) -> web.Response:
        server = self.server
        order = await self._admit(req, shot)
        if isinstance(order, web.Response):
            return order
        try:
            async with server._offloop_eval_gate:
                results, parents, asset_hash = await asyncio.to_thread(
                    self._file_state, order
                )
        except Exception as e:
            # Never serve stale pixels on failure: the error is the
            # response (same wrapping rationale as _reload_and_broadcast).
            await server._maybe_evict()
            return wire.refusal(wire.as_error(e, "screenshot evaluation"), 500)
        await server._maybe_evict()
        stats = {name: r["stats"] for name, r in results.items()}
        cam = camera_mod.resolve(
            **order.cam_args, bounds=camera_mod.asset_bounds(stats, parents),
        )
        png_b64 = await self._render(wire.drawn(results, parents), cam, order.size)
        if isinstance(png_b64, web.Response):
            return png_b64
        meta = self._meta(order, cam, asset_hash)
        view = order.cam_args["view"]
        shot.update(
            asset_hash=asset_hash, size=order.size, bytes=len(png_b64) * 3 // 4,
            **({"view": view} if view is not None else {}),
            **({"partial": True} if order.params else {}),
        )
        return web.json_response({"meta": meta, "png": png_b64})

    async def _admit(self, req: web.Request, shot: dict) -> _Order | web.Response:
        """The request as an order, or the refusal that answers it.
        Everything a request can get wrong is refused here, before the
        evaluation."""
        server = self.server
        if not wire.origin_allowed(req, server.port):
            # A foreign page could otherwise drive evaluations and large
            # renders through a no-preflight cross-origin POST.
            return wire.refusal(
                MoraineError("forbidden", "cross-origin screenshot request refused"), 403
            )
        refused = server._refuse_other_root(req)
        if refused is not None:
            return refused
        try:
            body = await req.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = {}
        if not isinstance(body, dict):
            # Valid JSON that is not an object (null, a string, a list)
            # must not crash into aiohttp's HTML 500 — the terse-JSON
            # error contract holds on every path.
            body = {}
        size = body.get("size", [512, 512])
        # Shape via the shared pair judgment (ops.common.num_pair);
        # bounds stay here with their actionable message.
        if not (
            isinstance(size, list)
            and ops_common.num_pair(size, integral=True)
            and all(16 <= v <= _SCREENSHOT_MAX_DIM for v in size)
        ):
            return wire.refusal(MoraineError(
                "bad_size", f"size must be [w, h] integers in 16..{_SCREENSHOT_MAX_DIM}"
            ), 400)
        cam_args = {
            k: body.get(k)
            for k in ("view", "azimuth", "elevation", "distance", "target")
        }
        if all(cam_args[k] is None for k in ("view", "azimuth", "elevation")):
            cam_args["view"] = "iso"
        try:
            # Validation pass with placeholder bounds: camera errors must
            # fail fast (before no_viewer and the evaluation), and the
            # real bounds exist only after evaluating. Pure math, rerun
            # with real bounds once they exist.
            camera_mod.resolve(**cam_args, bounds=([0.0] * 3, [0.0] * 3))
        except MoraineError as e:
            return wire.refusal(e, 400)
        try:
            # The addressed project (DESIGN 7.2): the caller's, not the
            # displayed one - several sessions share one viewer and each
            # shoots its own asset through it.
            if isinstance(body.get("project"), str):
                await server._refresh_roster()
            asset_path, project = server._resolve_project(body.get("project"))
        except MoraineError as e:
            return wire.refusal(e, 400)
        shot["project"] = project
        # Values the caller gives for the project's knobs (DESIGN 6): the
        # shot is then of the asset under them, built as a consumer's
        # offer and evaluated into the preview bucket, and says so.
        params = body.get("params")
        if params is not None and not isinstance(params, dict):
            return wire.refusal(MoraineError(
                "bad_params", "params must be an object of knob id to value"
            ), 400)
        if params and asset_mod.is_ir_file(asset_path):
            err = MoraineError(
                "param_needs_recipe",
                f"params are offered to a recipe's knobs, and '{asset_path.name}' "
                f"is an IR, rendered as it is",
            )
            return wire.refusal(err, 400)
        if not server.clients:
            return wire.refusal(MoraineError(
                "no_viewer",
                f"no viewer connected; open http://{req.host}/ in a browser, then "
                f"retry (with no display, a headless one: 'moraine docs screenshot')",
            ), 503)
        return _Order(size, cam_args, asset_path, project, params)

    def _file_state(self, order: _Order) -> tuple[dict, dict | None, str]:
        # File-state pass, the parents that place its outputs, and its
        # revision stamp, off the loop: a cold-cache evaluation here
        # would otherwise stall every WebSocket send and the watch
        # broadcast for its duration.
        server = self.server
        asset_path, params = order.asset_path, order.params
        if params:
            given = target_mod.open_target(
                asset_path, offered=dict(params), write=False, ranged_offers=False,
            )
            results, ev, opened = server._evaluate_results(
                dict(params), opened=given, asset_path=asset_path,
            )
        else:
            results, ev, opened = server._evaluate_results(asset_path=asset_path)
        return results, opened.asset.parents, opened.revision_hash(
            ev.asset_files, root=server.watch_root, also={asset_path},
        )

    async def _render(self, drawn: dict, cam: dict, size: list) -> str | web.Response:
        """The viewer's render of ``drawn`` (``wire.drawn``: the GLBs
        and what places them) from ``cam``, as base64 PNG, or the
        refusal where no current tab delivers one."""
        request_id = uuid.uuid4().hex
        fut: asyncio.Future = asyncio.get_event_loop().create_future()
        self.pending[request_id] = fut
        await self.server._broadcast(
            {
                "type": "screenshot_request",
                "request_id": request_id,
                **drawn,
                "camera": {k: cam[k] for k in ("position", "target", "up", "fov")},
                "size": size,
            }
        )
        try:
            data = await asyncio.wait_for(fut, timeout=SCREENSHOT_TIMEOUT_S)
        except asyncio.TimeoutError:
            self.pending.pop(request_id, None)
            if request_id in self.stale:
                self.stale.discard(request_id)
                return wire.refusal(MoraineError(
                    "stale_client",
                    "a connected viewer tab is running an old client - reload "
                    "every open viewer tab, then retry",
                ), 502)
            return wire.refusal(
                MoraineError("screenshot_timeout", "viewer did not respond"), 504
            )
        self.stale.discard(request_id)
        if data.get("error"):
            return wire.refusal(MoraineError(
                "screenshot_failed", f"viewer could not render: {data['error']}"
            ), 502)
        png_b64 = data.get("png", "")
        if not isinstance(png_b64, str):
            return wire.refusal(
                MoraineError("bad_screenshot", "viewer sent invalid png data"), 502
            )
        try:
            raw = base64.b64decode(png_b64, validate=True)
        except (binascii.Error, ValueError):
            return wire.refusal(
                MoraineError("bad_screenshot", "viewer sent invalid png data"), 502
            )
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            return wire.refusal(
                MoraineError("bad_screenshot", "viewer sent invalid png data"), 502
            )
        return png_b64

    def _meta(self, order: _Order, cam: dict, asset_hash: str) -> dict:
        """What the shot is of, for the report that carries it."""
        server = self.server
        try:
            # Workspace-relative like the content hash's framing: reports
            # get quoted into committed journals, and an absolute path
            # would leak the local machine layout there.
            asset_rel = order.asset_path.resolve().relative_to(server.watch_root).as_posix()
        except ValueError:  # pragma: no cover - watched assets live under root
            asset_rel = order.asset_path.name
        meta = {
            "project": order.project,
            "asset": asset_rel,
            "asset_hash": asset_hash,
            "moraine_version": dist_version(),
            "watch": "dead" if server.liveness.watch_dead else "alive",
            "camera": {
                k: cam[k] for k in ("azimuth", "elevation", "distance", "target")
            },
            "size": order.size,
        }
        if server.liveness.listen_rearmed:
            meta["listen_rearmed"] = server.liveness.listen_rearmed
        if order.params:
            meta["params_given"] = order.params
        if order.cam_args["view"] is not None:
            meta["view"] = order.cam_args["view"]
        return meta
