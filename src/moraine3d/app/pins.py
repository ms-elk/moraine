"""The server's deixis pins (DESIGN 7.2): pointing gestures into the
displayed asset, placed by a click in the viewer or by the agent's
``pins`` channel, and resolved against file state.
"""

from __future__ import annotations

import asyncio
import json

from aiohttp import web

from ..core import asset as asset_mod
from ..core import predicates
from ..core.placement import Tree, path_text
from ..core.sites import where
from ..engine.evaluator import Evaluation
from ..errors import MoraineError
from ..ops import common as ops_common
from . import session
from . import wire

# Deixis pin cap (DESIGN 7.2): pins are a gesture stream, not storage —
# the oldest is evicted FIFO rather than erroring at the cap.
_PINS_MAX = 16


def pointed_placement(parents, output: str, placement) -> tuple:
    """The placement of ``output`` a pin points into (DESIGN 7.2), as
    ``(path, matrix)``: the path text the record carries and the matrix
    that moves the unplaced output there. ``(None, None)`` for an
    output no parent holds, whose record carries no path. ``placement``
    is the path the pointer gave, required where parents hold the
    output more than once: a frame is never guessed."""
    if placement is not None and not isinstance(placement, str):
        raise MoraineError(
            "pin_invalid",
            "pin 'placement' must be a placement's path, a string such as "
            "'wheel_fl/tire'",
        )
    found = {
        path_text(p.path): p for p in Tree(parents, [output]).placements
    }
    if placement is None:
        if len(found) > 1:
            raise MoraineError(
                "missing_placement",
                f"output '{output}' is placed {len(found)} times; add the "
                f"placement, one of {sorted(found)} - a frame is never guessed",
            )
        (placement,) = found
    elif placement not in found:
        raise MoraineError(
            "bad_placement",
            f"output '{output}' has no placement '{placement}'; its "
            f"placements: {sorted(found)}",
        )
    pointed = found[placement]
    if len(pointed.path) == 1:
        return None, None
    return placement, pointed.matrix()


class PinBoard:
    """The pins of the displayed asset and the two transports that
    place and remove them. ``server`` is the ``MoraineServer`` whose
    file state a pin resolves against."""

    def __init__(self, server) -> None:
        self.server = server
        # Pin ids stay unique across re-roots (the store itself is
        # per-asset state, emptied by ``rebind``): an id seen once never
        # names a different pin later in the session.
        self._seq = 0
        self.pins: list[dict] = []

    def rebind(self) -> None:
        """Start the store of a newly bound asset. Per-asset state — a
        re-root drops the pins with the asset they pointed into —
        surviving file reloads (each pin records the revision it was
        resolved against, so staleness is derivable) and dying with the
        server."""
        self.pins = []

    def payload(self) -> dict:
        # Full state, idempotent: receivers replace, never merge.
        return {
            "type": "pins", "project": self.server.project,
            "asset_hash": self.server.asset_hash, "pins": self.pins,
        }

    async def add(
        self,
        output,
        *,
        face=None,
        instance=None,
        placement=None,
        predicate=None,
        position=None,
        source: str,
    ) -> dict:
        """Resolve one pin against file state (the screenshot rule: a
        preview overlay active in the pointing tab must never skew the
        record) and store it. Raises MoraineError; the caller owns
        reporting, the session-log event, and the ``pins`` broadcast.
        Resolution reads the records the last reload's evaluation
        already holds, so no build and no sweep stands between a click
        and its pin; a server that has not evaluated the displayed
        asset yet (a re-root whose reload has not landed) rebuilds, and
        a record evicted from under the held evaluation falls back to
        the same fresh pass. It runs in a worker thread (a cold-cache
        evaluation on the loop would stall every WebSocket for its
        duration); the store mutation stays on the loop. A reload
        landing across the await leaves the pin honestly stamped with
        the revision it resolved against — the same staleness the pins
        panel already surfaces."""
        server = self.server
        if not isinstance(output, str):
            raise MoraineError("pin_invalid", "pin needs a string 'output'")
        if position is not None and not (
            isinstance(position, list) and len(position) == 3
            and all(ops_common.is_num(v) for v in position)
        ):
            raise MoraineError(
                "pin_invalid", "pin 'position' must be [x, y, z] finite numbers"
            )

        def _resolve_in(opened, ev) -> tuple[asset_mod.Asset, dict, str]:
            sc = opened.asset
            # unknown_output lists the roster
            rec = ev.records(only=output)[output]
            subject = f"output '{output}'"
            path, matrix = pointed_placement(sc.parents, output, placement)
            if predicate is not None:
                predicates.validate_predicate(predicate, where="pin")
                resolved = predicates.resolve_predicate_pin(
                    rec.value(), predicate, instance, subject=subject,
                    placement=matrix,
                )
            else:
                resolved = predicates.resolve_pin(
                    rec.value(), face, instance, subject=subject,
                    position=position, placement=matrix,
                )
            if path is not None:
                resolved = {"placement": path, **resolved}
            # Framed over the full watched set — the same file-set
            # framing as the reload stamp — so the pin's hash is
            # comparable to the server revision: hashing only the pinned
            # output's chain would read "stale" the moment any other
            # output pulls in an asset_ref. ``missing_ok``: the watched
            # set legitimately holds a dangling reference target (kept
            # so re-creating it hot-reloads), and a pin on a healthy
            # output must resolve in that state, as the reload stamp
            # does.
            stamp = opened.revision_hash(
                ev.asset_files, root=server.watch_root,
                also={server.asset_path} | server.watched, missing_ok=True,
            )
            return sc, resolved, stamp

        def _resolve() -> tuple[asset_mod.Asset, dict, str]:
            held = server._file_eval
            if held is not None and held[0] == server.asset_path:
                try:
                    return _resolve_in(held[1], held[2])
                except MoraineError as e:
                    if e.code != "cache_missing":
                        raise
                    # A held record's bytes are gone: evaluate afresh.
            opened = server._open(server.asset_path)
            return _resolve_in(opened, Evaluation(opened.asset, **opened.inputs))

        async with server._offloop_eval_gate:
            sc, resolved, stamp = await asyncio.to_thread(_resolve)
        self._seq += 1
        pin = {
            "id": self._seq,
            "output": output,
            "node_id": sc.outputs[output],
            **where(sc.nodes[sc.outputs[output]]),
            **resolved,
            "source": source,
            **({"predicate": predicate} if predicate is not None else {}),
            "asset_hash": stamp,
            "t": session._now_iso(),
        }
        self.pins.append(pin)
        if len(self.pins) > _PINS_MAX:
            del self.pins[0]
        return pin

    def remove(self, pid) -> MoraineError | None:
        """Store-level unpin, transport-neutral like ``add``: both the
        WebSocket and HTTP surfaces mutate through here so the filter
        and the ``unknown_pin`` answer cannot drift apart. Returns the
        error (None on success); the caller owns delivery and the
        ``pins`` broadcast."""
        kept = [p for p in self.pins if p["id"] != pid]
        if len(kept) == len(self.pins):
            return MoraineError(
                "unknown_pin",
                f"no pin with id {pid!r}; current ids: "
                f"{[p['id'] for p in self.pins]}",
            )
        self.pins[:] = kept
        return None

    def clear(self) -> int:
        """Store-level clear, shared by both transports; returns the
        count cleared. The caller owns the ``pins`` broadcast."""
        cleared = len(self.pins)
        self.pins.clear()
        return cleared

    async def select(self, ws: web.WebSocketResponse, data: dict) -> None:
        # The deixis seam (DESIGN 7.2). Malformed or unresolvable selects
        # answer the pointing client only and never take the socket down.
        server = self.server
        action = data.get("action")
        if action in ("pin", "replace"):
            output = data.get("output")
            try:
                pin = await self.add(
                    output,
                    face=data.get("face"), instance=data.get("instance"),
                    placement=data.get("placement"),
                    position=data.get("position"), source="viewer",
                )
            except Exception as exc:
                err = wire.as_error(exc, "pin resolution")
                await server._report_asset_error(err.to_dict(), "select_error", to=ws)
                await server._maybe_evict()
                return
            if action == "replace" and len(self.pins) > 1:
                # One click = one atomic mutation: the new pin becomes
                # the sole selection. Cleared only after a successful
                # resolution (a failed replace must not wipe the store),
                # one broadcast — no client-composed unpin burst to race
                # concurrent pin writers.
                self.pins[:] = [pin]
            await server._broadcast(self.payload())
            # Resolution evaluates file state and may have written cache
            # entries on a cold start — same post-growth rule as reloads.
            await server._maybe_evict()
        elif action == "unpin":
            err = self.remove(data.get("id"))
            if err is not None:
                await server._report_asset_error(err.to_dict(), "select_error", to=ws)
                return
            await server._broadcast(self.payload())
        elif action == "clear":
            self.clear()
            await server._broadcast(self.payload())
        else:
            err = MoraineError(
                "select_invalid",
                "select needs 'action': one of pin | replace | unpin | clear",
            )
            await server._report_asset_error(err.to_dict(), "select_error", to=ws)

    async def api(self, req: web.Request) -> web.Response:
        # The agent's pin surface (DESIGN 6): same origin gate as the
        # screenshot endpoint, no viewer tab required — pins are server
        # memory. GET reads, POST places (predicate or face form),
        # DELETE removes one (?id=N) or all.
        server = self.server
        if not wire.origin_allowed(req, server.port):
            return wire.refusal(
                MoraineError("forbidden", "cross-origin pins request refused"), 403
            )
        refused = server._refuse_other_root(req)
        if refused is not None:
            return refused
        # Addressed to the caller's project (DESIGN 7.2): pins are
        # pointing gestures in the displayed asset, so another project's
        # pins are none and a pin into one cannot be placed - refused,
        # never silently resolved against the displayed asset.
        if req.method == "POST":
            try:
                peek = await req.json()
            except (json.JSONDecodeError, UnicodeDecodeError):
                peek = {}
            raw = peek.get("project") if isinstance(peek, dict) else None
        else:
            raw = req.query.get("project")
        try:
            if isinstance(raw, str):
                await server._refresh_roster()
            _asset, project = server._resolve_project(raw)
        except MoraineError as e:
            return wire.refusal(e, 400)
        if project != server.project:
            if req.method == "GET":
                return web.json_response(
                    {"project": project, "displayed": server.project, "pins": []}
                )
            err = MoraineError(
                "not_displayed",
                f"the viewer displays '{server.project}', not '{project}'; a pin "
                f"points into what the human sees - say it in words, or ask "
                f"the human to switch",
            )
            return wire.refusal(err, 409)
        if req.method == "GET":
            # The agent's read stays terse (P5): the display-only
            # matched-face list (highlight resolution, DESIGN 7.2) rides
            # the pins broadcast to viewers, never the textual record.
            return web.json_response({
                "project": server.project,
                "asset_hash": server.asset_hash,
                "pins": [
                    {k: v for k, v in p.items() if k != "faces"}
                    for p in self.pins
                ],
            })
        if req.method == "DELETE":
            return await self._delete(req)
        return await self._post(req)

    async def _post(self, req: web.Request) -> web.Response:
        server = self.server
        try:
            body = await req.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = {}
        if not isinstance(body, dict):
            body = {}
        output = body.get("output")
        try:
            if ("predicate" in body) == ("face" in body):
                raise MoraineError(
                    "pin_invalid",
                    "pin body needs 'output' and exactly one of 'predicate' "
                    "(a face predicate) or 'face' (a face index)",
                )
            pin = await self.add(
                output,
                face=body.get("face"), instance=body.get("instance"),
                placement=body.get("placement"),
                predicate=body.get("predicate"), source="api",
            )
        except Exception as exc:
            await server._maybe_evict()
            return wire.refusal(
                wire.as_error(exc, "pin resolution"),
                400 if isinstance(exc, MoraineError) else 500,
            )
        await server._broadcast(self.payload())
        await server._maybe_evict()
        return web.json_response({
            "pin": {k: v for k, v in pin.items() if k != "faces"},
            "pins": len(self.pins),
        })

    async def _delete(self, req: web.Request) -> web.Response:
        server = self.server
        raw = req.query.get("id")
        if raw is None:
            cleared = self.clear()
            await server._broadcast(self.payload())
            return web.json_response({"cleared": cleared})
        try:
            pid = int(raw)
        except ValueError:
            return wire.refusal(
                MoraineError("pin_invalid", "id must be an integer pin id"), 400
            )
        err = self.remove(pid)
        if err is not None:
            return wire.refusal(err, 400)
        await server._broadcast(self.payload())
        return web.json_response({"cleared": 1})
