"""The server's session timeline (DESIGN 7.2 ``timeline``): the newest
session's summary under the watch root, derived from the session log
and kept current by a watch over the log directory.
"""

from __future__ import annotations

import asyncio

from . import session
from . import supervise
from . import wire

# Recheck interval while the log directory is missing at serve start
# (the log watch waits for it rather than giving up).
_LOG_DIR_RETRY_S = 30.0


class Timeline:
    """The ``timeline`` payload of ``server`` (a ``MoraineServer``) and
    the watch that refreshes it."""

    def __init__(self, server) -> None:
        self.server = server
        # Rebuilt when the log directory changes and replayed on
        # connect. Root-scoped rather than per-asset state: the session
        # log is framed by the watch root, so the payload survives a
        # re-root. None while logging is off or nothing is readable —
        # absence means no panel.
        self.payload: dict | None = None

    def build(self) -> dict | None:
        # Blocking file I/O — callers run this via asyncio.to_thread.
        # session.latest_report is the reader ``moraine sessions`` uses,
        # so the panel and the CLI read the same numbers (DESIGN 7.2
        # ``timeline``).
        report = session.latest_report(self.server.watch_root)
        if report is None:
            return None
        return {
            "type": "timeline",
            "root": report["root"],
            "gap_minutes": report["gap_minutes"],
            "session": report["sessions"][-1],
        }

    async def refresh(self) -> None:
        payload = await asyncio.to_thread(self.build)
        if payload is None:
            # A derivation that vanishes under an existing payload (the
            # day files holding the session deleted or retired
            # mid-serve) freezes the panel — it must say so rather than
            # keep the old economy up as if live (DESIGN 7.2
            # ``timeline`` ``stale``).
            if self.payload is not None:
                await self.mark_stale("session vanished from the log")
            return
        # Day files are machine-shared: a sibling root's CLI run wakes
        # the log watch with an identical derivation for this root, so
        # an unchanged payload is not re-broadcast. The broadcast may
        # land before or after a concurrent asset_updated — both are
        # self-contained full-state messages, so the order is free.
        if payload == self.payload:
            return
        self.payload = payload
        await self.server._broadcast(payload)

    async def mark_stale(self, reason: str) -> None:
        # Frozen-panel detection (DESIGN 7.2 ``timeline``, the
        # ``watch_dead`` discipline): report only, sticky through the
        # payload itself, which the snapshot replays, until the log
        # watch re-arms. With no payload there is no panel to freeze,
        # and a session-less stale message would break the message's
        # own shape — log and stop.
        wire.log("timeline_watch_error", error=reason)
        if self.payload is None or self.payload.get("stale"):
            return
        self.payload = {**self.payload, "stale": True}
        await self.server._broadcast(self.payload)

    async def mark_fresh(self) -> None:
        # The log watch re-armed (DESIGN 7.2 ``timeline``): the frozen
        # flag comes off the payload, and one refresh catches up the
        # events that landed while the watch was dead.
        wire.log("timeline_watch_rearmed")
        if self.payload is not None and self.payload.get("stale"):
            self.payload = {k: v for k, v in self.payload.items() if k != "stale"}
            await self.server._broadcast(self.payload)
        try:
            await self.refresh()
        except Exception as e:
            wire.log("timeline_watch_error", error=f"{type(e).__name__}: {e}")

    async def watch(self, _app) -> None:
        # The asset watch's sibling over the session log directory
        # (DESIGN 7.2 ``timeline``): the rounds that drive the panel
        # are written by CLI processes, so the server cannot learn of
        # them from its own record() calls — it watches the day files
        # instead, one refresh path for every writer. No suffix filter
        # (the directory holds only day files); awatch's own step
        # batching coalesces bursts.
        d = session.log_dir()
        if d is None:
            return  # logging off — no panel (the absence rule)
        try:
            while not d.is_dir():
                # The startup record() failed (it warns, never raises)
                # before it could create the directory; a later writer
                # may still succeed — recheck instead of leaving the
                # panel dead for the server's lifetime.
                await asyncio.sleep(_LOG_DIR_RETRY_S)
        except asyncio.CancelledError:
            return
        try:
            # Cover events that landed between startup's refresh and
            # the watch starting (or while waiting for the directory).
            await self.refresh()
        except Exception as e:
            wire.log("timeline_watch_error", error=f"{type(e).__name__}: {e}")

        async def on_change(_changes):
            await self.refresh()

        async def on_dead(e):
            await self.mark_stale(f"{type(e).__name__}: {e}")

        await supervise.watch_forever(
            d, on_change, on_dead, self.mark_fresh, tag="timeline_watch_error",
        )
