"""Liveness of what the server stands on (DESIGN 7.2): the file watch
and the listener. Each is one armed instance, re-armed with backoff
when it dies, and its death is said on every channel still reachable
instead of the server going on quietly without it.
"""

from __future__ import annotations

import asyncio
import signal
import socket
import sys
import time
from pathlib import Path

from aiohttp import web
from watchfiles import awatch

from ..errors import MoraineError
from . import session
from . import wire

# Re-arm schedule shared by the file watches and the listener (DESIGN
# 7.2): first retry after this delay, doubling per failed attempt up to
# the cap. An attempt that survives the birth window is announced armed
# (the OS watcher is created and the listener bound and probed on the
# first iteration, so most failures are immediate), but the backoff
# resets only after an attempt has held for the stable period — one
# that dies later (resources exhausted while registering a new
# directory, the root breaking under it, the accept loop dying under a
# new tab) is the same outage, and its retries keep doubling instead of
# flapping every few seconds.
_REARM_S = 1.0
_REARM_CAP_S = 60.0
_BIRTH_S = 2.0
_STABLE_S = 60.0
# Listener liveness (DESIGN 7.2 ``listen_dead``): the platform's accept
# loop closes the listening socket on an accept error while every
# accepted socket keeps streaming, so nothing the server reports through
# those sockets can notice. Two checks an interval apart: the listening
# socket itself (closed under the site is the platform's exact
# signature) and a loopback connect made off the event loop, so a long
# evaluation on the loop cannot run its budget out — the kernel
# completes the handshake for a listening socket regardless.
_LISTEN_PROBE_S = 5.0
_LISTEN_PROBE_TIMEOUT_S = 2.0


def claim_port(port: int) -> socket.socket:
    """The loopback port, bound and not yet listening (DESIGN 6): taken
    before the first evaluation, so a held port is refused with nothing
    evaluated and nothing reported. Until the site listens on it a
    connection is refused, as on a port nobody holds."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if sys.platform != "win32":
            # The loop's own default for a listener it binds: a port in
            # TIME_WAIT from the previous server is not a held port.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        sock.setblocking(False)
    except BaseException:
        sock.close()
        raise
    return sock


def site_listening(site: web.BaseSite) -> bool:
    """Whether the site's listening socket is still open — the platform
    closes it under the site when its accept loop dies (DESIGN 7.2
    ``listen_dead``), the one failure this catches without a handshake.
    Reads the site's server directly: aiohttp exposes no accessor."""
    server = getattr(site, "_server", None)
    socks = server.sockets if server is not None else ()
    return bool(socks) and all(s.fileno() != -1 for s in socks)


async def listen_probe(port: int) -> bool:
    # A loopback handshake and nothing else, made in a worker thread:
    # the budget is wall time there, so an evaluation blocking the
    # event loop delays the verdict but cannot turn a completed
    # handshake into a timeout. The request handler sees a
    # connection that closes before a byte.
    def connect() -> bool:
        try:
            with socket.create_connection(
                ("127.0.0.1", port), timeout=_LISTEN_PROBE_TIMEOUT_S
            ):
                return True
        except OSError:
            return False

    return await asyncio.to_thread(connect)


async def run_watch(root: Path, on_change, on_dead, *, tag: str) -> bool:
    # One armed watch: a per-event failure is logged and retried by
    # the next event; awatch itself dying is reported through
    # on_dead, never hidden, and returns True so the re-arm loop
    # (``watch_forever``) retries. Exception, not BaseException:
    # KeyboardInterrupt / GeneratorExit must propagate (awaiting
    # inside their delivery would raise).
    try:
        async for changes in awatch(root):
            try:
                await on_change(changes)
            except Exception as e:
                wire.log(tag, error=f"{type(e).__name__}: {e}")
    except asyncio.CancelledError:
        return False
    except Exception as e:
        await on_dead(e)
        return True
    return False


async def watch_forever(root: Path, on_change, on_dead, on_alive, *, tag: str) -> None:
    # A file watch under the shared re-arm discipline: never retried
    # while the root itself is missing.
    await rearm_forever(
        lambda: run_watch(root, on_change, on_dead, tag=tag),
        on_alive, ready=root.is_dir,
    )


async def rearm_forever(attempt, on_alive, *, ready=lambda: True) -> None:
    # The re-arm discipline shared by the asset watch, the log watch,
    # and the listener (DESIGN 7.2): ``attempt`` arms one instance
    # and returns True when it died (retry) or False when canceled;
    # a death is retried with doubling backoff up to the cap, only
    # once ``ready`` says the retry can succeed; an attempt that dies
    # at birth is the same outage (its on_dead is called again — each
    # callback is idempotent per outage), one that outlives the birth
    # window is announced through on_alive; the backoff resets only
    # once an attempt has held for the stable period, so an instance
    # that keeps dying late never flaps.
    delay = _REARM_S
    dead = False
    while True:
        task = asyncio.ensure_future(attempt())
        started = time.monotonic()
        try:
            if dead:
                done, _ = await asyncio.wait({task}, timeout=_BIRTH_S)
                if not done:
                    dead = False
                    await on_alive()
            died = await task
        except asyncio.CancelledError:
            # Shutdown while an attempt runs: the inner instance must
            # not outlive this task.
            task.cancel()
            raise
        if not died:
            return
        dead = True
        if time.monotonic() - started >= _STABLE_S:
            delay = _REARM_S
        while True:
            await asyncio.sleep(delay)
            delay = min(delay * 2, _REARM_CAP_S)
            if ready():
                break


class Liveness:
    """Whether the asset watch and the listener of ``server`` (a
    ``MoraineServer``) stand, and the run loop that keeps the listener
    armed."""

    def __init__(self, server) -> None:
        self.server = server
        # Set when the watch task dies (awatch itself failing: root
        # deleted, OS watch resources exhausted): hot reload is off and
        # the viewer display may be stale — every evidence channel must
        # say so instead of serving stale pixels silently (DESIGN 7.2
        # ``watch_dead``). Sticky until the watch re-arms.
        self.watch_dead: dict | None = None
        # Set when the loopback probe finds the port closed while this
        # process still runs (DESIGN 7.2 ``listen_dead``): the accept
        # loop died and every connected tab still streams. Sticky per
        # outage until the listener re-arms; the re-arm count is the
        # one trace a healed half-death leaves in a report.
        self.listen_dead: dict | None = None
        self.listen_rearmed = 0
        # The site this server bound and holds (``run_listen``); None
        # between a death and the next successful bind. Ownership is the
        # identity check: a probe passing against a port this server did
        # not bind is a foreign listener, never a re-arm.
        self.site: web.BaseSite | None = None

    async def mark_watch_dead(self, exc: BaseException) -> None:
        # Watch death detection (DESIGN 7.2 ``watch_dead``): the one failure mode
        # the watch cannot retry through is awatch itself dying — without
        # this, the server keeps serving with hot reload silently off and
        # every screenshot of the stale display looks legitimate. The
        # death is logged every time; the sticky flag and its broadcast
        # are set once per outage (a re-arm attempt that dies at birth
        # must not flap the viewer).
        server = self.server
        error = MoraineError(
            "watch_dead",
            f"file watch died ({type(exc).__name__}: {exc}); hot reload "
            f"is off until the watch re-arms (retried with backoff) - "
            f"the display may be stale meanwhile",
        ).to_dict()
        wire.log("watch_error", error=error)
        if self.watch_dead is not None:
            return
        self.watch_dead = error
        session.record(
            "watch_dead", root=str(server.watch_root), port=server.port,
            error=error["message"],
        )
        await server._broadcast({"type": "watch_dead", "error": error})

    async def mark_watch_alive(self) -> None:
        # The re-arm succeeded (DESIGN 7.2 ``watch_alive``): clear the
        # sticky flag, say so, and catch up — edits that landed while the
        # watch was dead produced no event, so the display is re-derived
        # from the file once, the same way a watch event would.
        server = self.server
        self.watch_dead = None
        wire.log("watch_rearmed", root=str(server.watch_root))
        session.record("watch_alive", root=str(server.watch_root), port=server.port)
        await server._broadcast({"type": "watch_alive"})
        await server._reload_and_broadcast(drop_overrides=True, trigger="watch")

    async def mark_listen_dead(self, why: str) -> None:
        # Listener death (DESIGN 7.2 ``listen_dead``): logged every time
        # a check or a re-bind fails; the sticky flag, its session
        # record, and the broadcast to the tabs that are still connected
        # — the only parties reachable — once per outage.
        server = self.server
        error = MoraineError(
            "listen_dead",
            f"the server stopped accepting connections ({why}); connected "
            f"tabs keep streaming, but new tabs and commands cannot reach "
            f"port {server.port} until the listener re-arms (retried with "
            f"backoff)",
        ).to_dict()
        wire.log("listen_error", error=error)
        if self.listen_dead is not None:
            return
        self.listen_dead = error
        session.record(
            "listen_dead", root=str(server.watch_root), port=server.port,
            error=error["message"],
        )
        await server._broadcast({"type": "listen_dead", "error": error})

    async def mark_listen_alive(self) -> None:
        server = self.server
        self.listen_dead = None
        self.listen_rearmed += 1
        wire.log("listen_rearmed", port=server.port, count=self.listen_rearmed)
        session.record("listen_alive", root=str(server.watch_root), port=server.port)
        await server._broadcast({"type": "listen_alive"})

    async def run_listen(self, runner: web.BaseRunner, port: int) -> bool:
        # One armed listener (DESIGN 7.2 ``listen_dead``), the attempt
        # ``rearm_forever`` retries: bind if this server holds no site,
        # then check on an interval — the socket under the site and the
        # loopback probe — until a check fails. Returns True on death
        # (retry), False when canceled. Only a site this server bound
        # counts: a bind refused (a foreign listener took the port) is a
        # death, whatever a probe would say.
        site = self.site
        if site is None:
            site = web.TCPSite(runner, "127.0.0.1", port)
            try:
                await site.start()
            except OSError as e:
                await self.mark_listen_dead(f"re-bind failed: {type(e).__name__}: {e}")
                return True
            self.site = site
        try:
            while True:
                if not (site_listening(site) and await listen_probe(port)):
                    await self.mark_listen_dead(
                        "the listening socket is closed or refuses the "
                        "loopback handshake"
                    )
                    break
                await asyncio.sleep(_LISTEN_PROBE_S)
        except asyncio.CancelledError:
            return False
        self.site = None
        try:
            await site.stop()  # releases the (already dead) listening socket
        except RuntimeError as e:
            wire.log("listen_error", error=f"stop: {e}")
        return True

    async def serve(self, app: web.Application, port: int, on_bound=None) -> None:
        # The run loop: an explicit runner and site rather than
        # ``web.run_app``, so the listener can be re-armed in place —
        # run_app owns its site and offers no way back to it. Startup,
        # shutdown, and cleanup hooks fire exactly as under run_app; the
        # port is claimed before on_startup evaluates anything and the
        # site listens on it right after on_startup returns; the
        # termination signal the framework's loop handled cancels this
        # task instead (Windows has no loop signal handlers — the
        # console's Ctrl+C reaches asyncio.run directly), so a `kill`
        # still runs the shutdown hooks.
        sock = claim_port(port)
        try:
            loop = asyncio.get_running_loop()
            task = asyncio.current_task()
            try:
                loop.add_signal_handler(signal.SIGTERM, task.cancel)
            except (NotImplementedError, RuntimeError):
                pass
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            try:
                self.site = web.SockSite(runner, sock)
                await self.site.start()
                if on_bound is not None:
                    on_bound()
                await rearm_forever(
                    lambda: self.run_listen(runner, port), self.mark_listen_alive,
                )
            finally:
                await runner.cleanup()
        finally:
            sock.close()
