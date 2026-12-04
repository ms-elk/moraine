"""The session timeline on the server (DESIGN 7.2): its payload, its
replay, and the watch on the session log.
"""

import asyncio
import json

from moraine3d.app import session as session_mod
from moraine3d.app import timeline as timeline_mod
from support.servers import _capture_broadcasts, _server, _StubWS


# Round semantics are pinned in test_session.py; these pin the transport:
# congruence with the CLI report, replay, dedupe, and the stale flag.


def test_timeline_payload_is_the_cli_reports_session(tmp_path, monkeypatch):
    """The timeline's session object is the CLI report's, field for
    field, so the panel and ``moraine sessions`` read the same numbers
    (DESIGN 7.2 ``timeline``) — and the payload carries names, never
    paths (DESIGN 6)."""
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    root = str(server.watch_root)
    session_mod.record(
        "serve_start", root=root, port=8642,
        project=server.project, asset_hash="a" * 24,
    )
    session_mod.record(
        "reload", root=root, project=server.project, trigger="watch",
        ok=True, ms=5, asset_hash="b" * 24, changed_lines=3,
    )
    session_mod.record(
        "command", cmd="validate", ok=True, ms=20, out_bytes=100,
        root=root, project=server.project, asset_hash="b" * 24,
        summary={"outputs": 1, "failed_outputs": 0, "failed_checks": [],
                 "asserts_failed": 0, "budgets_failed": 0, "warnings": 0},
    )
    asyncio.run(server.timeline.refresh())
    assert [m["type"] for m in sent] == ["timeline"]
    payload = server.timeline.payload
    report = session_mod.summarize(
        session_mod.read_events(session_mod.log_dir()), server.watch_root,
        last=1,
    )
    assert payload["session"] == report["sessions"][-1]
    assert payload["root"] == report["root"]
    assert payload["session"]["rounds"] == 1
    # Names, never paths: the JSON-escaped absolute root must not occur.
    assert json.dumps(root)[1:-1] not in json.dumps(payload)


def test_timeline_absent_when_logging_off(tmp_path, monkeypatch):
    """Absence means logging is off: with the log disabled no timeline
    message is ever sent, so the panel never appears (DESIGN 7.2
    ``timeline``, the workspace-absence rule)."""
    monkeypatch.setenv(session_mod.LOG_DIR_ENV, "")
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    asyncio.run(server.timeline.refresh())
    assert server.timeline.payload is None
    assert sent == []


def test_timeline_rebroadcast_deduped(tmp_path, monkeypatch):
    """Day files are machine-shared: a log write under an unrelated root
    wakes the watch with an identical derivation for this root, which is
    not re-broadcast (DESIGN 7.2 ``timeline``)."""
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    session_mod.record("serve_start", root=str(server.watch_root), port=8642)
    asyncio.run(server.timeline.refresh())
    session_mod.record(
        "command", cmd="stats", ok=True, ms=1, out_bytes=10,
        root=str(tmp_path) + "-elsewhere",
    )
    asyncio.run(server.timeline.refresh())
    assert len([m for m in sent if m["type"] == "timeline"]) == 1


def test_timeline_replayed_in_snapshot(tmp_path):
    """The timeline is replayed on connect when available — after the
    state pair — so a tab opened mid-session reads the same economy a
    live tab does; None replays nothing (DESIGN 7.2 ``timeline``)."""
    server = _server(tmp_path)
    server.asset_payload = {"type": "asset_updated"}
    server.param_payload = {"type": "param_schema"}
    server.timeline.payload = {"type": "timeline", "root": "r", "session": {}}
    ws = _StubWS()
    asyncio.run(server._send_snapshot(ws))
    assert [m["type"] for m in ws.messages()] == [
        "asset_updated", "param_schema", "timeline",
    ]
    server.timeline.payload = None
    ws2 = _StubWS()
    asyncio.run(server._send_snapshot(ws2))
    assert "timeline" not in [m["type"] for m in ws2.messages()]


def test_timeline_watch_death_marks_stale(tmp_path, monkeypatch):
    """Log-watch death is detection and report only: the payload gains
    ``stale: true``, is broadcast, and replays sticky on connect — a
    frozen panel must say it is frozen rather than show a silently
    stale economy (DESIGN 7.2 ``timeline``)."""
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    server.timeline.payload = {"type": "timeline", "root": "r", "session": {}}
    asyncio.run(server.timeline.mark_stale("boom"))
    assert sent[-1]["type"] == "timeline" and sent[-1]["stale"] is True
    ws = _StubWS()
    asyncio.run(server._send_snapshot(ws))
    replayed = [m for m in ws.messages() if m["type"] == "timeline"]
    assert replayed and replayed[0]["stale"] is True


def test_stale_mark_without_payload_sends_nothing(tmp_path, monkeypatch):
    """With no payload there is no panel to freeze, and a session-less
    stale message would break the message's own shape (DESIGN 7.2
    ``timeline``: nothing is sent)."""
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    asyncio.run(server.timeline.mark_stale("boom"))
    assert server.timeline.payload is None
    assert sent == []


def test_timeline_marks_stale_when_the_session_vanishes(tmp_path, monkeypatch):
    """A derivation that vanishes under an existing payload freezes the
    panel and says so (DESIGN 7.2 ``timeline`` ``stale``): the old
    economy must not stay up as if live."""
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    session_mod.record("serve_start", root=str(server.watch_root), port=8642)
    asyncio.run(server.timeline.refresh())
    assert server.timeline.payload is not None
    for f in session_mod.log_dir().glob("*.jsonl"):
        f.unlink()
    asyncio.run(server.timeline.refresh())
    assert server.timeline.payload["stale"] is True
    assert sent[-1]["stale"] is True


def test_watch_log_returns_when_logging_is_off(tmp_path, monkeypatch):
    """Logging off means no timeline and no watch (DESIGN 7.2
    ``timeline``: absence means logging is off)."""
    monkeypatch.setenv(session_mod.LOG_DIR_ENV, "")
    server = _server(tmp_path)
    asyncio.run(server.timeline.watch(None))
    assert server.timeline.payload is None


def test_watch_log_waits_for_a_late_log_directory(tmp_path, monkeypatch):
    """A log directory missing at serve start may still appear when a
    later writer succeeds — the watch waits for it instead of leaving
    the panel dead for the server's lifetime (DESIGN 7.2
    ``timeline``)."""
    server = _server(tmp_path)
    monkeypatch.setattr(timeline_mod, "_LOG_DIR_RETRY_S", 0.01)
    sent = _capture_broadcasts(server, monkeypatch)

    async def go():
        task = asyncio.ensure_future(server.timeline.watch(None))
        await asyncio.sleep(0.05)
        assert server.timeline.payload is None
        session_mod.record("serve_start", root=str(server.watch_root), port=1)
        for _ in range(200):
            if server.timeline.payload is not None:
                break
            await asyncio.sleep(0.02)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(go())
    assert server.timeline.payload is not None
    assert sent and sent[-1]["type"] == "timeline"


def test_timeline_stale_clears_when_the_log_watch_rearms(tmp_path, monkeypatch):
    """The log watch re-arms under the same discipline as the asset
    watch (DESIGN 7.2 `timeline`): the frozen flag comes off the payload
    and is broadcast, and a refresh follows."""
    server = _server(tmp_path)
    sent = _capture_broadcasts(server, monkeypatch)
    refreshed: list[int] = []

    async def refresh():
        refreshed.append(1)

    monkeypatch.setattr(server.timeline, "refresh", refresh)
    server.timeline.payload = {"type": "timeline", "root": "r", "gap_minutes": 30,
                               "session": {}}
    asyncio.run(server.timeline.mark_stale("gone"))
    assert sent[-1]["stale"] is True
    asyncio.run(server.timeline.mark_fresh())
    assert "stale" not in sent[-1] and "stale" not in server.timeline.payload
    assert refreshed == [1]
