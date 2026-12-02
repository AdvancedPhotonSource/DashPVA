"""Tests for the viewer remote-control socket and the MCP client that talks to it."""

import os
import threading

import pytest
from PyQt5.QtCore import QCoreApplication, QObject

pytest.importorskip("mcp")

import dashpva.settings as app_settings  # noqa: E402
from dashpva.mcp.server import _running_viewers, _send  # noqa: E402
from dashpva.viewer.core.remote_control import (  # noqa: E402
    RemoteControlServer,
    attach_remote_control,
)


@pytest.fixture(scope="module")
def qapp():
    return QCoreApplication.instance() or QCoreApplication([])


@pytest.fixture()
def rc_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(app_settings, "REMOTE_CONTROL_DIR", tmp_path / "rc")
    return tmp_path / "rc"


def test_handle_runs_command_with_args(qapp, rc_dir):
    server = RemoteControlServer("Test", {"add": lambda a, b: a + b})

    assert server.handle(b'{"cmd": "add", "args": {"a": 2, "b": 3}}') == {"ok": True, "result": 5}


def test_handle_reports_unknown_command_and_errors(qapp, rc_dir):
    def boom():
        raise ValueError("bad value")

    server = RemoteControlServer("Test", {"boom": boom})

    assert "unknown command 'nope'" in server.handle(b'{"cmd": "nope"}')["error"]
    assert server.handle(b'{"cmd": "boom"}') == {"ok": False, "error": "ValueError: bad value"}
    assert server.handle(b"not json")["ok"] is False


def test_commands_lists_docstrings(qapp, rc_dir):
    def ping():
        """Reply with pong."""
        return "pong"

    result = RemoteControlServer("Test", {"ping": ping}).handle(b'{"cmd": "commands"}')["result"]

    assert result["ping"] == {"signature": "ping()", "doc": "Reply with pong."}
    assert "commands" in result


def _call_in_thread(qapp, fn):
    out = {}

    def run():
        try:
            out["result"] = fn()
        except Exception as exc:
            out["error"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    while thread.is_alive():
        qapp.processEvents()
        thread.join(0.01)
    return out


def test_mcp_client_round_trip_over_socket(qapp, rc_dir):
    server = RemoteControlServer("Test", {"echo": lambda value: {"got": value}})
    assert server.start()
    try:
        assert _running_viewers(rc_dir) == [{"viewer": "Test", "pid": os.getpid(), "socket": str(server.path)}]
        assert oct(rc_dir.stat().st_mode & 0o777) == "0o700"

        out = _call_in_thread(qapp, lambda: _send("Test", "echo", {"value": [1, 2]}, rc_dir))
        assert out == {"result": {"got": [1, 2]}}

        out = _call_in_thread(qapp, lambda: _send("Test", "missing", None, rc_dir))
        assert "unknown command" in str(out["error"])
    finally:
        server.stop()
    assert not server.path.exists()


def test_running_viewers_removes_dead_and_skips_malformed_sockets(rc_dir):
    rc_dir.mkdir()
    (rc_dir / "WorkbenchWindow-999999999.sock").touch()
    (rc_dir / "garbage.sock").touch()

    assert _running_viewers(rc_dir) == []
    assert sorted(p.name for p in rc_dir.iterdir()) == ["garbage.sock"]


def test_send_without_running_viewer_raises(rc_dir):
    with pytest.raises(RuntimeError, match="no running WorkbenchWindow"):
        _send("WorkbenchWindow", "get_state", None, rc_dir)


def test_attach_remote_control_starts_and_lists_signatures(qapp, rc_dir):
    owner = QObject()

    def set_frame(index: int):
        """Show a frame."""

    server = attach_remote_control(owner, {"set_frame": set_frame})
    try:
        assert server.path.exists()
        listed = server.handle(b'{"cmd": "commands"}')["result"]
        assert listed["set_frame"] == {"signature": "set_frame(index: int)", "doc": "Show a frame."}
    finally:
        server.stop()
