"""Drive a real offscreen Scan Monitor through its remote command table, with no live PV server."""

import time

import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QSettings
from PyQt5.QtWidgets import QApplication

import dashpva.settings as app_settings
from dashpva.viewer.scan_view import ScanMonitorWindow
from dashpva.viewer.scan_view_remote_commands import scan_view_commands


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path):
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path / "qs"))
    monkeypatch.setattr(app_settings, "REMOTE_CONTROL_DIR", tmp_path)
    monkeypatch.setattr(app_settings, "FILE_PATH_PV", None)
    monkeypatch.setattr(app_settings, "FILE_NAME_PV", None)
    monkeypatch.setattr(app_settings, "reload", lambda *a, **k: None)
    monkeypatch.setattr(app_settings, "OUTPUT_PATH", str(tmp_path / "out"), raising=False)
    win = ScanMonitorWindow(channel="dashpva:test:noserver")
    win.show()
    qapp.processEvents()
    yield win
    win.close()
    win.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _wait(qapp, condition, timeout=10.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        qapp.processEvents()
        time.sleep(0.01)


def test_window_serves_its_command_table(window, qapp):
    _wait(qapp, lambda: getattr(window, "_remote_control", None) is not None)

    assert window._remote_control.path.exists()
    listed = window._remote_control.handle(b'{"cmd": "commands"}')["result"]
    assert {"get_state", "connect", "disconnect", "save_now"} <= set(listed)
    assert not any("stop" in name for name in listed)


def test_channel_and_save_options(window):
    cmd = scan_view_commands(window)

    state = cmd["get_state"]()
    assert state["channel"] == "dashpva:test:noserver" and not state["connected"]

    assert cmd["set_channel"]("other:image") == "other:image"
    assert window.lineedit_channel.text() == "other:image"

    out = cmd["set_save_targets"](write_temp=False, write_output=False)
    assert out["warning"].startswith("Warning")
    out = cmd["set_save_targets"](write_output=True)
    assert out == {"write_temp": False, "write_output": True, "warning": ""}

    assert cmd["set_save_location"]("/data/out", "scan.h5") == {"folder": "/data/out", "filename": "scan.h5"}
    assert cmd["set_save_location"](filename="b.h5")["folder"] == "/data/out"
    assert cmd["refresh_save_location"]() == {"folder": "", "filename": ""}
    assert cmd["get_activity"]() == {"seconds": [], "frames": []}


def test_connect_disconnect_and_errors(window, tmp_path):
    cmd = scan_view_commands(window)
    cmd["set_save_targets"](write_temp=False, write_output=False)
    cmd["set_save_location"](str(tmp_path / "out"), "s.h5")

    with pytest.raises(ValueError):
        cmd["save_now"]()
    cmd["set_channel"]("")
    with pytest.raises(ValueError):
        cmd["connect"]()

    state = cmd["connect"]("dashpva:test:noserver")
    assert state["connected"] and state["applied_channel"] == "dashpva:test:noserver"
    assert cmd["save_now"]() == "save requested"

    state = cmd["disconnect"]()
    assert not state["connected"] and state["listening"] == "00:00"

