"""Drive a real offscreen HKL 3D viewer through its remote command table."""

import time

import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QObject, QSettings, pyqtSignal
from PyQt5.QtWidgets import QApplication

pytest.importorskip("pyvistaqt")

import dashpva.settings as app_settings
import dashpva.viewer.hkl3d.hkl_3d_viewer as hkl_viewer


class _GridClient:
    def refresh_status(self):
        return {"state": "idle"}

    def command(self, command, payload):
        raise AssertionError(f"remote commands must not send grid command {command!r}")


class _Channel:
    def __init__(self):
        self.active = False

    def isMonitorActive(self):
        return self.active


class _Reader(QObject):
    reader_scan_complete = pyqtSignal()
    reader_new_frame = pyqtSignal()
    OUTPUT_FILE_LOCATION = ""

    def __init__(self, input_channel, viewer_type):
        super().__init__()
        self.input_channel = input_channel
        self.channel = _Channel()
        self.provider = "pva"
        self.frames_missed = self.frames_received = 0
        self.cache_limit_notice = ""
        self.image = None
        shape = (8, 8)
        grid = np.meshgrid(np.linspace(0, 1, 8), np.linspace(0, 1, 8), indexing="ij")
        self.cached_images = [np.arange(64, dtype=np.float32).reshape(shape)]
        self.cached_qx, self.cached_qy, self.cached_qz = [grid[0]], [grid[1]], [np.full(shape, 0.5)]

    def start_channel_monitor(self):
        self.channel.active = True

    def start_scan_monitor(self):
        pass

    def stop_channel_monitor(self):
        self.channel.active = False

    def performance_snapshot(self):
        return {"preview_frames_superseded_before_decode": 0, "preview_frames_superseded_before_gui": 0,
                "preview_frames_rejected": 0}


class _Writer(QObject):
    hdf5_writer_finished = pyqtSignal(str)

    def __init__(self, location, reader):
        super().__init__()
        self.pva_reader = reader
        self.saves = []

    def save_caches_to_h5(self, clear_caches=True):
        self.saves.append(clear_caches)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path):
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path / "qs"))
    monkeypatch.setattr(app_settings, "REMOTE_CONTROL_DIR", tmp_path / "rc")
    monkeypatch.setattr(hkl_viewer, "PVAReader", _Reader)
    monkeypatch.setattr(hkl_viewer, "HDF5Handler", _Writer)
    monkeypatch.setattr(app_settings, "reload", lambda: None)
    win = hkl_viewer.HKLImageWindow(input_channel="test:hkl", grid_client=_GridClient())
    monkeypatch.setattr(win.plotter, "render", lambda *args, **kwargs: None)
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
    assert {"get_state", "connect", "disconnect", "set_plot_mode", "set_levels", "set_camera"} <= set(listed)


def test_channel_mode_connect_plot_and_save(window):
    cmd = window.remote_commands()

    state = cmd["get_state"]()
    assert state["channel"] == "test:hkl" and not state["connected"] and state["plot_mode"] == "gridded"
    with pytest.raises(ValueError):
        cmd["set_channel"]("  ")
    assert cmd["set_channel"]("proc:2:analysis") == "proc:2:analysis"

    with pytest.raises(ValueError):
        cmd["plot_cache"]()
    with pytest.raises(ValueError):
        cmd["set_plot_mode"]("bogus")
    assert cmd["set_plot_mode"]("post_scan") == "post_scan"

    state = cmd["connect"]()
    assert state["connected"] and state["monitor_active"]
    assert window.reader.input_channel == "proc:2:analysis"

    assert cmd["plot_cache"]() == 64
    with pytest.raises(ValueError):
        cmd["save_cache"]()

    assert not cmd["disconnect"]()["connected"]
    window.reader = _Reader("proc:2:analysis", "rsm")
    assert cmd["save_cache"]() == "saving in the background"
    assert window.file_writer.saves == [True]


def test_display_camera_and_docks(window):
    cmd = window.remote_commands()

    assert cmd["set_levels"](vmin=10, vmax=2, autoscale=False) == {"levels": [2.0, 10.0], "autoscale": False}
    assert cmd["set_opacity"](0.2, 0.9) == [0.2, 0.9]
    with pytest.raises(ValueError):
        cmd["set_opacity"](vmax=2)
    assert cmd["set_log_scale"](False) is False

    for view in ("HK", "KL", "HL", "iso", "zoom_in", "zoom_out", "reset"):
        assert cmd["set_camera"](view) == view
    with pytest.raises(ValueError):
        cmd["set_camera"]("top")

    titles = {d["title"] for d in cmd["list_docks"]()}
    assert {"Plot Mode", "Stats", "Image"} <= titles
    assert cmd["show_dock"]("Image", False) == {"title": "Image", "visible": False}
    with pytest.raises(ValueError):
        cmd["show_dock"]("Nope")

    assert cmd["open_slice_window"]() == "opened"
    assert cmd["get_state"]()["slice_window_open"]
    window.slice_window.close()
