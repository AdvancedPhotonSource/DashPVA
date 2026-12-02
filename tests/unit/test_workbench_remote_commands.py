"""Drive a real offscreen Workbench through its remote command table."""

import time

import h5py
import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QSettings
from PyQt5.QtWidgets import QApplication

pytest.importorskip("pyvista")

import dashpva.settings as app_settings  # noqa: E402
from dashpva.utils.volume_io import save_volume  # noqa: E402
from dashpva.viewer.workbench.workbench import WorkbenchWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path):
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path / "qs"))
    monkeypatch.setattr(app_settings, "REMOTE_CONTROL_DIR", tmp_path / "rc")
    win = WorkbenchWindow()
    win.show()
    qapp.processEvents()
    yield win
    monkeypatch.setattr(win, "confirm_close", lambda event: True)
    win.close()
    win.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture()
def scan(tmp_path):
    path = tmp_path / "scan.h5"
    frames = np.zeros((3, 32, 32), dtype=np.float32)
    frames[:, 8:12, 8:12] = np.arange(1, 4, dtype=np.float32)[:, None, None]
    with h5py.File(path, "w") as f:
        f.create_dataset("entry/data/data", data=frames)
        x = np.arange(64)
        f.create_dataset("entry/data/line", data=100 * np.exp(-0.5 * ((x - 30) / 3.0) ** 2) + 2)
    return str(path)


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
    assert {"open_file", "show_dataset", "get_state", "add_roi", "roi_stats"} <= set(listed)


def test_open_show_frame_display_and_rois(window, qapp, scan):
    cmd = window.remote_commands()

    assert cmd["open_file"](scan) == [["file", scan]]
    assert cmd["list_files"]() == [["file", scan]]
    assert any(node["path"] == "/entry" for node in cmd["file_tree"](scan))

    with pytest.raises(LookupError):
        cmd["show_dataset"](scan, "/entry/missing")
    cmd["show_dataset"](scan, "/entry/data/data")
    _wait(qapp, lambda: window.current_2d_data is not None)
    state = cmd["get_state"]()
    assert state["file"] == scan and state["dataset"] == "/entry/data/data"
    assert state["shape"] == [3, 32, 32]

    assert cmd["set_frame"](2) == 2
    with pytest.raises(ValueError):
        cmd["set_frame"](99)

    with pytest.raises(ValueError, match="choose from"):
        cmd["set_colormap"]("not-a-colormap")
    combo = window.tab_2d.cbColorMapSelect_2d
    other = combo.itemText(combo.count() - 1)
    assert cmd["set_colormap"](other) == other
    assert cmd["set_log_scale"](True) is True
    assert cmd["set_levels"](auto=False)["auto_levels"] is False

    roi = cmd["add_roi"](8, 8, 4, 4)
    assert (roi["index"], roi["x"], roi["y"], roi["w"], roi["h"]) == (0, 8.0, 8.0, 4.0, 4.0)
    assert [r["index"] for r in cmd["list_rois"]()] == [0]
    assert cmd["roi_stats"](0)["stats"]["count"] == 16
    with pytest.raises(IndexError):
        cmd["roi_stats"](5)
    assert cmd["delete_roi"](0) == []


def test_show_and_analyze_1d_dataset(window, qapp, scan):
    cmd = window.remote_commands()
    with pytest.raises(ValueError, match="no 1D data"):
        cmd["analyze_1d"]()

    cmd["show_dataset"](scan, "/entry/data/line")
    _wait(qapp, lambda: window._y_1d is not None)

    assert cmd["get_state"]()["plot_1d_length"] == 64
    data = cmd["get_1d_data"](28, 33)
    assert data["length"] == 64 and list(data["x"]) == [28, 29, 30, 31, 32]
    assert cmd["set_1d_cursor"](30)["y"] == pytest.approx(102.0)
    assert window.slider_1d.value() == 30
    assert cmd["analyze_1d"]()["peak_pos"] == 30
    fit = cmd["fit_1d"]()
    assert fit["success"] is True and fit["fwhm"] == pytest.approx(7.06, abs=0.05)
    assert "y_fit" not in fit


def test_tabs_and_docks(window):
    cmd = window.remote_commands()

    tabs = cmd["list_tabs"]()["tabs"]
    assert {"1D View", "3D View"} <= set(tabs)
    assert cmd["set_tab"]("3D View") == "3D View"
    assert cmd["list_tabs"]()["current"] == "3D View"
    with pytest.raises(ValueError, match="choose from"):
        cmd["set_tab"]("Nope")

    title = cmd["list_docks"]()[0]["title"]
    assert cmd["show_dock"](title, False) == {"title": title, "visible": False}
    assert cmd["show_dock"](title, True) == {"title": title, "visible": True}
    with pytest.raises(ValueError, match="unknown dock"):
        cmd["show_dock"]("Nope")


def test_save_roi_writes_into_open_file_then_overwrites(window, qapp, scan):
    cmd = window.remote_commands()
    cmd["show_dataset"](scan, "/entry/data/data")
    _wait(qapp, lambda: window.current_2d_data is not None)
    cmd["add_roi"](8, 8, 4, 4)

    saved = cmd["save_roi"](0, "peak")
    assert saved["roi_dataset_path"] == "/entry/data/rois/peak"
    with h5py.File(scan, "r") as f:
        roi = f["/entry/data/rois/peak"]
        assert roi.shape == (3, 4, 4) and roi.attrs["x"] == 8

    assert cmd["save_roi"](0)["roi_dataset_path"] == "/entry/data/rois/peak"
    with h5py.File(scan, "r") as f:
        assert list(f["/entry/data/rois"]) == ["info", "peak"]


def test_3d_volume_controls(window, qapp, tmp_path):
    cmd = window.remote_commands()
    vol = str(tmp_path / "vol.h5")
    assert save_volume(vol, np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6))

    with pytest.raises(ValueError, match="no file is open"):
        cmd["load_3d"]()
    cmd["load_3d"](vol)
    _wait(qapp, lambda: window.tab_3d._data_mode == "volume")

    state = cmd["get_3d_state"]()
    assert state["mode"] == "volume" and "slice" not in state
    combo = window.tab_3d.cb_colormap_3d
    other = combo.itemText(combo.count() - 1)
    assert cmd["set_3d_colormap"](other) == other
    with pytest.raises(ValueError, match="choose from"):
        cmd["set_3d_colormap"]("nope")
    assert cmd["set_3d_levels"](10, 50) == [10, 50]
    assert cmd["set_3d_visibility"](points=False)["show_points"] is False
    for view in ("HK", "iso", "zoom_in", "reset"):
        assert cmd["set_3d_camera"](view) == view
    with pytest.raises(ValueError, match="unknown view"):
        cmd["set_3d_camera"]("sideways")
    with pytest.raises(ValueError, match="HKL point cloud"):
        cmd["set_slice"]("HK")
    with pytest.raises(ValueError, match="axis must be"):
        cmd["rotate_slice"]("Q", 5)
