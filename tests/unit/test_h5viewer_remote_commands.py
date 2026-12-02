"""Drive a real offscreen HDF5 Viewer through its remote command table."""

import h5py
import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QSettings
from PyQt5.QtWidgets import QApplication

import dashpva.settings as app_settings
from dashpva.hdf_viewer.interactive import HDF5ImageViewer


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path):
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path / "qs"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(app_settings, "REMOTE_CONTROL_DIR", tmp_path / "rc")
    win = HDF5ImageViewer()
    win.show()
    qapp.processEvents()
    yield win
    win.close()
    win.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture()
def scan(tmp_path):
    path = tmp_path / "scan.h5"
    frames = np.zeros((4, 32, 32), dtype=np.uint16)
    frames[:, 8:12, 8:12] = np.arange(1, 5, dtype=np.uint16)[:, None, None] * 100
    with h5py.File(path, "w") as f:
        f.create_dataset("entry/data/data", data=frames)
        f.create_dataset("entry/data/line", data=np.arange(16, dtype=np.float64))
    return str(path)


def test_window_serves_its_command_table(window):
    assert window._remote_control is not None and window._remote_control.path.exists()
    listed = window._remote_control.handle(b'{"cmd": "commands"}')["result"]
    assert {"open_file", "show_dataset", "get_state", "set_frame", "draw_roi"} <= set(listed)


def test_open_browse_show_and_display(window, scan):
    cmd = window._remote_control.commands

    with pytest.raises(ValueError, match="no file is open"):
        cmd["file_tree"]()
    with pytest.raises(FileNotFoundError):
        cmd["open_file"](scan + ".missing")
    assert cmd["open_file"](scan) == scan
    assert cmd["list_files"]() == [scan]
    tree = {n["path"]: n for n in cmd["file_tree"]()}
    assert tree["/entry"]["kind"] == "group"
    assert tree["/entry/data/data"]["shape"] == [4, 32, 32]

    assert "Shape: (4, 32, 32)" in cmd["select_dataset"]("/entry/data/data")
    with pytest.raises(LookupError):
        cmd["show_dataset"](scan, "/entry/missing")
    with pytest.raises(ValueError, match="group"):
        cmd["show_dataset"](scan, "/entry")

    state = cmd["show_dataset"](scan, "/entry/data/data", frame=2)
    assert (state["view"], state["shape"], state["frame"]) == ("image", [4, 32, 32], 2)
    with pytest.raises(ValueError, match="0..3"):
        cmd["set_frame"](9)

    with pytest.raises(ValueError, match="choose from"):
        cmd["set_colormap"]("nope")
    assert cmd["set_colormap"]("gray") == "gray"
    assert cmd["set_levels"](vmin=5, vmax=400) == {"levels": [5, 400], "auto_levels": False}
    assert cmd["set_levels"](auto=True)["auto_levels"] is True
    assert cmd["set_log_scale"](True) is True
    assert cmd["set_threshold"](enabled=True, min=0, max=250) == {
        "enabled": True, "auto": False, "min": 0, "max": 250}

    opts = cmd["set_load_options"](start_frame=1, end_frame=2, downsample=2, reload=True)
    assert (opts["start_frame"], opts["end_frame"], opts["downsample"]) == (1, 2, 2)
    assert cmd["get_state"]()["shape"] == [2, 16, 16]
    with pytest.raises(ValueError, match="choose from"):
        cmd["set_load_options"](downsample=3)

    assert cmd["show_dataset"](scan, "/entry/data/line")["view"] == "plot"


def test_roi_and_close(window, scan):
    cmd = window._remote_control.commands
    with pytest.raises(ValueError, match="no image"):
        cmd["draw_roi"](1, 1, 4, 4)

    cmd["show_dataset"](scan, "/entry/data/data")
    assert cmd["draw_roi"](8, 8, 4, 4) == {"x": 8.0, "y": 8.0, "w": 4.0, "h": 4.0}
    assert cmd["get_state"]()["roi"] == cmd["get_roi"]()
    assert cmd["clear_roi"]() is None and cmd["get_roi"]() is None

    cmd["close_file"]()
    assert cmd["list_files"]() == [] and cmd["get_state"]()["view"] == "blank"
    with h5py.File(scan, "r") as f:
        assert "entry/data/data" in f
