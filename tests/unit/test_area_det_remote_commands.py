"""Drive a real offscreen Area Detector viewer (no detector connected) through its remote command table."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QSettings
from PyQt5.QtWidgets import QApplication

import dashpva.settings as app_settings
from dashpva.viewer.area_det.area_det_viewer import DiffractionImageWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path, tmp_path_factory):
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path / "qs"))
    monkeypatch.setattr(app_settings, "REMOTE_CONTROL_DIR", tmp_path_factory.getbasetemp() / "rc")
    # tmp_path is too long for a unix socket path with this class name
    win = DiffractionImageWindow(input_channel="test:image")
    win.show()
    qapp.processEvents()
    yield win
    win.close()
    win.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture()
def shown_image(window):
    image = np.zeros((32, 32), dtype=np.float64)
    image[10:14, 10:14] = 5.0
    window.image = image
    window.image_view.setImage(image)
    return image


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
    assert {"get_state", "start_live_view", "set_levels", "add_manual_roi", "roi_stats"} <= set(listed)


def test_state_channel_and_display_controls(window):
    cmd = window.remote_commands()

    state = cmd["get_state"]()
    assert state["channel"] == "test:image"
    assert not state["running"] and not state["connected"] and state["shape"] is None

    assert cmd["set_channel"]("s6lambda1:Pva1:Image") == "s6lambda1:Pva1:Image"
    with pytest.raises(ValueError):
        cmd["set_channel"]("  ")
    assert cmd["stop_live_view"]()["running"] is False

    assert cmd["set_plot_rate"](5) == 5
    with pytest.raises(ValueError):
        cmd["set_plot_rate"](0)
    assert cmd["set_log_scale"](True) is True
    assert cmd["set_log_scale"](False) is False
    assert cmd["set_freeze"](True) is True
    assert cmd["set_transpose"](True) is True
    assert cmd["set_pixel_ordering"]("F") == "F"
    with pytest.raises(ValueError):
        cmd["set_pixel_ordering"]("X")
    assert cmd["rotate"]() in (1, 2, 3, 4)
    assert cmd["set_threshold"](True) is True
    assert cmd["set_apply_mask"](True) is True
    assert cmd["set_hkl_enabled"](False) is False

    assert cmd["set_levels"](1.0, 50.0) == [1.0, 50.0]
    with pytest.raises(ValueError):
        cmd["set_levels"](5.0, 1.0)
    assert cmd["set_autoscale"](True) is True

    state = cmd["get_state"]()
    assert state["plot_rate_hz"] == 5 and state["frozen"] and state["transposed"]
    assert state["pixel_ordering"] == "F" and state["threshold"] and not state["hkl_enabled"]
    assert state["autoscale"] and state["levels"] == [1.0, 50.0]


def test_rois_need_a_live_view_or_image(window):
    cmd = window.remote_commands()

    with pytest.raises(ValueError):
        cmd["add_manual_roi"]()
    with pytest.raises(ValueError):
        cmd["roi_stats"]()
    with pytest.raises(ValueError):
        cmd["pixel_value"](0, 0)
    with pytest.raises(ValueError):
        cmd["show_roi_stats_panel"]()
    with pytest.raises(LookupError):
        cmd["remove_manual_roi"]("Manual1")
    with pytest.raises(IndexError):
        cmd["set_roi_visible"](9, True)
    assert cmd["set_roi_visible"](2, False) is False
    assert cmd["set_show_rois"](False) is False
    assert cmd["list_rois"]() == {"epics": [], "manual": []}


def test_manual_rois_pixels_and_stats(window, shown_image):
    cmd = window.remote_commands()
    window.reader = SimpleNamespace(pva_prefix="test", frames_received=1, rois={}, shape=(32, 32))

    assert cmd["pixel_value"](11, 11)["value"] == 5.0
    with pytest.raises(IndexError):
        cmd["pixel_value"](99, 0)

    roi = cmd["add_manual_roi"]()
    assert roi["key"] == "Manual1"
    moved = cmd["set_manual_roi"]("Manual1", 10, 10, 4, 4)
    assert (moved["x"], moved["y"], moved["w"], moved["h"]) == (10.0, 10.0, 4.0, 4.0)
    with pytest.raises(ValueError):
        cmd["set_manual_roi"]("Manual1", 0, 0, 0, 4)

    stats = cmd["roi_stats"]()["Manual1"]
    assert stats["Total_RBV"] == pytest.approx(80.0)
    assert stats["MaxValue_RBV"] == 5.0

    assert cmd["list_rois"]()["manual"][0]["key"] == "Manual1"
    assert cmd["get_state"]()["manual_rois"] == ["Manual1"]
    assert cmd["remove_manual_roi"]("Manual1") == []


def test_docks_waterfall_and_beam_fit(window):
    cmd = window.remote_commands()

    titles = {d["title"] for d in cmd["list_docks"]()}
    assert len(titles) >= 8
    title = sorted(titles)[0]
    assert cmd["show_dock"](title, False)["visible"] is False
    assert cmd["show_dock"](title, True)["visible"] is True
    with pytest.raises(ValueError):
        cmd["show_dock"]("Nope")
    assert len(cmd["reset_layout"]()) == len(titles)

    wf = cmd["set_waterfall"](direction="Vertical", depth=50)
    assert wf["direction"] == "Vertical" and wf["depth"] == 50
    with pytest.raises(ValueError):
        cmd["set_waterfall"](direction="Diagonal")
    assert cmd["clear_waterfall"]() is True

    fit = cmd["set_beam_fit"](model="Lorentzian", frame_bin=3, autofit=False)
    assert fit == {"model": "Lorentzian", "frame_bin": 3, "autofit": False}
    with pytest.raises(ValueError):
        cmd["set_beam_fit"](frame_bin=999)
    assert cmd["clear_beam_fit"]() is True
