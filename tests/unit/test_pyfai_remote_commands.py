"""Drive a real offscreen pyFAI 1D Reduction window through its remote command table."""

from pathlib import Path

import fabio
import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QSettings
from PyQt5.QtWidgets import QApplication

import dashpva.settings as app_settings
from dashpva.viewer import pyFAI_analysis
from dashpva.viewer.pyFAI_analysis import PyFAIAnalysisWindow
from dashpva.viewer.pyfai_remote_commands import pyfai_commands

DATA = Path(__file__).resolve().parents[1] / "test_data"
PONI = str(DATA / "2022-3_calib.poni")
MASK = str(DATA / "2022-3_mask.edf")
IMAGE = DATA / "d350_CeO2-000000.tif"


class FakeChannel:
    """Stands in for pva.Channel so the test opens no network monitor."""

    def __init__(self, *args):
        self.active = False

    def subscribe(self, *args):
        pass

    def startMonitor(self):
        self.active = True

    def stopMonitor(self):
        self.active = False

    def isMonitorActive(self):
        return self.active


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path, tmp_path_factory):
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path / "qs"))
    monkeypatch.setattr(app_settings, "REMOTE_CONTROL_DIR", tmp_path_factory.mktemp("rc"))
    monkeypatch.setattr(pyFAI_analysis.pva, "Channel", FakeChannel)
    monkeypatch.setattr(PyFAIAnalysisWindow, "_init_pv_publisher", lambda self: setattr(self, "pv_server", None))
    monkeypatch.setattr(PyFAIAnalysisWindow, "load_config", lambda self: setattr(self, "config", {}))
    monkeypatch.setattr(PyFAIAnalysisWindow, "save_config", lambda self: None)
    win = PyFAIAnalysisWindow()
    win.show()
    qapp.processEvents()
    yield win
    win.close()
    win.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_window_serves_its_command_table(window):
    assert window._remote_control is not None and window._remote_control.path.exists()
    listed = window._remote_control.handle(b'{"cmd": "commands"}')["result"]
    assert {"get_state", "load_poni", "set_mask", "get_pattern", "save_plot"} <= set(listed)


def test_calibration_mask_and_settings(window):
    cmd = pyfai_commands(window)
    window.ai = None
    with pytest.raises(ValueError, match="no calibration"):
        cmd["get_calibration"]()
    with pytest.raises(FileNotFoundError):
        cmd["load_poni"]("/nonexistent.poni")

    calib = cmd["load_poni"](PONI)
    assert calib["dist"] == pytest.approx(0.24368, abs=1e-5)
    assert window.config["last_poni_file"] == PONI
    assert "2022-3_calib.poni" in window.metadata_panel.toPlainText()

    mask = cmd["set_mask"](MASK)
    assert mask["shape"] == list(fabio.open(MASK).data.shape)
    assert cmd["get_state"]()["mask_file"] == MASK
    assert cmd["clear_mask"]() is None and window.mask is None
    assert Path(MASK).exists()

    assert cmd["set_threshold"](0, 1000) == {"enabled": True, "min": 0, "max": 1000}
    assert cmd["set_threshold"]() == {"enabled": False, "min": None, "max": None}
    with pytest.raises(ValueError, match="both"):
        cmd["set_threshold"](0)

    assert cmd["set_max_frames"](50) == 50 and window.max_frames_spinbox.value() == 50
    with pytest.raises(ValueError):
        cmd["set_max_frames"](1)

    assert cmd["set_paused"](True) is True and window.pause_button.text() == "Resume"
    assert cmd["set_paused"](False) is False

    assert cmd["set_monitoring"](False) is False
    assert cmd["get_state"]()["monitoring"] is False
    assert cmd["set_monitoring"](True) is True


def test_pattern_waterfall_and_export(window, tmp_path):
    cmd = pyfai_commands(window)
    with pytest.raises(ValueError, match="no integrated frames"):
        cmd["get_pattern"]()
    cmd["load_poni"](PONI)
    image = fabio.open(str(IMAGE)).data.astype(np.float32)
    window.update_image(image)
    window.update_image(image)

    state = cmd["get_state"]()
    assert state["frame_count"] == 2 and state["cached_frames"] == 2
    full = cmd["get_pattern"]()
    assert full["frame"] == 1 and full["length"] == 1000
    part = cmd["get_pattern"](0, q_min=2.0, q_max=4.0)
    assert 0 < part["length"] < 1000 and part["q"].min() >= 2.0 and part["q"].max() <= 4.0
    with pytest.raises(IndexError):
        cmd["get_pattern"](5)
    assert cmd["get_waterfall"]()["rows"] == 2

    out = str(tmp_path / "plot.png")
    assert cmd["save_plot"](out) == out and Path(out).stat().st_size > 0


def test_launch_phase_fitter_targets_output_pv(window, monkeypatch):
    launched = []
    monkeypatch.setattr("subprocess.Popen", lambda args, **kw: launched.append(args))
    assert pyfai_commands(window)["launch_phase_fitter"]() == window.output_pv_address
    assert window.output_pv_address in launched[0]
