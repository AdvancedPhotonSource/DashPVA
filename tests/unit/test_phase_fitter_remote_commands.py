"""Drive a real offscreen XRD Phase Fitter through its remote command table."""

import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QSettings
from PyQt5.QtWidgets import QApplication

pytest.importorskip("ssrl_xrd_tools")

import dashpva.settings as app_settings  # noqa: E402
from dashpva.viewer.phase_fitter import PhaseFitApp  # noqa: E402
from dashpva.viewer.phase_fitter_remote_commands import _busy  # noqa: E402

CIF_DIR = Path(__file__).resolve().parents[1] / "test_data"


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path):
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path / "qs"))
    monkeypatch.setattr(app_settings, "REMOTE_CONTROL_DIR", tmp_path / "rc")
    win = PhaseFitApp()
    win.show()
    qapp.processEvents()
    yield win
    _wait(qapp, lambda: not _busy(win))
    win.close()
    win.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture()
def cif_dir(tmp_path):
    d = tmp_path / "cifs"
    d.mkdir()
    for cif in CIF_DIR.glob("*.cif"):
        shutil.copy(cif, d)
    return str(d)


def _wait(qapp, condition, timeout=60.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        qapp.processEvents()
        time.sleep(0.01)


def _call(win, cmd, **args):
    return win._remote_control.commands[cmd](**args)


def _load_phases(win, qapp, cif_dir):
    assert _call(win, "load_cifs", cif_dir=cif_dir, wavelength_A=0.7293) == "loading"
    _wait(qapp, lambda: not _call(win, "get_state")["phases_loading"])
    return _call(win, "get_state")["phases"]


def _pattern(win):
    q = np.linspace(1.5, 4.0, 600)
    ph = win.phases[0]
    y = 10 + sum(pk.intensity * np.exp(-0.5 * ((q - pk.q) / 0.02) ** 2)
                 for pk in ph.peaks if 1.5 <= pk.q <= 4.0)
    return {"q": q.tolist(), "intensity": y.tolist()}


def test_window_serves_its_command_table(window):
    assert window._remote_control.path.exists()
    listed = window._remote_control.handle(b'{"cmd": "commands"}')["result"]
    assert {"get_state", "load_cifs", "set_patterns", "fit_current", "get_results"} <= set(listed)
    state = window._remote_control.handle(b'{"cmd": "get_state"}')["result"]
    assert state["phases"] == [] and state["patterns"] == [] and not state["live_connected"]


def test_load_cifs_and_select_phases(window, qapp, cif_dir):
    phases = _load_phases(window, qapp, cif_dir)
    names = [p["name"] for p in phases]
    assert len(names) == 2 and all(p["selected"] for p in phases)

    assert _call(window, "select_all_phases", selected=False) == []
    assert _call(window, "select_phases", names=[names[1]]) == [names[1]]
    with pytest.raises(LookupError, match="unknown phases"):
        _call(window, "select_phases", names=["nope"])


def test_load_cifs_rejects_bad_input(window, tmp_path):
    with pytest.raises(FileNotFoundError):
        _call(window, "load_cifs", cif_dir=str(tmp_path / "missing"), wavelength_A=0.7)
    with pytest.raises(FileNotFoundError, match="no .cif"):
        _call(window, "load_cifs", cif_dir=str(tmp_path), wavelength_A=0.7)


def test_fit_params_and_config_round_trip(window, tmp_path):
    params = _call(window, "set_fit_params", profile="gaussian", max_nfev=500, caglioti=False)
    assert params["profile"] == "gaussian" and params["max_nfev"] == 500 and not params["caglioti"]
    assert window.cmb_profile.currentText() == "gaussian"
    with pytest.raises(ValueError, match="unknown choice"):
        _call(window, "set_fit_params", texture="bogus")
    with pytest.raises(ValueError, match="unknown fit params"):
        _call(window, "set_fit_params", nope=1)
    with pytest.raises(ValueError, match="max_nfev must be"):
        _call(window, "set_fit_params", max_nfev=1)

    path = str(tmp_path / "fit.json")
    _call(window, "save_config", path=path)
    _call(window, "set_fit_params", profile="voigt", max_nfev=3000)
    loaded = _call(window, "load_config", path=path)
    assert loaded["profile"] == "gaussian" and loaded["max_nfev"] == 500


def test_patterns_and_paths(window, tmp_path):
    with pytest.raises(ValueError, match="no patterns"):
        _call(window, "fit_current")
    q = np.linspace(1, 4, 50).tolist()
    labels = _call(window, "set_patterns", patterns=[{"q": q, "intensity": q}, {"q": q, "intensity": q}],
                   labels=["a", "b"])
    assert labels == ["a", "b"]
    assert _call(window, "select_pattern", index=1) == "[1] b"
    assert _call(window, "get_pattern")["label"] == "b"
    with pytest.raises(IndexError):
        _call(window, "select_pattern", index=5)
    with pytest.raises(ValueError, match="equal-length"):
        _call(window, "set_patterns", patterns=[{"q": q, "intensity": q[:-1]}])

    paths = _call(window, "set_paths", poni="/x/a.poni", tif_pattern="*_0001.tif")
    assert paths["poni"] == "/x/a.poni" and window.txt_tif_pattern.text() == "*_0001.tif"
    (tmp_path / "CIF").mkdir()
    assert _call(window, "auto_detect_paths", data_dir=str(tmp_path))["cif_dir"] == str(tmp_path / "CIF")
    with pytest.raises(FileNotFoundError):
        _call(window, "load_and_integrate")


def test_fit_current_runs_and_reports_results(window, qapp, cif_dir):
    _load_phases(window, qapp, cif_dir)
    name = window.phases[0].name
    _call(window, "select_all_phases", selected=False)
    _call(window, "select_phases", names=[name])
    _call(window, "set_patterns", patterns=[_pattern(window)], labels=["synthetic"])
    _call(window, "set_fit_params", max_nfev=200)
    with pytest.raises(LookupError):
        _call(window, "get_results", index=0)

    assert _call(window, "fit_current") == "running"
    _wait(qapp, lambda: 0 in window.results_cache, timeout=120)
    result = _call(window, "get_results", index=0)
    assert result["label"] == "synthetic" and result["phases"][0]["name"] == name
    assert _call(window, "get_state")["fitted"] == [0]
    assert len(_call(window, "get_results")) == 1


def test_live_commands_without_connecting(window):
    opts = _call(window, "set_live_options", pv_address="test:pv", auto_fit=False, max_history=50)
    assert opts == {"pv_address": "test:pv", "auto_fit": False, "max_history": 50}
    assert _call(window, "get_live_history") == []
    with pytest.raises(ValueError, match="not connected"):
        _call(window, "disconnect_live")
    assert _call(window, "stop_watch") == "stopped"
