"""Drive a real offscreen RSM Volume Builder through its remote command table."""

import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QCoreApplication, QEvent, QSettings
from PyQt5.QtWidgets import QApplication, QMessageBox

import dashpva.settings as app_settings
from dashpva.utils.hdf5_loader import HDF5Loader
from dashpva.viewer.rsmgrid.rsm_grid_builder import NO_MONITOR, RSMGridBuilderDialog

from ._synthetic_hdf5 import make_synthetic_scan_h5


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def dialog(qapp, monkeypatch, tmp_path):
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path / "qs"))
    rc_dir = Path(tempfile.mkdtemp(prefix="rc"))
    monkeypatch.setattr(app_settings, "REMOTE_CONTROL_DIR", rc_dir)
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, lambda *a: pytest.fail(f"modal popped: {a}"))
    dlg = RSMGridBuilderDialog()
    dlg.show()
    qapp.processEvents()
    yield dlg
    dlg.close()
    dlg.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    shutil.rmtree(rc_dir, ignore_errors=True)


@pytest.fixture()
def scans(tmp_path):
    paths = []
    for i in range(2):
        path = str(tmp_path / f"scan_{i}.h5")
        make_synthetic_scan_h5(path, n_frames=3, shape=(4, 5),
                               ca_monitor=("IonChamber", np.array([1.0, 2.0, 3.0])))
        paths.append(path)
    return paths


def _wait(qapp, condition, timeout=30.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        qapp.processEvents()
        time.sleep(0.01)


def _cmd(dialog):
    return dialog._remote_control.commands


def test_dialog_serves_its_command_table(dialog):
    assert dialog._remote_control.path.exists()
    listed = dialog._remote_control.handle(b'{"cmd": "commands"}')["result"]
    assert {"get_state", "add_files", "remove_file", "set_resolution", "set_bounds",
            "set_options", "set_output", "memory_estimate", "start_build", "cancel_build"} <= set(listed)


def test_files_settings_and_estimate(dialog, scans, tmp_path):
    cmd = _cmd(dialog)

    assert cmd["add_files"](scans + [scans[0]]) == scans
    with pytest.raises(FileNotFoundError):
        cmd["add_files"]([str(tmp_path / "missing.h5")])
    assert cmd["remove_file"](scans[1]) == [scans[0]]
    assert os.path.isfile(scans[1])
    with pytest.raises(LookupError):
        cmd["remove_file"](scans[1])

    assert cmd["set_resolution"](n=30) == [30, 30, 30]
    assert cmd["set_resolution"](nx=5, ny=6, nz=7) == [5, 6, 7]
    with pytest.raises(ValueError):
        cmd["set_resolution"]()
    with pytest.raises(ValueError):
        cmd["set_resolution"](n=10 ** 9)

    bounds = cmd["set_bounds"](h=[-1.0, 1.0], k=[-2.0, 2.0], l=[0.0, 3.0])
    assert bounds == {"h": [-1.0, 1.0], "k": [-2.0, 2.0], "l": [0.0, 3.0]}
    with pytest.raises(ValueError):
        cmd["set_bounds"](h=[1.0, 1.0])
    assert cmd["set_bounds"](auto=True) is None

    state = cmd["get_state"]()
    assert NO_MONITOR in state["monitors"] and len(state["monitors"]) > 1
    monitor = state["monitors"][1]
    assert cmd["set_options"](use_mask=False, mask_transposed=True, monitor=monitor) == {
        "use_mask": False, "mask_transposed": True, "monitor": monitor}
    with pytest.raises(ValueError):
        cmd["set_options"](monitor="nope")

    estimate = cmd["memory_estimate"]()
    assert estimate["output_bytes"] == 5 * 6 * 7 * 4
    assert cmd["set_output"](str(tmp_path / "vol.h5")) == str(tmp_path / "vol.h5")

    state = cmd["get_state"]()
    assert state["files"] == [scans[0]] and state["grid"] == [5, 6, 7]
    assert state["auto_range"] and state["mask_transposed"] and not state["running"]


def test_build_writes_volume_without_modals(dialog, qapp, scans, tmp_path):
    cmd = _cmd(dialog)
    with pytest.raises(ValueError):
        cmd["start_build"]()
    with pytest.raises(ValueError):
        cmd["cancel_build"]()

    out = str(tmp_path / "out" / "vol.h5")
    cmd["add_files"](scans)
    cmd["set_resolution"](nx=5, ny=6, nz=7)
    cmd["set_options"](use_mask=False)
    cmd["set_output"](out)

    assert cmd["start_build"]().startswith("running")
    with pytest.raises(ValueError):
        cmd["start_build"]()
    _wait(qapp, lambda: not cmd["get_state"]()["running"])

    state = cmd["get_state"]()
    assert state["last_success"], state["last_message"]
    assert state["result_available"]
    volume, _ = HDF5Loader().load_h5_volume_3d(out)
    assert volume.shape == (5, 6, 7)


def test_cancel_build(dialog, qapp, tmp_path):
    cmd = _cmd(dialog)
    scan = str(tmp_path / "big.h5")
    make_synthetic_scan_h5(scan, n_frames=400, shape=(64, 64))
    cmd["add_files"]([scan])
    cmd["set_options"](use_mask=False)
    cmd["set_output"](str(tmp_path / "cancelled.h5"))

    cmd["start_build"]()
    assert cmd["cancel_build"]() == "cancelling"
    _wait(qapp, lambda: not cmd["get_state"]()["running"])

    state = cmd["get_state"]()
    assert state["last_success"] is False
    assert state["last_message"] == "Cancelled by user."
    assert not state["result_available"]
