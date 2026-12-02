"""Drive a real offscreen Bayesian Optimization viewer through its read/view remote command table."""

import json
import time

import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QSettings
from PyQt5.QtWidgets import QApplication

import dashpva.settings as app_settings
from dashpva.viewer.bayesian import profile_store
from dashpva.viewer.bayesian.bayesian_viewer import BayesianViewer
from dashpva.viewer.bayesian.blop_adapter import DOFSpec, ObjectiveSpec, OptimizerConfig

SETUP = OptimizerConfig(
    dofs=[DOFSpec(name="a", pv="", lo=0.0, hi=10.0), DOFSpec(name="b", pv="", lo=0.0, hi=4.0),
          DOFSpec(name="c", pv="", lo=-1.0, hi=1.0)],
    objectives=[ObjectiveSpec(name="y1", role="maximize"), ObjectiveSpec(name="y2", role="minimize")],
    iterations=12,
    n_points=2,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def window(qapp, monkeypatch, tmp_path):
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path / "qs"))
    QSettings("DashPVA", "Viewer").setValue("bayesian/local_setups", json.dumps({"scan1": SETUP.to_dict()}))
    monkeypatch.setattr(app_settings, "REMOTE_CONTROL_DIR", tmp_path / "rc")
    monkeypatch.setattr(profile_store, "active_source", lambda: (None, ""))
    win = BayesianViewer()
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


def _call(win, cmd, **args):
    reply = win._remote_control.handle(json.dumps({"cmd": cmd, "args": args}).encode())
    assert reply["ok"], reply
    return reply["result"]


def _measure(win):
    cfg = win._gather_config()
    opt = cfg.optimized_objectives()
    win._agent_config = cfg
    win._plots.reset(cfg.active_dofs(), opt[0].minimize, [o.name for o in cfg.active_objectives()],
                     [o.name for o in opt], {o.name: o.minimize for o in opt})
    for i, (y1, y2) in enumerate([(1.0, 5.0), (3.0, 2.0), (2.0, 1.0)], 1):
        win._on_point({"params": {"a": float(i), "b": 1.0, "c": 0.0},
                       "objectives": {"y1": y1, "y2": y2}, "primary": y1, "index": i})


def test_serves_read_only_command_table(window):
    listed = _call(window, "commands")
    assert {"get_state", "load_setup", "list_points", "get_best", "set_view"} <= set(listed)
    assert not {n for n in listed if any(w in n for w in ("start", "stop", "move", "save", "delete", "reset"))}
    assert window._remote_control.path.exists()


def test_state_and_setup_loading(window):
    state = _call(window, "get_state")
    assert state["profile"] == "Local (no profile selected)"
    assert state["setups"] == ["scan1"] and state["running"] is False and state["simulate"] is False

    _call(window, "set_run_options", iterations=3, points_per_iteration=1)
    assert window._iterations.value() == 3
    cfg = _call(window, "load_setup", name="scan1")
    assert [d["name"] for d in cfg["DOFS"]] == ["a", "b", "c"]
    assert window._iterations.value() == 12 and window._n_points.value() == 2
    assert _call(window, "get_state")["current_setup"] == "scan1"
    assert _call(window, "refresh_profile") == ["scan1"]

    bad = window._remote_control.handle(b'{"cmd": "load_setup", "args": {"name": "nope"}}')
    assert not bad["ok"] and "LookupError" in bad["error"]
    bad = window._remote_control.handle(b'{"cmd": "set_run_options", "args": {"iterations": 0}}')
    assert not bad["ok"] and "outside" in bad["error"]


def test_results_and_plot_controls(window):
    _call(window, "load_setup", name="scan1")
    assert _call(window, "get_best") is None
    _measure(window)

    points = _call(window, "list_points")
    assert len(points) == 3 and points[1]["objectives"] == {"y1": 3.0, "y2": 2.0}
    assert _call(window, "get_best")["index"] == 1

    assert _call(window, "list_primary_objectives") == ["y1", "y2"]
    assert _call(window, "set_primary", name="y2") == "y2"
    best = _call(window, "get_best")
    assert best["primary_objective"] == "y2" and best["index"] == 2
    assert "Best y2" in window._best_lbl.text()

    assert _call(window, "set_view", mode="Predicted surface") == "Predicted surface"
    assert _call(window, "set_axes", x="a", y="c") == {"x": "a", "y": "c"}
    assert _call(window, "set_fixed", name="b", value=2.0)["b"] == 2.0
    state = _call(window, "get_state")
    assert state["view"] == "Predicted surface" and state["n_points"] == 3

    for cmd, args, err in [("set_view", {"mode": "nope"}, "unknown choice"),
                           ("set_fixed", {"name": "a", "value": 1.0}, "LookupError"),
                           ("set_fixed", {"name": "b", "value": 9.0}, "within"),
                           ("update_surface", {}, "run an optimization first")]:
        reply = window._remote_control.handle(json.dumps({"cmd": cmd, "args": args}).encode())
        assert not reply["ok"] and err in reply["error"], reply
