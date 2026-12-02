"""Commands the MCP server can run on an open Bayesian Optimization viewer; read/view only, never hardware."""


def _set_combo(combo, name):
    names = [combo.itemText(i) for i in range(combo.count())]
    if name not in names:
        raise ValueError(f"unknown choice {name!r}; choose from {names}")
    combo.setCurrentText(name)
    return name


def _record(rec, index):
    return {"index": index, "params": dict(rec.get("params", {})),
            "objectives": dict(rec.get("objectives", {})), "primary": rec.get("primary")}


def bayesian_commands(win) -> dict:
    """Build the remote command table for ``win``; nothing here starts a scan, moves a motor or writes a PV.

    Example::

        commands = bayesian_commands(window)
        commands["list_setups"]()
        commands["load_setup"]("flash-anneal")
        commands["set_view"]("Predicted surface")
        commands["get_best"]()
    """
    plots = win._plots

    def get_state():
        """Summarize the viewer: profile, setup, run status, model readiness, points and plot view."""
        running = win._worker is not None and win._worker.isRunning()
        moving = win._move_worker is not None and win._move_worker.isRunning()
        x, y = plots.current_dof_pair()
        return {
            "profile": win._profile_label.text(),
            "current_setup": win._current_setup,
            "setups": win._store_list(),
            "status": win._status_lbl.text(),
            "best": win._best_lbl.text(),
            "running": running,
            "moving": moving,
            "simulate": win._simulate.isChecked(),
            "model_ready": win._agent is not None,
            "n_points": len(plots._records),
            "iterations": win._iterations.value(),
            "points_per_iteration": win._n_points.value(),
            "primary": plots.primary_name(),
            "view": plots._mode_combo.currentText(),
            "x_axis": x,
            "y_axis": y,
            "fixed": plots.fixed_overrides(),
            "can_update_surface": plots._update_btn.isEnabled(),
        }

    def get_config():
        """Return the setup currently in the form (DOFs, objectives, run options) as a dict."""
        return win._gather_config().to_dict()

    def list_setups():
        """List the named setups saved in the active profile (or locally when no profile is selected)."""
        return win._store_list()

    def load_setup(name: str):
        """Load a saved setup into the form (no hardware is touched); returns the loaded config."""
        names = win._store_list()
        if name not in names:
            raise LookupError(f"no setup {name!r}; saved setups are {names}")
        win._setup_combo.setCurrentText(name)
        win._on_setup_selected(name)
        return get_config()

    def refresh_profile():
        """Re-read the app-selected profile and its setups; returns the setup names."""
        win._on_refresh_profile()
        return win._store_list()

    def set_run_options(iterations: int = None, points_per_iteration: int = None):
        """Set the Iterations and Points/iteration fields in the form (does not start a run)."""
        for spin, value in ((win._iterations, iterations), (win._n_points, points_per_iteration)):
            if value is None:
                continue
            if not spin.minimum() <= value <= spin.maximum():
                raise ValueError(f"{value} is outside {spin.minimum()}..{spin.maximum()}")
            spin.setValue(int(value))
        return {"iterations": win._iterations.value(), "points_per_iteration": win._n_points.value()}

    def list_points():
        """Return every measured point so far: DOF params, objective values and primary value."""
        return [_record(r, i) for i, r in enumerate(plots._records)]

    def get_best():
        """Return the best measured point for the selected Primary objective, or None before any points."""
        best = plots.best_record()
        if best is None:
            return None
        return {"primary_objective": plots.primary_name(), **_record(best, plots._best_idx)}

    def list_primary_objectives():
        """List the optimized objectives the Primary selector can follow."""
        return [win._primary_combo.itemText(i) for i in range(win._primary_combo.count())]

    def set_primary(name: str):
        """Choose which optimized objective the trace, best star and best label follow."""
        win._refresh_primary_combo()
        return _set_combo(win._primary_combo, name)

    def list_views():
        """List the 2-D projection view modes."""
        return [plots._mode_combo.itemText(i) for i in range(plots._mode_combo.count())]

    def set_view(mode: str):
        """Switch the 2-D projection view (points, phase map, surface, σ, acquisition, objectives vs DOF)."""
        return _set_combo(plots._mode_combo, mode)

    def set_axes(x: str, y: str = None):
        """Choose the DOFs on the projection X (and optionally Y) axis."""
        _set_combo(plots._x_combo, x)
        if y is not None:
            _set_combo(plots._y_combo, y)
        return dict(zip(("x", "y"), plots.current_dof_pair()))

    def set_fixed(name: str, value: float):
        """Hold a non-axis DOF at ``value`` (within its bounds) for model surfaces; returns all held values."""
        if name not in plots._fixed_widgets:
            raise LookupError(f"no fixed-DOF slider {name!r}; available: {list(plots._fixed_widgets)}")
        lo, hi, _ = plots._dof_bounds[name]
        if not lo <= value <= hi:
            raise ValueError(f"{name} must be within {lo}..{hi}")
        slider = plots._fixed_widgets[name][0]
        slider.setValue(int(round((value - lo) / (hi - lo) * 1000)) if hi > lo else 0)
        return plots.fixed_overrides()

    def update_surface():
        """Compute the model prediction for the current view and axes (needs a finished run; no hardware)."""
        if not plots._update_btn.isEnabled():
            raise ValueError("update is unavailable: run an optimization first, wait for it to finish, "
                             "and pick a view other than 'Measured points'")
        plots._update_btn.click()
        return win._status_lbl.text()

    return {
        "get_state": get_state,
        "get_config": get_config,
        "list_setups": list_setups,
        "load_setup": load_setup,
        "refresh_profile": refresh_profile,
        "set_run_options": set_run_options,
        "list_points": list_points,
        "get_best": get_best,
        "list_primary_objectives": list_primary_objectives,
        "set_primary": set_primary,
        "list_views": list_views,
        "set_view": set_view,
        "set_axes": set_axes,
        "set_fixed": set_fixed,
        "update_surface": update_surface,
    }
