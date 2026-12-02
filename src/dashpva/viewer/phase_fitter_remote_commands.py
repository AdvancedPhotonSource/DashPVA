"""Commands the MCP server can run on an open XRD Phase Fitter; each one calls an existing PhaseFitApp method."""

from pathlib import Path

import numpy as np
from ssrl_xrd_tools.analysis.fitting import FitConfig


def _set_combo(combo, name):
    names = [combo.itemText(i) for i in range(combo.count())]
    if name not in names:
        raise ValueError(f"unknown choice {name!r}; choose from {names}")
    combo.setCurrentText(name)


def _set_spin(spin, value, label):
    if not spin.minimum() <= value <= spin.maximum():
        raise ValueError(f"{label} must be {spin.minimum()}..{spin.maximum()}")
    spin.setValue(value)


def _existing(path, label, is_dir=False):
    p = Path(path)
    if not (p.is_dir() if is_dir else p.is_file()):
        raise FileNotFoundError(f"{label} not found: {path}")
    return str(p)


def _busy(win):
    workers = (win.fit_worker, win.integration_worker, win._phase_load_worker)
    return any(w is not None and w.isRunning() for w in workers)


def _result_info(win, index):
    if index not in win.results_cache:
        raise LookupError(f"pattern {index} has no fit result; fitted: {sorted(win.results_cache)}")
    result, elapsed = win.results_cache[index]
    if result is None:
        return {"index": index, "success": False, "elapsed": elapsed, "phases": []}
    fracs = result.phase_fractions()
    phases = []
    for i, ph in enumerate(result.fitter.phases):
        lp = result.lattice_params(i)
        phases.append({"name": ph.name, "fraction": float(fracs.get(ph.name, 0)),
                       "a": float(lp.get("a", 0)), "b": float(lp.get("b", 0)), "c": float(lp.get("c", 0)),
                       "scale": float(result.phase_scale(i))})
    return {"index": index, "label": win.labels[index] if index < len(win.labels) else str(index),
            "success": bool(result.success), "redchi": float(result.redchi),
            "elapsed": float(elapsed), "phases": phases}


def phase_fitter_commands(win) -> dict:
    """Build the remote command table for ``win``.

    Example::

        commands = phase_fitter_commands(window)
        commands["load_cifs"]("/data/cifs", 0.7293)
        commands["set_patterns"]([{"q": q, "intensity": y}], ["scan_1"])
        commands["fit_current"]()        # "running"; poll get_state, then get_results
    """
    fit_spins = {
        "lattice_pct": win.spn_lattice_pct, "q_shift": win.spn_qshift, "snip_width": win.spn_snip_width,
        "width_min": win.spn_width_min, "width_max": win.spn_width_max,
        "min_intensity": win.spn_min_intensity, "max_nfev": win.spn_max_nfev,
    }
    fit_combos = {
        "profile": win.cmb_profile, "prefit_bg": win.cmb_prefit_bg, "fit_bg": win.cmb_fit_bg,
        "texture": win.cmb_texture, "amorphous": win.cmb_amorphous,
    }
    fit_checks = {
        "caglioti": win.chk_caglioti, "lock_cross": win.chk_lock_cross,
        "sequential": win.chk_sequential, "fast_fit": win.chk_fast_fit,
    }
    path_fields = {
        "data_dir": win.txt_data_dir, "poni": win.txt_poni, "mask": win.txt_mask,
        "cif_dir": win.txt_cif_dir, "substrate": win.txt_substrate, "tif_pattern": win.txt_tif_pattern,
    }

    def get_fit_params():
        """Return every fit setting shown in the Fit Settings panel."""
        return {**{k: s.value() for k, s in fit_spins.items()},
                **{k: c.currentText() for k, c in fit_combos.items()},
                **{k: c.isChecked() for k, c in fit_checks.items()}}

    def get_state():
        """Return paths, wavelength, phases, patterns, fit settings, busy flags, fitted indices and live status."""
        return {
            "paths": {k: w.text() for k, w in path_fields.items()},
            "wavelength_A": win.wavelength_A,
            "phases": [{"name": ph.name, "selected": win.phase_checkboxes[ph.name].isChecked()}
                       for ph in win.phases if ph.name in win.phase_checkboxes],
            "phases_loading": win._phases_loading,
            "patterns": list(win.labels),
            "current_pattern": win.cmb_pattern.currentIndex(),
            "has_template": win.fit_background_template is not None,
            "fit_params": get_fit_params(),
            "busy": _busy(win),
            "fitted": sorted(win.results_cache),
            "progress": win.progress_bar.value(),
            "watching": win.chk_watch.isChecked(),
            "live_connected": win._live_connected,
            "live_status": win.lbl_live_status.text(),
            "live_frames": len(win._live_history),
            "auto_fit": win.chk_auto_fit.isChecked(),
            "status": win.statusBar().currentMessage(),
        }

    def set_paths(data_dir: str | None = None, poni: str | None = None, mask: str | None = None,
                  cif_dir: str | None = None, substrate: str | None = None, tif_pattern: str | None = None):
        """Fill the File Mode path fields; omitted fields are left unchanged."""
        given = dict(data_dir=data_dir, poni=poni, mask=mask, cif_dir=cif_dir,
                     substrate=substrate, tif_pattern=tif_pattern)
        for key, value in given.items():
            if value is not None:
                path_fields[key].setText(value)
        return {k: w.text() for k, w in path_fields.items()}

    def auto_detect_paths(data_dir: str):
        """Set Data Dir and auto-fill CIF/PONI/mask/substrate from its standard subfolders."""
        win.txt_data_dir.setText(_existing(data_dir, "data directory", is_dir=True))
        win._auto_detect_paths(Path(data_dir))
        return {k: w.text() for k, w in path_fields.items()}

    def load_cifs(cif_dir: str, wavelength_A: float):
        """Load every CIF in ``cif_dir`` as phases at ``wavelength_A`` (Å) in the background; returns "loading"."""
        _existing(cif_dir, "CIF directory", is_dir=True)
        if not list(Path(cif_dir).glob("*.cif")):
            raise FileNotFoundError(f"no .cif files in {cif_dir}")
        if wavelength_A <= 0:
            raise ValueError("wavelength_A must be positive")
        if _busy(win):
            raise ValueError("a load, integration or fit is already running")
        win.txt_cif_dir.setText(cif_dir)
        win._load_phases_async(cif_dir, wavelength_A)
        return "loading"

    def load_and_integrate():
        """Load CIFs (PONI wavelength) and integrate the TIFs in Data Dir in the background; returns "running"."""
        _existing(win.txt_data_dir.text(), "data directory", is_dir=True)
        _existing(win.txt_poni.text(), "PONI file")
        _existing(win.txt_cif_dir.text(), "CIF directory", is_dir=True)
        if _busy(win) or win._live_connected:
            raise ValueError("busy or connected to live mode; wait or disconnect first")
        win.load_and_integrate()
        return "running"

    def set_patterns(patterns: list, labels: list | None = None):
        """Show 1D patterns given as [{"q": [...], "intensity": [...], "sigma": [...] (optional)}]; clears fits."""
        if win._live_connected:
            raise ValueError("disconnect live mode first")
        built = []
        for i, p in enumerate(patterns):
            q, y = np.asarray(p["q"], dtype=float), np.asarray(p["intensity"], dtype=float)
            if q.ndim != 1 or q.shape != y.shape or q.size < 2:
                raise ValueError(f"pattern {i}: q and intensity must be equal-length 1D lists")
            sigma = p.get("sigma")
            built.append((q, y, None if sigma is None else np.asarray(sigma, dtype=float)))
        if labels is not None and len(labels) != len(built):
            raise ValueError(f"got {len(labels)} labels for {len(built)} patterns")
        win.set_patterns(built, labels)
        return list(win.labels)

    def select_pattern(index: int):
        """Show pattern ``index`` with its fit, if any."""
        if not 0 <= index < win.cmb_pattern.count():
            raise IndexError(f"no pattern {index}; there are {win.cmb_pattern.count()}")
        win.cmb_pattern.setCurrentIndex(index)
        return win.cmb_pattern.currentText()

    def get_pattern(index: int | None = None):
        """Return q, intensity and label of pattern ``index`` (default: current)."""
        idx = win.cmb_pattern.currentIndex() if index is None else index
        if not 0 <= idx < len(win.patterns):
            raise IndexError(f"no pattern {idx}; there are {len(win.patterns)}")
        q, y = win.patterns[idx][0], win.patterns[idx][1]
        return {"index": idx, "label": win.labels[idx], "q": q, "intensity": y}

    def select_phases(names: list, selected: bool = True):
        """Check (or uncheck with ``selected=False``) the named phases."""
        unknown = [n for n in names if n not in win.phase_checkboxes]
        if unknown:
            raise LookupError(f"unknown phases {unknown}; loaded: {list(win.phase_checkboxes)}")
        for n in names:
            win.phase_checkboxes[n].setChecked(selected)
        return [ph.name for ph in win.selected_phases]

    def select_all_phases(selected: bool = True):
        """Check (or uncheck) every loaded phase, like the All/None buttons."""
        win._set_all_phase_checks(selected)
        return [ph.name for ph in win.selected_phases]

    def set_fit_params(**params):
        """Set Fit Settings by name (see get_fit_params for keys and current values)."""
        known = set(fit_spins) | set(fit_combos) | set(fit_checks)
        unknown = sorted(set(params) - known)
        if unknown:
            raise ValueError(f"unknown fit params {unknown}; choose from {sorted(known)}")
        for key, value in params.items():
            if key in fit_spins:
                _set_spin(fit_spins[key], value, key)
            elif key in fit_combos:
                _set_combo(fit_combos[key], value)
            else:
                fit_checks[key].setChecked(bool(value))
        return get_fit_params()

    def load_config(path: str):
        """Apply a saved FitConfig JSON file to the Fit Settings panel."""
        win._apply_config(FitConfig.load(_existing(path, "config file")))
        return get_fit_params()

    def save_config(path: str):
        """Save the current fit settings and selected phases as a FitConfig JSON file at ``path``."""
        if not Path(path).parent.is_dir():
            raise FileNotFoundError(f"folder not found: {Path(path).parent}")
        win._build_config().save(path)
        return path

    def _check_can_fit():
        if _busy(win):
            raise ValueError("a load, integration or fit is already running")
        if win._live_connected:
            raise ValueError("live mode fits frames automatically; disconnect first")
        if not win.patterns:
            raise ValueError("no patterns loaded; call set_patterns or load_and_integrate")
        if not win.selected_phases:
            raise ValueError("no phases selected; call load_cifs and select_phases")

    def fit_current(index: int | None = None):
        """Fit pattern ``index`` (default: current) in the background; returns "running"."""
        _check_can_fit()
        if index is not None:
            select_pattern(index)
        win.fit_current()
        return "running"

    def fit_all():
        """Fit every pattern in the background (clears previous fits); returns "running"."""
        _check_can_fit()
        if win.chk_watch.isChecked():
            raise ValueError("watch mode is on; Fit All toggles watch fitting there — stop_watch first")
        win.fit_all()
        return "running"

    def get_results(index: int | None = None):
        """Return fit results (redchi, phase fractions, lattice a/b/c, scale) for ``index``, or all fitted patterns."""
        if index is not None:
            return _result_info(win, index)
        return [_result_info(win, i) for i in sorted(win.results_cache)]

    def get_live_history():
        """Return the live-mode fit history: frame, phase fractions, redchi, elapsed."""
        return [{"frame": h["frame"], "fractions": {k: float(v) for k, v in h["fracs"].items()},
                 "redchi": float(h["redchi"]), "elapsed": float(h["elapsed"])} for h in win._live_history]

    def set_live_options(pv_address: str | None = None, auto_fit: bool | None = None,
                         max_history: int | None = None):
        """Set the live PV address, auto-fit and max history; does not connect."""
        if pv_address is not None:
            if win._live_connected:
                raise ValueError("disconnect before changing the PV address")
            win.txt_pv_address.setText(pv_address)
        if auto_fit is not None:
            win.chk_auto_fit.setChecked(auto_fit)
        if max_history is not None:
            _set_spin(win.spn_max_history, max_history, "max_history")
        return {"pv_address": win.txt_pv_address.text(), "auto_fit": win.chk_auto_fit.isChecked(),
                "max_history": win.spn_max_history.value()}

    def disconnect_live():
        """Stop monitoring the live stream and clear live patterns/fits from the view."""
        if not win._live_connected:
            raise ValueError("not connected to a live stream")
        win._disconnect_live()
        return "disconnected"

    def stop_watch():
        """Turn off watch-for-new-data mode."""
        win.chk_watch.setChecked(False)
        return "stopped"

    return {
        "get_state": get_state,
        "get_fit_params": get_fit_params,
        "set_paths": set_paths,
        "auto_detect_paths": auto_detect_paths,
        "load_cifs": load_cifs,
        "load_and_integrate": load_and_integrate,
        "set_patterns": set_patterns,
        "select_pattern": select_pattern,
        "get_pattern": get_pattern,
        "select_phases": select_phases,
        "select_all_phases": select_all_phases,
        "set_fit_params": set_fit_params,
        "load_config": load_config,
        "save_config": save_config,
        "fit_current": fit_current,
        "fit_all": fit_all,
        "get_results": get_results,
        "get_live_history": get_live_history,
        "set_live_options": set_live_options,
        "disconnect_live": disconnect_live,
        "stop_watch": stop_watch,
    }
