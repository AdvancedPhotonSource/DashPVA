"""Commands the MCP server can run on an open RSM Volume Builder; each one drives existing dialog widgets and methods."""

import os

from PyQt5.QtCore import Qt

from dashpva.utils.rsm_gridder import RSMMergeError, ensure_memory_available


def _check_spin(spin, value, name):
    if not spin.minimum() <= value <= spin.maximum():
        raise ValueError(f"{name} must be {spin.minimum()}..{spin.maximum()}")


def rsmgrid_commands(win) -> dict:
    """Build the remote command table for an ``RSMGridBuilderDialog``.

    Example::

        commands = rsmgrid_commands(dialog)
        commands["add_files"](["/data/scan_001.h5", "/data/scan_002.h5"])
        commands["set_resolution"](nx=100, ny=120, nz=80)
        commands["set_output"]("/data/rsm_volume.h5")
        commands["start_build"]()
        commands["get_state"]()["running"]
    """
    last_result = {"success": None, "message": None}

    def _files_changed():
        win._refresh_monitors()
        win._refresh_detector_shapes()
        win._update_memory_estimate()
        return win._filenames()

    def _on_finished(success, message):
        last_result.update(success=success, message=message)
        win._append_log(message)
        win.btn_start.setEnabled(True)
        win.btn_cancel.setEnabled(False)
        if win.worker is not None:
            win.worker.wait()
            win.worker = None

    def get_state():
        """Return the scan files, grid settings, output path, memory estimate, build progress and last result."""
        dims = win._grid_dims()
        bounds = win._fixed_bounds()
        output = win.txt_output_file.text().strip()
        return {
            "files": win._filenames(),
            "grid": list(dims),
            "per_axis": win._per_axis(),
            "auto_range": bounds is None,
            "bounds": {axis: [low.value(), high.value()] for axis, (low, high) in win._range_boxes.items()},
            "use_mask": win.chk_use_mask.isChecked(),
            "mask_transposed": win.chk_mask_transposed.isChecked(),
            "monitor": win.cmb_monitor.currentText(),
            "monitors": [win.cmb_monitor.itemText(i) for i in range(win.cmb_monitor.count())],
            "output": output,
            "memory_estimate": win.lbl_memory_estimate.text(),
            "running": win.worker is not None,
            "progress": [win.progress_bar.value(), win.progress_bar.maximum()],
            "last_success": last_result["success"],
            "last_message": last_result["message"],
            "result_available": bool(last_result["success"]) and os.path.isfile(output),
            "log": win.txt_log.toPlainText(),
        }

    def add_files(paths: list[str]):
        """Add scan HDF5 files to the list (duplicates are ignored); returns the file list."""
        missing = [p for p in paths if not os.path.isfile(p)]
        if missing:
            raise FileNotFoundError(f"not files: {missing}")
        existing = set(win._filenames())
        for path in paths:
            if path not in existing:
                win.lst_files.addItem(path)
                existing.add(path)
        return _files_changed()

    def remove_file(path: str):
        """Remove a scan file from the dialog's list only; the file on disk is never touched. Returns the file list."""
        items = win.lst_files.findItems(path, Qt.MatchExactly)
        if not items:
            raise LookupError(f"{path!r} is not in the list; files are {win._filenames()}")
        win.lst_files.clearSelection()
        for item in items:
            item.setSelected(True)
        win._remove_selected_file()
        return win._filenames()

    def set_resolution(n: int | None = None, nx: int | None = None, ny: int | None = None, nz: int | None = None):
        """Set voxel counts: ``n`` for a cube, or ``nx``/``ny``/``nz`` for per-axis counts; returns the grid."""
        per_axis = (nx, ny, nz)
        if (n is None) == all(v is None for v in per_axis):
            raise ValueError("give either n, or nx/ny/nz")
        if n is not None:
            _check_spin(win.spn_resolution, n, "n")
            win.chk_per_axis.setChecked(False)
            win.spn_resolution.setValue(n)
        else:
            spins = [(spin, value, name) for spin, value, name in
                     zip((win.spn_nx, win.spn_ny, win.spn_nz), per_axis, ("nx", "ny", "nz")) if value is not None]
            for spin, value, name in spins:
                _check_spin(spin, value, name)
            win.chk_per_axis.setChecked(True)
            for spin, value, _name in spins:
                spin.setValue(value)
        return list(win._grid_dims())

    def set_bounds(auto: bool = False, h: list[float] | None = None, k: list[float] | None = None,
                   l: list[float] | None = None):  # noqa: E741
        """Use the data's full HKL range (``auto=True``) or a fixed [min, max] box per axis; returns the bounds."""
        pairs = {axis: pair for axis, pair in zip(win._range_boxes, (h, k, l)) if pair is not None}
        for axis, pair in pairs.items():
            if len(pair) != 2 or pair[1] <= pair[0]:
                raise ValueError(f"{axis} must be [min, max] with max > min")
            low, high = win._range_boxes[axis]
            _check_spin(low, pair[0], f"{axis} min")
            _check_spin(high, pair[1], f"{axis} max")
        win.chk_auto_range.setChecked(auto)
        if auto:
            return None
        for axis, (lo, hi) in pairs.items():
            low, high = win._range_boxes[axis]
            low.setValue(lo)
            high.setValue(hi)
        return {axis: [low.value(), high.value()] for axis, (low, high) in win._range_boxes.items()}

    def set_options(use_mask: bool | None = None, mask_transposed: bool | None = None, monitor: str | None = None):
        """Set masking, mask transposition and the monitor normalization channel ('(none)' for none)."""
        if monitor is not None:
            names = [win.cmb_monitor.itemText(i) for i in range(win.cmb_monitor.count())]
            if monitor not in names:
                raise ValueError(f"unknown monitor {monitor!r}; choose from {names}")
            win.cmb_monitor.setCurrentText(monitor)
        if use_mask is not None:
            win.chk_use_mask.setChecked(use_mask)
        if mask_transposed is not None:
            win.chk_mask_transposed.setChecked(mask_transposed)
        return {"use_mask": win.chk_use_mask.isChecked(),
                "mask_transposed": win.chk_mask_transposed.isChecked(),
                "monitor": win.cmb_monitor.currentText()}

    def set_output(path: str):
        """Set the output HDF5 path the volume is written to when the build finishes."""
        if not path.strip():
            raise ValueError("output path is empty")
        win.txt_output_file.setText(path)
        return win.txt_output_file.text()

    def memory_estimate():
        """Return the estimated peak RAM and output size in bytes for the current grid and files."""
        try:
            estimate = win._memory_estimate()
        except RSMMergeError as exc:
            raise ValueError(str(exc)) from exc
        return {"peak_bytes": estimate.peak_bytes, "output_bytes": estimate.output_bytes,
                "text": win.lbl_memory_estimate.text()}

    def start_build():
        """Start merging the listed files into the output volume in the background; poll get_state for progress."""
        if win.worker is not None:
            raise ValueError("a build is already running; cancel_build or wait")
        if not win._filenames():
            raise ValueError("no scan files; call add_files first")
        if not win.txt_output_file.text().strip():
            raise ValueError("no output path; call set_output first")
        if win._fixed_bounds() is not None:
            for axis, (low, high) in win._range_boxes.items():
                if high.value() <= low.value():
                    raise ValueError(f"{axis.upper()} max must be greater than {axis.upper()} min")
        try:
            ensure_memory_available(win._memory_estimate())
        except RSMMergeError as exc:
            raise ValueError(str(exc)) from exc
        last_result.update(success=None, message=None)
        win._start()
        win.worker.finished.disconnect(win._on_finished)
        win.worker.finished.connect(_on_finished)
        return "running; call get_state to see progress"

    def cancel_build():
        """Ask the running build to stop; it finishes with 'Cancelled by user.'."""
        if win.worker is None:
            raise ValueError("no build is running")
        win._cancel()
        return "cancelling"

    return {
        "get_state": get_state,
        "add_files": add_files,
        "remove_file": remove_file,
        "set_resolution": set_resolution,
        "set_bounds": set_bounds,
        "set_options": set_options,
        "set_output": set_output,
        "memory_estimate": memory_estimate,
        "start_build": start_build,
        "cancel_build": cancel_build,
    }

