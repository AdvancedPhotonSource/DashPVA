"""Commands the MCP server can run on an open Workbench; each one calls an existing Workbench method."""

import os
from dataclasses import asdict

from PyQt5.QtWidgets import QDockWidget

from dashpva.utils.peak_fit import fit_profile
from dashpva.utils.stats_analysis import calculate_1d_analysis


def _roi(win, index):
    rois = win.roi_manager.rois
    if not 0 <= index < len(rois):
        raise IndexError(f"no ROI {index}; there are {len(rois)}")
    return rois[index]


def _roi_info(win, index):
    roi = _roi(win, index)
    pos, size = roi.pos(), roi.size()
    return {"index": index, "name": win.roi_manager.get_roi_name(roi),
            "x": float(pos[0]), "y": float(pos[1]), "w": float(size[0]), "h": float(size[1])}


def _plot_1d(win):
    if win._y_1d is None:
        raise ValueError("no 1D data shown; show a 1D dataset first")
    return win._x_1d, win._y_1d


def _set_combo(combo, name):
    names = [combo.itemText(i) for i in range(combo.count())]
    if name not in names:
        raise ValueError(f"unknown choice {name!r}; choose from {names}")
    combo.setCurrentText(name)
    return name


def _check_axis(axis, allowed=("H", "K", "L")):
    if axis not in allowed:
        raise ValueError(f"axis must be one of {list(allowed)}")


def _slice_tab(win):
    tab = win.tab_3d
    if tab._data_mode != 'points':
        raise ValueError("slice controls need an HKL point cloud in the 3D view; volumes have no slice plane")
    return tab


def workbench_commands(win) -> dict:
    """Build the remote command table for ``win``.

    Example::

        commands = workbench_commands(window)
        commands["open_file"]("/data/scan_001.h5")
        commands["show_dataset"]("/data/scan_001.h5", "/entry/data/data")
        commands["add_roi"](10, 20, 64, 64)
    """
    tab = win.tab_2d
    rm = win.roi_manager

    def open_file(path: str):
        """Open an HDF5 or image file in the data tree; returns the loaded files."""
        win.load_file_content(path)
        return win.session_paths()

    def open_folder(path: str):
        """Open a folder of HDF5/image files in the data tree; returns the loaded files."""
        win.load_folder_content(path)
        return win.session_paths()

    def list_files():
        """List the files and folders in the data tree, top to bottom."""
        return win.session_paths()

    def file_tree(path: str):
        """Return the groups and datasets (with shapes) inside an HDF5 file."""
        return win._inspect_hdf5_file(path)

    def show_dataset(file: str, dataset: str, frame: int | None = None):
        """Load a dataset like a double-click (opens the file first if needed); loads in the background."""
        if win._find_file_root(file) is None:
            win.load_file_content(file)
        win._populate_prepared_file(file)
        if win._find_dataset_item(file, dataset) is None:
            raise LookupError(f"dataset {dataset!r} not found in {file}")
        win.restore_session_view({"file": file, "dataset": dataset, "tab": None, "frame": frame})
        return "loading; call get_state to see when it is shown"

    def get_state():
        """Return the open file, dataset, frame, image shape, display settings, and ROI count."""
        data = win.current_2d_data
        timer = getattr(tab, "play_timer", None)
        return {
            **win.session_view(),
            "shape": list(data.shape) if data is not None else None,
            "frame_max": win.frame_spinbox.maximum(),
            "colormap": tab.cbColorMapSelect_2d.currentText(),
            "levels": [tab.sbVmin.value(), tab.sbVmax.value()],
            "auto_levels": tab.cbAutoLevels.isChecked(),
            "log_scale": tab.cbLogScale.isChecked(),
            "playing": bool(timer is not None and timer.isActive()),
            "roi_count": len(rm.rois),
            "plot_1d_length": None if win._y_1d is None else len(win._y_1d),
        }

    def set_frame(index: int):
        """Show frame ``index`` of the current 3D dataset."""
        spin = win.frame_spinbox
        if not spin.isEnabled():
            raise ValueError("the current dataset has no frames")
        if not spin.minimum() <= index <= spin.maximum():
            raise ValueError(f"frame must be {spin.minimum()}..{spin.maximum()}")
        spin.setValue(index)
        return spin.value()

    def play(fps: float | None = None):
        """Start frame playback, optionally at ``fps``."""
        if fps is not None:
            tab.sb_fps.setValue(fps)
        win.start_playback()
        return "playing"

    def pause():
        """Pause frame playback."""
        tab.pause_playback()
        return "paused"

    def set_colormap(name: str):
        """Set the 2D colormap by name."""
        return _set_combo(tab.cbColorMapSelect_2d, name)

    def set_levels(vmin: float | None = None, vmax: float | None = None, auto: bool | None = None):
        """Set the 2D intensity levels and/or turn auto-levels on or off."""
        if auto is not None:
            tab.cbAutoLevels.setChecked(auto)
        if vmin is not None:
            tab.sbVmin.setValue(vmin)
        if vmax is not None:
            tab.sbVmax.setValue(vmax)
        return {"levels": [tab.sbVmin.value(), tab.sbVmax.value()], "auto_levels": tab.cbAutoLevels.isChecked()}

    def set_log_scale(enabled: bool):
        """Turn the 2D log scale on or off."""
        tab.cbLogScale.setChecked(enabled)
        return tab.cbLogScale.isChecked()

    def add_roi(x: float, y: float, w: float, h: float):
        """Add a rectangular ROI at x, y with width w and height h (pixels)."""
        count = len(rm.rois)
        rm.create_and_add_roi()
        if len(rm.rois) == count:
            raise RuntimeError("load image data before adding an ROI")
        roi = rm.rois[-1]
        roi.setPos([x, y])
        roi.setSize([w, h])
        rm.show_roi_stats_for_roi(roi)
        return _roi_info(win, len(rm.rois) - 1)

    def list_rois():
        """List the ROIs with their index, name, and geometry."""
        return [_roi_info(win, i) for i in range(len(rm.rois))]

    def roi_stats(index: int):
        """Return sum, min, max, mean, std, and count inside ROI ``index`` on the current frame."""
        return {**_roi_info(win, index), "stats": rm.compute_roi_stats(rm.get_current_frame_data(), _roi(win, index))}

    def delete_roi(index: int):
        """Remove ROI ``index`` from the workspace only; a copy saved in the HDF5 file is kept."""
        rm.delete_roi(_roi(win, index), prompt=False)
        return list_rois()

    def save_roi(index: int, name: str | None = None):
        """Save ROI ``index`` into the current HDF5 file under /entry/data/rois (overwrites it if already saved)."""
        roi = _roi(win, index)
        source = rm.roi_source_by_id.get(id(roi), {})
        if isinstance(source.get('roi_dataset_path'), str):
            rm.save_roi(roi)
            return rm.get_roi_source(roi)
        file_path = win.current_file_path
        if not isinstance(file_path, str) or not file_path:
            raise ValueError("no HDF5 file is open")
        dataset_path = source.get('dataset_path')
        if not isinstance(dataset_path, str) or dataset_path.startswith('/entry/data/rois'):
            dataset_path = win.selected_dataset_path or '/entry/data/data'
        pos, size = roi.pos(), roi.size()
        geometry = (max(0, int(pos.x())), max(0, int(pos.y())), max(1, int(size.x())), max(1, int(size.y())))
        saved_path = rm._save_roi_geometry_to_file(file_path, dataset_path, name or rm.get_roi_name(roi), geometry)
        rm.roi_source_by_id[id(roi)] = {'file_path': os.path.abspath(file_path), 'dataset_path': dataset_path,
                                        'roi_dataset_path': saved_path}
        win.data_structure_dock.refresh_data_structure_display(file_path)
        return rm.get_roi_source(roi)

    def list_tabs():
        """List the analysis tabs and which one is shown."""
        tabs = win.tabWidget_analysis
        return {"tabs": [tabs.tabText(i) for i in range(tabs.count())], "current": tabs.tabText(tabs.currentIndex())}

    def set_tab(name: str):
        """Show the analysis tab called ``name`` (see list_tabs)."""
        tabs = win.tabWidget_analysis
        names = [tabs.tabText(i) for i in range(tabs.count())]
        if name not in names:
            raise ValueError(f"unknown tab {name!r}; choose from {names}")
        tabs.setCurrentIndex(names.index(name))
        return name

    def list_docks():
        """List the dock panels with their titles and whether each is shown."""
        return [{"title": d.windowTitle(), "visible": d.isVisible()} for d in win.findChildren(QDockWidget)]

    def show_dock(title: str, visible: bool = True):
        """Open (visible=True) or close (visible=False) the dock panel called ``title``."""
        docks = {d.windowTitle(): d for d in win.findChildren(QDockWidget)}
        if title not in docks:
            raise ValueError(f"unknown dock {title!r}; choose from {sorted(docks)}")
        docks[title].setVisible(visible)
        if visible:
            docks[title].raise_()
        return {"title": title, "visible": docks[title].isVisible()}

    def load_3d(file: str | None = None):
        """Load the current (or given) file into the 3D view; HKL scans render in the background."""
        if file and win._find_file_root(file) is None:
            win.load_file_content(file)
        elif file:
            win.current_file_path = file
        if not win.current_file_path:
            raise ValueError("no file is open; pass file=")
        win.tab_3d.load_data()
        return "loading; call get_3d_state to see when it is shown"

    def get_3d_state():
        """Return the 3D view's mode (volume/points), colormap, levels, visibility, and slice plane."""
        t = win.tab_3d
        state = {"mode": t._data_mode, "colormap": t.cb_colormap_3d.currentText(),
                 "levels": [t.sb_min_intensity_3d.value(), t.sb_max_intensity_3d.value()],
                 "show_points": t.cb_show_points.isChecked(), "show_slice": t.cb_show_slice.isChecked()}
        if t._data_mode == 'points':
            normal, origin = t.get_plane_state()
            state["slice"] = {"normal": normal, "origin": origin}
        return state

    def set_3d_colormap(name: str):
        """Set the 3D colormap by name."""
        return _set_combo(win.tab_3d.cb_colormap_3d, name)

    def set_3d_levels(vmin: float | None = None, vmax: float | None = None):
        """Set the 3D intensity range."""
        t = win.tab_3d
        if vmin is not None:
            t.sb_min_intensity_3d.setValue(vmin)
        if vmax is not None:
            t.sb_max_intensity_3d.setValue(vmax)
        t.update_intensity()
        return [t.sb_min_intensity_3d.value(), t.sb_max_intensity_3d.value()]

    def set_3d_visibility(points: bool | None = None, slice: bool | None = None):
        """Show or hide the 3D points/volume and the slice plane."""
        t = win.tab_3d
        if points is not None:
            t.cb_show_points.setChecked(points)
        if slice is not None:
            t.cb_show_slice.setChecked(slice)
        return {"show_points": t.cb_show_points.isChecked(), "show_slice": t.cb_show_slice.isChecked()}

    def set_3d_camera(view: str):
        """Point the 3D camera: HK, KL, HL, iso, slice (look along the slice normal), zoom_in, zoom_out, or reset."""
        t = win.tab_3d
        actions = {"zoom_in": t.zoom_in, "zoom_out": t.zoom_out, "reset": t.reset_camera,
                   "slice": t.view_slice_normal}
        if view in actions:
            actions[view]()
        elif view.lower() in ("hk", "kl", "hl", "iso", "xy", "yz", "xz"):
            t.set_camera_position(view)
        else:
            raise ValueError(f"unknown view {view!r}; choose HK, KL, HL, iso, {', '.join(actions)}")
        return view

    def set_slice(preset: str | None = None, normal: list[float] | None = None, origin: list[float] | None = None):
        """Set the 3D slice plane: preset HK/KL/HL, or an explicit normal and/or origin in HKL."""
        t = _slice_tab(win)
        if preset is not None:
            t.set_plane_preset(preset)
        if normal is not None or origin is not None:
            cur_normal, cur_origin = t.get_plane_state()
            t.set_plane_state(cur_normal if normal is None else normal, cur_origin if origin is None else origin)
        return get_3d_state()["slice"]

    def move_slice(axis: str = "normal", steps: int = 1):
        """Nudge the 3D slice along its normal or the H, K, or L axis by ``steps`` (negative moves back)."""
        _check_axis(axis, ("normal", "H", "K", "L"))
        t = _slice_tab(win)
        sign = 1 if steps > 0 else -1
        for _ in range(abs(steps)):
            if axis == "normal":
                t.nudge_along_normal(sign)
            else:
                t.nudge_along_axis(axis, sign)
        return get_3d_state()["slice"]

    def rotate_slice(axis: str, degrees: float):
        """Rotate the 3D slice plane about the H, K, or L axis."""
        _check_axis(axis)
        t = _slice_tab(win)
        t.rotate_about_axis(axis, degrees)
        return get_3d_state()["slice"]

    def get_1d_data(start: int = 0, stop: int | None = None):
        """Return x and y of the 1D plot, optionally only points start..stop."""
        x, y = _plot_1d(win)
        return {"length": len(y), "x": x[start:stop], "y": y[start:stop]}

    def set_1d_cursor(index: int):
        """Move the 1D cursor to point ``index``; returns its x and y."""
        x, y = _plot_1d(win)
        if not 0 <= index < len(y):
            raise ValueError(f"index must be 0..{len(y) - 1}")
        win.slider_1d.setValue(index)
        return {"index": index, "x": x[index], "y": y[index]}

    def analyze_1d():
        """Return peak, center of mass, and FWHM of the 1D plot."""
        return calculate_1d_analysis(*_plot_1d(win))

    def fit_1d(model: str = "gaussian", weights: str = "poisson"):
        """Fit a gaussian, lorentzian, or laplacian peak to the 1D plot."""
        fit = asdict(fit_profile(*_plot_1d(win), model, weights=weights))
        fit.pop("y_fit")
        return fit

    return {fn.__name__: fn for fn in (
        open_file, open_folder, list_files, file_tree, show_dataset, get_state, set_frame, play, pause,
        set_colormap, set_levels, set_log_scale, add_roi, list_rois, roi_stats, delete_roi,
        get_1d_data, set_1d_cursor, analyze_1d, fit_1d, save_roi, list_tabs, set_tab, list_docks, show_dock,
        load_3d, get_3d_state, set_3d_colormap, set_3d_levels, set_3d_visibility, set_3d_camera,
        set_slice, move_slice, rotate_slice)}
