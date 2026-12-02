"""Commands the MCP server can run on an open HDF5 Viewer; each one calls an existing viewer method."""

import os

import h5py
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QTreeWidgetItemIterator


def _items(win):
    it = QTreeWidgetItemIterator(win.tree_widget)
    while it.value():
        yield it.value()
        it += 1


def _item(win, path):
    if win.h5_file is None:
        raise ValueError("no file is open; call open_file first")
    for item in _items(win):
        if item.data(0, Qt.UserRole) == path:
            return item
    raise LookupError(f"{path!r} not found in {win.selected_file_path}; see file_tree")


def _set_combo(combo, name):
    names = [combo.itemText(i) for i in range(combo.count())]
    if name not in names:
        raise ValueError(f"unknown choice {name!r}; choose from {names}")
    combo.setCurrentText(name)
    return name


def _image_shown(win):
    return win.stacked_widget.currentWidget() is win.image_view and win.binned_data is not None


def _roi_info(win):
    if win.current_roi is None:
        return None
    pos, size = win.current_roi.pos(), win.current_roi.size()
    return {"x": float(pos[0]), "y": float(pos[1]), "w": float(size[0]), "h": float(size[1])}


def h5viewer_commands(win) -> dict:
    """Build the remote command table for an ``HDF5ImageViewer``.

    Example::

        commands = h5viewer_commands(window)
        commands["open_file"]("/data/scan_001.h5")
        commands["set_load_options"](start_frame=0, end_frame=50, downsample=2)
        commands["show_dataset"]("/data/scan_001.h5", "/entry/data/data")
        commands["draw_roi"](10, 20, 64, 64)
    """

    def open_file(path: str):
        """Open an HDF5 file read-only and show its tree (replaces the open file); returns the file."""
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        close_file()
        win.selected_file_path = path
        win.load_button.setEnabled(True)
        win.load_data()
        if win.h5_file is None:
            raise RuntimeError(win.status_label.text())
        return path

    def close_file():
        """Close the open file in the viewer only; the file on disk is untouched."""
        if win.h5_file is not None:
            win.h5_file.close()
            win.h5_file = None
        win.tree_widget.clear()
        win.current_h5_obj = win.selected_dataset_path = win.selected_file_path = None
        win.binned_data = None
        win.load_button.setEnabled(False)
        win.stacked_widget.setCurrentWidget(win.blank_widget)
        win.metadata_text.clear()
        return None

    def list_files():
        """List the open file (the viewer holds at most one)."""
        return [win.selected_file_path] if win.h5_file is not None else []

    def file_tree():
        """Return every group and dataset (with shape and dtype) in the open file's tree."""
        _item(win, "/")
        nodes = []
        for item in _items(win):
            path = item.data(0, Qt.UserRole)
            obj = win.h5_file[path]
            node = {"path": path, "kind": "dataset" if isinstance(obj, h5py.Dataset) else "group"}
            if isinstance(obj, h5py.Dataset):
                node.update(shape=list(obj.shape), dtype=str(obj.dtype))
            nodes.append(node)
        return nodes

    def select_dataset(path: str):
        """Select a tree node like a single click (sets frame/crop limits); returns its metadata text."""
        item = _item(win, path)
        win.tree_widget.setCurrentItem(item)
        win.on_item_clicked(item, 0)
        return win.metadata_text.toPlainText()

    def show_dataset(file: str, dataset: str, frame: int | None = None):
        """Load and show a dataset like a double-click (opens the file first if needed), using the load options."""
        if win.h5_file is None or win.selected_file_path != file:
            open_file(file)
        item = _item(win, dataset)
        if not isinstance(win.h5_file[dataset], h5py.Dataset):
            raise ValueError(f"{dataset!r} is a group, not a dataset")
        select_dataset(dataset)
        win.on_item_double_clicked(item, 0)
        if win.stacked_widget.currentWidget() is win.blank_widget:
            raise RuntimeError(win.status_label.text())
        if frame is not None:
            set_frame(frame)
        return get_state()

    def set_load_options(start_frame: int | None = None, end_frame: int | None = None,
                         downsample: int | None = None, crop: bool | None = None,
                         x_start: int | None = None, x_end: int | None = None,
                         y_start: int | None = None, y_end: int | None = None, reload: bool = False):
        """Set the frame range, downsample factor, and crop box used when a dataset is shown; reload=True reapplies them."""
        if downsample is not None:
            _set_combo(win.bin_combo, "1 (None)" if downsample == 1 else str(downsample))
        if crop is not None:
            win.enable_crop_checkbox.setChecked(crop)
        for spin, value in ((win.start_frame_spin, start_frame), (win.end_frame_spin, end_frame),
                            (win.x_start_spin, x_start), (win.x_end_spin, x_end),
                            (win.y_start_spin, y_start), (win.y_end_spin, y_end)):
            if value is not None:
                if not spin.minimum() <= value <= spin.maximum():
                    raise ValueError(f"{value} is outside {spin.minimum()}..{spin.maximum()}")
                spin.setValue(int(value))
        if reload:
            reload_dataset()
        return get_state()["load_options"]

    def reload_dataset():
        """Reload the shown dataset with the current load, threshold, and log settings."""
        if win.selected_dataset_path is None:
            raise ValueError("no dataset selected; call show_dataset first")
        win.load_and_display_dataset()
        return get_state()

    def get_state():
        """Return the open file, dataset, shown view, frame, display settings, load options, and ROI."""
        shown = win.stacked_widget.currentWidget()
        view = {win.image_view: "image", win.plot_widget: "plot"}.get(shown, "blank")
        data = win.binned_data if view == "image" else None
        return {
            "file": win.selected_file_path if win.h5_file is not None else None,
            "dataset": win.selected_dataset_path,
            "view": view,
            "shape": list(data.shape) if data is not None else None,
            "frame": win.image_view.currentIndex if data is not None else None,
            "frame_max": data.shape[0] - 1 if data is not None else None,
            "colormap": win.colormap_combo.currentText(),
            "levels": [win.vmin_spin.value(), win.vmax_spin.value()],
            "auto_levels": win.auto_linear_scale_checkbox.isChecked(),
            "log_scale": win.log_scale_checkbox.isChecked(),
            "threshold": {"enabled": win.chk_threshold.isChecked(), "auto": win.chk_threshold_auto.isChecked(),
                          "min": win.threshold_min_spin.value(), "max": win.threshold_max_spin.value()},
            "load_options": {"start_frame": win.start_frame_spin.value(), "end_frame": win.end_frame_spin.value(),
                             "downsample": int(win.bin_combo.currentText().split(" ")[0]),
                             "crop": win.enable_crop_checkbox.isChecked(),
                             "x": [win.x_start_spin.value(), win.x_end_spin.value()],
                             "y": [win.y_start_spin.value(), win.y_end_spin.value()]},
            "roi": _roi_info(win),
            "status": win.status_label.text(),
        }

    def set_frame(index: int):
        """Show frame ``index`` of the loaded frames (0 is the first loaded frame, not the file's frame 0)."""
        if not _image_shown(win):
            raise ValueError("no image dataset shown; call show_dataset first")
        last = win.binned_data.shape[0] - 1
        if not 0 <= index <= last:
            raise ValueError(f"frame must be 0..{last}")
        win.image_view.setCurrentIndex(index)
        return win.image_view.currentIndex

    def set_colormap(name: str):
        """Set the image colormap by name."""
        return _set_combo(win.colormap_combo, name)

    def set_levels(vmin: int | None = None, vmax: int | None = None, auto: bool | None = None):
        """Set the image Vmin/Vmax levels and/or turn Auto Linear Scale (5th-95th percentile) on or off."""
        if auto is not None:
            win.auto_linear_scale_checkbox.setChecked(auto)
        if vmin is not None:
            win.vmin_spin.setValue(int(vmin))
        if vmax is not None:
            win.vmax_spin.setValue(int(vmax))
        return {"levels": [win.vmin_spin.value(), win.vmax_spin.value()],
                "auto_levels": win.auto_linear_scale_checkbox.isChecked()}

    def set_log_scale(enabled: bool):
        """Turn the log scale on or off and redraw the shown dataset."""
        win.log_scale_checkbox.setChecked(enabled)
        if win.selected_dataset_path is not None and win.stacked_widget.currentWidget() is not win.blank_widget:
            win.load_and_display_dataset()
        return win.log_scale_checkbox.isChecked()

    def set_threshold(enabled: bool | None = None, auto: bool | None = None,
                      min: int | None = None, max: int | None = None):
        """Turn intensity thresholding on/off and set its min/max (setting min/max turns Auto off); redraws."""
        if enabled is not None:
            win.chk_threshold.setChecked(enabled)
        if auto is not None:
            win.chk_threshold_auto.setChecked(auto)
        if min is not None:
            win.threshold_min_spin.setValue(int(min))
        if max is not None:
            win.threshold_max_spin.setValue(int(max))
        return get_state()["threshold"]

    def draw_roi(x: float = 50, y: float = 50, w: float = 100, h: float = 100):
        """Draw the rectangular ROI at x, y with width w and height h (pixels), replacing any existing one."""
        if win.stacked_widget.currentWidget() is not win.image_view:
            raise ValueError("no image dataset shown; call show_dataset first")
        win.draw_roi()
        win.current_roi.setPos([x, y])
        win.current_roi.setSize([w, h])
        return _roi_info(win)

    def get_roi():
        """Return the ROI geometry, or None if no ROI is drawn."""
        return _roi_info(win)

    def clear_roi():
        """Remove the ROI from the image."""
        if win.current_roi is not None:
            win.image_view.removeItem(win.current_roi)
            win.current_roi = None
        return None

    return {fn.__name__: fn for fn in (
        open_file, close_file, list_files, file_tree, select_dataset, show_dataset, set_load_options,
        reload_dataset, get_state, set_frame, set_colormap, set_levels, set_log_scale, set_threshold,
        draw_roi, get_roi, clear_roi)}
