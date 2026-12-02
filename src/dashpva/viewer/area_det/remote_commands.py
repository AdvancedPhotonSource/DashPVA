"""Commands the MCP server can run on an open Area Detector viewer; each one calls an existing viewer method or widget."""

from PyQt5.QtWidgets import QDockWidget


def _set_spin(spin, value):
    if not spin.minimum() <= value <= spin.maximum():
        raise ValueError(f"value must be {spin.minimum()}..{spin.maximum()}")
    spin.setValue(value)
    return spin.value()


def _set_combo(combo, name):
    names = [combo.itemText(i) for i in range(combo.count())]
    if name not in names:
        raise ValueError(f"unknown choice {name!r}; choose from {names}")
    combo.setCurrentText(name)
    return name


def _manual_entry(win, key):
    entry = next((e for e in win.manual_rois if e['key'] == key), None)
    if entry is None:
        raise LookupError(f"no manual ROI {key!r}; there are {[e['key'] for e in win.manual_rois]}")
    return entry


def _manual_info(win, entry):
    state = win._roi_state(entry['roi'])
    return {"key": entry['key'], "x": state['pos'][0], "y": state['pos'][1],
            "w": state['size'][0], "h": state['size'][1], "angle": state['angle']}


def area_det_commands(win) -> dict:
    """Build the remote command table for ``win``.

    Example::

        commands = area_det_commands(window)
        commands["set_channel"]("s6lambda1:Pva1:Image")
        commands["start_live_view"]()
        commands["set_log_scale"](True)
        key = commands["add_manual_roi"]()
    """

    def get_state():
        """Return the channel, connection, image shape, display settings, mask, and ROI counts."""
        reader = win.reader
        channel = getattr(reader, "channel", None)
        return {
            "channel": win._input_channel,
            "running": win._running,
            "connected": bool(channel is not None and channel.isMonitorActive()),
            "shape": list(win.image.shape) if win.image is not None else None,
            "frames_received": getattr(reader, "frames_received", 0),
            "frames_missed": getattr(reader, "frames_missed", 0),
            "plot_rate_hz": win.plotting_frequency.value(),
            "log_scale": win.log_image.isChecked(),
            "frozen": win.freeze_image.isChecked(),
            "transposed": win.chk_transpose.isChecked(),
            "pixel_ordering": "C" if win.rbtn_C.isChecked() else "F",
            "rotation": win.rot_num,
            "autoscale": win.chk_autoscale.isChecked(),
            "levels": [win.min_setting_val.value(), win.max_setting_val.value()],
            "threshold": win.chk_threshold.isChecked(),
            "apply_mask": win.chk_apply_mask.isChecked(),
            "mask_path": win.mask_manager.mask_path,
            "masked_pixels": win.mask_manager.num_masked_pixels,
            "show_rois": win.display_rois.isChecked(),
            "epics_rois": sorted(win._roi_overlays),
            "manual_rois": [e['key'] for e in win.manual_rois],
            "hkl_enabled": not win.stop_hkl.isChecked(),
        }

    def set_channel(channel: str):
        """Set the detector PVA channel used by the next start_live_view."""
        if not channel.strip():
            raise ValueError("channel must not be empty")
        win.pv_prefix.setText(channel.strip())
        return win._input_channel

    def start_live_view():
        """Connect the viewer's read-only monitor to the current channel (reconnects if running)."""
        win.start_live_view_clicked()
        return get_state()

    def stop_live_view():
        """Stop the viewer's monitor on the channel; the detector itself is not touched."""
        win.stop_live_view_clicked()
        return get_state()

    def set_plot_rate(hz: int):
        """Set the display refresh rate in Hz."""
        return _set_spin(win.plotting_frequency, hz)

    def set_log_scale(enabled: bool):
        """Show the image on a log10 intensity scale (True) or linear (False)."""
        if win.log_image.isChecked() != bool(enabled):
            win.log_image.click()
        return win.log_image.isChecked()

    def set_freeze(enabled: bool):
        """Freeze (True) or resume (False) the displayed image; frames keep arriving."""
        win.freeze_image.setChecked(bool(enabled))
        return win.freeze_image.isChecked()

    def set_transpose(enabled: bool):
        """Transpose the displayed image."""
        win.chk_transpose.setChecked(bool(enabled))
        return win.chk_transpose.isChecked()

    def set_pixel_ordering(order: str):
        """Set the pixel ordering of incoming frames: "C" or "F"."""
        buttons = {"C": win.rbtn_C, "F": win.rbtn_F}
        if order not in buttons:
            raise ValueError("order must be 'C' or 'F'")
        buttons[order].click()
        return order

    def rotate():
        """Rotate the displayed image a further 90 degrees counter-clockwise; returns the quarter-turn count."""
        win.rotate90degCCW.click()
        return win.rot_num

    def set_autoscale(enabled: bool):
        """Turn sampled 5-95% autoscaling of the intensity levels on or off."""
        win.chk_autoscale.setChecked(bool(enabled))
        return win.chk_autoscale.isChecked()

    def set_levels(vmin: float, vmax: float):
        """Set fixed intensity levels; turns autoscale off."""
        if vmin >= vmax:
            raise ValueError("vmin must be less than vmax")
        win.chk_autoscale.setChecked(False)
        _set_spin(win.min_setting_val, vmin)
        _set_spin(win.max_setting_val, vmax)
        win.update_min_max_setting()
        return [win.min_setting_val.value(), win.max_setting_val.value()]

    def set_threshold(enabled: bool):
        """Clip pixels to the data-type range (auto threshold)."""
        win.chk_threshold.setChecked(bool(enabled))
        return win.chk_threshold.isChecked()

    def set_apply_mask(enabled: bool):
        """Apply the loaded mask to the displayed image."""
        win.chk_apply_mask.setChecked(bool(enabled))
        return win.chk_apply_mask.isChecked()

    def set_hkl_enabled(enabled: bool):
        """Keep the HKL readout updating (True) or freeze it (False)."""
        win.stop_hkl.setChecked(not enabled)
        return not win.stop_hkl.isChecked()

    def pixel_value(x: int, y: int):
        """Return the displayed pixel value (and H, K, L when available) at image index (x, y)."""
        image = win.image
        if image is None:
            raise ValueError("no image shown; start live view first")
        if not (0 <= x < image.shape[0] and 0 <= y < image.shape[1]):
            raise IndexError(f"pixel must be inside {list(image.shape[:2])}")
        out = {"x": x, "y": y, "value": float(image[x][y])}
        if win.qx is not None and len(win.qx) > 0:
            out.update(h=float(win.qx[x][y]), k=float(win.qy[x][y]), l=float(win.qz[x][y]))
        return out

    def set_show_rois(enabled: bool):
        """Show or hide every ROI box on the image (view only)."""
        win.display_rois.setChecked(bool(enabled))
        return win.display_rois.isChecked()

    def set_roi_visible(index: int, visible: bool):
        """Show or hide EPICS ROI ``index`` (1-4) on the image (view only)."""
        if not 1 <= index <= len(win.chk_show_roi):
            raise IndexError(f"ROI index must be 1..{len(win.chk_show_roi)}")
        win.chk_show_roi[index - 1].setChecked(bool(visible))
        return win.chk_show_roi[index - 1].isChecked()

    def list_rois():
        """List the detector (EPICS) ROI boxes and the manual ROI boxes with their geometry."""
        epics = []
        for name, roi in sorted(win._roi_overlays.items()):
            pos, size = roi.pos(), roi.size()
            epics.append({"name": name, "x": float(pos[0]), "y": float(pos[1]),
                          "w": float(size[0]), "h": float(size[1])})
        return {"epics": epics, "manual": [_manual_info(win, e) for e in win.manual_rois]}

    def roi_stats():
        """Return the cached Total/Min/Max/Sigma/Mean stats for the detector Stats1-5 and manual ROIs."""
        reader = win.reader
        if reader is None:
            raise ValueError("no live view; start live view first")
        win._update_manual_roi_stats(force=True)
        prefix = reader.pva_prefix
        groups = [*win.STATS_GROUPS, *(e['key'] for e in win.manual_rois)]
        fields = (*win.STATS_FIELDS, *win._MANUAL_COM_FIELDS)
        out = {}
        for group in groups:
            values = {f: win.stats_data[f"{prefix}:{group}:{f}"] for f in fields
                      if f"{prefix}:{group}:{f}" in win.stats_data}
            if values:
                out[group] = values
        return out

    def add_manual_roi():
        """Add a manual ROI box (M1-M5) at the image centre; returns its key."""
        if win._next_manual_slot() is None:
            raise ValueError(f"all {win.MAX_MANUAL_ROIS} manual ROIs are in use")
        key = win.add_manual_roi()
        if key is None:
            raise ValueError("no image shown; start live view first")
        return _manual_info(win, _manual_entry(win, key))

    def set_manual_roi(key: str, x: float, y: float, w: float, h: float, angle: float = 0.0):
        """Move/resize/rotate manual ROI ``key`` (e.g. "Manual1") in image pixels."""
        if w <= 0 or h <= 0:
            raise ValueError("w and h must be positive")
        entry = _manual_entry(win, key)
        entry['roi'].setState({'pos': [float(x), float(y)], 'size': [float(w), float(h)],
                               'angle': float(angle)})
        win._update_manual_roi_stats(force=True)
        return _manual_info(win, entry)

    def remove_manual_roi(key: str):
        """Remove manual ROI ``key`` from the view and forget its saved box; no files are deleted."""
        _manual_entry(win, key)
        win.remove_manual_roi(key)
        return [e['key'] for e in win.manual_rois]

    def show_roi_stats_panel():
        """Show the ROI stats and plots panel inside the ROI dock."""
        if win.reader is None:
            raise ValueError("no live view; start live view first")
        win._embed_roi_stats()
        return True

    def set_waterfall(source: str | None = None, direction: str | None = None, depth: int | None = None):
        """Set the waterfall dock's ROI source, averaging direction ("Horizontal"/"Vertical") and frame depth."""
        dock = win.waterfall_dock
        if source is not None:
            _set_combo(dock.roi_combo, source)
        if direction is not None:
            _set_combo(dock.direction_combo, direction)
        if depth is not None:
            _set_spin(dock.depth_spin, depth)
        return {"source": dock.roi_combo.currentText(), "direction": dock.direction_combo.currentText(),
                "depth": dock.depth_spin.value()}

    def clear_waterfall():
        """Clear the waterfall dock's stacked frames (view only)."""
        win.waterfall_dock.btn_clear.click()
        return True

    def set_beam_fit(model: str | None = None, frame_bin: int | None = None, autofit: bool | None = None):
        """Set the beam-fit dock's peak model, frame bin and auto-fit switch."""
        dock = win.beam_fit_dock
        if model is not None:
            _set_combo(dock.model_combo, model)
        if frame_bin is not None:
            _set_spin(dock.bin_spin, frame_bin)
        if autofit is not None:
            dock.chk_autofit.setChecked(bool(autofit))
        return {"model": dock.model_combo.currentText(), "frame_bin": dock.bin_spin.value(),
                "autofit": dock.chk_autofit.isChecked()}

    def clear_beam_fit():
        """Clear the beam-fit dock's profiles and fit results (view only)."""
        win.beam_fit_dock.btn_clear.click()
        return True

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

    def reset_layout():
        """Put every dock back in its default place."""
        win._reset_layout()
        return list_docks()

    return {f.__name__: f for f in (
        get_state, set_channel, start_live_view, stop_live_view, set_plot_rate, set_log_scale,
        set_freeze, set_transpose, set_pixel_ordering, rotate, set_autoscale, set_levels,
        set_threshold, set_apply_mask, set_hkl_enabled, pixel_value, set_show_rois, set_roi_visible,
        list_rois, roi_stats, add_manual_roi, set_manual_roi, remove_manual_roi, show_roi_stats_panel,
        set_waterfall, clear_waterfall, set_beam_fit, clear_beam_fit, list_docks, show_dock, reset_layout,
    )}
