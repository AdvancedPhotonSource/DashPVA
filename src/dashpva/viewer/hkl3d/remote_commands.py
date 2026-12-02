"""Commands the MCP server can run on an open HKL 3D viewer; each one calls an existing viewer method."""

from PyQt5.QtWidgets import QDockWidget


def hkl3d_commands(win) -> dict:
    """Build the remote command table for ``win`` (an ``HKLImageWindow``).

    Example::

        commands = hkl3d_commands(window)
        commands["set_channel"]("processor:1:analysis")
        commands["set_plot_mode"]("realtime")
        commands["connect"]()
        commands["set_levels"](vmin=0, vmax=500)
    """
    modes = {"gridded": win.plot_mode_dock.rb_gridded, "realtime": win.plot_mode_dock.rb_realtime,
             "per_frame": win.plot_mode_dock.rb_per_frame, "post_scan": win.plot_mode_dock.rb_post_scan}

    def _monitor_active():
        return bool(win.reader is not None and win.reader.channel.isMonitorActive())

    def get_state():
        """Return the channel, connection, plot mode, display settings, point count, and live-grid state."""
        return {
            "channel": win._input_channel,
            "connected": win._live_running,
            "monitor_active": _monitor_active(),
            "provider": win.provider_name.text(),
            "plot_mode": win.plot_mode_dock.current_mode,
            "frames_received": win.frames_received_val.text(),
            "missed_frames": win.missed_frames_val.text(),
            "levels": [win.sbox_min_intensity.value(), win.sbox_max_intensity.value()],
            "autoscale": win.stats_dock.autoscale.isChecked(),
            "opacity": [win.sbox_min_opacity.value(), win.sbox_max_opacity.value()],
            "log_scale": win.log_image.isChecked(),
            "points_shown": 0 if win.cloud is None else int(win.cloud.n_points),
            "grid": {"state": win.grid_dock._state, "frames_accepted": win.grid_dock._frames_accepted,
                     "volume_shown": win.grid_volume.actor is not None},
            "slice_window_open": bool(getattr(win, "slice_window", None) and win.slice_window.isVisible()),
        }

    def set_channel(name: str):
        """Set the PVA input channel to monitor; takes effect on the next connect."""
        if not name.strip():
            raise ValueError("channel name must not be empty")
        win.pv_prefix.setText(name.strip())
        return win._input_channel

    def connect(channel: str | None = None):
        """Start the viewer's read-only monitor on the input channel (optionally set ``channel`` first)."""
        if channel is not None:
            set_channel(channel)
        win.start_live_view_clicked()
        if not win._live_running:
            raise RuntimeError(f"could not connect to {win._input_channel!r}; see the viewer log")
        return get_state()

    def disconnect():
        """Stop the viewer's monitor on the input channel."""
        win.stop_live_view_clicked()
        return get_state()

    def set_plot_mode(mode: str):
        """Set the plot mode: gridded, realtime, per_frame, or post_scan."""
        if mode not in modes:
            raise ValueError(f"unknown mode {mode!r}; choose from {list(modes)}")
        if mode in ("per_frame", "post_scan"):
            win.plot_mode_dock.chk_advanced.setChecked(True)
        modes[mode].setChecked(True)
        return win.plot_mode_dock.current_mode

    def set_levels(vmin: float | None = None, vmax: float | None = None, autoscale: bool | None = None):
        """Set the intensity color range and/or turn live-grid autoscale on or off."""
        if vmin is not None:
            win.sbox_min_intensity.setValue(vmin)
        if vmax is not None:
            win.sbox_max_intensity.setValue(vmax)
        if vmin is not None or vmax is not None:
            win.update_intensity()
        if autoscale is not None:
            win.stats_dock.autoscale.setChecked(autoscale)
        return {"levels": [win.sbox_min_intensity.value(), win.sbox_max_intensity.value()],
                "autoscale": win.stats_dock.autoscale.isChecked()}

    def set_opacity(vmin: float | None = None, vmax: float | None = None):
        """Set the min/max opacity (0..1) of the point cloud and live-grid volume."""
        for value in (vmin, vmax):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError("opacity must be between 0 and 1")
        if vmin is not None:
            win.sbox_min_opacity.setValue(vmin)
        if vmax is not None:
            win.sbox_max_opacity.setValue(vmax)
        win.update_opacity()
        return [win.sbox_min_opacity.value(), win.sbox_max_opacity.value()]

    def set_log_scale(enabled: bool):
        """Turn the log intensity scale on or off."""
        win.log_image.setChecked(enabled)
        return win.log_image.isChecked()

    def set_camera(view: str):
        """Point the 3D camera: HK, KL, HL, iso, zoom_in, zoom_out, or reset (isometric and fit)."""
        p = win.plotter
        actions = {"reset": win.reset_camera, "iso": p.view_isometric, "HK": p.view_xy, "KL": p.view_yz,
                   "HL": p.view_xz, "zoom_in": lambda: p.camera.zoom(1.25), "zoom_out": lambda: p.camera.zoom(0.8)}
        if view not in actions:
            raise ValueError(f"unknown view {view!r}; choose from {list(actions)}")
        actions[view]()
        p.render()
        return view

    def plot_cache():
        """Plot every frame cached for the current scan, like the Plot Cache button."""
        if win.reader is None:
            raise ValueError("not connected; call connect first")
        win.update_image_from_button()
        return get_state()["points_shown"]

    def save_cache():
        """Write the cached scan frames to the configured HDF5 output and clear the cache (needs the monitor stopped)."""
        if win.reader is None:
            raise ValueError("nothing cached; connect and collect a scan first")
        if _monitor_active():
            raise ValueError("stop the live view (disconnect) before saving the cache")
        win.trigger_save_caches()
        return "saving in the background"

    def open_slice_window():
        """Open the HKL 3D slice window on the current point cloud."""
        win.open_3d_slice_window()
        if getattr(win, "slice_window", None) is None:
            raise RuntimeError("the slice window failed to open; see the viewer log")
        return "opened"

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

    return {fn.__name__: fn for fn in (
        get_state, set_channel, connect, disconnect, set_plot_mode, set_levels, set_opacity, set_log_scale,
        set_camera, plot_cache, save_cache, open_slice_window, list_docks, show_dock)}
