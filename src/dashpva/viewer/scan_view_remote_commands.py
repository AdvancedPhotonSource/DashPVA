"""Commands the MCP server can run on an open Scan Monitor; each one calls an existing ScanMonitorWindow method."""


def scan_view_commands(win) -> dict:
    """Build the remote command table for a ``ScanMonitorWindow``.

    Nothing here writes to EPICS; the window's stop-scan ``caput`` is deliberately not exposed.

    Example::

        commands = scan_view_commands(window)
        commands["connect"]("8idi:Pva1:Image")
        commands["set_save_targets"](write_temp=False, write_output=True)
        commands["get_state"]()["listening"]   # "00:12"
    """

    def get_state():
        """Return the channel, monitor/scan status, info-panel labels and save options."""
        reader = win.reader
        return {
            "channel": win.channel,
            "applied_channel": win.applied_channel,
            "connected": reader is not None,
            "scan_on": bool(win.scan_state),
            "frames_received": int(getattr(reader, "frames_received", 0) or 0) if reader else 0,
            "caching_mode": win.label_caching_mode.text(),
            "flag_pv": win.label_flag_pv.text(),
            "monitor_active": win.label_channel_active.text(),
            "listening": win.label_listening.text(),
            "is_caching": win.label_is_caching.text(),
            "scan_time": win.label_scan_time.text(),
            "last_scan": win.label_last_scan_date.text(),
            "file_output": win.label_file_output.text(),
            "write_temp": win.checkbox_write_temp.isChecked(),
            "write_output": win.checkbox_write_output.isChecked(),
            "save_folder": win.lineedit_save_folder.text(),
            "save_filename": win.lineedit_save_filename.text(),
            "warning": win.label_mode.text(),
        }

    def set_channel(channel: str):
        """Type a PVA channel name into the channel box (does not connect); returns it."""
        win.lineedit_channel.setText(channel)
        return win.channel

    def connect(channel: str = ""):
        """Start the read-only monitor on ``channel`` (or the current one), like pressing Apply."""
        if channel:
            win.lineedit_channel.setText(channel)
        if not win.channel:
            raise ValueError("no channel set; pass a channel or call set_channel first")
        win._on_apply_clicked()
        if win.reader is None:
            raise RuntimeError(f"could not start monitoring {win.channel!r}; see the viewer log")
        return get_state()

    def disconnect():
        """Stop the viewer's own monitor and worker threads; the beamline scan is untouched."""
        win._cleanup_existing_instances()
        win._update_info_display()
        return get_state()

    def set_save_targets(write_temp: bool = None, write_output: bool = None):
        """Tick or untick the temp-file and output-file save targets; omitted ones are left as is."""
        if write_temp is not None:
            win.checkbox_write_temp.setChecked(bool(write_temp))
        if write_output is not None:
            win.checkbox_write_output.setChecked(bool(write_output))
        return {"write_temp": win.checkbox_write_temp.isChecked(),
                "write_output": win.checkbox_write_output.isChecked(),
                "warning": win.label_mode.text()}

    def set_save_location(folder: str = None, filename: str = None):
        """Fill the Save folder / filename boxes used by the next save; omitted ones are left as is."""
        if folder is not None:
            win.lineedit_save_folder.setText(folder)
        if filename is not None:
            win.lineedit_save_filename.setText(filename)
        return {"folder": win.lineedit_save_folder.text(), "filename": win.lineedit_save_filename.text()}

    def refresh_save_location():
        """Re-read the save folder/filename from the file path/name PVs (read-only caget)."""
        win._refresh_save_fields()
        return {"folder": win.lineedit_save_folder.text(), "filename": win.lineedit_save_filename.text()}

    def save_now():
        """Write the cached scan frames to HDF5 now, using the save targets and location shown."""
        if win.h5_handler is None:
            raise ValueError("not connected; call connect first")
        win._trigger_automatic_save()
        return "save requested"

    def get_activity():
        """Return the activity graph: seconds since monitoring began and frames collected."""
        return {"seconds": list(win.graph_x), "frames": list(win.graph_y)}

    return {
        "get_state": get_state,
        "set_channel": set_channel,
        "connect": connect,
        "disconnect": disconnect,
        "set_save_targets": set_save_targets,
        "set_save_location": set_save_location,
        "refresh_save_location": refresh_save_location,
        "save_now": save_now,
        "get_activity": get_activity,
    }
