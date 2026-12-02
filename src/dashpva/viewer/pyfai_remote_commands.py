"""Commands the MCP server can run on an open pyFAI 1D Reduction window; each one calls existing window state."""

import os

import pyFAI

_CALIBRATION_KEYS = ("dist", "poni1", "poni2", "rot1", "rot2", "rot3", "pixel1", "pixel2", "wavelength")


def _channel(win):
    channel = getattr(win, "channel", None)
    if channel is None:
        raise ValueError(f"not connected to PV {win.pv_address!r}")
    return channel


def pyfai_commands(win) -> dict:
    """Build the remote command table for a ``PyFAIAnalysisWindow``.

    Example::

        commands = pyfai_commands(window)
        commands["load_poni"]("/data/calib.poni")
        commands["set_mask"]("/data/mask.edf")
        commands["get_pattern"](q_min=1.0, q_max=4.0)
    """

    def get_state():
        """Return the PV, monitor/pause state, PONI, mask, thresholds, frame counts, and cache size."""
        channel = getattr(win, "channel", None)
        return {
            "pv_address": win.pv_address,
            "output_pv_address": win.output_pv_address,
            "monitoring": bool(channel is not None and channel.isMonitorActive()),
            "paused": win.paused,
            "poni_file": win.poni_file,
            "mask_file": win._mask_file,
            "mask_shape": None if win.mask is None else list(win.mask.shape),
            "threshold": {"enabled": win.threshold_enabled, "min": win.threshold_min, "max": win.threshold_max},
            "frame_count": win.frame_count,
            "cached_frames": len(win.integration_data),
            "max_frames": win.max_frames,
            "last_error": win.last_error_message,
        }

    def get_calibration():
        """Return the loaded PONI geometry (distance, PONI, rotations, pixel sizes, wavelength in m)."""
        if win.ai is None:
            raise ValueError("no calibration loaded; call load_poni first")
        return {"poni_file": win.poni_file, **{k: float(getattr(win.ai, k)) for k in _CALIBRATION_KEYS}}

    def load_poni(path: str):
        """Load a PONI calibration file like the Load PONI button (remembered as the last PONI)."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"no PONI file at {path}")
        win.ai = pyFAI.load(path)
        win.poni_file = path
        win.config["last_poni_file"] = path
        win.save_config()
        win.update_metadata()
        return get_calibration()

    def set_mask(path: str):
        """Load a mask (.npy, .edf, .tif) applied to every frame; it reloads when the file changes."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"no mask file at {path}")
        win._mask_file = path
        win._load_mask_file()
        if win.mask is None:
            raise ValueError(f"could not read a mask from {path}")
        return {"mask_file": path, "shape": list(win.mask.shape), "masked": int(win.mask.sum())}

    def clear_mask():
        """Stop applying the mask in this window; the mask file on disk is untouched."""
        win._mask_file = None
        win.mask = None
        win._mask_mtime = None
        return None

    def set_threshold(minimum: float | None = None, maximum: float | None = None):
        """Clip pixels below ``minimum`` up to it and zero pixels above ``maximum``; omit both to disable."""
        if (minimum is None) != (maximum is None):
            raise ValueError("give both minimum and maximum, or neither to disable")
        if maximum is not None and maximum <= minimum:
            raise ValueError("maximum must be greater than minimum")
        win.threshold_min, win.threshold_max = minimum, maximum
        win.threshold_enabled = maximum is not None and maximum > 0
        return get_state()["threshold"]

    def set_max_frames(count: int):
        """Set how many frames are cached for the waterfall and history."""
        spin = win.max_frames_spinbox
        if not spin.minimum() <= count <= spin.maximum():
            raise ValueError(f"count must be {spin.minimum()}..{spin.maximum()}")
        spin.setValue(count)
        return win.max_frames

    def set_paused(paused: bool):
        """Pause or resume integrating incoming frames, like the Pause button."""
        if win.paused != paused:
            win.toggle_pause()
        return win.paused

    def set_monitoring(enabled: bool):
        """Start or stop this window's read-only monitor on its input image PV."""
        channel = _channel(win)
        if enabled and not channel.isMonitorActive():
            channel.startMonitor()
        elif not enabled and channel.isMonitorActive():
            channel.stopMonitor()
        return channel.isMonitorActive()

    def get_pattern(frame: int = -1, q_min: float | None = None, q_max: float | None = None):
        """Return the integrated q (1/A), intensity and sigma of a cached frame (-1 = latest), optionally clipped to a q range."""
        cache = win.integration_data
        if not cache:
            raise ValueError("no integrated frames yet; wait for the PV to deliver an image")
        if not -len(cache) <= frame < len(cache):
            raise IndexError(f"no cached frame {frame}; there are {len(cache)}")
        q, intensity, sigma = cache[frame]
        keep = (q >= (q.min() if q_min is None else q_min)) & (q <= (q.max() if q_max is None else q_max))
        return {"frame": frame % len(cache), "length": int(keep.sum()),
                "q": q[keep], "intensity": intensity[keep], "sigma": sigma[keep]}

    def get_waterfall():
        """Return the waterfall as q values plus one intensity row per cached frame."""
        if not win.waterfall_data:
            raise ValueError("no integrated frames yet; wait for the PV to deliver an image")
        return {"q": win.q_values, "rows": len(win.waterfall_data), "intensity": win.waterfall_data}

    def save_plot(path: str):
        """Save the current-frame plot to an image file (PNG, PDF, SVG ... by extension); overwrites."""
        win.figure.savefig(path)
        return path

    def launch_phase_fitter():
        """Open the Phase Fitter reading this window's integrated-pattern PV."""
        win._launch_phase_fitter()
        return win.output_pv_address

    return {fn.__name__: fn for fn in (
        get_state, get_calibration, load_poni, set_mask, clear_mask, set_threshold, set_max_frames,
        set_paused, set_monitoring, get_pattern, get_waterfall, save_plot, launch_phase_fitter,
    )}
