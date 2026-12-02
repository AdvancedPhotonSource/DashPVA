"""Model Context Protocol server for DashPVA: read-only tools, viewer launching, and Workbench control."""

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
from mcp.server.fastmcp import FastMCP

import dashpva.settings as app_settings
from dashpva.database import DatabaseInterface
from dashpva.utils.hdf5_loader import HDF5Loader, discover_hkl_axis_labels
from dashpva.utils.peak_fit import fit_profile
from dashpva.utils.stats_analysis import calculate_1d_analysis
from dashpva.viewer.launcher.registry import get_views

mcp = FastMCP("DashPVA")


def _serialize(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _serialize(asdict(value))
    if isinstance(value, dict):
        return {str(k): _serialize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_serialize(v) for v in value]
    if isinstance(value, np.ndarray):
        return _serialize(value.tolist())
    if isinstance(value, np.generic):
        return _serialize(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


def _read_project_readme(project_root: Path | None = None) -> dict[str, Any]:
    readme_path = (project_root or app_settings.PROJECT_ROOT) / "README.md"
    try:
        return {"path": str(readme_path), "content": readme_path.read_text()}
    except OSError as exc:
        return {"path": str(readme_path), "error": str(exc)}


def _get_profiles(database: DatabaseInterface | None = None) -> dict[str, Any]:
    try:
        db = database or DatabaseInterface()
        profiles = db.get_all_profiles()
    except Exception as exc:
        return {"profiles": [], "error": str(exc)}

    return {
        "profiles": [
            {
                "id": profile.id,
                "name": profile.name,
                "description": profile.description,
                "is_selected": profile.is_selected,
                "is_default": profile.is_default,
                "created_at": _serialize(profile.created_at),
                "updated_at": _serialize(profile.updated_at),
            }
            for profile in profiles
        ]
    }


def _get_active_config(settings_module=app_settings) -> dict[str, Any]:
    config = settings_module.CONFIG or {}
    return {
        "source_type": settings_module.SOURCE_TYPE,
        "locator": _serialize(settings_module.LOCATOR),
        "config_error": settings_module.CONFIG_ERROR,
        "runtime": {
            "ioc_prefix": settings_module.IOC_PREFIX,
            "input_channel": settings_module.INPUT_CHANNEL,
            "input_channel_hkl3d": settings_module.INPUT_CHANNEL_HKL3D,
            "output_file_location": settings_module.OUTPUT_FILE_LOCATION,
            "consumer_mode": settings_module.CONSUMER_MODE,
            "caching_mode": settings_module.CACHING_MODE,
        },
        "configured_sections": sorted(
            key for key, value in config.items() if isinstance(value, dict)
        ),
        "configured_keys": sorted(config),
    }


def _get_profile_config(profile_id: int, database: DatabaseInterface | None = None) -> dict[str, Any]:
    try:
        db = database or DatabaseInterface()
        return {"profile_id": profile_id, "config": _serialize(db.load_profile_toml_strict(profile_id))}
    except Exception as exc:
        return {"profile_id": profile_id, "error": str(exc)}


def _setting_node(setting) -> dict[str, Any]:
    return {
        "id": setting.id,
        "name": setting.name,
        "type": setting.type,
        "desc": setting.desc,
        "values": _serialize(setting.get_all_values()),
        "children": [_setting_node(child) for child in setting.children],
    }


def _get_settings_tree(database: DatabaseInterface | None = None) -> dict[str, Any]:
    try:
        db = database or DatabaseInterface()
        return {"settings": [_setting_node(root) for root in db.get_setting_tree()]}
    except Exception as exc:
        return {"settings": [], "error": str(exc)}


def _launch_targets(views: list[dict] | None = None) -> dict[str, dict]:
    targets = {"launcher": {"key": "launcher", "label": "DashPVA Launcher", "section": "Launcher",
                            "cmd": [sys.executable, "-m", "dashpva.cli", "run"],
                            "tooltip": "Open the DashPVA launcher (CLI: DashPVA run)"}}
    targets.update({view["key"]: view for view in (get_views() if views is None else views)})
    return targets


def _launch_viewer(key: str, popen=subprocess.Popen, views: list[dict] | None = None) -> dict[str, Any]:
    target = _launch_targets(views).get(key)
    if target is None:
        return {"key": key, "error": f"unknown viewer {key!r}; call list_viewers for valid keys"}
    env = os.environ.copy()
    env["DASHPVA_MODULE_LABEL"] = target["label"]
    # stdout must not inherit the MCP stdio stream.
    process = popen(target["cmd"], start_new_session=True, env=env,
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"key": key, "label": target["label"], "pid": process.pid}


def _running_viewers(directory: Path | None = None) -> list[dict[str, Any]]:
    viewers = []
    sockets = (directory or app_settings.REMOTE_CONTROL_DIR).glob("*.sock")
    for path in sorted(sockets, key=lambda p: p.stat().st_mtime, reverse=True):
        name, _, pid = path.stem.rpartition("-")
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            path.unlink(missing_ok=True)
            continue
        except (ValueError, OSError):
            continue
        viewers.append({"viewer": name, "pid": int(pid), "socket": str(path)})
    return viewers


def _send(viewer: str, command: str, args: dict | None = None, directory: Path | None = None) -> Any:
    running = [v for v in _running_viewers(directory) if v["viewer"] == viewer]
    if not running:
        raise RuntimeError(f"no running {viewer}; open one with launch_viewer")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(app_settings.REMOTE_CONTROL_TIMEOUT_SECONDS)
        try:
            sock.connect(running[0]["socket"])
            sock.sendall(json.dumps({"cmd": command, "args": args or {}}).encode() + b"\n")
            reply = b""
            while not reply.endswith(b"\n"):
                chunk = sock.recv(65536)
                if not chunk:
                    break
                reply += chunk
        except TimeoutError:
            raise TimeoutError(f"{viewer} did not reply; a dialog may be waiting in its window") from None
    response = json.loads(reply)
    if not response.get("ok"):
        raise RuntimeError(response.get("error"))
    return _serialize(response["result"])


def _workbench(command: str, **args) -> Any:
    return _send("WorkbenchWindow", command, {k: v for k, v in args.items() if v is not None})


@mcp.tool()
def read_project_readme() -> dict[str, Any]:
    """Return the DashPVA project README and its resolved path."""
    return _read_project_readme()


@mcp.tool()
def get_profiles() -> dict[str, Any]:
    """List DashPVA database profiles and their selection state."""
    return _get_profiles()


@mcp.tool()
def get_active_config() -> dict[str, Any]:
    """Summarize the active DashPVA runtime configuration."""
    return _get_active_config()


@mcp.tool()
def get_profile_config(profile_id: int) -> dict[str, Any]:
    """Return the full stored configuration of one DashPVA database profile."""
    return _get_profile_config(profile_id)


@mcp.tool()
def get_settings_tree() -> dict[str, Any]:
    """Return the DashPVA application settings tree stored in the database."""
    return _get_settings_tree()


@mcp.tool()
def get_h5_file_info(file_path: str) -> dict[str, Any]:
    """Summarize an HDF5/NeXus file: datasets, shapes, dtypes, attributes, and metadata."""
    return {"file_path": file_path, "info": _serialize(HDF5Loader().get_file_info(file_path, style="dict"))}


@mcp.tool()
def get_h5_hkl_axis_labels(file_path: str) -> dict[str, Any]:
    """Return the sample/detector HKL axis labels stored in an HDF5 file's metadata."""
    return _serialize(discover_hkl_axis_labels(file_path))


@mcp.tool()
def analyze_1d(positions: list[float], intensities: list[float]) -> dict[str, Any] | None:
    """Compute peak, center of mass, and FWHM of a 1D intensity profile."""
    return _serialize(calculate_1d_analysis(positions, intensities))


@mcp.tool()
def fit_peak(x: list[float], y: list[float], model: str = "gaussian", weights: str = "poisson") -> dict[str, Any]:
    """Fit a 1D peak (gaussian, lorentzian, or laplacian) and return amplitude, center, FWHM, and fit quality."""
    return _serialize(fit_profile(x, y, model, weights=weights))


@mcp.tool()
def list_viewers() -> list[dict[str, Any]]:
    """List the DashPVA launcher and the viewers available in this installed edition."""
    return [{k: v for k, v in target.items() if k != "cmd"} for target in _launch_targets().values()]


@mcp.tool()
def launch_viewer(key: str) -> dict[str, Any]:
    """Open a DashPVA viewer (or the launcher) by key from list_viewers; returns its PID."""
    return _launch_viewer(key)


@mcp.tool()
def list_running_viewers() -> list[dict[str, Any]]:
    """List open DashPVA viewers that accept remote commands (newest first)."""
    return _running_viewers()


@mcp.tool()
def viewer_commands(viewer: str) -> Any:
    """List the remote commands (arguments and descriptions) an open DashPVA viewer accepts; viewer is a name from list_running_viewers."""
    return _send(viewer, "commands")


@mcp.tool()
def viewer_call(viewer: str, command: str, args: dict[str, Any] | None = None) -> Any:
    """Run a remote command on an open DashPVA viewer; see viewer_commands for its commands and arguments."""
    return _send(viewer, command, args)


@mcp.tool()
def workbench_open_file(path: str) -> Any:
    """Open an HDF5 or image file in the running Workbench's data tree; returns the loaded files."""
    return _workbench("open_file", path=path)


@mcp.tool()
def workbench_open_folder(path: str) -> Any:
    """Open a folder of HDF5/image files in the running Workbench; returns the loaded files."""
    return _workbench("open_folder", path=path)


@mcp.tool()
def workbench_list_files() -> Any:
    """List the files and folders loaded in the running Workbench."""
    return _workbench("list_files")


@mcp.tool()
def workbench_file_tree(path: str) -> Any:
    """Return the groups and datasets (with shapes) inside an HDF5 file, as the Workbench sees it."""
    return _workbench("file_tree", path=path)


@mcp.tool()
def workbench_show_dataset(file: str, dataset: str, frame: int | None = None) -> Any:
    """Display a dataset (e.g. /entry/data/data) in the Workbench; loads in the background, then check workbench_get_state."""
    return _workbench("show_dataset", file=file, dataset=dataset, frame=frame)


@mcp.tool()
def workbench_get_state() -> Any:
    """Return the Workbench's open file, dataset, frame, image shape, colormap, levels, log scale, and ROI count."""
    return _workbench("get_state")


@mcp.tool()
def workbench_set_frame(index: int) -> Any:
    """Show frame ``index`` of the current 3D dataset in the Workbench."""
    return _workbench("set_frame", index=index)


@mcp.tool()
def workbench_play(fps: float | None = None) -> Any:
    """Start frame playback in the Workbench, optionally at ``fps``."""
    return _workbench("play", fps=fps)


@mcp.tool()
def workbench_pause() -> Any:
    """Pause frame playback in the Workbench."""
    return _workbench("pause")


@mcp.tool()
def workbench_set_colormap(name: str) -> Any:
    """Set the Workbench 2D colormap (an invalid name returns the valid choices)."""
    return _workbench("set_colormap", name=name)


@mcp.tool()
def workbench_set_levels(vmin: float | None = None, vmax: float | None = None, auto: bool | None = None) -> Any:
    """Set the Workbench 2D intensity levels and/or turn auto-levels on or off."""
    return _workbench("set_levels", vmin=vmin, vmax=vmax, auto=auto)


@mcp.tool()
def workbench_set_log_scale(enabled: bool) -> Any:
    """Turn the Workbench 2D log scale on or off."""
    return _workbench("set_log_scale", enabled=enabled)


@mcp.tool()
def workbench_add_roi(x: float, y: float, w: float, h: float) -> Any:
    """Add a rectangular ROI to the Workbench image at x, y with width w and height h (pixels)."""
    return _workbench("add_roi", x=x, y=y, w=w, h=h)


@mcp.tool()
def workbench_list_rois() -> Any:
    """List the Workbench ROIs with index, name, and geometry."""
    return _workbench("list_rois")


@mcp.tool()
def workbench_roi_stats(index: int) -> Any:
    """Return sum, min, max, mean, std, and pixel count inside Workbench ROI ``index`` on the current frame."""
    return _workbench("roi_stats", index=index)


@mcp.tool()
def workbench_delete_roi(index: int) -> Any:
    """Remove Workbench ROI ``index`` from the workspace only; a copy saved in the HDF5 file is kept.

    If the user says "delete", first ask whether they mean remove it from the workspace or also
    delete the saved copy from the file — this tool only does the first.
    """
    return _workbench("delete_roi", index=index)


@mcp.tool()
def workbench_save_roi(index: int, name: str | None = None) -> Any:
    """Save Workbench ROI ``index`` into the open HDF5 file under /entry/data/rois (writes the file; overwrites if already saved)."""
    return _workbench("save_roi", index=index, name=name)


@mcp.tool()
def workbench_list_tabs() -> Any:
    """List the Workbench analysis tabs (2D, 1D, 3D) and which one is shown."""
    return _workbench("list_tabs")


@mcp.tool()
def workbench_set_tab(name: str) -> Any:
    """Show a Workbench analysis tab by its title (see workbench_list_tabs)."""
    return _workbench("set_tab", name=name)


@mcp.tool()
def workbench_list_docks() -> Any:
    """List the Workbench dock panels and whether each is open."""
    return _workbench("list_docks")


@mcp.tool()
def workbench_show_dock(title: str, visible: bool = True) -> Any:
    """Open (visible=True) or close (visible=False) a Workbench dock panel by title."""
    return _workbench("show_dock", title=title, visible=visible)


@mcp.tool()
def workbench_load_3d(file: str | None = None) -> Any:
    """Load the open (or given) file into the Workbench 3D view; check workbench_get_3d_state after."""
    return _workbench("load_3d", file=file)


@mcp.tool()
def workbench_get_3d_state() -> Any:
    """Return the Workbench 3D view's mode (volume/points), colormap, levels, visibility, and slice plane."""
    return _workbench("get_3d_state")


@mcp.tool()
def workbench_set_3d_colormap(name: str) -> Any:
    """Set the Workbench 3D colormap (an invalid name returns the valid choices)."""
    return _workbench("set_3d_colormap", name=name)


@mcp.tool()
def workbench_set_3d_levels(vmin: float | None = None, vmax: float | None = None) -> Any:
    """Set the Workbench 3D intensity range."""
    return _workbench("set_3d_levels", vmin=vmin, vmax=vmax)


@mcp.tool()
def workbench_set_3d_visibility(points: bool | None = None, slice: bool | None = None) -> Any:
    """Show or hide the Workbench 3D points/volume and the slice plane."""
    return _workbench("set_3d_visibility", points=points, slice=slice)


@mcp.tool()
def workbench_set_3d_camera(view: str) -> Any:
    """Point the Workbench 3D camera: HK, KL, HL, iso, slice, zoom_in, zoom_out, or reset."""
    return _workbench("set_3d_camera", view=view)


@mcp.tool()
def workbench_set_slice(preset: str | None = None, normal: list[float] | None = None,
                        origin: list[float] | None = None) -> Any:
    """Set the Workbench 3D slice plane: preset HK/KL/HL, or a normal and/or origin in HKL (point clouds only)."""
    return _workbench("set_slice", preset=preset, normal=normal, origin=origin)


@mcp.tool()
def workbench_move_slice(axis: str = "normal", steps: int = 1) -> Any:
    """Nudge the Workbench 3D slice along its normal or H/K/L by ``steps`` (negative moves back)."""
    return _workbench("move_slice", axis=axis, steps=steps)


@mcp.tool()
def workbench_rotate_slice(axis: str, degrees: float) -> Any:
    """Rotate the Workbench 3D slice plane about H, K, or L by ``degrees``."""
    return _workbench("rotate_slice", axis=axis, degrees=degrees)


@mcp.tool()
def workbench_get_1d_data(start: int = 0, stop: int | None = None) -> Any:
    """Return x and y of the Workbench 1D plot, optionally only points start..stop."""
    return _workbench("get_1d_data", start=start, stop=stop)


@mcp.tool()
def workbench_set_1d_cursor(index: int) -> Any:
    """Move the Workbench 1D cursor to point ``index``; returns its x and y."""
    return _workbench("set_1d_cursor", index=index)


@mcp.tool()
def workbench_analyze_1d() -> Any:
    """Return peak, center of mass, and FWHM of the Workbench 1D plot."""
    return _workbench("analyze_1d")


@mcp.tool()
def workbench_fit_1d(model: str = "gaussian", weights: str = "poisson") -> Any:
    """Fit a gaussian, lorentzian, or laplacian peak to the Workbench 1D plot."""
    return _workbench("fit_1d", model=model, weights=weights)


def main() -> None:
    """Run the DashPVA MCP server over standard input/output."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
