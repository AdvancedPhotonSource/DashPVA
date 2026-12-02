"""Model Context Protocol server for DashPVA: read-only tools plus viewer launching."""

from __future__ import annotations

import math
import os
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


def main() -> None:
    """Run the DashPVA MCP server over standard input/output."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
