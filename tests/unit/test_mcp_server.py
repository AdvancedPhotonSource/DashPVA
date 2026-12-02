"""Tests for the DashPVA MCP server tools."""

import json
from datetime import datetime
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

pytest.importorskip("mcp")

from dashpva.mcp.server import (  # noqa: E402
    _get_active_config,
    _get_profile_config,
    _get_profiles,
    _get_settings_tree,
    _launch_viewer,
    _read_project_readme,
    _serialize,
    analyze_1d,
    fit_peak,
    get_h5_file_info,
)


def test_read_project_readme(tmp_path):
    content = "# Test DashPVA\n"
    (tmp_path / "README.md").write_text(content)

    result = _read_project_readme(tmp_path)

    assert result == {
        "path": str(tmp_path / "README.md"),
        "content": content,
    }


def test_read_project_readme_reports_missing_file(tmp_path):
    result = _read_project_readme(tmp_path)

    assert result["path"] == str(tmp_path / "README.md")
    assert "error" in result


def test_get_profiles_serializes_profile_metadata():
    timestamp = datetime(2026, 11, 16, 12, 30)
    profile = SimpleNamespace(
        id=7,
        name="beamline",
        description="Beamline profile",
        is_selected=True,
        is_default=False,
        created_at=timestamp,
        updated_at=None,
    )
    database = SimpleNamespace(get_all_profiles=lambda: [profile])

    result = _get_profiles(database)

    assert result == {
        "profiles": [
            {
                "id": 7,
                "name": "beamline",
                "description": "Beamline profile",
                "is_selected": True,
                "is_default": False,
                "created_at": "2026-11-16T12:30:00",
                "updated_at": None,
            }
        ]
    }


def test_get_profiles_reports_database_error():
    class BrokenDatabase:
        def get_all_profiles(self):
            raise RuntimeError("database unavailable")

    result = _get_profiles(BrokenDatabase())

    assert result == {"profiles": [], "error": "database unavailable"}


def test_get_active_config_summarizes_settings_without_full_values():
    settings = SimpleNamespace(
        CONFIG={"IOC_PREFIX": "test:", "METADATA": {"CA": {}}, "ROI": {}},
        SOURCE_TYPE="db",
        LOCATOR=7,
        CONFIG_ERROR=None,
        IOC_PREFIX="test:",
        INPUT_CHANNEL="test:image",
        INPUT_CHANNEL_HKL3D=None,
        OUTPUT_FILE_LOCATION="/tmp/output.h5",
        CONSUMER_MODE="standalone",
        CACHING_MODE="saved",
    )

    result = _get_active_config(settings)

    assert result["source_type"] == "db"
    assert result["locator"] == 7
    assert result["runtime"]["input_channel"] == "test:image"
    assert result["configured_sections"] == ["METADATA", "ROI"]
    assert result["configured_keys"] == ["IOC_PREFIX", "METADATA", "ROI"]


def test_serialize_converts_numpy_and_nested_values():
    result = _serialize({"a": np.float32(1.5), "b": np.arange(3), "c": (b"x", np.int64(2)), "d": np.nan})

    assert result == {"a": 1.5, "b": [0, 1, 2], "c": ["x", 2], "d": None}
    json.dumps(result)


def test_get_profile_config_returns_stored_config():
    database = SimpleNamespace(load_profile_toml_strict=lambda pid: {"IOC_PREFIX": "x:", "ROI": {}})

    assert _get_profile_config(3, database) == {"profile_id": 3, "config": {"IOC_PREFIX": "x:", "ROI": {}}}


def test_get_profile_config_reports_missing_profile():
    def missing(pid):
        raise LookupError(f"profile {pid} does not exist")

    result = _get_profile_config(99, SimpleNamespace(load_profile_toml_strict=missing))

    assert result == {"profile_id": 99, "error": "profile 99 does not exist"}


def test_get_settings_tree_nests_children_and_values():
    child = SimpleNamespace(id=2, name="workflow", type="section", desc=None,
                            get_all_values=lambda: {"n": 4}, children=[])
    root = SimpleNamespace(id=1, name="APP_DATA", type="root", desc="app",
                           get_all_values=lambda: {}, children=[child])

    result = _get_settings_tree(SimpleNamespace(get_setting_tree=lambda: [root]))

    assert result["settings"][0]["name"] == "APP_DATA"
    assert result["settings"][0]["children"][0] == {
        "id": 2, "name": "workflow", "type": "section", "desc": None, "values": {"n": 4}, "children": [],
    }


VIEWS = [{"key": "workbench", "label": "Workbench", "section": "Post Analysis",
          "cmd": ["python", "-m", "dashpva.cli", "workbench"], "tooltip": ""}]


def test_launch_viewer_starts_registry_command_detached():
    calls = []

    def fake_popen(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(pid=4242)

    result = _launch_viewer("workbench", popen=fake_popen, views=VIEWS)

    assert result == {"key": "workbench", "label": "Workbench", "pid": 4242}
    cmd, kwargs = calls[0]
    assert cmd == ["python", "-m", "dashpva.cli", "workbench"]
    assert kwargs["start_new_session"] is True
    assert kwargs["stdout"] is not None and kwargs["env"]["DASHPVA_MODULE_LABEL"] == "Workbench"


def test_launch_viewer_includes_launcher_target():
    calls = []
    _launch_viewer("launcher", popen=lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(pid=1), views=[])

    assert calls[0][-2:] == ["dashpva.cli", "run"]


def test_launch_viewer_rejects_unknown_key():
    result = _launch_viewer("nope", popen=None, views=VIEWS)

    assert "unknown viewer" in result["error"]


def test_get_h5_file_info_is_json_serializable(tmp_path):
    path = tmp_path / "scan.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("entry/data/data", data=np.zeros((2, 4, 4), dtype=np.uint16))

    result = get_h5_file_info(str(path))

    assert result["file_path"] == str(path)
    json.dumps(result)
    assert "(2, 4, 4)" in json.dumps(result) or "[2, 4, 4]" in json.dumps(result)


def test_analyze_1d_and_fit_peak_on_gaussian():
    x = np.linspace(-5, 5, 101)
    y = 100 * np.exp(-0.5 * (x / 1.0) ** 2) + 5

    stats = analyze_1d(x.tolist(), y.tolist())
    fit = fit_peak(x.tolist(), y.tolist())

    assert abs(stats["peak_pos"]) < 1e-9
    assert fit["success"] is True
    assert abs(fit["fwhm"] - 2.3548) < 0.01
    json.dumps(fit)
