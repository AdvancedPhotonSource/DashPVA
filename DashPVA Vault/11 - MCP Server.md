---
tags:
  - dashpva
  - mcp
status: in-progress
updated: 2026-12-02
---

# DashPVA MCP server

Goal: let Claude (or any MCP client) drive DashPVA through tools. Each tool **wraps an existing DashPVA method**; no new domain logic goes into the MCP layer.

- Worktree: `.trees/mcp` · branch `add/mcp-server` · upstream `origin/dev-osayi`
- Code: `src/dashpva/mcp/server.py` · tests: `tests/unit/test_mcp_server.py`
- Packaging: `pyproject.toml` extra `mcp = ["mcp>=1.20.0,<2"]`, script `DashPVA-mcp = "dashpva.mcp.server:main"`

## Log

### 2026-12-02

- Found the starter server already in the worktree (untracked). It had three read-only tools: `read_project_readme`, `get_profiles`, `get_active_config`.
- Found why the `dashpva` MCP connection failed: root `.mcp.json` sits in the **main checkout** and points to `DashPVA/src/dashpva/mcp`, which only exists in `.trees/mcp`.
- Worktree was 60 commits behind `origin/dev-osayi`. Backed up the local diff to `~/tmp/mcp-backup/`, ran `git checkout -- pyproject.toml uv.lock`, `git merge --ff-only origin/dev-osayi`, reapplied `pyproject.patch`, re-ran `uv lock` (added mcp, sse-starlette, starlette, uvicorn), and set upstream to `origin/dev-osayi`.

- Inventoried existing methods (table below). Scope decided with user: **read-only tools + launching through the launcher**. Workflow consumers **deferred** (no headless method).
- Added 8 tools to `server.py` (11 total), each wrapping an existing method:

| Tool | Wraps |
|---|---|
| `read_project_readme` | README at `settings.PROJECT_ROOT` (starter) |
| `get_profiles` | `DatabaseInterface.get_all_profiles` (starter) |
| `get_active_config` | `settings` runtime constants (starter) |
| `get_profile_config(profile_id)` | `DatabaseInterface.load_profile_toml_strict` |
| `get_settings_tree` | `DatabaseInterface.get_setting_tree` + `Settings.get_all_values` |
| `get_h5_file_info(file_path)` | `HDF5Loader.get_file_info(style="dict")` |
| `get_h5_hkl_axis_labels(file_path)` | `hdf5_loader.discover_hkl_axis_labels` |
| `analyze_1d(positions, intensities)` | `stats_analysis.calculate_1d_analysis` |
| `fit_peak(x, y, model, weights)` | `peak_fit.fit_profile` |
| `list_viewers` | `launcher/registry.get_views()` + launcher entry (`DashPVA run`) |
| `launch_viewer(key)` | registry `cmd` via `Popen(start_new_session=True)`, same as `Launcher.launch` |

- `_serialize` now recurses and converts numpy, dataclasses, bytes; NaN/inf → `null` (fit failures returned `NaN`, which is invalid JSON).
- `launch_viewer` sends child stdin/stdout/stderr to DEVNULL. **Why:** a child inheriting stdout would write into the MCP stdio JSON-RPC stream and break the session.
- Note: `database/db.py` uses `PROJECT_ROOT/dashpva.db`, so running from the worktree reads the **worktree's** DB (0 profiles), not the main checkout's. Didn't touch the main DB because `DatabaseInterface()` may create tables.

- **Merged + pushed:** rebased onto `origin/dev-osayi` (75d19a2; upstream only changed AGENTS.md, no rules affecting MCP), 14 tests + `ruff check src/dashpva/` passed, fast-forwarded `dev-osayi` 75d19a2 → 1c504a1 and pushed. Commits: `40df319 add: dashpva mcp server with profile, config, hdf5, peak-fit and viewer-launch tools`, `1c504a1 add: mcp server tool tests`. No version bump (direct push, not a PR). `.mcp.json` stays untracked in the main checkout.

## Existing methods to wrap (inventory)

| Area | Existing method | Notes |
|---|---|---|
| Viewers | `viewer/launcher/registry.py` `get_views()` / `VIEWS` | Qt-free list of launchable modules (key, label, cmd); filtered by edition |
| Process control | `Launcher.launch` / `_terminate_proc` (launcher.py) | Qt-bound; the pattern is `Popen(start_new_session=True)` + `killpg` |
| Profiles | `database/interface.py` `DatabaseInterface` | list/get/select/default/create, `load_profile_toml_strict`, export TOML |
| Settings tree | `DatabaseInterface.get_setting_tree`, `get_all_setting_values_by_name` | app-level settings |
| Runtime config | `settings.set_locator`, `settings.reload`, `get_input_channel`, `save_input_channel`, `save_detector_prefix` | |
| HDF5 read | `utils/hdf5_loader.py` `HDF5Loader.get_file_info`, `validate_file`, `extract_slice`, `load_volume_auto`; `discover_hkl_axis_labels` | no Qt, read-only |
| Analysis | `stats_analysis.calculate_1d_analysis`, `peak_fit.fit_profile`, `roi_ops.per_frame_mean` / `align_stacks`, `preview.sampled_percentiles` | pure functions |
| RSM | `rsm_converter.RSMConverter`, `rsm_gridder.build_volume` / `estimate_files_memory` / `read_file_info`, `volume_io.save_volume` | gridding is CPU/memory heavy; save writes a file |
| HKL config | `utils/config/hkl.py` `required_rsm_channels`, `semantic_hkl_channels`; `rsm_parameter_config.validate_parameter_profile` | pure |
| Metadata files | `metadata_converter.convert_files_or_dir(..., dry_run=...)` | writes HDF5 unless dry_run |
| EPICS PVs | `viewer/bayesian/pva_signal.py` `PvaSignal.get` / `put`, `split_protocol` | only generic PV wrapper; no Qt; `put` is an EPICS write |
| Live grid | `utils/rsm_grid_transport.py` `GridControlClient.get_status` / `command` | `command` writes to the control PV |
| Live stream | `utils/pva_reader.py` `PVAReader` | imports QtCore; monitor threads |

### Gaps (no headless method exists)

- **Workflow consumers** (associator, collector, analysis, sim server): command building lives inside Qt methods in `workflow/workflow.py` (`run_associator_consumers` :2658, `run_collector` :3038, `run_analysis_consumer` :3118, `run_sim_server` :2288) that read widget values and pop dialogs. A headless start/stop needs a pure `build_*_cmd()` extracted first.
- **No generic caget/caput helper.** Callers use `epics.caget` directly (`pva_reader.py`, `scan_view.py`). `PvaSignal` is the closest.
- **No cross-process PID registry.** `Launcher.processes` / `Workflow.processes` are in-memory only.
- **RSM parameter IOC start/stop** are closures inside `ioc_rsm_parameter.main()`, not importable.
- **No headless "record N frames to HDF5"** (would assemble PVAReader + HDF5Writer).

## Tests run

| Date | Command | Result |
|---|---|---|
| 2026-12-02 | `PYTHONPATH=$PWD/src uv run --extra mcp python -m pytest tests/unit/test_mcp_server.py -q` (after rebase) | 5 passed |
| 2026-12-02 | same, after adding 8 tools + 9 tests | 14 passed |
| 2026-12-02 | E2E: `~/tmp/mcp-e2e/client.py` starts `python -m dashpva.mcp.server` over stdio with the official `mcp` client, lists tools, calls each read tool | 11 tools listed; all calls OK; `fit_peak` on flat data first returned `NaN` → fixed to `null`; bad model returns `isError=True` with message; `list_viewers` = 15 entries |
| 2026-12-02 | `ruff check src/dashpva/mcp tests/unit/test_mcp_server.py` | All checks passed |
| — | `launch_viewer` for real (opens a GUI window) | **not run**; unit-tested with a fake Popen only. Manual check needed |
| 2026-12-02 | Exact `.mcp.json` command piped an MCP `initialize` request | Replied with serverInfo `DashPVA 1.30.0` |
| 2026-12-02 | `bash -ic 'command -v claude; claude --version'` after CLI fix | `~/.local/bin/claude`, `2.1.334 (Claude Code)` |

## How to test the MCP from Claude Code

`.mcp.json` lives in the main checkout, so start Claude there:

```bash
source ~/.bashrc
cd ~/DashPVA
claude            # or: VS Code → Developer: Reload Window, then a new chat
/mcp              # dashpva should be "connected"; approve it if asked
```

Standalone check (no Claude): `cd .trees/mcp && PYTHONPATH=$PWD/src TMPDIR=~/tmp uv run --extra mcp python -I ~/tmp/mcp-e2e/client.py "$PWD"`
Connection debug: `claude --debug`

| # | Prompt | Expected |
|---|---|---|
| 1 | `What tools does the dashpva MCP server give you? List them.` | 11 tools |
| 2 | `Use the dashpva MCP to list the viewers I can launch.` | 15 entries, first "DashPVA Launcher" |
| 3 | `Use the dashpva MCP to show the active DashPVA config.` | `source_type` null (worktree DB is empty) |
| 4 | `Use the dashpva MCP to show the settings tree.` | BEAMLINE_NAME, PATHS, … |
| 5 | `Use the dashpva MCP to list my profiles.` | empty (worktree has its own DB) |
| 6 | `Use the dashpva MCP to summarize the HDF5 file /path/to/scan.h5.` | datasets, shapes, metadata |
| 7 | `Use the dashpva MCP to get the HKL axis labels from /path/to/scan.h5.` | sample/detector axes |
| 8 | `Use the dashpva MCP to fit a gaussian to x=[-3,-2,-1,0,1,2,3], y=[1,8,40,100,40,8,1].` | `success` true, center ≈ 0 |
| 9 | `Use the dashpva MCP to fit a peak with model "bogus" to x=[1,2,3,4,5], y=[1,2,3,2,1].` | clear error |
| 10 | `Use the dashpva MCP to launch the h5viewer.` | window opens, PID returned |
| 11 | `Now use the dashpva MCP to show the active config again.` | still works after launch |
| 12 | `Use the dashpva MCP to open the DashPVA launcher.` | launcher window opens |

## Environment fix: `claude: command not found` (2026-12-02)

- **Cause:** `~/.local/bin/claude` was a symlink to the VS Code extension's `2.1.299` binary; VS Code deleted that version on update, leaving a dead link. PATH in `~/.bashrc` was already fine.
- **Fix:** replaced the symlink with a 3-line wrapper that runs the newest `~/.vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude` (`sort -V | tail -1`), so future updates don't break it. Old link target saved in `~/tmp/claude-symlink.bak`.
- Leftover: `~/.bashrc` line 60 adds a stale `2.1.301` extension path. Harmless; left as is.

## Next / open

- [ ] Manual check: call `launch_viewer("h5viewer")` from Claude and confirm the window opens and the MCP session keeps working.
- [x] Root `.mcp.json` (main checkout, untracked) now runs `uv --directory .trees/mcp run --extra mcp python -m dashpva.mcp.server` with `PYTHONPATH=.trees/mcp/src`. Old file backed up to `~/tmp/mcp-backup/mcp.json.orig`. Verified the exact command answers an MCP `initialize` (serverInfo DashPVA 1.30.0). Before merge: decide whether to commit a config in the branch.
- [ ] Follow-up issue: extract pure `build_*_cmd()` from `workflow.py` `run_*` methods so consumers can be started headlessly.
- [ ] Later (needs user OK): profile writes, EPICS `PvaSignal.get` / `put` (put is opt-in — moves hardware), stop tool for launched viewers.

## Phase 2 — Workbench remote control (started 2026-12-02)

Goal: MCP tools that drive a **running** Workbench window (open files, show datasets, frames, display, ROIs).

**Key fact:** MCP server and Workbench are separate processes and DashPVA has **no IPC** (no QLocalServer/socket/xmlrpc anywhere) and the Workbench takes no CLI args. So a small in-window control endpoint is the one new piece; every command it runs calls an existing method on the GUI thread.

### Workbench methods to wrap (inventory, spot-checked)

| Action | Existing method | Notes |
|---|---|---|
| Open file | `WorkbenchWindow.load_file_content(path)` workbench.py:1055 | sync; QMessageBox on error |
| Open folder | `load_folder_content(path)` :1412 | sync; QMessageBox if empty |
| Loaded files | `session_paths()` :863 | `[[kind, path], …]` |
| File tree | `_inspect_hdf5_file(path)` :1472 (classmethod) | JSON-able node tree |
| Show dataset | `restore_session_view({"file","dataset","tab","frame"})` :886 | async via `start_dataset_load` QThread |
| Current state | `session_view()` :875, `current_2d_data.shape` | |
| Frame / playback | `tab_2d.frame_spinbox.setValue`, `start_playback()`, `tab_2d.pause_playback()` | |
| Colormap / levels / log | `tab_2d.cbColorMapSelect_2d`, `sbVmin`/`sbVmax`, `cbAutoLevels`, `cbLogScale` (set widget → existing slot) | |
| ROIs | `roi_manager.create_and_add_roi()` (fixed 50,50,100,100 → `setPos`/`setSize`), `rois`, `get_roi_name`, `compute_roi_stats(frame, roi)`, `delete_roi(roi, prompt=False)` | |
| ROI save to file | `ROIManager._save_roi_geometry_to_file(...)` :1200 (static, h5py, no dialog) | writes HDF5 |
| 3D slice | `tab_3d.set_plane_preset`, `set_plane_state`, `nudge_along_axis`, `rotate_about_axis` | `tab_3d.load_data` opens QFileDialog if no file |

### Gaps (dialog-only or missing)

- Remove file/folder: only `remove_file(item)` / `remove_folder_section` with a confirmation box.
- ROI rename: only `QInputDialog`. ROI create with geometry: none (workaround above).
- No image/slice/figure export, no transpose, no masks, no line cuts.
- **Pre-existing bugs found:** `WorkbenchWindow.on_3d_colormap_changed`, `toggle_3d_volume`, `toggle_3d_slice`, `change_slice_orientation` call `tab_3d` methods that don't exist; `update_intensity_controls` sets spinboxes on the window that live on `tab_3d`. Not in MCP scope — follow-up.
- Many error paths pop modal QMessageBoxes; a remote call that hits one blocks until a human clicks → MCP client needs a timeout.

### Decisions (user, 2026-12-02)

- Listening: **every Workbench** opens the control socket (hand-opened or launched).
- v1 scope: **view controls + ROIs**. Not HDF5 writes, not 3D.
- Dialog-only gaps (remove file, rename ROI): **skipped**, logged above.

### Built — branch `add/mcp-workbench` (from `origin/dev-osayi` 1c504a1, uncommitted)

- `viewer/core/remote_control.py` — `RemoteControlServer`: `QLocalServer` at `settings.REMOTE_CONTROL_DIR/<Class>-<pid>.sock`, dir `0700` + `UserAccessOption`, newline-JSON `{"cmd","args"}` → `{"ok","result"|"error"}`, built-in `commands` lists docstrings. Runs on the GUI thread.
- `BaseWindow.remote_commands()` (default `{}` = off) + `_start_remote_control` (QTimer 0, after the subclass finishes `__init__`); `closeEvent` stops it. Any viewer can opt in later by overriding `remote_commands`.
- `viewer/workbench/remote_commands.py` — `workbench_commands(win)`: 16 commands, each calling an existing method (`load_file_content`, `load_folder_content`, `session_paths`, `_inspect_hdf5_file`, `restore_session_view`, `frame_spinbox`, `start_playback`/`pause_playback`, colormap/levels/log widgets, `roi_manager.create_and_add_roi` + `setPos`/`setSize`, `compute_roi_stats`, `delete_roi(prompt=False)`).
- `WorkbenchWindow.remote_commands()` returns that table.
- `settings.py`: `REMOTE_CONTROL_DIR = PROJECT_ROOT / '.remote_control'`, `REMOTE_CONTROL_TIMEOUT_SECONDS = 30.0`. `.gitignore`: `.remote_control/`.
- MCP `server.py`: `_running_viewers()` (sockets newest first, skips other users' PIDs, **deletes sockets of dead PIDs**), `_send()` (AF_UNIX, timeout → "a dialog may be waiting"), 17 new tools: `list_running_viewers`, `workbench_open_file`, `workbench_open_folder`, `workbench_list_files`, `workbench_file_tree`, `workbench_show_dataset`, `workbench_get_state`, `workbench_set_frame`, `workbench_play`, `workbench_pause`, `workbench_set_colormap`, `workbench_set_levels`, `workbench_set_log_scale`, `workbench_add_roi`, `workbench_list_rois`, `workbench_roi_stats`, `workbench_delete_roi` (28 tools total).

### Gotchas found

- **`uv run --extra mcp` strips the worktree venv to core+mcp** (removes pyvista). A Workbench launched from that interpreter dies with `pv.set_plot_theme` on `None`. Fixed `.mcp.json` to `--extra full --extra mcp`; run tests the same way.
- **SIGTERM skips `closeEvent`** (launcher stop and `killpg` both use it), so the socket file stays. Discovery now unlinks sockets whose PID is gone.
- Offscreen pytest segfaulted **at exit** (pyqtgraph `ViewBox` GC after Qt teardown) even though tests passed. Fix in the fixture: `win.close(); win.deleteLater(); QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)`.
- ROI stats come from the **displayed** frame (`ROIManager.get_current_frame_data`), so with log scale on they are log values (5 → 1.79). Existing behavior.
- Discovery only finds viewers using the **same `PROJECT_ROOT`**. A Workbench opened from the main checkout won't show up for the worktree MCP until the branch is merged.
- Not Windows-ready: the MCP client uses `AF_UNIX`, and `QLocalServer` with a full path is Unix-only.

### Tests run (phase 2)

| Date | Command | Result |
|---|---|---|
| 2026-12-02 | `uv run --extra full --extra mcp python -m pytest tests/unit/test_remote_control.py` | 6 passed (handle, errors, `commands`, real socket round trip via MCP `_send`, dir is 0700, dead/malformed sockets) |
| 2026-12-02 | same for `tests/unit/test_workbench_remote_commands.py` (real offscreen `WorkbenchWindow`, QSettings + socket dir in tmp) | 2 passed after the teardown fix (first run: passed, then segfault at exit) |
| 2026-12-02 | `uv run --extra full --extra mcp python -m pytest tests/unit` | **994 passed** |
| 2026-12-02 | E2E `~/tmp/mcp-e2e/wb_client.py`: real Workbench process (offscreen, `XDG_CONFIG_HOME=~/tmp/xdg-e2e`) + real MCP stdio server + client | all 10 workbench calls OK; bad colormap → error with valid list; after SIGTERM, discovery returned `[]` and deleted the stale sockets |
| 2026-12-02 | `ruff check src/dashpva/` + new tests | All checks passed |

### Prompts to try (after `/mcp` reconnect)

1. `Open the DashPVA Workbench.` → `launch_viewer("workbench")`
2. `Which DashPVA viewers can you control right now?` → `list_running_viewers`
3. `Open /path/scan.h5 in the Workbench and show /entry/data/data.`
4. `What is the Workbench showing? Shape, frame, colormap?`
5. `Go to frame 10, switch to the magma colormap, and turn on log scale.`
6. `Set the levels to 0–500 with auto-levels off.`
7. `Play the frames at 5 fps.` then `Pause.`
8. `Add an ROI at x=100, y=120, 50×50 and give me its stats.`
9. `List the ROIs, then delete ROI 0.`
10. `Open the folder /path/scans in the Workbench and list the loaded files.`

### 1D view (2026-12-02)

- `show_dataset` already handled 1D: `WorkbenchWindow.on_dataset_loaded` sends `ndim == 1` to `display_1d_data` and switches to the "1D View" tab. What was missing was reading or using the plot.
- Added 4 commands in `remote_commands.py` that read `win._x_1d` / `win._y_1d` and call existing code: `get_1d_data(start, stop)`, `set_1d_cursor(index)` (→ `slider_1d.setValue` → `on_1d_slider_changed`), `analyze_1d` (→ `stats_analysis.calculate_1d_analysis`), `fit_1d(model, weights)` (→ `peak_fit.fit_profile`, `y_fit` dropped to keep replies small). `get_state` now reports `plot_1d_length`.
- MCP tools: `workbench_get_1d_data`, `workbench_set_1d_cursor`, `workbench_analyze_1d`, `workbench_fit_1d` (32 tools total).
- Tests: new `test_show_and_analyze_1d_dataset` (real Workbench, gaussian at x=30, σ=3 → peak 30, fit FWHM ≈ 7.06). MCP tests 23 passed. E2E through the MCP server: all 4 tools OK (fit center 30.0, FWHM 7.064). Full suite: **995 passed**.
- Not done: ROI intensity vs frame as a 1D curve (`utils/roi_ops.extract_roi_stack` + `per_frame_mean` exist). Offered to user.
- Prompts: `Show /entry/data/line from /path/scan.h5 in the Workbench.` · `Where is the peak in the 1D plot and how wide is it?` · `Fit a lorentzian to the 1D plot.` · `Move the 1D cursor to point 120.` · `Give me the 1D values from 100 to 140.`

### Tabs, docks, 3D, ROI save (2026-12-02)

- User picked **ROI into HDF5** as the only "saving" (not screenshots, session, or 1D CSV).
- **User rule (saved to memory):** when the user says "delete" a file/ROI, always ask whether they mean remove from the tree/workspace or delete from disk. `workbench_delete_roi` description now tells Claude to ask, because ROIManager has both `delete_roi(prompt=False)` (workspace only, what the tool does) and `delete_roi_from_disk`.
- 15 new commands in `remote_commands.py`, all wrapping existing code:

| Command | Wraps |
|---|---|
| `list_tabs` / `set_tab(name)` | `tabWidget_analysis` (tabs: 2D Viewer, 1D View, Data Info, 3D View) |
| `list_docks` / `show_dock(title, visible)` | every `QDockWidget` by `windowTitle()` → `setVisible` + `raise_` |
| `save_roi(index, name)` | already saved → `ROIManager.save_roi` (overwrite); new → the same steps as "Save To" minus its dialogs: `_save_roi_geometry_to_file` on the **current file only**, register `roi_source_by_id`, `data_structure_dock.refresh_data_structure_display` |
| `load_3d(file)` | `tab_3d.load_data()`; refuses with no open file (it would otherwise open a QFileDialog) |
| `get_3d_state` | `_data_mode`, `cb_colormap_3d`, intensity spinboxes, `cb_show_points`/`cb_show_slice`, `get_plane_state` |
| `set_3d_colormap` / `set_3d_levels` / `set_3d_visibility` | the 3D widgets + `update_intensity` (UI stays in sync) |
| `set_3d_camera(view)` | `set_camera_position` (HK/KL/HL/iso), `zoom_in`, `zoom_out`, `reset_camera`, `view_slice_normal` |
| `set_slice` / `move_slice` / `rotate_slice` | `set_plane_preset`, `set_plane_state`, `nudge_along_normal`/`_axis`, `rotate_about_axis` |

- Refactor: `set_colormap` and `set_3d_colormap` share `_set_combo` (error text now "unknown choice … choose from …").
- **Guards added, because the existing methods swallow every exception:** slice commands raise unless `_data_mode == 'points'` (volumes have no plane widget, so the calls would silently do nothing); axes are validated (`nudge_along_axis` treats any unknown axis as L).
- MCP: 14 new tools (`workbench_save_roi`, `_list_tabs`, `_set_tab`, `_list_docks`, `_show_dock`, `_load_3d`, `_get_3d_state`, `_set_3d_colormap`, `_set_3d_levels`, `_set_3d_visibility`, `_set_3d_camera`, `_set_slice`, `_move_slice`, `_rotate_slice`) → **46 tools total**.

| Date | Test | Result |
|---|---|---|
| 2026-12-02 | `test_workbench_remote_commands.py` + new `test_tabs_and_docks`, `test_save_roi_writes_into_open_file_then_overwrites`, `test_3d_volume_controls` (real Workbench; fixture now calls `win.show()` so `isVisible` is meaningful) | 6 passed, first run |
| 2026-12-02 | E2E via MCP server: tabs, docks hide/show, save ROI (verified `/entry/data/rois/peak` in the file with h5py), load 3D volume, camera iso, slice on volume → clear error | all OK |
| 2026-12-02 | full `tests/unit` | **998 passed** |

- **Not tested:** slice commands on a real HKL point cloud (needs a scan with HKL metadata for `RSMConverter.load_h5_to_3d`). Manual check with a real scan.
- Prompts: `Switch the Workbench to the 3D tab.` · `Which docks are open? Close 2D Info.` · `Save ROI 0 into the file as "bragg peak".` · `Load this scan in 3D, use the plasma colormap, look down HK.` · `Set the slice to KL and move it 5 steps along L.` · `Rotate the slice 10° about H.`

### Generic viewer tools + commit (2026-12-02)

- So per-viewer agents never touch `server.py`: added generic MCP tools `viewer_commands(viewer)` and `viewer_call(viewer, command, args)` (viewer = window class name from `list_running_viewers`). The built-in `commands` reply now gives each command's **signature + docstring** (`inspect.signature`).
- `attach_remote_control(window, commands)` in `remote_control.py` for windows that aren't BaseWindow (stops on `aboutToQuit`; discovery cleans up after crashes). `BaseWindow._start_remote_control` uses it too.
- Committed on `add/mcp-workbench` (dev-osayi had not moved, no rebase needed):
  - `357388d add: user-only remote-control socket so the mcp server can drive open viewers`
  - `dd8f249 add: workbench remote commands for files, datasets, 1d, 2d, 3d, rois, tabs and docks`
  - `2fd0a9a add: mcp tools to list, inspect and control running viewers and the workbench`
- Verified the exact commits in a clean clone (`~/tmp/mcp-head` @ 2fd0a9a, worktree venv): **999 passed**, ruff clean. Not pushed yet (pre-push check asked).

### Phase 3 — the other viewers, 8 agents in parallel (started 2026-12-02)

One agent per viewer, same brief: wrap existing methods in `<viewer>/remote_commands.py`, hook via `remote_commands()` (BaseWindow) or `attach_remote_control` (others), real offscreen test, **no EPICS/PVA writes, no motor moves, no hardware scan start/stop**, dialog-only actions → gaps, removals only from the view, no edits to shared files, no git.

| Viewer | Class | Hook |
|---|---|---|
| Area Detector | `DiffractionImageWindow` (BaseWindow) | `remote_commands()` |
| HKL 3D | `HKLImageWindow` (BaseWindow) | `remote_commands()` |
| Scan Monitor | `ScanMonitorWindow` | attach (its FLAG_PV caput excluded) |
| pyFAI | `PyFAIAnalysisWindow` | attach |
| Phase Fitter | `PhaseFitApp` | attach |
| RSM Grid Builder | `RSMGridBuilderDialog` | attach |
| HDF5 Viewer | `HDF5ImageViewer` | attach |
| Bayesian | (top-level window) | read/view only; scans, moves, and DB saves skipped |

- **Pushed** 2026-12-02: `origin/dev-osayi` 1c504a1 → **2fd0a9a** (fast-forward, by commit hash so the agents' WIP stayed local).

#### Agent results

**Scan Monitor (`ScanMonitorWindow`)**: done, 3 tests passed (real offscreen window, bogus channel, no PV server).
- Commands: `get_state`, `set_channel`, `connect`, `disconnect`, `set_save_targets`, `set_save_location`, `refresh_save_location` (read-only caget), `save_now` (writes cached frames to HDF5, no dialog), `get_activity`.
- Skipped (hardware): `_on_stop_scan_clicked` (FLAG_PV caput). The test asserts no command name contains "stop". `_on_start_scan_clicked` left out too.
- Noticed, not fixed: `btn_start_scan`/`btn_stop_scan` code is dead (buttons not in the .ui); the info timer cagets on the GUI thread every second; inline `setStyleSheet` violates the theme.qss rule.
- ⚠️ **Unix socket path limit (~108 chars).** A deep `PROJECT_ROOT` or a long pytest tmp path makes `attach_remote_control` return None silently. Follow-up: log a warning or fall back to a shorter dir.

**HKL 3D (`HKLImageWindow`)**: done, 3 tests passed (real window; fakes for the PVAReader, HDF5Handler, and grid client; `plotter.render` no-op because a real point cloud aborts with no GPU). Existing hkl tests still pass (19).
- Commands: `get_state`, `set_channel`, `connect`, `disconnect`, `set_plot_mode`, `set_levels`, `set_opacity`, `set_log_scale`, `set_camera`, `plot_cache`, `save_cache` (checks the monitor is stopped so it skips the QMessageBox; writes HDF5 and clears the cache), `open_slice_window`, `list_docks`, `show_dock`.
- Gaps: live-grid Save (QInputDialog), New grid (confirmation), slice-window loading.
- Skipped (PVA write): live-grid Start/Stop/Clear/Save via `GridControlClient.command`. Note: `set_plot_mode("gridded")` restarts the viewer's own status polling, which sends `get_stats` to the control channel (same as clicking the radio button).
- Noticed: the `rbtn_C`/`rbtn_F` pixel-order radios do nothing; the viewer still uses private `hkl3d_*` QSettings keys (AGENTS.md says BaseWindow should own them).

**pyFAI (`PyFAIAnalysisWindow`)**: done, 4 tests passed (real window and a real pyFAI integration of `tests/test_data/d350_CeO2-000000.tif` with the real PONI/mask; fakes for `pva.Channel`, the PVA publisher, and `load/save_config`).
- Commands: `get_state`, `get_calibration`, `load_poni(path)`, `set_mask(path)`, `clear_mask` (view only), `set_threshold`, `set_max_frames`, `set_paused`, `set_monitoring` (its own read-only input monitor), `get_pattern(frame, q_min, q_max)`, `get_waterfall`, `save_plot(path)` (`figure.savefig`), `launch_phase_fitter`.
- Gaps: `save_all` (file dialog + modal progress + message box); integration settings are hardcoded in `update_image` (points, unit, method, error model); no "integrate an image file" without also publishing to its own PV.
- Noticed: the default PONI fallback path doesn't exist; `load_config`/`save_config` write `config.json` into `src/dashpva/viewer/` (bypasses settings.py); the constructor always starts a PvaServer and a monitor; `self.channel` is unset if the PV connection fails.

**Bayesian (`BayesianViewer`, a QMainWindow)**: done, 3 tests passed (real window; `profile_store.active_source` patched so the DB isn't touched; points injected through the worker slot). The test asserts no command name contains start/stop/move/save/delete/reset.
- Commands (read/view only): `get_state`, `get_config`, `list_setups`, `load_setup` (form only), `refresh_profile`, `set_run_options` (doesn't start a run), `list_points`, `get_best`, `list_primary_objectives`, `set_primary`, `list_views`, `set_view`, `set_axes`, `set_fixed`, `update_surface` (model prediction only).
- Skipped (hardware): Start/Resume, Stop, Reset (can restore motors), Move to best, move to a clicked point, commit-PV writes. Skipped (DB): Save, Save As, Delete setup.
- Noticed: AGENTS.md still calls bayesian_viewer the "inline Catppuccin" exception, but the code now inherits the global theme, so the doc is stale.

⚠️ **Socket path limit hit again (pyFAI)**: two agents independently ran into the ~108-char Unix socket limit. Production paths are fine (`…/DashPVA/.remote_control/PyFAIAnalysisWindow-<pid>.sock` ≈ 80 chars), but failure is **silent** for non-BaseWindow viewers. Follow-up: log a clear warning on failure.

**HDF5 Viewer (`HDF5ImageViewer`)**: done, 3 tests passed (real window, real h5 in tmp, no fakes; `HOME` pointed at tmp because the viewer writes `~/.dashpva/hdfviewer_config.json`). 17 commands.
- Commands: `open_file`, `close_file` (view only), `list_files` (one file at a time), `file_tree`, `select_dataset`, `show_dataset`, `set_load_options` (frames, downsample, crop; `reload=`), `reload_dataset`, `get_state`, `set_frame` (relative to the first loaded frame), `set_colormap`, `set_levels`, `set_log_scale`, `set_threshold`, `draw_roi`, `get_roi`, `clear_roi`.
- Gaps: `select_file` (dialog), `analyze_speckle` (writes `speckle_profile.pdf` to the cwd + `plt.show()`), `plot_motor_positions` (matplotlib windows), no ROI stats method, no export.
- Noticed: the UI log-scale checkbox only rescales the levels, and the `log1p` is applied only on reload, so toggling it doesn't change the image until you double-click again (`set_log_scale` reloads to be correct); `load_data` doesn't reset the selected dataset; hardcoded `/gdata/dm/9IDD/` default + `chmod 0o666` on its config; hardcoded `~/DashPVA/.venv/lib/python3.11` plugin fallback.

**Phase Fitter (`PhaseFitApp`)**: done, 7 tests passed (real window, real HfO2 CIF loading from `tests/test_data`, a real background fit on a synthetic pattern; no fakes).
- Commands: `get_state`, `get_fit_params`, `set_paths`, `auto_detect_paths`, `load_cifs(cif_dir, wavelength_A)` (skips the wavelength QInputDialog), `load_and_integrate` (pre-checks paths so no warning box), `set_patterns`, `select_pattern`, `get_pattern`, `select_phases`, `select_all_phases`, `set_fit_params`, `load_config(path)`, `save_config(path)`, `fit_current`, `fit_all`, `get_results`, `get_live_history`, `set_live_options` (doesn't connect), `disconnect_live` (view only), `stop_watch`. Fits are refused while busy, while live is connected, or with nothing selected.
- Gaps: Export CSV (the logic sits after `QFileDialog`; suggest `export_csv(path=None)`), turning watch mode on (Ok/Cancel box), browse buttons.
- Skipped (PVA write): live connect (confirmation box + starts a PvaServer publishing `{address}:phaseFit` on every fit).
- ⚠️ Noticed: fit and integration errors pop a modal `QMessageBox.critical`, so a remote failure blocks until someone clicks (the MCP times out after 30 s with "a dialog may be waiting"). `load_and_integrate` has no try/except around `load_poni`.

**Area Detector (`DiffractionImageWindow`)**: done, 5 tests passed (real window, no PVA connection; fake test image + a SimpleNamespace reader for the ROI/pixel/stats test). 31 commands.
- Commands: `get_state`, `set_channel`, `start_live_view`/`stop_live_view` (read-only monitor), `set_plot_rate`, `set_log_scale`, `set_freeze`, `set_transpose`, `set_autoscale`, `set_threshold`, `set_apply_mask`, `set_show_rois`, `set_hkl_enabled`, `set_pixel_ordering`, `rotate`, `set_levels`, `pixel_value(x, y)` (+ q values), `set_roi_visible`, `list_rois`, `roi_stats`, `add_manual_roi`, `set_manual_roi`, `remove_manual_roi` (view + its saved box position in QSettings; no files), `show_roi_stats_panel`, `set_waterfall`, `clear_waterfall`, `set_beam_fit`, `clear_beam_fit`, `list_docks`, `show_dock`, `reset_layout`.
- Gaps: load mask, export JSON mask, detect dead pixels (dialogs); clear mask (dialog **and** `MaskManager.clear_mask` deletes the mask file on disk, so doubly excluded); crosshair (double-click only).
- Skipped (PV publishing): manual-ROI broadcast PvaServer, beam-fit "Broadcast fit as PVs".
- Noticed: module-level `rot_gen` shares rotation state across windows; `closeEvent` ends with a no-op `self.file_writer_thread` (probably meant `.wait()`).
- ⚠️ Third agent to hit the socket path limit (`DiffractionImageWindow` is a long class name).

**RSM Grid Builder (`RSMGridBuilderDialog`)**: done, 4 tests passed (real dialog, real `build_volume` + save on synthetic scans from `tests/unit/_synthetic_hdf5`, real cancel of a 400-frame build; QMessageBox patched to `pytest.fail` to prove no popup).
- Commands: `get_state`, `add_files(paths)`, `remove_file(path)` (list only, never disk), `set_resolution`, `set_bounds`, `set_options` (mask, transposed, monitor), `set_output(path)`, `memory_estimate`, `start_build` (repeats `_start`'s checks as ValueError; the build writes the volume to the output path, so that is the "save"), `cancel_build`.
- For remote builds, `start_build` swaps `worker.finished` to a handler that is `_on_finished` minus the two QMessageBox lines (~5 duplicated lines). GUI builds still show the popup.
- Gaps: file dialogs (`_add_files`, `_browse_output`), Close.
- Noticed: `test_rsm_grid_builder_controls.py` created real sockets in `PROJECT_ROOT/.remote_control` (fixed globally, below).

### Integration of the 8 viewers (2026-12-02)

- **Shared fixes I made:**
  - `RemoteControlServer.start` now **logs why** a socket failed (path length + Qt error) instead of failing silently. BaseWindow's duplicate warning removed.
  - `tests/conftest.py` autouse fixture `_remote_control_dir`: every test's sockets go to `tmp_path_factory.getbasetemp()/rc`. That keeps sockets out of the project dir (older tests that build viewers were creating real sockets) and keeps paths under the Unix limit.
- **Full-suite crash hunt:**
  - With all 8 agent test files: 1031 passed, but the process **crashed at a random point ~60% of runs** (segfault inside pyqtgraph `WidgetGroup.autoAdd` during window construction, or "FATAL: exception not rethrown" at exit).
  - Baseline without agent tests: 3/3 clean. Each half of the agent tests alone: 3/3 clean. So no single bad test; it's cumulative across many Qt/pyqtgraph windows created and destroyed in one process.
  - First try: Phase Fitter fixture now waits for its workers before teardown (correct anyway, didn't fix it).
  - Fix under test: `gc.collect()` after every test in the conftest autouse fixture, so pyqtgraph objects are freed at a known point instead of mid-construction of the next window.
  - Result: forced `gc.collect()` after **every** test removed the mid-run segfaults but made the suite ~3× slower (48 s → ~150 s; the heap grows). Narrowed to tests that use a `window`/`dialog` fixture → ~80 s, **6/6 runs with no mid-run segfault**.
  - **Still open:** about 1 run in 4 aborts **at interpreter exit after all 1031 tests pass** ("FATAL: exception not rethrown"). Threads alive at exit: bluesky RunEngine, ophyd pyepics callback threads, ~75 native threads (EPICS CA / pvaccess). This is glibc cancelling a native EPICS thread during shutdown. Not chased further (each try costs ~80 s at a 25% hit rate).
- **CI check (important):** `.github/workflows/ci.yml` runs pytest with only `--extra area-det --group dev`, on PRs and pushes to `main` (not on dev-osayi pushes). In a CI-identical env (`UV_PROJECT_ENVIRONMENT=~/tmp/ci-venv`, `uv sync --locked --extra area-det --group dev`), collection **failed**: `mcp` missing (`test_mcp_server.py`, `test_remote_control.py`, both already on dev-osayi!), `ssrl_xrd_tools` missing (phase fitter), `pyvista` missing (workbench). Fixed with module-level `pytest.importorskip(...)` (the repo's existing pattern). CI-identical run: **955 passed, 14 skipped, exit 0**. Follow-up idea: add `--extra mcp` to the CI test job so the MCP tests actually run there.
- Commits on `add/mcp-workbench` (on top of the pushed 2fd0a9a):
  - `840a151 fix: skip mcp and workbench remote tests when their optional extras are missing`
  - `61989e8 change: log why a remote-control socket fails and keep test sockets in a short temp dir`
  - `8c93972 add: remote commands for the area detector, hkl 3d, scan monitor and pyfai viewers`
  - `a9b27a7 add: remote commands for the phase fitter, rsm grid builder, hdf5 viewer and bayesian viewers`
- Full local suite: **1031 passed** (see the exit caveat above). Ruff clean on `src/dashpva/` + all changed tests.

### What the MCP can't do (as of 2026-12-02)

- **No hardware writes:** no caput/PV puts, no motor moves, no starting/stopping beamline scans (Scan Monitor stop-scan, Bayesian start/stop/reset/move, HKL 3D live-grid start/stop/clear/save, Phase Fitter live publishing, Area Detector PV broadcasts).
- **No deleting from disk:** no "remove file from tree" at all yet; ROI delete is workspace-only; mask clear excluded (it deletes the mask file).
- **Dialog-only actions skipped:** Workbench remove file/folder, rename ROI, ROI-calc save-as; HKL 3D grid save/new grid; Phase Fitter export CSV, turning watch mode on; pyFAI save-all; Area Detector load/export mask, dead-pixel detection; HDF5 viewer speckle/motor plots.
- **No visuals:** no screenshots or image export, so Claude reads state, not pixels. No session save, no 1D CSV.
- **Windows not covered:** Workflow setup (consumers/associator/collector have no headless methods), Launcher (launch only, no stop), metadata/HDF5 converter tools, RSM parameter IOC GUI, mask viewer, VIT viewer, analysis window, slice window internals.
- **Can't close/stop** viewers it launched. No profile/config edits.
- **Modal error popups block** a command until someone clicks (e.g. Phase Fitter fit errors); the MCP gives up after 30 s.
- **Environment limits:** same machine, same user, same checkout (`PROJECT_ROOT`); Linux/macOS only; very deep project paths can exceed the Unix socket limit (now logged).
- **Untested against live data:** the live viewers were tested with no channel or with fakes; Workbench slice tools not tested on a real HKL point cloud.
