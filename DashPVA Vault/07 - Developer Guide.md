---
tags:
  - development
  - testing
  - conventions
---

# Developer Guide

## Setup and validation

```bash
uv sync --extra full --group dev
uv run pytest tests/unit/test_relevant_feature.py
uv run pytest
uv run ruff check src/dashpva/
```

Qt tests run headlessly because `tests/conftest.py` defaults `QT_QPA_PLATFORM=offscreen`.

## Add a standalone viewer

1. Create a module under `src/dashpva/viewer/`.
2. Inherit `BaseWindow`, not raw `QMainWindow`.
3. Place the Designer file under `src/dashpva/gui/` and pass its name to `BaseWindow`.
4. Keep the window a coordinator; move panel logic into components.
5. Use `dashpva.settings` for all runtime configuration.
6. Add a runnable `__main__` block that creates `QApplication`, calls `configure_app`, shows the window, and enters the event loop.
7. Register a subprocess-launching Click command in `src/dashpva/cli.py`.
8. Add `doc/index.html` next to the viewer, in the format below.

## Viewer documentation: follow the Area Detector

Issue #93. The reference page is `src/dashpva/viewer/area_det/doc/index.html` (branch `add/area-det-docs`, worktree `trees/ad-doc`). Every viewer's doc page uses the same layout and `<style>` block; only the content changes. Claude skill: `viewer-docs`.

The **Documentation** menu (from `BaseWindow`) opens `DocumentationDialog`, which loads `doc/index.html` next to the viewer's module and builds a searchable left menu from the `<h2>` and `<h3>` headings.

### Files

- `viewer/<name>/doc/index.html`, with screenshots in `viewer/<name>/doc/img/*.png`.
- Single-file viewers (`scan_view.py`, `phase_fitter.py`, …) use `viewer/doc/<module>/index.html`, and the viewer sets `self.doc_path` to that folder. Never `viewer/doc/index.html`, which every flat viewer would share.
- Scan View, Phase Fitter, pyFAI, Bayesian and VIT are plain `QMainWindow`s with no Documentation menu yet. Their pages are written ahead and show once each viewer moves to `BaseWindow`.

### Page layout

1. Copyright/BSD comment block, then `<title><Viewer> Documentation</title>` and the reference `<style>` block.
2. `<h1>` viewer name.
3. **Introduction** (`<h2 id="intro">`): one short paragraph on what it does.
4. **Quick Use** (`<h2 id="quick-use">`): numbered steps from launch to a working view. The first step gives the launcher path and the CLI command (e.g. `DashPVA detector`). One action per step, UI labels in bold exactly as on screen, and a screenshot under steps that need one (`<p class="shot"><img src="img/….png" width=… height=… /></p>`).
5. **Docks** (`<h2 id="docks">`): one `<h3 id="…">` per dock in Windows-menu order, with one bullet per control: **Label**, then what it does. Group related toggles on one line. Use nested bullets only for modes the user must pick between, saying when to use each.
6. Footer: `<p class="note">File: <code>viewer/<name>/doc/index.html</code></p>`.

### Writing rules

- Copy labels from the code (`.ui` and dock files), not from memory.
- Write for the user: what the control does, plus any trap. No class names or internals.
- Short sentences, with units as shown in the UI.

**Check**: open the viewer, then **Documentation**. Every heading is in the left menu, search finds a control, images load, and labels match the live UI.

**Still missing** (from #93): Scan View, Phase Fitter, pyFAI, Bayesian (README in the wrong place), VIT. Area Detector is done on `add/area-det-docs` (not merged yet).

## Add a dock

Inherit `BaseDock` from `viewer/core/docks/base_dock.py`. Supply:

- a title,
- `main_window`,
- a consistent `segment_name`,
- a Qt dock area,
- initial visibility.

Build the content after `super().__init__()`. `BaseDock.setup()` handles insertion, a stable namespaced `objectName`, visibility, and the Windows-menu toggle action.

After changing a viewer's dock set, increment only that viewer's dock-state version. Establish the initial layout after all docks exist using `splitDockWidget`, `tabifyDockWidget`, and `resizeDocks`.

## Component ownership

- Windows coordinate shared state and cross-component signals.
- Workspaces own their plot/image viewer and direct controls.
- Docks own their calculations, formatting, and presentation.
- Components obtain shared state through `main_window` forwards.
- Add a narrow window property/method rather than making components depend on sibling internals.

## Configuration

- Import `dashpva.settings as app_settings`.
- Prefer DB profile support for new features.
- Use `app_settings.ensure_path()` only when an external/path-based API needs a TOML file.
- Build paths from `app_settings.PROJECT_ROOT`.
- Put defaults in the DB seed scripts, not in `QSettings`.
- Warn users to use Workflow when required configuration is absent.

## Styling

- Put cosmetic styles in `src/dashpva/gui/theme.qss`.
- Target widgets with object names or dynamic properties.
- Do not call `setStyleSheet()` for ordinary cosmetics; the Bayesian viewer is the documented palette exception.
- Right-align text in line edits, spin boxes, and editable combos in `.ui` files.
- Give numeric fields a fixed width to avoid layout movement.

## Persistence

`BaseWindow` provides shared QSettings-backed persistence for geometry, dock state, named inputs, and supported session paths. For custom persistence, use an application/viewer-specific QSettings namespace. Keep physical UI state out of DB profiles.

### Standard format: follow the Area Detector

The Area Detector (`area_det_viewer.py`, PR #193, commit `ff66e99`) is the reference for putting a viewer on `BaseWindow` persistence. Every viewer should look like this:

```python
_DOCK_STATE_VERSION = 3          # module level; bump when the dock set changes

class DiffractionImageWindow(BaseWindow):
    dock_state_version = _DOCK_STATE_VERSION
    #: Set from the launch channel each run; restoring it would override that.
    persist_input_skip = {"pv_prefix"}

    def __init__(self, ...):
        super().__init__(ui_file_name=..., viewer_name=...)
        self.restore_geometry()  # optional: avoids a size jump before show()
        self.show()
        ...                      # build docks, then _apply_default_layout()

    def _reset_layout(self):
        self._qsettings().remove("dock_state")
        ...

    def closeEvent(self, event):
        ...                      # viewer-specific teardown only
        super().closeEvent(event)  # BaseWindow saves geometry, docks, inputs
```

Rules:

- **No `persist_state = False`.** Opting out turns off input saving as well, which is why #193 failed for the Area Detector at first.
- **No layout saving of the viewer's own.** Don't call `saveGeometry`/`saveState`/`restoreState` with a private `QSettings` key. `BaseWindow` restores layout once `__init__` finishes (`_restore_on_start`) and saves it in `closeEvent`. One persistence owner per window.
- **Set `dock_state_version`** on the class from the module `_DOCK_STATE_VERSION`.
- **List runtime-only inputs in `persist_input_skip`**: anything set from the launch channel, live data or a connection (PV prefix, freeze, status fields). Otherwise the old value overwrites the new one.
- **Give inputs an `objectName`.** Only named `QLineEdit`, `QComboBox`, spin boxes, check boxes, radio buttons and splitters are saved. Unnamed widgets and `qt_*` widgets are skipped.
- **Always call `super().closeEvent(event)`** at the end of the viewer's `closeEvent`.
- **Keep data that isn't an input on the viewer's own `QSettings`** (for example the Area Detector's manual ROIs and last prefix). That is fine; only geometry, docks and inputs must go through `BaseWindow`.
- **Expect a one-time layout reset** when moving a viewer over, because the storage key changes. Mention it in the PR.

Check it with a round trip: change inputs, close, reopen and confirm they come back, then reopen with a different channel and confirm skipped inputs keep the new value.

## HDF5

- Write with `utils/hdf5_writer.py` only.
- Keep `hdf5_handler.py` as a signal/slot delegator.
- Use `settings.HDF5_STRUCTURE` for NeXus schema.
- Resolve motor axes to semantic labels before writing.

## Tests by domain

| Domain | Representative tests |
| --- | --- |
| CLI/package | `test_cli.py`, `test_package_imports.py` |
| Configuration | `test_settings.py`, `test_config_resolution.py`, `test_config_cas.py` |
| GUI persistence | `test_ui_state_inputs.py`, `test_window_layout_persistence.py`, `test_session_restore.py` |
| Streaming | `test_frame_delivery.py`, `test_preview_delivery.py`, `test_performance_metrics.py` |
| RSM | `test_rsm_gridder_validation.py`, `test_rsm_live_grid.py`, `test_rsm_grid_transport.py` |
| ROI/analysis | `test_roi_visibility.py`, `test_stats_analysis.py`, `test_peak_fit.py` |
| Database | `test_database.py`, `test_seed_defaults.py` |

## Release sequence

1. Update `pyproject.toml` version.
2. Run `uv lock` and commit it with `pyproject.toml`.
3. Merge through a PR.
4. Run `uv sync` locally.
5. Tag the merged commit as `vX.Y.Z` and push the tag.
6. Create the non-draft GitHub release; this drives update discovery.
7. Verify both the application version state and GitHub Latest release.

## Commit messages

Use a one-line lowercase prefix such as `fix:`, `add:`, `feat:`, `change:`, or `remove:`. Large restructures use `Refactor`. Scope the message to staged changes and run Ruff first.

The complete contribution contract is in `AGENTS.md`.
