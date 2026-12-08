---
tags:
  - operations
  - troubleshooting
  - beamline
---

# Operations and Troubleshooting

## Recommended startup order

### Simple direct viewing

1. Confirm the detector PVA channel is publishing.
2. Open `DashPVA detector --pv CHANNEL`.
3. Verify frame counts and preview metrics in the Stats dock.
4. Configure ROI/mask/analysis panels as needed.

### Managed RSM pipeline

1. Open `DashPVA setup`.
2. Select and review the DB profile.
3. Start the profile-driven IOC if needed: `DashPVA ioc`.
4. Start metadata associator consumer(s).
5. Start the collector/pipeline services expected by the deployment.
6. Start exactly one live-grid analysis consumer when using stateful gridding.
7. Open `DashPVA hkl3d` against the configured analysis output.

### Local smoke test

```bash
# terminal 1
DashPVA sim

# terminal 2
DashPVA detector --pv pvapy:image
```

Use `DashPVA sim pyfai` for diffraction reduction or `DashPVA sim probe` for beam-profile testing.

## Configuration failures

Check:

- active source: `settings.SOURCE_TYPE`,
- active locator: `settings.LOCATOR`,
- selected profile in Workflow,
- profile schema and required sections,
- generated effective values in `settings.CONFIG`,
- that `settings.reload()` ran after source changes.

Prefer fixing the DB profile in Workflow. Do not bypass missing configuration by selecting arbitrary files inside a viewer.

## No detector frames

- Verify the exact PVA channel name.
- Distinguish a detector prefix from a full channel (`--prefix` appends `:Pva1:Image`; `--pv` does not).
- Confirm pvapy/pvaccess is installed by using an area-detector/full edition.
- Check network/EPICS environment and host routing.
- Inspect Workflow console startup messages and durable logs.
- Test with the local `pvapy:image` simulator to separate application issues from beamline transport.

## EPICS DBD error

If the runtime reports that it cannot find a DBD directory, set the installation-specific path, for example:

```bash
export EPICS_DB_INCLUDE_PATH=/APSshare/epics/base-7.0.8/dbd
```

Persist it in the appropriate shell startup file only after confirming the site's EPICS base version.

## Metadata missing or rejected

The associator requires a current value with a timestamp close enough to the frame timestamp after applying the configured offset. Review:

- metadata channel names,
- CA/PVA reachability,
- timestamp offset,
- tolerance,
- value type,
- processor counters for processed and discarded metadata.

Repeated tolerance warnings are rate-limited; counters are a better measure than console volume.

## Preview skips and frame gaps

Preview skips can be intentional. The latest-frame GUI mechanism coalesces updates so the display remains responsive. Stats distinguish attempted processing, observed frame-ID gaps, intentional preview skips, and rejected previews. Use acquisition caches/HDF5 output—not the visible rolling preview—for quantitative completeness.

## HDF5 output issues

- Confirm output paths come from the active profile/settings.
- Review writer completion messages and logs.
- Verify axis-label mappings if motor datasets are absent.
- Remember that unmapped raw motor PV names are intentionally skipped.
- Test file structure with the HDF5 Viewer or Workbench.

## GUI layout problems

- Saved geometry and dock state live in `QSettings`, not profiles.
- A changed dock set requires a dock-state version bump in that viewer.
- Missing `.ui` files should be checked under `src/dashpva/gui/`.
- Run Qt tests with `QT_QPA_PLATFORM=offscreen` on headless systems.

## `DashPVA` command not found

The `DashPVA` command is a symlink in `~/.local/bin` that points to the executable inside the venv:

```
/home/beams/<user>/.local/bin/DashPVA  ->  /home/beams/<user>/DashPVA/.venv/bin/DashPVA
```

On beams machines `/home/beams/<user>` is itself a symlink to `/home/beams0/<user>`, so either path works.

Recreate the link:

```bash
mkdir -p /home/beams/<user>/.local/bin
ln -sf /home/beams/<user>/DashPVA/.venv/bin/DashPVA /home/beams/<user>/.local/bin/DashPVA
```

Put `~/.local/bin` on PATH and check:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc
which DashPVA
```

If `.venv/bin/DashPVA` itself is missing, run `uv sync` in the repo first so the link has a target.

## Opening this vault in Obsidian

Obsidian is installed as a user Flatpak (`md.obsidian.Obsidian`), so it is not on PATH. The vault root is the DashPVA repo (where `.obsidian/` lives); notes are in `DashPVA Vault/`.

```bash
flatpak run md.obsidian.Obsidian "obsidian://open?path=/home/beams/<user>/DashPVA"
```

Optional alias:

```bash
echo "alias obsidian='flatpak run md.obsidian.Obsidian'" >> ~/.bashrc && source ~/.bashrc
```

If Obsidian cannot see the folder (the Flatpak only has `home` access and the real path is under `/home/beams0`):

```bash
flatpak override --user --filesystem=/home/beams0/<user> md.obsidian.Obsidian
```

## Logs and process isolation

Most tools run as separate subprocesses. A failed child does not necessarily terminate the launcher. Use the launcher's process/log views, Workflow console for operator progress, and the configured durable logs for tracebacks and post-run diagnosis.

See [[02 - Installation and Commands]], [[03 - Configuration and Profiles]], and [[04 - Data Pipelines]].
