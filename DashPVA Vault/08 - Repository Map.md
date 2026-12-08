---
tags:
  - repository
  - source-map
---

# Repository Map

## Root

| Path | Role |
| --- | --- |
| `README.md` | User-facing overview, installation, and operating notes |
| `AGENTS.md` | Maintainer architecture and contribution rules |
| `pyproject.toml` | Package metadata, dependencies, editions, Ruff, pytest |
| `uv.lock` | Reproducible dependency resolution |
| `install.sh` | Edition-aware uv installer/updater |
| `pv_configs/` | Example and beamline TOML configurations |
| `notebooks/` | Tutorials and analysis notebooks |
| `tests/` | Unit, integration, benchmark, and sample data |

## Package

| Path | Role |
| --- | --- |
| `src/dashpva/cli.py` | Click command tree and subprocess launchers |
| `src/dashpva/settings.py` | Effective runtime configuration and NeXus schema |
| `src/dashpva/gui/` | Qt Designer files, shared theme, GUI helpers |
| `src/dashpva/viewer/` | Top-level applications and components |
| `src/dashpva/workflow/` | Profiles and managed consumer orchestration |
| `src/dashpva/consumers/` | pvapy processors and IOC/simulation servers |
| `src/dashpva/utils/` | Shared data, analysis, transport, and persistence logic |
| `src/dashpva/database/` | SQLAlchemy models, managers, interface, SQLite setup |
| `src/dashpva/hdf_viewer/` | Focused HDF5 viewer implementation |
| `src/dashpva/scripts/` | Idempotent database seed scripts |

## Viewer map

| Path | Application/domain |
| --- | --- |
| `viewer/core/` | BaseWindow and BaseDock infrastructure |
| `viewer/launcher/` | Main launcher, process/log/update dialogs, registry |
| `viewer/area_det/` | Live area-detector display and analysis docks |
| `viewer/workbench/` | Offline file analysis and 1D/2D/3D workspaces |
| `viewer/hkl3d/` | Live reciprocal-space visualization |
| `viewer/rsmgrid/` | Reciprocal-space volume construction |
| `viewer/bayesian/` | Adaptive scan optimization and signal adapters |
| `viewer/pyFAI_analysis.py` | Live 2D-to-1D diffraction reduction |
| `viewer/phase_fitter.py` | XRD phase fitting |
| `viewer/scan_view.py` | Scan monitoring and save control |
| `viewer/tools/` | File and metadata conversion utilities |
| `viewer/documentation/` | Auto-discovered viewer documentation dialog |

## Utility map

| Concern | Files |
| --- | --- |
| Configuration | `config/source.py`, `config/resolver.py`, `config/repository.py` |
| PVA/frame transport | `pva_reader.py`, `frame_delivery.py`, `preview.py` |
| HDF5 | `hdf5_writer.py`, `hdf5_handler.py`, `hdf5_loader.py` |
| RSM | `rsm_geometry.py`, `rsm_converter.py`, `rsm_gridder.py`, `rsm_live_grid.py` |
| Metadata | `metadata_binding.py`, `metadata_converter.py`, `hkl_axes.py` |
| Analysis | `stats_analysis.py`, `peak_fit.py`, `roi_ops.py`, `point_sampling.py` |
| Volumes | `volume_io.py`, `rsm_grid_transport.py`, `rsm_grid_session.py` |
| UI support | `log_manager.py`, `mask_manager.py`, `size_manager.py` |

## Consumer map

| Path | Role |
| --- | --- |
| `consumers/core/base_hpc.py` | Common pvapy image processor behavior |
| `consumers/core/base_meta_associator.py` | Metadata sampling and frame association |
| `consumers/core/base_analysis_processor.py` | Analysis image/ROI/attribute scaffolding |
| `consumers/hpc/meta/` | Metadata, MCA, and passthrough processors |
| `consumers/hpc/analysis/` | RSM and general analysis processors |
| `consumers/caIOC_servers/` | Detector/probe/RSM simulation servers |
| `consumers/ioc_rsm_parameter.py` | Profile-driven RSM parameter IOC and editor |

## Where to start for a change

- New configuration field → `settings.py`, DB seeds/profile model, Workflow UI, tests.
- New panel behavior → the owning dock module.
- New viewer behavior → owning workspace/component, with a thin window forward if needed.
- New live processor → subclass the relevant consumer base.
- New HDF5 field/layout → `hdf5_writer.py` plus focused tests.
- New cosmetic appearance → `gui/theme.qss` and widget selectors.
- New launcher application → CLI command plus launcher registry entry.
