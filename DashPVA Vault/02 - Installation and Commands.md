---
tags:
  - installation
  - cli
  - operations
---

# Installation and Commands

## Requirements

- Python `>=3.11,<3.13`
- Git
- Linux, macOS ARM64, or Windows as represented by the uv lock environments
- EPICS/PVA runtime support for streaming editions

## Installer

```bash
git clone https://github.com/AdvancedPhotonSource/DashPVA.git
cd DashPVA
bash install.sh
```

The installer uses `uv sync` and records the chosen edition in `.dashpva_edition`.

| Edition | Dependency layer | Intended use |
| --- | --- | --- |
| Full | `DashPVA[full]` | Streaming, standalone analysis, and Bayesian tools |
| Area Detector | `DashPVA[area-det]` | Lean live detector and EPICS operation |
| Standalone | `DashPVA[standalone]` | Offline analysis without streaming |
| Bayesian | `DashPVA[bayesian]` | Area detector foundation plus blop/Ax/BoTorch |

Non-interactive choices:

```bash
bash install.sh --full
bash install.sh --area-det
bash install.sh --standalone
bash install.sh --bayesian
bash install.sh --update
```

The launcher filters entries using `.dashpva_edition` and each view's `requires` tuple in `src/dashpva/viewer/launcher/registry.py`.

## Main commands

| Command | Purpose |
| --- | --- |
| `DashPVA run` | Open the launcher and process tracker |
| `DashPVA setup` | Open the Workflow/profile/consumer manager |
| `DashPVA detector` | Open the area detector viewer |
| `DashPVA hkl3d` | Open the live HKL 3D viewer |
| `DashPVA workbench` | Open offline 1D/2D/3D analysis |
| `DashPVA h5viewer` | Open the lightweight HDF5 browser |
| `DashPVA pyfai` | Open live pyFAI azimuthal integration |
| `DashPVA phasefitter` | Open XRD phase fitting |
| `DashPVA rsmgrid` | Build a gridded reciprocal-space volume |
| `DashPVA bayesian` | Open Bayesian scan optimization |
| `DashPVA monitor scan` | Open the scan monitor |
| `DashPVA ioc` | Run the RSM-parameter IOC with its GUI |
| `DashPVA ioc --no-gui` | Run the RSM-parameter IOC headlessly |

Run `DashPVA --help` and `DashPVA COMMAND --help` for the exact installed interface.

## Detector connection

```bash
DashPVA detector --pv s6lambda1:Pva1:Image
DashPVA detector --prefix s6lambda1
```

`--pv` is used verbatim. `--prefix` appends `:Pva1:Image`. Do not pass both.

## Simulation

Random 1024×1024 uint8 frames at 10 fps:

```bash
DashPVA sim
```

CeO2 TIFF frames suitable for pyFAI testing:

```bash
DashPVA sim pyfai
```

Moving synthetic probe beam for beam-profile tools:

```bash
DashPVA sim probe
```

All simulators accept command-specific options; inspect them with `--help`. The default image channel is `pvapy:image`.

## Development environment

```bash
uv sync --extra full --group dev
uv run pytest
uv run ruff check src/dashpva/
```

Target a small test set first while iterating:

```bash
uv run pytest tests/unit/test_settings.py
uv run pytest tests/unit/test_cli.py
```

See [[07 - Developer Guide]] for repository rules and [[09 - Operations and Troubleshooting]] for beamline startup concerns.
