---
tags:
  - configuration
  - database
  - profiles
---

# Configuration and Profiles

## Single runtime boundary

Application code reads configuration from `src/dashpva/settings.py`:

```python
import dashpva.settings as app_settings

channels = app_settings.METADATA_CA
output = app_settings.PROJECT_ROOT / "outputs" / "result.h5"
config_path = app_settings.ensure_path()
```

Do not parse a profile or TOML independently inside a viewer. `settings.py` is responsible for source selection, defaults, normalization, and exported constants.

## Source priority

```mermaid
flowchart TD
    Locator[Explicit locator or persisted selection] --> Detect{Locator type}
    Detect -->|profile ID / profile:name| DB[(SQLite profile)]
    Detect -->|path| TOML[TOML file]
    Detect -->|none| Selected[Selected DB profile]
    Selected -->|none available| Defaults[Minimal defaults]
    DB --> Raw[RAW_CONFIG]
    TOML --> Raw
    Defaults --> Raw
    Raw --> Resolver[resolve_profile_config]
    Resolver --> Effective[CONFIG + exported constants]
```

Database profiles are the primary product path. TOML is retained for legacy configurations, imports, exports, and one-off operation.

## Selecting and reloading

`settings.set_locator()` accepts:

- an integer profile ID,
- a `profile:<name>` string,
- a TOML path,
- or `None` for auto-detection.

After changing the source, call `settings.reload()` to refresh module-level values. The environment variable is spelled `DASPVA_CONFIG_LOCATOR` in the current source.

Useful diagnostics:

- `settings.SOURCE_TYPE` — `db`, `toml`, or `None`
- `settings.LOCATOR` — active source locator
- `settings.RAW_CONFIG` — exact persisted mapping
- `settings.CONFIG` — resolved effective mapping
- `settings.ensure_path()` — materializes effective DB configuration as a temporary TOML when a path-based API requires one

## Profile resolution

`src/dashpva/utils/config/resolver.py` builds an effective `HKL` mapping from canonical `IOC_RSM_PARAMETER` data when present. It:

- validates schema version 1,
- validates unique unprefixed record names,
- generates sample and detector circle-axis PV mappings,
- derives energy, UB matrix, direction, and detector-setup channels from `IOC_PREFIX`,
- preserves unmanaged extension fields,
- never mutates the persisted raw mapping.

This makes the IOC parameter model canonical while maintaining the runtime shape expected by HKL consumers.

## Workflow UI

`src/dashpva/workflow/workflow.py` is the operator-facing configuration manager. It can:

- create, select, rename, duplicate, and delete DB profiles,
- import TOML into a newly named DB profile,
- edit structured profile content,
- select consumer implementations,
- start and stop associator and analysis processes,
- show subprocess output and status,
- manage consumer counts, including the single-consumer constraint for stateful live gridding.

When configuration is missing, viewers should direct users to this Workflow dialog rather than opening an arbitrary file chooser as fallback.

## Concurrency and safe saves

`src/dashpva/utils/config/source.py` supports strict reads and compare-and-swap writes using content revisions. TOML access uses lock files plus platform file locking where available. Save results distinguish:

- saved,
- revision conflict,
- error.

This prevents a stale editor from silently overwriting a newer profile/configuration revision.

## Application defaults versus UI state

- Seed application/profile defaults through `src/dashpva/scripts/seed_settings_defaults_sql.py` and `seed_profile_defaults_sql.py`.
- Store only machine-local UI geometry, dock state, and widget input state in `QSettings`.
- Never use `QSettings` as the application configuration database.

## Configuration-related tests

- `tests/unit/test_settings.py`
- `tests/unit/test_config_resolution.py`
- `tests/unit/test_config_cas.py`
- `tests/unit/test_hkl_config_semantics.py`
- `tests/unit/test_seed_defaults.py`
- `tests/unit/test_seed_profile_defaults.py`
- `tests/unit/test_workflow_config_tree.py`

See [[04 - Data Pipelines]] for how profiles feed processors.
