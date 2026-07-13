# SpatialSynchronization

Static ray-traced LiDAR-INS spatial extrinsic calibration simulator.

The simulator now models the physical observation chain:

```text
static LiDAR-INS pose -> raster scan angles -> noisy emitted rays
-> ray-target intersections -> noisy LiDAR ranges
-> raw 200 Hz INS samples -> averaged INS pose -> extrinsic calibration
```

It estimates the LiDAR-to-INS rotation `R_IL` and translation `t_IL` using the
active column-vector convention:

```text
p_W = R_WI @ (R_IL @ p_L + t_IL) + t_WI
```

## Install

```bash
uv sync
```

## CLI

```bash
uv run python -m spatial_sync validate-config configs/baseline.yaml
uv run python -m spatial_sync test-model configs/model_test.yaml
uv run python -m spatial_sync run configs/experiments/range_noise.yaml
uv run python -m spatial_sync run-suite configs/suites/smoke.yaml
uv run python -m spatial_sync summarize outputs/latest
uv run python -m spatial_sync plot outputs/latest
uv run python -m spatial_sync report outputs/latest
```

## Configuration

The config tree separates baseline model settings from experiment overrides:

```text
configs/
  baseline.yaml
  profiles/{smoke,screening,final}.yaml
  scanners/raster_default.yaml
  targets/{three_planes,sphere_field}.yaml
  poses/manual_balanced.yaml
  noise/baseline.yaml
  experiments/*.yaml
  suites/*.yaml
```

Experiment files inherit a profile and override only the intended factor.
First-stage excluded uncertainty sources such as timing offset, outliers, INS
bias, random walk, and target-survey uncertainty are rejected unless disabled.

## Outputs

Each run writes:

```text
outputs/<run_id>/
  resolved_config.yaml
  provenance.json
  targets.json
  poses.json
  rays.csv
  hits.csv
  trials.csv
  summaries.csv
  failures.csv
  observability.csv
  factor_rankings.csv
  figures/
  report.md
```

`outputs/latest/` is replaced with the most recent completed run.

## Tests

```bash
uv run pytest
```

Tests cover transform conventions, raster generation, analytic plane/sphere
intersections, occlusion, physical angular/range noise placement, raw INS
averaging on `SO(3)`, deterministic dataset generation, ideal recovery, and
degenerate single-plane controls.
