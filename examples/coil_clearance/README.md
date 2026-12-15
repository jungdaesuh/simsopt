# Coil-Clearance Stage-2 and Single-Stage Examples

This directory contains clean, device-spec-driven coil optimization drivers for
Stage-2 (fixed plasma surface) and single-stage (live Boozer plasma surface)
optimization under both soft-penalty (`--constraint-method penalty`) and
Augmented Lagrangian Method (`--constraint-method alm`) formulations, with
point-cloud and signed-distance-field (SDF) hardware keep-out support.

## Entry points

- `run_stage2.py`: Stage-2 coil optimization against a fixed target plasma
  surface; writes `results.json`, `biot_savart_opt.json`, and a schema-1
  `resume_packet/` for single-stage continuation.
- `run_single_stage.py`: Single-stage optimization of coils together with a
  re-solved vacuum Boozer plasma surface; supports atomic checkpointing,
  resumption, and `best_feasible/` incumbent export.

All physical device limits are supplied at runtime via `--device-spec <file.json>`
(see `constraint_table.DeviceSpec`); no machine-specific numbers are stored in
this directory.

## Dependencies

- **Core SIMSOPT + penalty mode (`--constraint-method penalty`)**: requires this
  `simsopt` checkout built with its C++ extension (`simsoptpp`).
- **ALM mode (`--constraint-method alm`)**: additionally requires `simsopt-alm`
  at a revision providing `simsopt_alm.measurement`, `dof_scale` box
  projection, and `trust_radius_max` resume validation.
  Both drivers' `--help` output and `--constraint-method penalty` start without
  `simsopt-alm` or `simsopt_alm.measurement`; selecting
  `--constraint-method alm` without them raises an explicit `RuntimeError`.

## Quick check

```bash
python examples/coil_clearance/run_stage2.py --help
python examples/coil_clearance/run_single_stage.py --help
```
