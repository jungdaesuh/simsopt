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

Supply physical limits with `--device-spec <file.json>` (see
`constraint_table.DeviceSpec`). The bundled example uses synthetic limits.

## Geometry checks

Both drivers apply the device's major and minor radius bounds to the
corresponding free winding-surface coefficients. A finite-build pack with
the `surface_tangent` frame requires a fixed major radius. If a saved
frame's axis radius differs from the winding surface's `rc(0,0)`, rebuild
the pack from its centreline. To use `--winding-surface-free-r0`, build the
pack with `--finitebuild-frame centroid` or `--finitebuild-frame frenet`,
or start with `--filament-only`.

The SDF check samples the coil channel against the hardware grid and also
checks grid nodes inside hardware against the swept channel boxes. This
second check catches small components enclosed by the channel when the
grid resolves their interior. The result is a clearance estimate. Features
below grid resolution can still be missed.

The plasma-surface check samples a field period at four sections per
shortest toroidal wavelength. It checks one section for axisymmetry.
Crossings between sampled sections can go undetected.

## Comparing and resuming hardware runs

Stage 2 uses the unweighted squared clearance penalty for its ALM hardware
row, even when the soft penalty weight is zero. A small squared penalty can
hide a clearance breach. Both drivers therefore check feasibility and update
multipliers using the signed worst shortfall. In single-stage ALM, the
point-cloud objective takes a smooth maximum over all station–point pairs.

When the required SDF sample count changes, the penalty blends the means on
the two neighboring grids. The single-stage smooth maximum includes samples
from both grids near the transition. The hard check always uses the grid
required by the covering radius. Ties between nearest hardware nodes can
still give different derivatives on either side of a tie.

Start a fresh solver from the input geometry if you have an older ALM
checkpoint with a hardware row or an older single-stage SDF penalty
checkpoint. These checkpoints contain evaluations or multipliers from the
previous formulas and the drivers reject them. Older top-level Stage-2
`biot_savart_opt.json` exports that serialized unbounded `±Infinity` DOF bounds
as JSON `null` (decoded as `NaN`) are likewise rejected on `--stage2-bs-path`
reload; load `resume_packet/biot_savart_opt.json` or re-export the seed
instead. For single-stage comparisons,
use the same seed surface and normalize quasisymmetry at that seed in both
runs. Reusing a reference from a previous run changes the objective.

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

From the repository root, run the same one-step optimization as
`examples/run_serial_examples`.

```bash
python examples/coil_clearance/quick_stage2.py
```

The example uses the bundled low-resolution Landreman–Paul equilibrium,
`synthetic_device.json` and a single sensor point in `synthetic_cloud.json`.
It checks that one Stage-2 penalty step moves the sampled coil channel clear
of the sensor and prints the signed gap in metres. The iteration cap is
intentional. Other constraints may still be violated. The driver writes
its output to a temporary directory that is removed on exit.
