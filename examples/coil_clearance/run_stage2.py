"""Stage-2 coil-clearance driver: CLI, penalty/ALM dispatch, results, packet.

The script loads a DeviceSpec and a VMEC equilibrium, builds the Stage-2
problem of :mod:`stage2_objectives`, runs the weighted-penalty L-BFGS-B route
or the augmented-Lagrangian route through :mod:`alm_adapter`, writes
``results.json``, ``biot_savart_opt.json`` and (when the plasma surface has a
state sidecar) a ``resume_packet/`` for single-stage optimization. Lengths are
metres, currents amperes, angles radians.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from simsopt.field.biotsavart import BiotSavart

import alm_adapter
import constraint_table
import handoff
import keepout
import stage2_objectives

_POSITIVE_MIN = 1e-12
_POSITIVE_MAX = 1e6


@dataclasses.dataclass
class _Stage2Settings:
    """Every Stage-2 CLI setting after DeviceSpec defaults and validation.

    Values are stored in their physical units (metres, amperes, radians,
    inverse metres) after all owner range checks and DeviceSpec defaults have
    been applied. Paths are existing files or the output folder, and
    ``alm_controls`` always holds validated adapter controls even on the
    penalty route.
    """

    device: constraint_table.DeviceSpec
    equilibrium_path: Path
    output_root: Path
    stage2_bs_path: Path | None
    stage2_plasma_surface_path: Path | None
    nphi: int
    ntheta: int
    init_only: bool
    banana_surf_radius: float
    winding_surface_free_mpol: int
    winding_surface_free_ntor: int
    winding_surface_free_r0: bool
    winding_surface_free_minor: bool
    tf_current_A: float
    banana_init_current_A: float
    banana_current_max_A: float
    major_radius: float
    toroidal_flux_s: float
    order: int
    num_quadpoints: int
    maxiter: int
    constraint_method: str
    length_weight: float
    length_min_weight: float
    length_target: float
    stage2_poloidal_weight: float
    stage2_width_weight: float
    stage2_selfint_weight: float
    self_envelope_mode: str
    self_envelope_weight: float
    self_envelope_floor: float
    self_distance_window: float
    self_envelope_sampling_margin: float
    cc_threshold: float
    cc_objective_margin: float
    cc_weight: float
    curvature_weight: float
    curvature_threshold: float
    curvature_threshold_user: float
    curvature_p_norm: int
    theta_center: float
    phi_center: float
    theta_width: float
    phi_width: float
    fold_weight: float
    fold_geodesic_curvature_limit: float
    fold_geodesic_curvature_margin_fraction: float
    squared_flux_weight: float
    finite_build: bool
    finitebuild_numfilaments_n: int
    finitebuild_numfilaments_b: int
    finitebuild_gapsize_n: float
    finitebuild_gapsize_b: float
    finitebuild_rotation_order: int
    finitebuild_frame: str
    finitebuild_pin_current: bool
    finitebuild_frame_aware_curvature_threshold: bool | None
    frame_aware_curvature_limit_inv_m: float | None
    frame_aware_curvature_limit_applied: bool
    keepout_config: keepout.KeepoutConfig
    loaded_keepout: keepout.LoadedKeepout | None
    vessel_keepout_clearance_m: float
    alm_controls: alm_adapter.AlmControls


def _arg(args: argparse.Namespace, name: str, flag: str | None = None):
    if not hasattr(args, name):
        label = flag or f"--{name.replace('_', '-')}"
        raise ValueError(f"{label} is missing from args")
    return getattr(args, name)


def _real(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a real number; got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return number


def _positive(name: str, value: object) -> float:
    number = _real(name, value)
    if not _POSITIVE_MIN <= number <= _POSITIVE_MAX:
        raise ValueError(f"{name} must lie in [1e-12, 1e6]; got {value!r}")
    return number


def _nonnegative(name: str, value: object) -> float:
    number = _real(name, value)
    if number < 0.0:
        raise ValueError(f"{name} must be >= 0; got {value!r}")
    return number


def _integer(name: str, value: object, low: int, high: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise ValueError(f"{name} must be an int; got {value!r}")
    number = int(value)
    if number < low or (high is not None and number > high):
        upper = "inf" if high is None else str(high)
        raise ValueError(f"{name} must lie in [{low}, {upper}]; got {value!r}")
    return number


def _bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool; got {value!r}")
    return value


def _bool_or_none(name: str, value: object) -> bool | None:
    if value is None:
        return None
    return _bool(name, value)


def _checked_file(name: str, value: object, *, allow_none: bool = False) -> Path | None:
    """Return ``value`` as an existing regular file path, or None if allowed."""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} is required")
    if not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"{name} must be a path; got {value!r}")
    path = Path(value)
    if not path.is_file():
        raise ValueError(f"{name} must name an existing regular file; got {str(value)!r}")
    return path


def _checked_output_root(value: object) -> Path:
    """Return ``value`` as an output folder path that is not a regular file."""
    if not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"--output-root must be a path; got {value!r}")
    path = Path(value)
    if path.exists() and not path.is_dir():
        raise ValueError(f"--output-root must be a writable folder; got {str(value)!r}")
    return path


def _device_default(args, dest: str, device, field: str, flag: str):
    """Resolve a CLI value, else the named DeviceSpec field, else raise."""
    value = _arg(args, dest, flag)
    if value is not None:
        return value
    if device is None:
        raise ValueError(f"--device-spec is required for {flag}")
    if field not in constraint_table.DEVICE_SPEC_FIELDS:
        raise ValueError(f"{field!r} is not a DeviceSpec field; --device-spec is required for {flag}")
    return getattr(device, field)


def _device_positive(args, dest: str, device, field: str, flag: str) -> float:
    value = _device_default(args, dest, device, field, flag)
    return _positive(flag, value)


def _device_integer(args, dest: str, device, field: str, flag: str, low: int, high: int) -> int:
    value = _device_default(args, dest, device, field, flag)
    return _integer(flag, value, low, high)


class _Stage2ArgumentParser(argparse.ArgumentParser):
    """ArgumentParser whose errors are ValueError naming the offending flag."""

    def error(self, message):
        raise ValueError(message)


def add_device_spec_argument(parser: argparse.ArgumentParser) -> None:
    """Add the ``--device-spec`` option owned by the Stage-2 CLI table."""
    constraint_table.add_device_spec_argument(parser)


def build_parser() -> argparse.ArgumentParser:
    """The full Stage-2 CLI; 82 option strings including ``--device-spec``."""
    parser = _Stage2ArgumentParser(
        description="Run Stage-2 banana coil optimization against a fixed plasma surface."
    )
    add_device_spec_argument(parser)
    parser.add_argument("--equilibrium-path", type=Path, required=True, metavar="PATH",
                        help="VMEC wout netCDF equilibrium file")
    parser.add_argument("--output-root", type=Path, default="stage2_output", metavar="PATH",
                        help="output folder for results and artifacts")
    parser.add_argument("--stage2-bs-path", type=Path, default=None, metavar="PATH",
                        help="saved Stage-2 biot_savart_opt.json restart seed")
    parser.add_argument("--stage2-plasma-surface-path", type=Path, default=None, metavar="PATH",
                        help="saved Boozer surface JSON for the squared-flux target")
    parser.add_argument("--nphi", type=int, default=255)
    parser.add_argument("--ntheta", type=int, default=64)
    parser.add_argument("--init-only", action="store_true", default=False)
    parser.add_argument("--banana-surf-radius", type=float, default=None, metavar="M")
    parser.add_argument("--winding-surface-free-mpol", type=int, default=0)
    parser.add_argument("--winding-surface-free-ntor", type=int, default=0)
    parser.add_argument("--winding-surface-free-r0", action="store_true", default=False)
    parser.add_argument("--winding-surface-free-minor", action="store_true", default=False)
    parser.add_argument("--tf-current-A", type=float, default=None, metavar="A")
    parser.add_argument("--banana-init-current-A", type=float, default=None, metavar="A")
    parser.add_argument("--banana-current-max-A", type=float, default=None, metavar="A")
    parser.add_argument("--major-radius", type=float, default=None, metavar="M")
    parser.add_argument(
        "--toroidal-flux",
        type=float,
        default=None,
        metavar="S",
        help="VMEC normalized toroidal-flux label s in [0, 1] used when loading the equilibrium surface",
    )
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--num-quadpoints", type=int, default=128)
    parser.add_argument("--maxiter", type=int, default=300)
    alm_adapter.add_alm_arguments(parser, stage="stage2")
    parser.add_argument("--constraint-method", choices=("penalty", "alm"), default="penalty")
    parser.add_argument("--length-weight", type=float, default=0.0005)
    parser.add_argument("--length-min-weight", type=float, default=1.0)
    parser.add_argument("--length-target", type=float, default=None, metavar="M")
    parser.add_argument("--stage2-poloidal-weight", type=float, default=1.0)
    parser.add_argument("--stage2-width-weight", type=float, default=1.0)
    parser.add_argument("--stage2-selfint-weight", type=float, default=1.0)
    parser.add_argument("--self-envelope-mode", choices=("hinge", "groc", "off"), default="hinge")
    parser.add_argument("--self-envelope-weight", type=float, default=1.0)
    parser.add_argument("--self-envelope-floor", type=float, default=None, metavar="M")
    parser.add_argument("--self-distance-window", type=float, default=0.06, metavar="M")
    parser.add_argument("--self-envelope-sampling-margin", type=float, default=0.0, metavar="M")
    parser.add_argument("--cc-threshold", type=float, default=None, metavar="M")
    parser.add_argument("--cc-objective-margin", type=float, default=0.002, metavar="M")
    parser.add_argument("--cc-weight", type=float, default=100.0)
    parser.add_argument("--curvature-weight", type=float, default=1e-4)
    parser.add_argument("--curvature-threshold", type=float, default=None, metavar="1/M")
    parser.add_argument("--curvature-p-norm", type=int, default=4)
    parser.add_argument("--theta-center", type=float, default=0.5)
    parser.add_argument("--phi-center", type=float, default=0.06)
    parser.add_argument("--theta-width", type=float, default=0.1)
    parser.add_argument("--phi-width", type=float, default=0.03)
    parser.add_argument("--fold-weight", type=float, default=1.0)
    parser.add_argument("--fold-geodesic-curvature-limit", type=float, default=None, metavar="1/M")
    parser.add_argument("--fold-geodesic-curvature-margin-fraction", type=float, default=0.10)
    parser.add_argument("--squared-flux-weight", type=float, default=1.0)
    finite_group = parser.add_mutually_exclusive_group()
    finite_group.add_argument("--finite-build", dest="finite_build", action="store_true", default=True)
    finite_group.add_argument("--filament-only", dest="finite_build", action="store_false")
    parser.set_defaults(finite_build=True)
    parser.add_argument("--finitebuild-numfilaments-n", type=int, default=None)
    parser.add_argument("--finitebuild-numfilaments-b", type=int, default=None)
    parser.add_argument("--finitebuild-gapsize-n", type=float, default=None, metavar="M")
    parser.add_argument("--finitebuild-gapsize-b", type=float, default=None, metavar="M")
    parser.add_argument("--finitebuild-rotation-order", type=int, default=1)
    parser.add_argument("--finitebuild-frame", choices=("centroid", "frenet", "surface_tangent"),
                        default="surface_tangent")
    parser.add_argument("--finitebuild-pin-current", action="store_true", default=False)
    frame_aware_group = parser.add_mutually_exclusive_group()
    frame_aware_group.add_argument(
        "--finitebuild-frame-aware-curvature-threshold",
        dest="finitebuild_frame_aware_curvature_threshold",
        action="store_true",
        default=None,
    )
    frame_aware_group.add_argument(
        "--no-finitebuild-frame-aware-curvature-threshold",
        dest="finitebuild_frame_aware_curvature_threshold",
        action="store_false",
    )
    parser.set_defaults(finitebuild_frame_aware_curvature_threshold=None)
    keepout.add_keepout_arguments(parser, stage="stage2")
    return parser


def _finite_build_frame_aware_limit(
    device: constraint_table.DeviceSpec,
) -> float:
    """Edgewise curvature cap of the outer channel from DeviceSpec, 1/metres."""
    half_w = float(device.channel_width_binormal_m) / 2.0
    half_d = float(device.channel_depth_normal_m) / 2.0
    required_radius = float(device.channel_inner_radius_margin_m) + max(half_w, half_d)
    if required_radius <= 0.0:
        return float("inf")
    return 1.0 / required_radius


def _stage2_settings_from_args(args: argparse.Namespace) -> _Stage2Settings:
    """Validate every Stage-2 CLI value and resolve DeviceSpec defaults.

    All path, range, scale and adapter checks run before any optimizer or
    problem object is constructed. The returned settings carry physical units
    and the resolved frame-aware curvature threshold.
    """
    device_value = _arg(args, "device_spec", "--device-spec")
    device_path = _checked_file("--device-spec", device_value, allow_none=True)
    device = (
        None
        if device_path is None
        else constraint_table.load_device_spec(device_path)
    )
    equilibrium_path = _checked_file(
        "--equilibrium-path", _arg(args, "equilibrium_path", "--equilibrium-path")
    )
    seed_path = _checked_file(
        "--stage2-bs-path", _arg(args, "stage2_bs_path", "--stage2-bs-path"), allow_none=True
    )
    plasma_surface_path = _checked_file(
        "--stage2-plasma-surface-path",
        _arg(args, "stage2_plasma_surface_path", "--stage2-plasma-surface-path"),
        allow_none=True,
    )
    output_root = _checked_output_root(
        _arg(args, "output_root", "--output-root")
    )
    nphi = _integer("--nphi", _arg(args, "nphi", "--nphi"), 8, 4096)
    ntheta = _integer("--ntheta", _arg(args, "ntheta", "--ntheta"), 8, 4096)
    init_only = _bool("--init-only", _arg(args, "init_only", "--init-only"))
    free_mpol = _integer(
        "--winding-surface-free-mpol",
        _arg(args, "winding_surface_free_mpol", "--winding-surface-free-mpol"),
        0,
        16,
    )
    free_ntor = _integer(
        "--winding-surface-free-ntor",
        _arg(args, "winding_surface_free_ntor", "--winding-surface-free-ntor"),
        0,
        16,
    )
    free_r0 = _bool(
        "--winding-surface-free-r0",
        _arg(args, "winding_surface_free_r0", "--winding-surface-free-r0"),
    )
    free_minor = _bool(
        "--winding-surface-free-minor",
        _arg(args, "winding_surface_free_minor", "--winding-surface-free-minor"),
    )
    order = _integer("--order", _arg(args, "order", "--order"), 1, 64)
    num_quadpoints = _integer(
        "--num-quadpoints",
        _arg(args, "num_quadpoints", "--num-quadpoints"),
        8,
        4096,
    )
    maxiter = _integer("--maxiter", _arg(args, "maxiter", "--maxiter"), 0)
    constraint_method = _arg(args, "constraint_method", "--constraint-method")
    if constraint_method not in ("penalty", "alm"):
        raise ValueError(
            f"--constraint-method must be 'penalty' or 'alm'; got {constraint_method!r}"
        )
    length_weight = _nonnegative(
        "--length-weight", _arg(args, "length_weight", "--length-weight")
    )
    length_min_weight = _nonnegative(
        "--length-min-weight", _arg(args, "length_min_weight", "--length-min-weight")
    )
    poloidal_weight = _nonnegative(
        "--stage2-poloidal-weight",
        _arg(args, "stage2_poloidal_weight", "--stage2-poloidal-weight"),
    )
    width_weight = _nonnegative(
        "--stage2-width-weight",
        _arg(args, "stage2_width_weight", "--stage2-width-weight"),
    )
    selfint_weight = _nonnegative(
        "--stage2-selfint-weight",
        _arg(args, "stage2_selfint_weight", "--stage2-selfint-weight"),
    )
    self_envelope_mode = _arg(args, "self_envelope_mode", "--self-envelope-mode")
    if self_envelope_mode not in ("hinge", "groc", "off"):
        raise ValueError(
            "--self-envelope-mode must be hinge, groc or off; "
            f"got {self_envelope_mode!r}"
        )
    self_envelope_weight = _nonnegative(
        "--self-envelope-weight",
        _arg(args, "self_envelope_weight", "--self-envelope-weight"),
    )
    self_distance_window = _positive(
        "--self-distance-window",
        _arg(args, "self_distance_window", "--self-distance-window"),
    )
    self_envelope_sampling_margin = _nonnegative(
        "--self-envelope-sampling-margin",
        _arg(
            args,
            "self_envelope_sampling_margin",
            "--self-envelope-sampling-margin",
        ),
    )
    if self_envelope_sampling_margin > 0.0 and self_envelope_mode != "hinge":
        raise ValueError(
            "--self-envelope-sampling-margin is only supported with "
            f"--self-envelope-mode hinge; got {self_envelope_mode!r}"
        )
    cc_objective_margin = _nonnegative(
        "--cc-objective-margin",
        _arg(args, "cc_objective_margin", "--cc-objective-margin"),
    )
    cc_weight = _nonnegative("--cc-weight", _arg(args, "cc_weight", "--cc-weight"))
    curvature_weight = _nonnegative(
        "--curvature-weight", _arg(args, "curvature_weight", "--curvature-weight")
    )
    curvature_p_norm = _integer(
        "--curvature-p-norm",
        _arg(args, "curvature_p_norm", "--curvature-p-norm"),
        1,
        16,
    )
    theta_center = _real("--theta-center", _arg(args, "theta_center", "--theta-center"))
    phi_center = _real("--phi-center", _arg(args, "phi_center", "--phi-center"))
    theta_width = _positive(
        "--theta-width", _arg(args, "theta_width", "--theta-width")
    )
    phi_width = _positive("--phi-width", _arg(args, "phi_width", "--phi-width"))
    fold_weight = _nonnegative(
        "--fold-weight", _arg(args, "fold_weight", "--fold-weight")
    )
    fold_margin = _real(
        "--fold-geodesic-curvature-margin-fraction",
        _arg(
            args,
            "fold_geodesic_curvature_margin_fraction",
            "--fold-geodesic-curvature-margin-fraction",
        ),
    )
    if not 0.0 <= fold_margin < 1.0:
        raise ValueError(
            "--fold-geodesic-curvature-margin-fraction must lie in [0, 1); "
            f"got {fold_margin!r}"
        )
    squared_flux_weight = _nonnegative(
        "--squared-flux-weight",
        _arg(args, "squared_flux_weight", "--squared-flux-weight"),
    )
    finite_build = _bool(
        "--finite-build/--filament-only",
        _arg(args, "finite_build", "--finite-build"),
    )
    rotation_order = _integer(
        "--finitebuild-rotation-order",
        _arg(args, "finitebuild_rotation_order", "--finitebuild-rotation-order"),
        0,
        16,
    )
    frame = _arg(args, "finitebuild_frame", "--finitebuild-frame")
    if frame not in ("centroid", "frenet", "surface_tangent"):
        raise ValueError(
            "--finitebuild-frame must be centroid, frenet or surface_tangent; "
            f"got {frame!r}"
        )
    pin_current = _bool(
        "--finitebuild-pin-current",
        _arg(args, "finitebuild_pin_current", "--finitebuild-pin-current"),
    )
    frame_aware = _bool_or_none(
        "--finitebuild-frame-aware-curvature-threshold",
        _arg(
            args,
            "finitebuild_frame_aware_curvature_threshold",
            "--finitebuild-frame-aware-curvature-threshold",
        ),
    )
    if pin_current and constraint_method == "alm":
        raise ValueError(
            "--finitebuild-pin-current is supported only with "
            f"--constraint-method penalty; got {constraint_method!r}"
        )
    if frame_aware is True and not finite_build:
        raise ValueError(
            "--finitebuild-frame-aware-curvature-threshold is incompatible with "
            f"--filament-only; got {frame_aware!r}"
        )
    if seed_path is not None and (free_mpol > 0 or free_ntor > 0):
        raise ValueError(
            "--winding-surface-free-mpol / --winding-surface-free-ntor require "
            "fresh Stage-2 initialization; a loaded seed preserves its shape modes; "
            f"got {free_mpol!r} and {free_ntor!r}"
        )

    # Device-defaulted flags. Missing DeviceSpec names the flag before any
    # object is constructed.
    banana_surf_radius = _device_positive(
        args,
        "banana_surf_radius",
        device,
        "winding_minor_radius_m",
        "--banana-surf-radius",
    )
    if device is not None and seed_path is None:
        if not (
            device.winding_minor_radius_min_m
            <= banana_surf_radius
            <= device.winding_minor_radius_max_m
        ):
            raise ValueError(
                f"--banana-surf-radius={banana_surf_radius} m is outside "
                f"DeviceSpec bounds [{device.winding_minor_radius_min_m}, "
                f"{device.winding_minor_radius_max_m}] m"
            )
        if not (
            device.winding_surface_major_radius_min_m
            <= device.winding_surface_major_radius_m
            <= device.winding_surface_major_radius_max_m
        ):
            raise ValueError(
                "DeviceSpec winding_surface_major_radius_m="
                f"{device.winding_surface_major_radius_m} m is outside "
                f"DeviceSpec bounds [{device.winding_surface_major_radius_min_m}, "
                f"{device.winding_surface_major_radius_max_m}] m"
            )
    tf_current = _real(
        "--tf-current-A", _device_default(args, "tf_current_A", device, "tf_current_default_a", "--tf-current-A")
    )
    if tf_current == 0.0:
        raise ValueError(f"--tf-current-A must be nonzero; got {tf_current!r}")
    if device is not None and abs(tf_current) > device.tf_current_hard_limit_a:
        raise ValueError(
            "--tf-current-A exceeds the DeviceSpec TF current hard limit; "
            f"got {tf_current!r}"
        )
    banana_max = _real(
        "--banana-current-max-A",
        _device_default(
            args,
            "banana_current_max_A",
            device,
            "banana_current_hard_limit_a",
            "--banana-current-max-A",
        ),
    )
    if banana_max <= 0.0:
        raise ValueError(
            f"--banana-current-max-A must be positive; got {banana_max!r}"
        )
    if device is not None and banana_max > device.banana_current_hard_limit_a:
        raise ValueError(
            "--banana-current-max-A exceeds the DeviceSpec banana current hard limit; "
            f"got {banana_max!r}"
        )
    banana_init = _real(
        "--banana-init-current-A",
        _device_default(
            args,
            "banana_init_current_A",
            device,
            "banana_current_default_a",
            "--banana-init-current-A",
        ),
    )
    if banana_init == 0.0:
        raise ValueError(
            f"--banana-init-current-A must be nonzero; got {banana_init!r}"
        )
    if abs(banana_init) > banana_max:
        raise ValueError(
            "abs(--banana-init-current-A) cannot exceed --banana-current-max-A; "
            f"got {banana_init!r}"
        )
    major_radius = _device_positive(
        args,
        "major_radius",
        device,
        "vacuum_vessel_major_radius_m",
        "--major-radius",
    )
    toroidal_flux_s = _real(
        "--toroidal-flux",
        _device_default(
            args,
            "toroidal_flux",
            device,
            "toroidal_flux_s",
            "--toroidal-flux",
        ),
    )
    if not 0.0 <= toroidal_flux_s <= 1.0:
        raise ValueError(
            f"--toroidal-flux must lie in [0, 1]; got {toroidal_flux_s!r}"
        )
    length_target = _device_positive(
        args,
        "length_target",
        device,
        "coil_length_target_m",
        "--length-target",
    )
    cc_threshold = _device_positive(
        args,
        "cc_threshold",
        device,
        "coil_coil_min_dist_m",
        "--cc-threshold",
    )
    curvature_user = _arg(args, "curvature_threshold", "--curvature-threshold")
    if curvature_user is None:
        if device is None:
            raise ValueError("--device-spec is required for --curvature-threshold")
        curvature_threshold = _positive(
            "--curvature-threshold", device.max_curvature_inv_m
        )
    else:
        curvature_threshold = _positive("--curvature-threshold", curvature_user)
    fold_user = _arg(
        args,
        "fold_geodesic_curvature_limit",
        "--fold-geodesic-curvature-limit",
    )
    if fold_user is None:
        if device is None:
            raise ValueError(
                "--device-spec is required for --fold-geodesic-curvature-limit"
            )
        fold_limit = _positive(
            "--fold-geodesic-curvature-limit", device.max_curvature_inv_m
        )
    else:
        fold_limit = _positive("--fold-geodesic-curvature-limit", fold_user)
    envelope_floor_value = _arg(
        args, "self_envelope_floor", "--self-envelope-floor"
    )
    if envelope_floor_value is not None:
        self_envelope_floor = _positive(
            "--self-envelope-floor", envelope_floor_value
        )
    elif self_envelope_mode == "groc":
        field = "channel_width_binormal_m"
        if device is None:
            raise ValueError("--device-spec is required for --self-envelope-floor")
        if field not in constraint_table.DEVICE_SPEC_FIELDS:
            raise ValueError(
                f"{field!r} is not a DeviceSpec field; --device-spec is required for --self-envelope-floor"
            )
        self_envelope_floor = _positive(
            "--self-envelope-floor", float(device.channel_width_binormal_m) / 2.0
        )
    else:
        self_envelope_floor = _positive(
            "--self-envelope-floor",
            _device_default(
                args,
                "self_envelope_floor",
                device,
                "coil_coil_min_dist_m",
                "--self-envelope-floor",
            ),
        )
    numfilaments_n = _device_integer(
        args,
        "finitebuild_numfilaments_n",
        device,
        "finite_build_numfilaments_n",
        "--finitebuild-numfilaments-n",
        1,
        16,
    )
    numfilaments_b = _device_integer(
        args,
        "finitebuild_numfilaments_b",
        device,
        "finite_build_numfilaments_b",
        "--finitebuild-numfilaments-b",
        1,
        16,
    )
    gapsize_n = _device_positive(
        args,
        "finitebuild_gapsize_n",
        device,
        "finite_build_gapsize_n_m",
        "--finitebuild-gapsize-n",
    )
    gapsize_b = _device_positive(
        args,
        "finitebuild_gapsize_b",
        device,
        "finite_build_gapsize_b_m",
        "--finitebuild-gapsize-b",
    )
    if device is None:
        raise ValueError("--device-spec is required for device limits used by Stage 2")
    if length_target > device.coil_length_hard_limit_m:
        raise ValueError(
            "--length-target exceeds the DeviceSpec coil length hard limit; "
            f"got {length_target!r}"
        )
    if cc_threshold < device.coil_coil_min_dist_m:
        raise ValueError(
            "--cc-threshold must be at least the DeviceSpec coil-coil centerline floor; "
            f"got {cc_threshold!r}"
        )
    frame_aware_enabled = (
        bool(finite_build) if frame_aware is None else bool(frame_aware)
    )
    if frame_aware_enabled and not finite_build:
        raise ValueError(
            "--finitebuild-frame-aware-curvature-threshold requires --finite-build; "
            f"got {frame_aware!r}"
        )
    frame_limit = None
    frame_applied = False
    if frame_aware_enabled:
        frame_limit = _finite_build_frame_aware_limit(device)
        if frame_limit < curvature_threshold:
            curvature_threshold = frame_limit
            frame_applied = True

    backend = _arg(
        args, "hardware_keepout_backend", "--hardware-keepout-backend"
    )
    if backend not in ("none", "point_cloud", "sdf"):
        raise ValueError(
            "--hardware-keepout-backend must be one of none, point_cloud, sdf; "
            f"got {backend!r}"
        )
    _nonnegative(
        "--hardware-keepout-weight",
        _arg(args, "hardware_keepout_weight", "--hardware-keepout-weight"),
    )
    _nonnegative(
        "--vessel-keepout-weight",
        _arg(args, "vessel_keepout_weight", "--vessel-keepout-weight"),
    )
    for dest, flag in (
        ("hardware_keepout_json", "--hardware-keepout-json"),
        ("hardware_keepout_sdf_manifest", "--hardware-keepout-sdf-manifest"),
        ("hardware_keepout_glb", "--hardware-keepout-glb"),
    ):
        _checked_file(flag, _arg(args, dest, flag), allow_none=True)
    keepout_config = keepout.keepout_config_from_args(
        args, stage="stage2", device=device
    )
    loaded_keepout = keepout.load_keepout(keepout_config, device=device)
    vessel_clearance = _positive(
        "--vessel-keepout-clearance", keepout_config.vessel_clearance_m
    )

    # Validate the adapter-owned ALM flags even on the penalty route. A zero
    # inner budget is a valid Stage-2 exhaustion case, not a control value.
    controls_args = args
    if maxiter == 0:
        controls_args = copy.copy(args)
        controls_args.maxiter = 1
    controls = alm_adapter.alm_controls_from_args(controls_args, stage="stage2")

    return _Stage2Settings(
        device=device,
        equilibrium_path=equilibrium_path,
        output_root=output_root,
        stage2_bs_path=seed_path,
        stage2_plasma_surface_path=plasma_surface_path,
        nphi=nphi,
        ntheta=ntheta,
        init_only=init_only,
        banana_surf_radius=banana_surf_radius,
        winding_surface_free_mpol=free_mpol,
        winding_surface_free_ntor=free_ntor,
        winding_surface_free_r0=free_r0,
        winding_surface_free_minor=free_minor,
        tf_current_A=tf_current,
        banana_init_current_A=banana_init,
        banana_current_max_A=banana_max,
        major_radius=major_radius,
        toroidal_flux_s=toroidal_flux_s,
        order=order,
        num_quadpoints=num_quadpoints,
        maxiter=maxiter,
        constraint_method=constraint_method,
        length_weight=length_weight,
        length_min_weight=length_min_weight,
        length_target=length_target,
        stage2_poloidal_weight=poloidal_weight,
        stage2_width_weight=width_weight,
        stage2_selfint_weight=selfint_weight,
        self_envelope_mode=self_envelope_mode,
        self_envelope_weight=self_envelope_weight,
        self_envelope_floor=self_envelope_floor,
        self_distance_window=self_distance_window,
        self_envelope_sampling_margin=self_envelope_sampling_margin,
        cc_threshold=cc_threshold,
        cc_objective_margin=cc_objective_margin,
        cc_weight=cc_weight,
        curvature_weight=curvature_weight,
        curvature_threshold=curvature_threshold,
        curvature_threshold_user=curvature_threshold
        if curvature_user is None
        else _positive("--curvature-threshold", curvature_user),
        curvature_p_norm=curvature_p_norm,
        theta_center=theta_center,
        phi_center=phi_center,
        theta_width=theta_width,
        phi_width=phi_width,
        fold_weight=fold_weight,
        fold_geodesic_curvature_limit=fold_limit,
        fold_geodesic_curvature_margin_fraction=fold_margin,
        squared_flux_weight=squared_flux_weight,
        finite_build=finite_build,
        finitebuild_numfilaments_n=numfilaments_n,
        finitebuild_numfilaments_b=numfilaments_b,
        finitebuild_gapsize_n=gapsize_n,
        finitebuild_gapsize_b=gapsize_b,
        finitebuild_rotation_order=rotation_order,
        finitebuild_frame=frame,
        finitebuild_pin_current=pin_current,
        finitebuild_frame_aware_curvature_threshold=frame_aware,
        frame_aware_curvature_limit_inv_m=frame_limit,
        frame_aware_curvature_limit_applied=frame_applied,
        keepout_config=keepout_config,
        loaded_keepout=loaded_keepout,
        vessel_keepout_clearance_m=vessel_clearance,
        alm_controls=controls,
    )


def _json_ready(value: object):
    if isinstance(value, np.ndarray):
        return [_json_ready(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int, str)):
        return value
    raise ValueError(f"value of type {type(value).__name__} is not JSON data")


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    """Write canonical JSON via a same-folder temporary file and rename."""
    text = json.dumps(
        _json_ready(payload), indent=2, sort_keys=True, allow_nan=False, ensure_ascii=True
    )
    descriptor, name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    temp = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    flags = getattr(os, "O_RDONLY", None)
    if flags is not None and os.name != "nt":
        dir_fd = os.open(path.parent, flags | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


def _gson_ready(value: object):
    """Preserve SIMSOPT GSON -Infinity/Infinity bounds while refusing NaN."""
    if isinstance(value, np.ndarray):
        return [_gson_ready(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _gson_ready(value.item())
    if isinstance(value, Mapping):
        return {str(key): _gson_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_gson_ready(item) for item in value]
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError("GSON payload must not contain NaN values")
        return value
    if value is None or isinstance(value, (bool, int, str)):
        return value
    raise ValueError(f"value of type {type(value).__name__} is not GSON data")


def _canonical_gson_payload(payload: Mapping[str, object]) -> dict[str, object]:
    """A GSON payload with process-local object names replaced in creation order."""
    objects = payload.get("simsopt_objs")
    if not isinstance(objects, Mapping):
        return _gson_ready(payload)
    mapping = {str(old): f"object_{index:04d}" for index, old in enumerate(objects)}

    def rewrite(value: object):
        if isinstance(value, Mapping):
            if value.get("$type") == "ref" and str(value.get("value")) in mapping:
                return {"$type": "ref", "value": mapping[str(value["value"])]}
            result = {str(key): rewrite(item) for key, item in value.items()}
            if "@name" in result and str(result["@name"]) in mapping:
                result["@name"] = mapping[str(result["@name"])]
            return result
        if isinstance(value, (list, tuple)):
            return [rewrite(item) for item in value]
        return _gson_ready(value)

    rewritten_objects = {}
    for old_name, obj in objects.items():
        canonical = mapping[str(old_name)]
        rewritten = rewrite(obj)
        if isinstance(rewritten, dict):
            rewritten["@name"] = canonical
        rewritten_objects[canonical] = rewritten
    result = {
        str(key): rewrite(value)
        for key, value in payload.items()
        if key != "simsopt_objs"
    }
    result["simsopt_objs"] = rewritten_objects
    return result


def _save_optimizable_atomic(optimizable, path: Path) -> None:
    """Save a canonical GSON optimizable graph atomically to ``path``."""
    descriptor, name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".json"
    )
    os.close(descriptor)
    temp = Path(name)
    try:
        raw = temp.with_name(temp.name + ".raw.json")
        optimizable.save(str(raw))
        payload = json.loads(raw.read_text(encoding="utf-8"))
        raw.unlink(missing_ok=True)
        canonical = _canonical_gson_payload(payload)
        with temp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(
                json.dumps(
                    canonical,
                    indent=2,
                    sort_keys=True,
                    allow_nan=True,
                    ensure_ascii=True,
                )
                + "\n"
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        temp.with_name(temp.name + ".raw.json").unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    """Lowercase hexadecimal sha256 digest of the file at ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _state_sidecar_path(surface_path: Path) -> Path:
    """The handoff Boozer state sidecar path for a surface JSON path."""
    if surface_path.name.endswith("_boozer_surface.json"):
        return surface_path.with_name(
            surface_path.name.removesuffix("_boozer_surface.json")
            + "_boozer_state.json"
        )
    return surface_path.with_name(surface_path.name + ".boozer_state.json")


def _sanitize_failure_reason(reason: str, paths: Sequence[Path]) -> str:
    """Replace absolute paths in a packet failure reason with base names."""
    text = str(reason)
    for path in paths:
        if path is None:
            continue
        text = text.replace(str(path), Path(path).name)
        text = text.replace(str(Path(path).resolve()), Path(path).name)
    return text


def _alm_fallback_fields(
    problem: stage2_objectives.Stage2Problem, reason: str
) -> dict[str, object]:
    """ALM result keys for init-only, zero-budget or failed-before-run cases."""
    rows = problem.alm_row_names()
    resolved = constraint_table.resolve_rows(
        "stage2",
        rows,
        problem.thresholds,
        activity_tolerances=problem.alm_activity_tolerances(),
    )
    return {
        "ALM_SCHEMA_VERSION": alm_adapter.ALM_SCHEMA_VERSION,
        "ALM_SCALE_RULES_DIGEST": constraint_table.scale_rules_digest("stage2"),
        "ALM_SUCCESS": False,
        "ALM_CONVERGED_TO_TOLERANCES": False,
        "ALM_TERMINATION_REASON": reason,
        "ALM_OUTER_ITERATIONS": 0,
        "ALM_NIT": 0,
        "ALM_CONSTRAINT_NAMES": list(rows),
        "ALM_RAW_CONSTRAINT_VALUES": [],
        "ALM_NORMALIZED_CONSTRAINT_VALUES": [],
        "ALM_CONSTRAINT_SCALES": [float(value) for value in resolved.scales],
        "ALM_CONSTRAINT_SCALE_SOURCES": list(resolved.sources),
        "ALM_MULTIPLIERS": [0.0 for _ in rows],
        "ALM_PENALTY": None,
        "ALM_RESTORED_BEST_FEASIBLE": False,
        "ALM_BEST_FEASIBLE_X": None,
        "ALM_HISTORY_LENGTH": 0,
    }


def _make_outer_boundary_callback(
    output_root: Path,
    problem: stage2_objectives.Stage2Problem,
    controls: alm_adapter.AlmControls,
    smoothing_state: stage2_objectives.AlmSmoothingState,
):
    """Build the ALM outer-boundary callback that saves state and adapts widths."""
    def callback(checkpoint: alm_adapter.AlmCheckpoint) -> None:
        alm_adapter.write_alm_partial_state(output_root, checkpoint)
        history = checkpoint.payload["history"]
        for entry in history:
            outer_iteration = int(entry["outer_iteration"])
            if outer_iteration in smoothing_state.processed_outer_iterations:
                continue
            smoothing_state.processed_outer_iterations.add(outer_iteration)
            update = stage2_objectives.adapt_alm_smoothing_from_history(
                smoothing_state.distance_smoothing,
                smoothing_state.curvature_smoothing,
                entry,
                distance_smoothing_min=smoothing_state.distance_smoothing_min,
                curvature_smoothing_min=smoothing_state.curvature_smoothing_min,
            )
            previous_distance = smoothing_state.distance_smoothing
            previous_curvature = smoothing_state.curvature_smoothing
            smoothing_state.distance_smoothing = float(
                update["distance_smoothing"]
            )
            smoothing_state.curvature_smoothing = float(
                update["curvature_smoothing"]
            )
            changed = (
                smoothing_state.distance_smoothing != previous_distance
                or smoothing_state.curvature_smoothing != previous_curvature
            )
            if changed:
                problem.set_alm_smoothing(
                    smoothing_state.distance_smoothing,
                    smoothing_state.curvature_smoothing,
                )
                counts = update["gap_counts"]
                smoothing_state.events.append(
                    {
                        "outer_iteration": outer_iteration,
                        "distance_gap_count": int(counts["distance"]),
                        "curvature_gap_count": int(counts["curvature"]),
                        "previous_distance_smoothing": previous_distance,
                        "distance_smoothing": smoothing_state.distance_smoothing,
                        "previous_curvature_smoothing": previous_curvature,
                        "curvature_smoothing": smoothing_state.curvature_smoothing,
                    }
                )

    return callback


def _maybe_write_packet(
    settings: _Stage2Settings, problem: stage2_objectives.Stage2Problem
) -> tuple[bool, str | None]:
    """Write the centreline resume packet when the surface sidecar exists.

    Returns ``(written, failure_reason)``; a failed solve or packet validation
    never raises out of this helper and never leaves a partial packet. Reasons
    are sanitised so no absolute path reaches ``results.json``.
    """
    surface_path = settings.stage2_plasma_surface_path
    if surface_path is None:
        return False, "no_plasma_surface_path"
    sidecar = _state_sidecar_path(surface_path)
    if not sidecar.is_file():
        return False, "missing_state_sidecar"
    centreline_coils = problem._packet_centreline_coils()
    centreline_bs = BiotSavart(
        list(problem._tf_coils) + list(centreline_coils)
    )
    tf_coils = tuple(problem._tf_coils)
    # vacuum only (decision A5): the packet re-solves the surface in vacuum.
    try:
        solved = handoff.solve_packet_surface(
            surface_path, centreline_bs, tf_coils=tf_coils
        )
    except ValueError as error:
        return False, _sanitize_failure_reason(
            f"packet_validation: {error}",
            [
                surface_path,
                sidecar,
                settings.output_root,
                settings.equilibrium_path,
                settings.stage2_bs_path,
            ],
        )
    if not solved.success:
        return False, solved.reason
    try:
        problem.validate_export_winding_bounds()
        major, minor, r0 = problem._winding_geometry_radii()
        fields = handoff.ResumePacketFields(
            tf_current_A=float(problem._tf_current_A),
            major_radius_m=float(settings.major_radius),
            toroidal_flux_s=float(settings.toroidal_flux_s),
            banana_surf_radius_m=float(settings.banana_surf_radius),
            order=int(problem.banana_curve.order),
            banana_init_current_A=float(problem._initial_banana_current_A),
            flip_banana=False,
            coil_groups=handoff.CoilGroups(
                tf=(0, len(tf_coils)),
                banana=(len(tf_coils), len(centreline_coils)),
            ),
            winding_major_radius_m=major,
            winding_minor_radius_m=minor,
            winding_r0_coefficient_m=r0,
            wout_path=Path(settings.equilibrium_path),
            cc_threshold_m=float(problem._cc_threshold),
            curvature_threshold_inv_m=float(settings.curvature_threshold),
        )
        handoff.write_resume_packet(
            settings.output_root / "resume_packet",
            biot_savart=centreline_bs,
            boozer_surface=solved.boozer_surface,
            iota=float(solved.iota),
            G=float(solved.G),
            fields=fields,
            stem="stage2",
            device=settings.device,
        )
    except ValueError as error:
        return False, _sanitize_failure_reason(
            f"packet_validation: {error}",
            [
                surface_path,
                sidecar,
                settings.output_root,
                settings.equilibrium_path,
                settings.stage2_bs_path,
            ],
        )
    return True, None


def _self_envelope_report_floor(settings: _Stage2Settings) -> float:
    """The reported self-envelope clearance floor for the selected mode."""
    floor = float(settings.self_envelope_floor)
    if settings.self_envelope_mode == "groc":
        return 2.0 * floor
    if settings.self_envelope_mode == "hinge":
        return floor + float(settings.self_envelope_sampling_margin)
    return floor


def _finite_build_result_fields(
    settings: _Stage2Settings,
    problem: stage2_objectives.Stage2Problem,
    metrics: Mapping[str, object],
) -> dict[str, object]:
    """Finite-build pack provenance and buildability fields for results.json.

    Bend reach uses the DeviceSpec outer channel half-extents projected into
    the live centerline bend plane; centroid and frenet frames use the
    conservative corner reach. Envelope clearances use the same sampled
    minima recorded in the top-level result keys.
    """
    finite = problem._finite_build
    if finite is None:
        return {}
    curve = problem.banana_curve
    kappa = np.asarray(curve.kappa(), dtype=float)
    curvature_radius = np.divide(
        1.0,
        kappa,
        out=np.full(kappa.shape, float("inf"), dtype=float),
        where=kappa > 0.0,
    )
    half_n_outer = float(settings.device.channel_depth_normal_m) / 2.0
    half_b_outer = float(settings.device.channel_width_binormal_m) / 2.0
    if finite.frame != "surface_tangent":
        projected = np.full(
            kappa.shape,
            math.hypot(half_n_outer, half_b_outer),
            dtype=float,
        )
    else:
        gamma = np.asarray(curve.gamma(), dtype=float)
        gammadash = np.asarray(curve.gammadash(), dtype=float)
        gammadashdash = np.asarray(curve.gammadashdash(), dtype=float)
        live_r0 = float(problem._winding_r0())
        rho = np.hypot(gamma[:, 0], gamma[:, 1])
        safe_rho = np.where(rho > 0.0, rho, 1.0)
        axis = np.stack(
            (
                live_r0 * gamma[:, 0] / safe_rho,
                live_r0 * gamma[:, 1] / safe_rho,
                np.zeros_like(rho),
            ),
            axis=1,
        )
        delta = gamma - axis
        delta_norm = np.linalg.norm(delta, axis=1)
        surface_normal = delta / np.where(
            delta_norm > 0.0, delta_norm, 1.0
        )[:, None]
        tangent_norm = np.linalg.norm(gammadash, axis=1)
        tangent = gammadash / np.where(
            tangent_norm > 0.0, tangent_norm, 1.0
        )[:, None]
        normal_axis = (
            surface_normal
            - np.sum(surface_normal * tangent, axis=1)[:, None] * tangent
        )
        normal_norm = np.linalg.norm(normal_axis, axis=1)
        normal_axis = normal_axis / np.where(
            normal_norm > 0.0, normal_norm, 1.0
        )[:, None]
        binormal_axis = np.cross(tangent, normal_axis)
        curvature_vector = (
            gammadashdash
            - np.sum(gammadashdash * tangent, axis=1)[:, None] * tangent
        )
        bend_norm = np.linalg.norm(curvature_vector, axis=1)
        bend = curvature_vector / np.where(
            bend_norm > 0.0, bend_norm, 1.0
        )[:, None]
        projected = (
            np.abs(np.sum(bend * normal_axis, axis=1)) * half_n_outer
            + np.abs(np.sum(bend * binormal_axis, axis=1)) * half_b_outer
        )
    min_curvature_radius = float(np.min(curvature_radius))
    binding_half_build = float(np.max(projected))
    inner_edge_radius = float(np.min(curvature_radius - projected))
    inner_radius_margin = float(settings.device.channel_inner_radius_margin_m)
    required_radius = projected + inner_radius_margin
    min_radius_margin = float(np.min(curvature_radius - required_radius))
    strictest_required = float(np.max(required_radius))
    frame_aware_limit = (
        float("inf")
        if strictest_required <= 0.0
        else 1.0 / strictest_required
    )
    nfilaments = int(finite.nfilaments)
    banana_current = metrics.get("banana_current_A")
    report_floor = _self_envelope_report_floor(settings)
    fields: dict[str, object] = {
        "FINITE_BUILD_ENABLED": True,
        "FINITEBUILD_NUMFILAMENTS_N": int(finite.numfilaments_n),
        "FINITEBUILD_NUMFILAMENTS_B": int(finite.numfilaments_b),
        "FINITEBUILD_GAPSIZE_N_M": float(finite.gapsize_n),
        "FINITEBUILD_GAPSIZE_B_M": float(finite.gapsize_b),
        "FINITEBUILD_ROTATION_ORDER": int(finite.rotation_order),
        "FINITEBUILD_FRAME": finite.frame,
        "FINITEBUILD_FILAMENTS_PER_BANANA": nfilaments,
        "BANANA_FILAMENT_CURRENT_A": (
            None
            if banana_current is None
            else float(banana_current) / float(nfilaments)
        ),
        "FINITEBUILD_PACK_HALF_EXTENT_N_M": float(finite.pack_half_extent_n_m),
        "FINITEBUILD_PACK_HALF_EXTENT_B_M": float(finite.pack_half_extent_b_m),
        "FINITEBUILD_BINDING_HALF_BUILD_M": binding_half_build,
        "FINITEBUILD_PACK_REACH_M": float(finite.pack_reach_m),
        "FINITEBUILD_CS_REACH_M": float(finite.pack_half_extent_n_m),
        "FINITEBUILD_MIN_CURVATURE_RADIUS_M": min_curvature_radius,
        "FINITEBUILD_INNER_EDGE_RADIUS_M": inner_edge_radius,
        "FINITEBUILD_SINGLE_FILAMENT_MIN_BEND_RADIUS_M": inner_radius_margin,
        "FINITEBUILD_FRAME_AWARE_MAX_PROJECTED_HALF_EXTENT_M": (
            binding_half_build
        ),
        "FINITEBUILD_FRAME_AWARE_MIN_REQUIRED_CENTERLINE_RADIUS_M": (
            strictest_required
        ),
        "FINITEBUILD_FRAME_AWARE_CURVATURE_LIMIT_INV_M": frame_aware_limit,
        "FINITEBUILD_FRAME_AWARE_MIN_RADIUS_MARGIN_M": min_radius_margin,
        "FINITEBUILD_CURVATURE_OK": bool(min_radius_margin >= 0.0),
        "FINITEBUILD_FRAME_AWARE_CURVATURE_THRESHOLD_ENABLED": bool(
            settings.frame_aware_curvature_limit_inv_m is not None
        ),
        "FINITEBUILD_FRAME_AWARE_CURVATURE_THRESHOLD_PACK_LIMIT_INV_M": (
            settings.frame_aware_curvature_limit_inv_m
        ),
        "FINITEBUILD_FRAME_AWARE_CURVATURE_THRESHOLD_APPLIED": bool(
            settings.frame_aware_curvature_limit_applied
        ),
    }
    if settings.frame_aware_curvature_limit_inv_m is not None:
        raw_enabled = settings.finitebuild_frame_aware_curvature_threshold
        fields.update(
            {
                "FINITEBUILD_FRAME_AWARE_CURVATURE_THRESHOLD_MODE": (
                    "default_on"
                    if raw_enabled is None
                    else "explicit_on"
                ),
                "FINITEBUILD_FRAME_AWARE_CURVATURE_THRESHOLD_OPT_IN": bool(
                    raw_enabled is True
                ),
            }
        )
    cc_min = metrics.get("curve_curve_min_dist")
    if cc_min is not None:
        cc_nominal = float(settings.device.coil_coil_min_dist_m)
        fields["FINITEBUILD_CC_ENVELOPE_MIN_DIST_M"] = float(cc_min)
        fields["FINITEBUILD_CC_EDGE_GAP_M"] = float(cc_min) - cc_nominal
        fields["FINITEBUILD_CC_ENVELOPE_OK"] = bool(
            float(cc_min) >= cc_nominal
        )
    cs_min = metrics.get("curve_surface_min_dist")
    if cs_min is not None:
        cs_nominal = float(settings.device.coil_plasma_min_dist_m)
        cs_envelope = float(cs_min) - float(finite.pack_half_extent_n_m)
        fields["FINITEBUILD_CS_ENVELOPE_MIN_DIST_M"] = cs_envelope
        fields["FINITEBUILD_CS_ENVELOPE_OK"] = bool(
            cs_envelope >= cs_nominal
        )
    self_envelope_min = metrics.get("self_envelope_min_dist")
    if self_envelope_min is not None:
        fields["FINITEBUILD_SELF_ENVELOPE_MIN_DIST_M"] = float(
            self_envelope_min
        )
        fields["FINITEBUILD_SELF_ENVELOPE_MIN_DISTANCE_M"] = report_floor
        fields["FINITEBUILD_SELF_ENVELOPE_NOMINAL_MIN_DISTANCE_M"] = float(
            settings.self_envelope_floor
        )
        fields["FINITEBUILD_SELF_ENVELOPE_SAMPLING_MARGIN_M"] = float(
            settings.self_envelope_sampling_margin
        )
        fields["FINITEBUILD_SELF_ENVELOPE_MODE"] = settings.self_envelope_mode
        if settings.self_envelope_mode in ("hinge", "off"):
            fields["FINITEBUILD_SELF_DISTANCE_WINDOW_M"] = float(
                settings.self_distance_window
            )
        groc_radius = metrics.get("self_envelope_groc_radius")
        if groc_radius is not None:
            fields["FINITEBUILD_SELF_ENVELOPE_GROC_RADIUS_M"] = float(
                groc_radius
            )
        if settings.self_envelope_mode == "groc":
            fields["FINITEBUILD_SELF_ENVELOPE_GROC_RADIUS_FLOOR_M"] = float(
                settings.self_envelope_floor
            )
        fields["FINITEBUILD_SELF_ENVELOPE_OK"] = bool(
            float(self_envelope_min) >= report_floor
        )
    return fields


def _alm_control_result_fields(controls: alm_adapter.AlmControls) -> dict[str, object]:
    """Resolved ALM control echo fields for an ALM run's results.json."""
    return {
        "ALM_MAX_OUTER_ITERS": int(controls.max_outer_iterations),
        "ALM_MAX_SUBPROBLEM_CONTINUATIONS": int(
            controls.max_subproblem_continuations
        ),
        "ALM_PENALTY_INIT": float(controls.penalty_init),
        "ALM_PENALTY_SCALE": float(controls.penalty_scale),
        "ALM_PENALTY_MAX": float(controls.penalty_max),
        "ALM_PENALTY_SUFFICIENT_DECREASE_TAU": float(
            controls.penalty_sufficient_decrease_tau
        ),
        "ALM_FEAS_TOL": float(controls.feasibility_tol),
        "ALM_STATIONARITY_TOL": float(controls.stationarity_tol),
        "ALM_TRUST_RADIUS_INIT": float(controls.trust_radius_init),
        "ALM_TRUST_RADIUS_MIN": float(controls.trust_radius_min),
        "ALM_TRUST_RADIUS_SHRINK": float(controls.trust_radius_shrink),
        "ALM_TRUST_RADIUS_GROW": float(controls.trust_radius_grow),
        "ALM_MAX_INNER_ATTEMPTS": int(controls.max_inner_attempts),
        "ALM_DISTANCE_SMOOTHING": float(controls.smoothing["distance"]),
        "ALM_CURVATURE_SMOOTHING": float(controls.smoothing["curvature"]),
        "ALM_TAYLOR_TEST_ENABLED": False,
        "ALM_TAYLOR_TEST_SEED": None,
        "ALM_TAYLOR_RESULT": None,
    }


def _results_payload(
    *,
    settings: _Stage2Settings,
    problem: stage2_objectives.Stage2Problem,
    evaluation: stage2_objectives._Evaluation | None,
    metrics: Mapping[str, object] | None,
    iterations: int,
    termination_message: str,
    optimizer_success: bool,
    alm_outcome,
    alm_failure_reason: str | None,
    smoothing_state: stage2_objectives.AlmSmoothingState | None,
    packet_written: bool,
    packet_failure: str | None,
    output_bs_sha256: str,
) -> dict[str, object]:
    """Assemble the JSON-serialisable ``results.json`` payload.

    Every value is deterministic for a fixed argv and input files; input
    paths are recorded by base name and sha256 only. ALM runs add the outcome
    fields and the resolved control echo, and packet provenance is always
    present.
    """
    metrics = {} if metrics is None else dict(metrics)
    equilibrium_path = Path(settings.equilibrium_path)
    wout_convention = None
    wout_off_spec = None
    try:
        convention = handoff.classify_wout(equilibrium_path)
        wout_convention = convention.lane
        wout_off_spec = convention.lane != handoff.expected_wout_lane(
            problem._tf_current_A
        )
    except ValueError:
        pass
    tf_coils = problem._tf_coils
    banana_coils = problem._banana_coils
    total_coils = len(tf_coils) + len(banana_coils)
    # vacuum only (decision A5): only TF and banana coil groups exist.
    coil_groups = [
        {"role": "tf", "start": 0, "count": len(tf_coils)},
        {"role": "banana", "start": len(tf_coils), "count": len(banana_coils)},
        {"role": "proxy", "start": total_coils, "count": 0},
        {"role": "vf", "start": total_coils, "count": 0},
    ]
    row_hard = metrics.get("row_hard_values", {})
    self_envelope_floor = float(settings.self_envelope_floor)
    report_floor = _self_envelope_report_floor(settings)
    thresholds = problem._raw_thresholds_map
    winding_major, winding_minor, winding_r0 = (
        problem._winding_geometry_radii()
    )
    winding_surface = problem._winding_surface
    banana_current = metrics.get("banana_current_A")
    tf_current = metrics.get("tf_current_A", problem._tf_current_A)
    ratio = (
        None
        if banana_current is None or not tf_current
        else float(banana_current) / float(tf_current)
    )
    result: dict[str, object] = {
        "PLASMA_SURF_FILENAME": equilibrium_path.name,
        "PLASMA_SURF_PATH": equilibrium_path.name,
        "PLASMA_SURF_SHA256": _sha256_file(equilibrium_path),
        "STAGE2_BS_PATH": "biot_savart_opt.json",
        "TF_CURRENT_A": float(tf_current),
        "TF_CURRENT_SUM_ABS_A": float(
            sum(abs(float(coil.current.get_value())) for coil in tf_coils)
        ),
        "WOUT_CONVENTION": wout_convention,
        "WOUT_OFF_SPEC": wout_off_spec,
        "NUM_TF_COILS": len(tf_coils),
        "NUM_BANANA_COILS": len(banana_coils),
        "NUM_PROXY_COILS": 0,
        "NUM_VF_COILS": 0,
        "COIL_GROUPS": coil_groups,
        "BANANA_INIT_CURRENT_A": float(problem._initial_banana_current_A),
        "BANANA_CURRENT_MAX_A": float(settings.banana_current_max_A),
        "BANANA_CURRENT_A": None if banana_current is None else float(banana_current),
        "BANANA_TO_TF_CURRENT_RATIO": ratio,
        "BANANA_REPRESENTATION": (
            "typekk_pack" if problem._finite_build is not None else "filament"
        ),
        "TOTAL_COILS": total_coils,
        "FLIP_BANANA": False,
        "BANANA_CURRENT_SIGN": 1,
        "CC_THRESHOLD": float(problem._cc_threshold),
        "CC_WEIGHT": float(settings.cc_weight),
        "CC_OBJECTIVE_THRESHOLD": float(problem._cc_objective_threshold),
        "CC_OBJECTIVE_MARGIN_M": float(settings.cc_objective_margin),
        "CURVATURE_WEIGHT": float(settings.curvature_weight),
        "CURVATURE_THRESHOLD": float(settings.curvature_threshold),
        "POLOIDAL_EXTENT_RAD": metrics.get("poloidal_extent_rad"),
        "POLOIDAL_EXTENT_THRESHOLD_RAD": float(thresholds["poloidal_extent"]),
        "WIDTH_MIN_THRESHOLD": float(thresholds["width_min"]),
        "WIDTH_MAX_THRESHOLD": float(thresholds["width_max"]),
        "SELF_INTERSECT_THRESHOLD": 0.0,
        "TF_CURRENT_LIMIT_A": float(settings.device.tf_current_hard_limit_a),
        "COIL_PLASMA_MIN_DIST_M": float(settings.device.coil_plasma_min_dist_m),
        "HARDWARE_KEEPOUT_PENALTY": (
            None
            if problem._hardware_term is None
            else float(problem._hardware_term.J())
        ),
        "HARDWARE_KEEPOUT_THRESHOLD": (
            None if problem._hardware_term is None else 0.0
        ),
        "HARDWARE_CONSTRAINT_VIOLATIONS": [
            name
            for name, value in row_hard.items()
            if value is not None and float(value) > 0.0
        ],
        "CURVE_CURVE_DISTANCE_METRIC_KIND": "sampled_quadrature_point_minimum",
        "CURVE_SURFACE_DISTANCE_METRIC_KIND": "sampled_quadrature_point_minimum",
        "LENGTH_WEIGHT": float(settings.length_weight),
        "LENGTH_MIN_WEIGHT": float(settings.length_min_weight),
        "LENGTH_TARGET": float(settings.length_target),
        "LENGTH_MIN_TARGET": float(thresholds["coil_length_min"]),
        "COIL_LENGTH_HARD_LIMIT_M": float(settings.device.coil_length_hard_limit_m),
        "MAX_CURVATURE_HARD_LIMIT_INV_M": float(settings.device.max_curvature_inv_m),
        "CONSTRAINT_METHOD": settings.constraint_method,
        "theta_center": float(settings.theta_center),
        "phi_center": float(settings.phi_center),
        "theta_width": float(settings.theta_width),
        "phi_width": float(settings.phi_width),
        "MAJOR_RADIUS": float(settings.major_radius),
        "TOROIDAL_FLUX": float(settings.toroidal_flux_s),
        "NFP": int(problem._nfp),
        "banana_surf_radius": float(settings.banana_surf_radius),
        "WINDING_SURFACE_MPOL": int(problem._winding_surface.mpol),
        "WINDING_SURFACE_NTOR": int(problem._winding_surface.ntor),
        "WINDING_SURFACE_FREE_MPOL": int(problem.actual_winding_surface_free_mpol),
        "WINDING_SURFACE_FREE_NTOR": int(problem.actual_winding_surface_free_ntor),
        "WINDING_SURFACE_FREE_R0": bool(problem.actual_winding_surface_free_r0),
        "WINDING_SURFACE_FREE_MINOR": bool(problem.actual_winding_surface_free_minor),
        "WINDING_SURFACE_FREE_DOF_NAMES": list(
            problem._winding_surface_free_dof_names
        ),
        "WINDING_SURFACE_FREE_DOF_COUNT": len(
            problem._winding_surface_free_dof_names
        ),
        "WINDING_SURFACE_SHAPE_DOF_ENABLED": bool(
            problem._winding_surface_free_dof_names
        ),
        "WINDING_SURFACE_SUPERSEDED_BOUNDS": dict(
            problem.winding_surface_superseded_bounds
        ),
        "BANANA_WINDING_SURFACE_MAJOR_RADIUS_M": float(winding_major),
        "BANANA_CWS_EMBEDDED_WINDING_MINOR_RADIUS_M": float(winding_minor),
        "BANANA_WINDING_SURFACE_SPEC_MAJOR_RADIUS_M": float(
            settings.device.winding_surface_major_radius_m
        ),
        "BANANA_CWS_REEMBEDDED_ON_LIVE_SURFACE": False,
        "STAGE2_PLASMA_SCALING_MODE": "lcfs",
        "STAGE2_OBJECTIVE_NORMALIZE": False,
        "STAGE2_OBJECTIVE_J_REF": None,
        "COIL_WINDING_SURFACE_MAJOR_RADIUS_M": float(winding_major),
        "COIL_WINDING_SURFACE_MINOR_RADIUS_M": float(winding_minor),
        "COIL_WINDING_SURFACE_R0_COEFFICIENT_M": float(winding_r0),
        "COIL_WINDING_SURFACE_RC10_M": float(winding_surface.get_rc(1, 0)),
        "COIL_WINDING_SURFACE_ZS10_M": float(winding_surface.get_zs(1, 0)),
        "COIL_WINDING_SURFACE_DERIVED_MAJOR_RADIUS_M": float(
            winding_surface.major_radius()
        ),
        "order": int(problem.banana_curve.order),
        "init_only": bool(settings.init_only),
        "max_iterations": int(settings.maxiter),
        "iterations": int(iterations),
        "TERMINATION_MESSAGE": str(termination_message),
        "OPTIMIZER_SUCCESS": bool(optimizer_success),
        "FINAL_VOLUME": metrics.get("final_volume"),
        "FINAL_LCFS_MAJOR_RADIUS_M": float(
            problem._plasma_geometry.lcfs_major_radius_m
        ),
        "FINAL_LCFS_MINOR_RADIUS_M": float(
            problem._plasma_geometry.lcfs_minor_radius_m
        ),
        "FINAL_LCFS_OUTBOARD_EDGE_M": float(
            problem._plasma_geometry.lcfs_major_radius_m
            + problem._plasma_geometry.lcfs_minor_radius_m
        ),
        "FINAL_LCFS_INBOARD_EDGE_M": float(
            problem._plasma_geometry.lcfs_major_radius_m
            - problem._plasma_geometry.lcfs_minor_radius_m
        ),
        "FINAL_LCFS_OUTBOARD_EDGE_MAX_M": float(
            settings.device.lcfs_outboard_edge_cap_m(
                winding_major, winding_minor
            )
        ),
        "FINAL_LCFS_INBOARD_EDGE_MIN_M": float(
            settings.device.lcfs_inboard_edge_cap_m(
                winding_major, winding_minor
            )
        ),
        "R0_OFF_SPEC": bool(
            abs(
                float(settings.major_radius)
                - float(settings.device.vacuum_vessel_major_radius_m)
            )
            > 1.0e-12
        ),
        "BANANA_CURRENT_PINNED": bool(
            settings.finitebuild_pin_current and problem._finite_build is not None
        ),
        "BOOZER_I": 0.0,
        "G0_POLICY": "signed_explicit_tf_current",
        "ACCEPT_OFFSPEC_COIL_LENGTH": False,
        "OFFSPEC_COIL_LENGTH_TARGET_M": None,
        "ACCEPT_OFFSPEC_CURVATURE": False,
        "OFFSPEC_CURVATURE_THRESHOLD_INV_M": None,
        "FIELD_OBJECTIVE_SURFACE": (
            "stage2_plasma_surface"
            if settings.stage2_plasma_surface_path is not None
            else "equilibrium_working_surface"
        ),
        "STAGE2_HARDWARE_KEEPOUT_BACKEND": settings.keepout_config.backend,
        "STAGE2_HARDWARE_KEEPOUT_WEIGHT_ACTIVE": bool(
            settings.constraint_method != "alm"
        ),
        "FIELD_ERROR": metrics.get("field_error"),
        "SELF_INTERSECTING": metrics.get("self_intersecting"),
        "PLASMA_VESSEL_MIN_DIST_M": metrics.get("plasma_vessel_min_dist"),
        "SURFACE_VESSEL_MIN_DIST": metrics.get("plasma_vessel_min_dist"),
        "CURVE_CURVE_MIN_DIST": metrics.get("curve_curve_min_dist"),
        "CURVE_SURFACE_MIN_DIST": metrics.get("curve_surface_min_dist"),
        "CURVE_CURVE_MIN_DIST_THRESHOLD_M": float(problem._cc_threshold),
        "CURVE_SURFACE_MIN_DIST_THRESHOLD_M": float(problem._cs_threshold),
        "COIL_COIL_SPACING_HARD_SIGNED_M": row_hard.get("coil_coil_spacing"),
        "COIL_SURFACE_SPACING_HARD_SIGNED_M": row_hard.get("coil_surface_spacing"),
        "COIL_LENGTH": metrics.get("coil_length"),
        "MAX_CURVATURE": metrics.get("max_curvature"),
        "COIL_WIDTH": metrics.get("coil_width"),
        "SHORTEST_SELF_DISTANCE": metrics.get("shortest_self_distance"),
        "SELF_INTERSECT_PENALTY": metrics.get("self_intersect_penalty"),
        "SELF_INTERSECT_MIN_DISTANCE": float(thresholds["self_distance"]),
        "SELF_ENVELOPE_PENALTY": metrics.get("self_envelope_penalty"),
        "SELF_ENVELOPE_MODE": settings.self_envelope_mode,
        "SELF_ENVELOPE_MIN_DIST_M": metrics.get("self_envelope_min_dist"),
        "SELF_ENVELOPE_THRESHOLD_M": report_floor,
        "SELF_ENVELOPE_NOMINAL_MIN_DISTANCE_M": self_envelope_floor,
        "SELF_ENVELOPE_SAMPLING_MARGIN_M": float(
            settings.self_envelope_sampling_margin
        ),
        "SELF_DISTANCE_WINDOW_M": (
            float(settings.self_distance_window)
            if settings.self_envelope_mode in ("hinge", "off")
            else None
        ),
        "SELF_ENVELOPE_GROC_RADIUS_M": metrics.get("self_envelope_groc_radius"),
        "SELF_ENVELOPE_GROC_RADIUS_FLOOR_M": (
            self_envelope_floor if settings.self_envelope_mode == "groc" else None
        ),
        "FOLD_PENALTY": metrics.get("fold_penalty"),
        "FOLD_CURVATURE_MODE": "surface_geodesic",
        "FOLD_CURVATURE_MAX_INV_M": metrics.get("fold_curvature_max"),
        "FOLD_CURVATURE_LIMIT_INV_M": metrics.get("fold_curvature_limit"),
        "FOLD_CURVATURE_OBJECTIVE_THRESHOLD_INV_M": problem._fold_threshold,
        "FOLD_GEODESIC_CURVATURE_MAX_INV_M": metrics.get("fold_curvature_max"),
        "FOLD_GEODESIC_CURVATURE_LIMIT_INV_M": metrics.get("fold_curvature_limit"),
        "FOLD_GEODESIC_CURVATURE_OBJECTIVE_THRESHOLD_INV_M": problem._fold_threshold,
        "FOLD_GEODESIC_CURVATURE_MARGIN_FRACTION": float(
            settings.fold_geodesic_curvature_margin_fraction
        ),
        "FOLD_MATERIAL_FRAME_BINORMAL_CURVATURE_MAX_INV_M": None,
        "FOLD_MATERIAL_FRAME_BINORMAL_CURVATURE_LIMIT_INV_M": None,
        "FOLD_MATERIAL_FRAME_BINORMAL_CURVATURE_OBJECTIVE_THRESHOLD_INV_M": None,
        "FOLD_OK": metrics.get("fold_ok"),
        "HARDWARE_CONSTRAINTS_OK": metrics.get("hardware_constraints_ok"),
        "RESUME_PACKET_WRITTEN": bool(packet_written),
        "RESUME_PACKET_FAILURE": packet_failure,
        "STAGE2_PLASMA_SURFACE_FILENAME": (
            None
            if settings.stage2_plasma_surface_path is None
            else Path(settings.stage2_plasma_surface_path).name
        ),
        "STAGE2_PLASMA_SURFACE_SHA256": (
            None
            if settings.stage2_plasma_surface_path is None
            else _sha256_file(Path(settings.stage2_plasma_surface_path))
        ),
        "STAGE2_BS_FILENAME": "biot_savart_opt.json",
        "STAGE2_BS_SHA256": output_bs_sha256,
        "STAGE2_SEED_BS_FILENAME": (
            None
            if settings.stage2_bs_path is None
            else Path(settings.stage2_bs_path).name
        ),
        "STAGE2_SEED_BS_SHA256": (
            None
            if settings.stage2_bs_path is None
            else _sha256_file(Path(settings.stage2_bs_path))
        ),
    }
    result.update(metrics.get("keepout_fields", {}))
    result.update(metrics.get("vessel_fields", {}))
    result.update(metrics.get("segment_exact_fields", {}))
    if settings.keepout_config.backend != "none":
        result.update(
            {
                "STAGE2_HARDWARE_KEEPOUT_WEIGHT": float(
                    settings.keepout_config.weight
                ),
                "STAGE2_HARDWARE_KEEPOUT_PENALTY": (
                    None
                    if problem._hardware_term is None
                    else float(problem._hardware_term.J())
                ),
            }
        )
    result.update(_finite_build_result_fields(settings, problem, metrics))
    if settings.constraint_method == "alm":
        result.update(_alm_control_result_fields(settings.alm_controls))
        if alm_outcome is not None and hasattr(alm_outcome, "results_fields"):
            result.update(alm_outcome.results_fields())
            if alm_failure_reason is not None:
                result["ALM_SUCCESS"] = False
                result["ALM_CONVERGED_TO_TOLERANCES"] = False
                result["ALM_TERMINATION_REASON"] = alm_failure_reason
        else:
            result.update(
                _alm_fallback_fields(
                    problem,
                    alm_failure_reason
                    or ("init_only" if settings.init_only else "not_run"),
                )
            )
            result["ALM_TERMINATION_REASON"] = (
                alm_failure_reason
                or ("init_only" if settings.init_only else "not_run")
            )
            result["ALM_NIT"] = int(iterations)
        if smoothing_state is not None:
            result.update(
                {
                    "ALM_EFFECTIVE_DISTANCE_SMOOTHING": float(
                        smoothing_state.distance_smoothing
                    ),
                    "ALM_EFFECTIVE_CURVATURE_SMOOTHING": float(
                        smoothing_state.curvature_smoothing
                    ),
                    "ALM_ADAPTIVE_SMOOTHING_EVENTS": list(
                        smoothing_state.events
                    ),
                }
            )
    return result


def _check_initial_dofs_in_bounds(
    dof_names: Sequence[str],
    x0: np.ndarray,
    bounds: Sequence[tuple[float | None, float | None]] | None,
    *,
    loaded_seed: bool,
) -> None:
    """Reject initial DOFs outside optimizer bounds instead of silently clipping."""
    if bounds is None:
        return
    label = "loaded Stage-2 seed DOF" if loaded_seed else "Stage-2 initial DOF"
    for name, value, (lo, hi) in zip(dof_names, x0, bounds):
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            raise ValueError(
                f"{label} {name!r}={value} is outside optimizer bounds [{lo}, {hi}]"
            )


def main(argv: Sequence[str] | None = None) -> int:
    """Run Stage 2; returns 0 on a completed run (feasible or not).

    Invalid input raises :class:`ValueError` before any optimizer is built.
    The completed run writes ``biot_savart_opt.json``, ``results.json``, any
    ALM partial state, and, when the surface sidecar exists, the centreline
    resume packet. A rejected solver evaluation ends with an explicit failure
    status instead of raising or silently reporting a normal cap.
    """
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as error:
        if error.code == 0:
            return 0
        raise ValueError("invalid command line arguments") from None
    settings = _stage2_settings_from_args(args)
    if settings.constraint_method == "alm":
        alm_adapter.require_alm_available()
    output_root = settings.output_root
    try:
        output_root.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ValueError(
            f"--output-root is not a writable folder: {str(output_root)!r}"
        ) from error
    problem = stage2_objectives.Stage2Problem(settings)
    iterations = 0
    termination_message = "init_only"
    optimizer_success = True
    alm_outcome = None
    alm_failure_reason = None
    smoothing_state = None
    method = settings.constraint_method
    if settings.init_only:
        termination_message = "init_only"
        optimizer_success = True
    elif settings.maxiter == 0:
        termination_message = "maxiter_budget_exhausted"
        optimizer_success = False
        if method == "alm":
            alm_failure_reason = "maxiter_budget_exhausted"
    elif method == "penalty":
        bounds = problem._penalty_bounds()
        x0 = problem.x.copy()
        _check_initial_dofs_in_bounds(
            problem.dof_names,
            x0,
            bounds,
            loaded_seed=settings.stage2_bs_path is not None,
        )
        options = {
            "maxiter": int(settings.maxiter),
            "maxcor": int(settings.alm_controls.maxcor),
            "ftol": float(settings.alm_controls.ftol),
            "gtol": float(settings.alm_controls.gtol),
        }
        result = minimize(
            problem.value_and_grad,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=options,
        )
        result_x = getattr(result, "x", None)
        if result_x is not None:
            problem.set_x(np.asarray(result_x, dtype=float))
        iterations = int(getattr(result, "nit", 0) or 0)
        optimizer_success = bool(getattr(result, "success", False))
        termination_message = str(getattr(result, "message", "optimizer_complete"))
    else:
        controls = alm_adapter.alm_controls_from_args(args, stage="stage2")
        bounds = problem._alm_base_bounds()
        x0 = problem.x.copy()
        _check_initial_dofs_in_bounds(
            problem.dof_names,
            x0,
            bounds,
            loaded_seed=settings.stage2_bs_path is not None,
        )
        widths = controls.smoothing
        smoothing_state = stage2_objectives.AlmSmoothingState(
            distance_smoothing=float(widths["distance"]),
            curvature_smoothing=float(widths["curvature"]),
            distance_smoothing_min=float(widths["distance"])
            * stage2_objectives.ALM_SMOOTHING_FLOOR_FRACTION,
            curvature_smoothing_min=float(widths["curvature"])
            * stage2_objectives.ALM_SMOOTHING_FLOOR_FRACTION,
        )
        callback = _make_outer_boundary_callback(
            output_root, problem, controls, smoothing_state
        )
        alm_problem = alm_adapter.AlmProblem(
            stage="stage2",
            x0=np.array(problem.x, dtype=float, copy=True),
            dof_names=problem.dof_names,
            row_names=problem.alm_row_names(),
            evaluate=problem.evaluate_alm_raw,
            snapshot_state=problem.snapshot,
            restore_state=problem.restore,
            base_bounds=bounds,
            dof_scale=None,
            activity_tolerances=problem.alm_activity_tolerances(),
        )
        callbacks = alm_adapter.AlmCallbacks(on_outer_boundary=callback)
        try:
            alm_outcome = alm_adapter.run_alm(
                alm_problem, controls, callbacks=callbacks
            )
        except Exception as error:
            if type(error).__name__ == "UnusableEvaluation":
                alm_outcome = None
                alm_failure_reason = f"evaluation_rejected: {error}"
                termination_message = alm_failure_reason
                optimizer_success = False
            else:
                raise
        if alm_outcome is not None:
            outcome_x = getattr(alm_outcome, "x", None)
            if outcome_x is not None:
                problem.set_x(np.asarray(outcome_x, dtype=float))
            iterations = int(getattr(alm_outcome, "nit", 0) or 0)
            optimizer_success = bool(getattr(alm_outcome, "success", False))
            termination_message = str(
                getattr(alm_outcome, "termination_reason", "alm_complete")
            )
            if termination_message == "every_trial_rejected":
                alm_failure_reason = "every_trial_rejected"
                optimizer_success = False
        elif alm_failure_reason is None:
            termination_message = "alm_no_result"
            optimizer_success = False
            alm_failure_reason = "alm_no_result"

    evaluation = problem._final_evaluation()
    if not problem._evaluation_is_finite(evaluation):
        evaluation = None
    metrics = None
    if evaluation is not None:
        metrics = problem._final_metrics(evaluation)
    if evaluation is None or metrics is None:
        optimizer_success = False
        if termination_message:
            termination_message = f"{termination_message}; evaluation_failed"
        else:
            termination_message = "evaluation_failed"

    problem.validate_export_winding_bounds()
    bs_path = output_root / "biot_savart_opt.json"
    _save_optimizable_atomic(problem._biot_savart, bs_path)
    output_bs_sha256 = _sha256_file(bs_path)
    packet_written, packet_failure = _maybe_write_packet(settings, problem)
    payload = _results_payload(
        settings=settings,
        problem=problem,
        evaluation=evaluation,
        metrics=metrics,
        iterations=iterations,
        termination_message=termination_message,
        optimizer_success=optimizer_success,
        alm_outcome=alm_outcome,
        alm_failure_reason=alm_failure_reason,
        smoothing_state=smoothing_state,
        packet_written=packet_written,
        packet_failure=packet_failure,
        output_bs_sha256=output_bs_sha256,
    )
    _write_json_atomic(output_root / "results.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
