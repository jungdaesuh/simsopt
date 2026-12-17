"""Stage-2 driver, objectives, ALM rows, packets and valid-input contract."""

import atexit
import dataclasses
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import simsoptpp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "coil_clearance"))

import alm_adapter  # noqa: E402
import coil_terms  # noqa: E402
import constraint_table  # noqa: E402
import handoff  # noqa: E402
import keepout  # noqa: E402
import run_single_stage  # noqa: E402
import run_stage2  # noqa: E402
import schema  # noqa: E402
import single_stage_objectives  # noqa: E402
import stage2_objectives  # noqa: E402
from simsopt._core.optimizable import load as simsopt_load  # noqa: E402
from simsopt.field.biotsavart import BiotSavart  # noqa: E402
from simsopt.field.coil import (  # noqa: E402
    Coil,
    Current,
    RegularizedCoil,
    ScaledCurrent,
    coils_via_symmetries,
)
from simsopt.geo.boozersurface import BoozerSurface  # noqa: E402
from simsopt.geo.curve import RotatedCurve, create_equally_spaced_curves  # noqa: E402
from simsopt.geo.curveobjectives import CurveLength  # noqa: E402
from simsopt.geo.curvexyzfourier import CurveXYZFourier  # noqa: E402
from simsopt.geo.finitebuild import CurveFilament  # noqa: E402
from simsopt.geo.framedcurve import FramedCurveCentroid, ZeroRotation  # noqa: E402
from simsopt.geo.signed_constraints import (  # noqa: E402
    smooth_min_curve_self_signed_constraint,
)
from simsopt.geo.surfacerzfourier import SurfaceRZFourier  # noqa: E402
from simsopt.geo.surfacexyztensorfourier import SurfaceXYZTensorFourier  # noqa: E402
from simsopt.geo.surfaceobjectives import Volume  # noqa: E402

WOUT = Path(__file__).resolve().parents[1] / "test_files" / "wout_LandremanPaul2021_QA_lowres.nc"

BASE_SPEC = {
    "tf_current_hard_limit_a": 1000.0,
    "banana_current_hard_limit_a": 1000.0,
    "coil_length_target_m": 2.0,
    "coil_length_hard_limit_m": 3.0,
    "coil_length_min_fraction": 0.5,
    "coil_coil_min_dist_m": 0.5,
    "coil_plasma_min_dist_m": 0.1,
    "channel_width_binormal_m": 0.4,
    "channel_depth_normal_m": 0.2,
    "channel_inner_radius_margin_m": 0.05,
    "single_filament_min_bend_radius_m": 0.5,
    "finite_build_numfilaments_n": 2,
    "finite_build_numfilaments_b": 3,
    "finite_build_gapsize_n_m": 0.05,
    "finite_build_gapsize_b_m": 0.04,
    "width_min_m": 0.2,
    "width_max_m": 1.0,
    "poloidal_extent_half_width_rad": 0.5,
    "hardware_keepout_safety_margin_m": 0.1,
    "vacuum_vessel_major_radius_m": 3.0,
    "vacuum_vessel_minor_radius_m": 1.5,
    "tf_coil_count": 8,
    "tf_coil_major_radius_m": 3.0,
    "tf_coil_minor_radius_m": 2.0,
    "winding_surface_major_radius_m": 2.8,
    "winding_minor_radius_m": 0.8,
    "winding_surface_major_radius_min_m": 2.6,
    "winding_surface_major_radius_max_m": 3.0,
    "winding_minor_radius_min_m": 0.5,
    "winding_minor_radius_max_m": 1.5,
    "target_lcfs_search_min_major_radius_m": 2.4,
    "target_lcfs_search_step_m": 0.2,
    "tf_current_default_a": -1000.0,
    "banana_current_default_a": 1000.0,
    "volume_target_m3": 2.0,
    "toroidal_flux_s": 0.5,
    "pack_width_binormal_m": 0.3,
    "pack_depth_normal_m": 0.2,
}

ACTIVE_SPEC_OVERRIDES = {
    "coil_length_target_m": 1.0,
    "coil_length_hard_limit_m": 3.0,
    "coil_length_min_fraction": 3.5,
    "coil_plasma_min_dist_m": 0.75,
    "winding_minor_radius_m": 1.25,
    "width_max_m": 0.9,
    "poloidal_extent_half_width_rad": 0.3,
    "single_filament_min_bend_radius_m": 0.8,
    "banana_current_default_a": -700.0,
}

ACTIVE_EXTRA_ARGV = (
    "--banana-surf-radius",
    "0.90",
    "--cc-threshold",
    "0.8",
    "--curvature-threshold",
    "2.0",
    "--fold-geodesic-curvature-limit",
    "0.5",
    "--self-envelope-floor",
    "0.8",
    "--banana-current-max-A",
    "800",
)

EXPECTED_OPTION_STRINGS = (
    "--device-spec",
    "--equilibrium-path",
    "--output-root",
    "--stage2-bs-path",
    "--stage2-plasma-surface-path",
    "--nphi",
    "--ntheta",
    "--init-only",
    "--banana-surf-radius",
    "--winding-surface-free-mpol",
    "--winding-surface-free-ntor",
    "--winding-surface-free-r0",
    "--winding-surface-free-minor",
    "--tf-current-A",
    "--banana-init-current-A",
    "--banana-current-max-A",
    "--major-radius",
    "--toroidal-flux",
    "--order",
    "--num-quadpoints",
    "--maxiter",
    "--maxcor",
    "--ftol",
    "--gtol",
    "--constraint-method",
    "--alm-max-outer-iters",
    "--alm-penalty-init",
    "--alm-penalty-scale",
    "--alm-penalty-max",
    "--alm-feas-tol",
    "--alm-stationarity-tol",
    "--alm-trust-radius-init",
    "--alm-trust-radius-min",
    "--alm-trust-radius-shrink",
    "--alm-trust-radius-grow",
    "--alm-max-inner-attempts",
    "--alm-max-subproblem-continuations",
    "--alm-distance-smoothing",
    "--alm-curvature-smoothing",
    "--alm-self-distance-smoothing",
    "--length-weight",
    "--length-min-weight",
    "--length-target",
    "--stage2-poloidal-weight",
    "--stage2-width-weight",
    "--stage2-selfint-weight",
    "--self-envelope-mode",
    "--self-envelope-weight",
    "--self-envelope-floor",
    "--self-distance-window",
    "--self-envelope-sampling-margin",
    "--cc-threshold",
    "--cc-objective-margin",
    "--cc-weight",
    "--curvature-weight",
    "--curvature-threshold",
    "--curvature-p-norm",
    "--theta-center",
    "--phi-center",
    "--theta-width",
    "--phi-width",
    "--fold-weight",
    "--fold-geodesic-curvature-limit",
    "--fold-geodesic-curvature-margin-fraction",
    "--squared-flux-weight",
    "--finite-build",
    "--filament-only",
    "--finitebuild-numfilaments-n",
    "--finitebuild-numfilaments-b",
    "--finitebuild-gapsize-n",
    "--finitebuild-gapsize-b",
    "--finitebuild-rotation-order",
    "--finitebuild-frame",
    "--finitebuild-pin-current",
    "--finitebuild-frame-aware-curvature-threshold",
    "--no-finitebuild-frame-aware-curvature-threshold",
    "--hardware-keepout-backend",
    "--hardware-keepout-json",
    "--hardware-keepout-sdf-manifest",
    "--hardware-keepout-glb",
    "--hardware-keepout-weight",
    "--vessel-keepout-weight",
)

DS_FLAGS = (
    ("--banana-surf-radius", "banana_surf_radius", "0.7"),
    ("--tf-current-A", "tf_current_A", "-900"),
    ("--banana-init-current-A", "banana_init_current_A", "-600"),
    ("--banana-current-max-A", "banana_current_max_A", "800"),
    ("--major-radius", "major_radius", "3.0"),
    ("--toroidal-flux", "toroidal_flux", "0.5"),
    ("--length-target", "length_target", "2.0"),
    ("--self-envelope-floor", "self_envelope_floor", "0.5"),
    ("--cc-threshold", "cc_threshold", "0.5"),
    ("--curvature-threshold", "curvature_threshold", "4.0"),
    ("--fold-geodesic-curvature-limit", "fold_geodesic_curvature_limit", "4.0"),
    ("--finitebuild-numfilaments-n", "finitebuild_numfilaments_n", "2"),
    ("--finitebuild-numfilaments-b", "finitebuild_numfilaments_b", "3"),
    ("--finitebuild-gapsize-n", "finitebuild_gapsize_n", "0.05"),
    ("--finitebuild-gapsize-b", "finitebuild_gapsize_b", "0.04"),
)


def _write_spec(directory, name="synthetic_device_spec.json", **overrides):
    values = {**BASE_SPEC, **overrides}
    path = Path(directory) / name
    path.write_text(json.dumps(values), encoding="utf-8")
    return path


def _base_argv(spec_path, output_root, *extra):
    return [
        "--device-spec",
        str(spec_path),
        "--equilibrium-path",
        str(WOUT),
        "--output-root",
        str(output_root),
        "--nphi",
        "8",
        "--ntheta",
        "8",
        "--num-quadpoints",
        "16",
        "--order",
        "2",
        *extra,
    ]


def _settings(parser, spec_path, output_root, *extra):
    args = parser.parse_args(_base_argv(spec_path, output_root, *extra))
    return run_stage2._stage2_settings_from_args(args)


def _problem(parser, spec_path, output_root, *extra):
    settings = _settings(parser, spec_path, output_root, *extra)
    return stage2_objectives.Stage2Problem(settings), settings


def _dummy_boozer_surface(nfp=2):
    phis = np.linspace(0.0, 1.0 / nfp, 8, endpoint=False)
    thetas = np.linspace(0.0, 1.0, 8, endpoint=False)
    rz = SurfaceRZFourier(
        nfp=nfp,
        stellsym=True,
        mpol=1,
        ntor=0,
        quadpoints_phi=phis,
        quadpoints_theta=thetas,
    )
    rz.set_rc(0, 0, 3.0)
    rz.set_rc(1, 0, 0.4)
    rz.set_zs(1, 0, 0.4)
    surface = SurfaceXYZTensorFourier(
        mpol=2,
        ntor=0,
        stellsym=True,
        nfp=nfp,
        quadpoints_phi=phis,
        quadpoints_theta=thetas,
    )
    surface.least_squares_fit(np.array(rz.gamma(), dtype=float, copy=True))
    curve = CurveXYZFourier(16, 1)
    curve.x = np.array([3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0])
    field = BiotSavart([Coil(curve, Current(1.0))])
    volume = Volume(surface)
    return BoozerSurface(
        field,
        surface,
        volume,
        float(volume.J()),
        constraint_weight=1.0,
        options={"verbose": False},
    )


def _write_plasma_surface(directory, *, nfp=2, sidecar=True, name="input_boozer_surface.json"):
    directory = Path(directory)
    boozer = _dummy_boozer_surface(nfp=nfp)
    surface_path = directory / name
    boozer.save(str(surface_path))
    sidecar_path = directory / "input_boozer_state.json"
    if sidecar:
        sidecar_path.write_text(
            json.dumps({"iota": 0.1, "G": -12500.0, "I": 0.0}),
            encoding="utf-8",
        )
    return surface_path, sidecar_path, boozer


def _assert_no_absolute_path(testcase, value, trail="root"):
    if isinstance(value, dict):
        for key, item in value.items():
            testcase.assertNotIn("/", str(key), f"{trail}.{key}")
            _assert_no_absolute_path(testcase, item, f"{trail}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_no_absolute_path(testcase, item, f"{trail}[{index}]")
    elif isinstance(value, str):
        testcase.assertFalse(
            value.startswith("/") or value.startswith("~"),
            f"{trail} holds an absolute path: {value!r}",
        )


def _rejected_raw(problem):
    rows = problem.alm_row_names()
    n = len(problem.dof_names)
    m = len(rows)
    return alm_adapter.RawEvaluation(
        base_value=float("nan"),
        base_grad=np.full(n, float("nan")),
        row_names=rows,
        values=np.full(m, float("nan")),
        grads=np.full((m, n), float("nan")),
        hard_values=np.full(m, float("nan")),
        dual_update_values=np.full(m, float("nan")),
        thresholds=problem.thresholds,
        rejected=True,
        diagnostics={"rejected_reason": "forced_nonfinite"},
    )


_SHARED_FIXTURE = None


def _shared_fixture():
    global _SHARED_FIXTURE
    if _SHARED_FIXTURE is not None:
        return _SHARED_FIXTURE
    directory = tempfile.TemporaryDirectory()
    atexit.register(directory.cleanup)
    root = Path(directory.name)
    parser = run_stage2.build_parser()
    base_spec = _write_spec(root, "base_spec.json")
    base_out = root / "base_out"
    base_problem, base_settings = _problem(
        parser, base_spec, base_out, "--filament-only", "--maxiter", "1"
    )
    base_problem.evaluate_alm_raw(base_problem.x)
    base_snapshot = base_problem.snapshot()
    active_spec = _write_spec(root, "active_spec.json", **ACTIVE_SPEC_OVERRIDES)
    active_out = root / "active_out"
    active_problem, active_settings = _problem(
        parser,
        active_spec,
        active_out,
        "--filament-only",
        "--maxiter",
        "1",
        *ACTIVE_EXTRA_ARGV,
    )
    active_problem.evaluate_alm_raw(active_problem.x)
    active_snapshot = active_problem.snapshot()
    active_finite_problem, active_finite_settings = _problem(
        parser,
        active_spec,
        root / "active_finite_out",
        "--maxiter",
        "1",
        *ACTIVE_EXTRA_ARGV,
    )
    active_finite_problem.evaluate_alm_raw(active_finite_problem.x)
    active_finite_snapshot = active_finite_problem.snapshot()
    _SHARED_FIXTURE = {
        "_directory": directory,
        "parser": parser,
        "base_spec": base_spec,
        "base_out": base_out,
        "base_problem": base_problem,
        "base_settings": base_settings,
        "base_snapshot": base_snapshot,
        "active_spec": active_spec,
        "active_out": active_out,
        "active_problem": active_problem,
        "active_settings": active_settings,
        "active_snapshot": active_snapshot,
        "active_finite_problem": active_finite_problem,
        "active_finite_settings": active_finite_settings,
        "active_finite_snapshot": active_finite_snapshot,
    }
    return _SHARED_FIXTURE


class SharedProblemsTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for name, value in _shared_fixture().items():
            setattr(cls, name, value)

    def setUp(self):
        self.base_problem.restore(self.base_snapshot)
        self.active_problem.restore(self.active_snapshot)
        self.active_finite_problem.restore(self.active_finite_snapshot)

    def _reuse_base_problem(self):
        def factory(settings):
            self.base_problem.restore(self.base_snapshot)
            return self.base_problem

        return mock.patch.object(stage2_objectives, "Stage2Problem", side_effect=factory)


class CliAndValidationTests(SharedProblemsTestCase):
    def test_cli_table_defaults_ranges_and_environment_independence(self):
        parser = run_stage2.build_parser()
        options = [
            option
            for action in parser._actions
            for option in action.option_strings
            if option not in ("-h", "--help")
        ]
        self.assertEqual(len(options), 82)
        self.assertEqual(set(options), set(EXPECTED_OPTION_STRINGS))
        self.assertEqual(len(set(EXPECTED_OPTION_STRINGS)), 82)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "out"
            args = parser.parse_args(
                ["--equilibrium-path", str(WOUT), "--output-root", str(out)]
            )
            self.assertEqual(args.output_root, out)
            self.assertEqual(args.equilibrium_path, WOUT)
            self.assertEqual(args.nphi, 255)
            self.assertEqual(args.ntheta, 64)
            self.assertEqual(args.order, 2)
            self.assertEqual(args.num_quadpoints, 128)
            self.assertEqual(args.maxiter, 300)
            self.assertEqual(args.constraint_method, "penalty")
            self.assertIsNone(args.device_spec)
            self.assertIsNone(args.stage2_bs_path)
            self.assertIsNone(args.stage2_plasma_surface_path)
            for _flag, dest, _value in DS_FLAGS:
                self.assertIsNone(getattr(args, dest), dest)
            self.assertEqual(args.length_weight, 0.0005)
            self.assertEqual(args.length_min_weight, 1.0)
            self.assertEqual(args.stage2_poloidal_weight, 1.0)
            self.assertEqual(args.stage2_width_weight, 1.0)
            self.assertEqual(args.stage2_selfint_weight, 1.0)
            self.assertEqual(args.self_envelope_mode, "hinge")
            self.assertEqual(args.self_envelope_weight, 1.0)
            self.assertEqual(args.self_distance_window, 0.06)
            self.assertEqual(args.self_envelope_sampling_margin, 0.0)
            self.assertEqual(args.cc_objective_margin, 0.002)
            self.assertEqual(args.cc_weight, 100.0)
            self.assertEqual(args.curvature_weight, 1e-4)
            self.assertEqual(args.curvature_p_norm, 4)
            self.assertEqual(args.theta_center, 0.5)
            self.assertEqual(args.phi_center, 0.06)
            self.assertEqual(args.theta_width, 0.1)
            self.assertEqual(args.phi_width, 0.03)
            self.assertEqual(args.fold_weight, 1.0)
            self.assertEqual(args.fold_geodesic_curvature_margin_fraction, 0.10)
            self.assertEqual(args.squared_flux_weight, 1.0)
            self.assertTrue(args.finite_build)
            self.assertEqual(args.finitebuild_rotation_order, 1)
            self.assertEqual(args.finitebuild_frame, "surface_tangent")
            self.assertFalse(args.finitebuild_pin_current)
            self.assertIsNone(args.finitebuild_frame_aware_curvature_threshold)
            self.assertFalse(args.init_only)
            self.assertFalse(args.winding_surface_free_r0)
            self.assertFalse(args.winding_surface_free_minor)
            self.assertEqual(args.winding_surface_free_mpol, 0)
            self.assertEqual(args.winding_surface_free_ntor, 0)
            self.assertEqual(args.maxcor, 40)
            self.assertEqual(args.ftol, 1e-15)
            self.assertEqual(args.gtol, 1e-15)
            self.assertEqual(args.alm_max_outer_iters, 10)
            self.assertEqual(args.alm_penalty_init, 0.1)
            self.assertEqual(args.alm_penalty_scale, 2.0)
            self.assertEqual(args.alm_penalty_max, 1e8)
            self.assertEqual(args.alm_feas_tol, 1e-6)
            self.assertEqual(args.alm_stationarity_tol, 1e-6)
            self.assertEqual(args.alm_trust_radius_init, 0.05)
            self.assertEqual(args.alm_trust_radius_min, 1e-4)
            self.assertEqual(args.alm_trust_radius_shrink, 0.5)
            self.assertEqual(args.alm_trust_radius_grow, 1.5)
            self.assertEqual(args.alm_max_inner_attempts, 4)
            self.assertEqual(args.alm_max_subproblem_continuations, 20)
            self.assertEqual(args.alm_distance_smoothing, 0.005)
            self.assertEqual(args.alm_curvature_smoothing, 0.25)
            self.assertEqual(args.alm_self_distance_smoothing, 0.00025)
            self.assertEqual(args.hardware_keepout_backend, "none")
            self.assertIsNone(args.hardware_keepout_json)
            self.assertIsNone(args.hardware_keepout_sdf_manifest)
            self.assertIsNone(args.hardware_keepout_glb)
            self.assertEqual(args.hardware_keepout_weight, 1000.0)
            self.assertEqual(args.vessel_keepout_weight, 1000.0)
            self.assertFalse(parser.parse_args(["--equilibrium-path", str(WOUT), "--filament-only"]).finite_build)
            self.assertFalse(
                parser.parse_args(
                    ["--equilibrium-path", str(WOUT), "--no-finitebuild-frame-aware-curvature-threshold"]
                ).finitebuild_frame_aware_curvature_threshold
            )
            self.assertTrue(
                parser.parse_args(
                    ["--equilibrium-path", str(WOUT), "--finitebuild-frame-aware-curvature-threshold"]
                ).finitebuild_frame_aware_curvature_threshold
            )
            env_changes = {
                "LENGTH_WEIGHT": "123",
                "STAGE2_POLOIDAL_WEIGHT": "456",
                "CC_WEIGHT": "789",
                "CURVATURE_THRESHOLD": "999",
                "ALM_MAX_OUTER_ITERS": "77",
                "NPHI": "512",
                "FINITE_BUILD": "0",
                "HARDWARE_KEEPOUT_WEIGHT": "0",
            }
            with mock.patch.dict(os.environ, env_changes, clear=False):
                env_args = parser.parse_args(
                    ["--equilibrium-path", str(WOUT), "--output-root", str(out)]
                )
            for dest in vars(args):
                self.assertEqual(getattr(args, dest), getattr(env_args, dest), dest)

        spec_path = _write_spec(
            Path(self._directory.name), "validation_spec.json"
        )
        out = Path(self._directory.name) / "validation_out"
        base = ["--device-spec", str(spec_path), "--equilibrium-path", str(WOUT), "--output-root", str(out)]
        cases = [
            ("--nphi", ["--nphi", "7"], None, None),
            ("--nphi", ["--nphi", "4097"], None, None),
            ("--ntheta", ["--ntheta", "7"], None, None),
            ("--ntheta", ["--ntheta", "4097"], None, None),
            ("--order", ["--order", "0"], None, None),
            ("--order", ["--order", "65"], None, None),
            ("--num-quadpoints", ["--num-quadpoints", "7"], None, None),
            ("--num-quadpoints", ["--num-quadpoints", "4097"], None, None),
            ("--maxiter", ["--maxiter", "-1"], None, None),
            ("--winding-surface-free-mpol", ["--winding-surface-free-mpol", "-1"], None, None),
            ("--winding-surface-free-mpol", ["--winding-surface-free-mpol", "17"], None, None),
            ("--winding-surface-free-ntor", ["--winding-surface-free-ntor", "-1"], None, None),
            ("--winding-surface-free-ntor", ["--winding-surface-free-ntor", "17"], None, None),
            ("--banana-surf-radius", ["--banana-surf-radius", "0.0"], None, None),
            ("--banana-surf-radius", ["--banana-surf-radius", "1000001"], None, None),
            ("--tf-current-A", ["--tf-current-A", "0.0"], None, None),
            ("--tf-current-A", ["--tf-current-A", "1001"], None, None),
            ("--banana-current-max-A", ["--banana-current-max-A", "0"], None, None),
            ("--banana-current-max-A", ["--banana-current-max-A", "1001"], None, None),
            ("--banana-init-current-A", ["--banana-init-current-A", "0"], None, None),
            ("--banana-init-current-A", ["--banana-init-current-A", "1001"], None, None),
            ("--major-radius", ["--major-radius", "0"], None, None),
            ("--major-radius", ["--major-radius", "1000001"], None, None),
            ("--toroidal-flux", ["--toroidal-flux", "-0.1"], None, None),
            ("--toroidal-flux", ["--toroidal-flux", "1.0000001"], None, None),
            ("--toroidal-flux", ["--toroidal-flux", "nan"], None, None),
            ("--toroidal-flux", ["--toroidal-flux", "inf"], None, None),
            ("--length-target", ["--length-target", "0"], None, None),
            ("--length-target", ["--length-target", "3.1"], None, None),
            ("--length-weight", ["--length-weight", "-1"], None, None),
            ("--length-weight", ["--length-weight", "nan"], None, None),
            ("--length-min-weight", ["--length-min-weight", "-1"], None, None),
            ("--stage2-poloidal-weight", ["--stage2-poloidal-weight", "-1"], None, None),
            ("--stage2-width-weight", ["--stage2-width-weight", "-1"], None, None),
            ("--stage2-selfint-weight", ["--stage2-selfint-weight", "-1"], None, None),
            ("--self-envelope-mode", [], "self_envelope_mode", "other"),
            ("--self-envelope-weight", ["--self-envelope-weight", "-1"], None, None),
            ("--self-envelope-floor", ["--self-envelope-floor", "0"], None, None),
            ("--self-envelope-floor", ["--self-envelope-floor", "1000001"], None, None),
            ("--self-distance-window", ["--self-distance-window", "0"], None, None),
            ("--self-distance-window", ["--self-distance-window", "1000001"], None, None),
            ("--self-envelope-sampling-margin", ["--self-envelope-sampling-margin", "-1"], None, None),
            (
                "--self-envelope-sampling-margin",
                ["--self-envelope-mode", "groc", "--self-envelope-sampling-margin", "0.01"],
                None,
                None,
            ),
            ("--cc-threshold", ["--cc-threshold", "0"], None, None),
            ("--cc-threshold", ["--cc-threshold", "0.4"], None, None),
            ("--cc-objective-margin", ["--cc-objective-margin", "-1"], None, None),
            ("--cc-weight", ["--cc-weight", "-1"], None, None),
            ("--curvature-weight", ["--curvature-weight", "-1"], None, None),
            ("--curvature-threshold", ["--curvature-threshold", "0"], None, None),
            ("--curvature-threshold", ["--curvature-threshold", "1000001"], None, None),
            ("--curvature-p-norm", ["--curvature-p-norm", "0"], None, None),
            ("--curvature-p-norm", ["--curvature-p-norm", "17"], None, None),
            ("--theta-center", ["--theta-center", "nan"], None, None),
            ("--phi-center", ["--phi-center", "inf"], None, None),
            ("--theta-width", ["--theta-width", "0"], None, None),
            ("--phi-width", ["--phi-width", "-1"], None, None),
            ("--fold-weight", ["--fold-weight", "-1"], None, None),
            ("--fold-geodesic-curvature-limit", ["--fold-geodesic-curvature-limit", "0"], None, None),
            ("--fold-geodesic-curvature-limit", ["--fold-geodesic-curvature-limit", "1000001"], None, None),
            (
                "--fold-geodesic-curvature-margin-fraction",
                ["--fold-geodesic-curvature-margin-fraction", "-0.1"],
                None,
                None,
            ),
            (
                "--fold-geodesic-curvature-margin-fraction",
                ["--fold-geodesic-curvature-margin-fraction", "1.0"],
                None,
                None,
            ),
            ("--squared-flux-weight", ["--squared-flux-weight", "-1"], None, None),
            ("--constraint-method", [], "constraint_method", "other"),
            ("--finitebuild-numfilaments-n", ["--finitebuild-numfilaments-n", "0"], None, None),
            ("--finitebuild-numfilaments-n", ["--finitebuild-numfilaments-n", "17"], None, None),
            ("--finitebuild-numfilaments-b", ["--finitebuild-numfilaments-b", "0"], None, None),
            ("--finitebuild-numfilaments-b", ["--finitebuild-numfilaments-b", "17"], None, None),
            ("--finitebuild-gapsize-n", ["--finitebuild-gapsize-n", "0"], None, None),
            ("--finitebuild-gapsize-n", ["--finitebuild-gapsize-n", "1000001"], None, None),
            ("--finitebuild-gapsize-b", ["--finitebuild-gapsize-b", "0"], None, None),
            ("--finitebuild-rotation-order", ["--finitebuild-rotation-order", "-1"], None, None),
            ("--finitebuild-rotation-order", ["--finitebuild-rotation-order", "17"], None, None),
            ("--finitebuild-frame", [], "finitebuild_frame", "other"),
            (
                "--finitebuild-pin-current",
                ["--finitebuild-pin-current", "--constraint-method", "alm"],
                None,
                None,
            ),
            (
                "--finitebuild-frame-aware-curvature-threshold",
                ["--filament-only", "--finitebuild-frame-aware-curvature-threshold"],
                None,
                None,
            ),
            ("--maxcor", ["--maxcor", "0"], None, None),
            ("--maxcor", ["--maxcor", "1001"], None, None),
            ("--ftol", ["--ftol", "-1"], None, None),
            ("--gtol", ["--gtol", "nan"], None, None),
            ("--alm-max-outer-iters", ["--alm-max-outer-iters", "0"], None, None),
            ("--alm-penalty-init", ["--alm-penalty-init", "0"], None, None),
            ("--alm-penalty-scale", ["--alm-penalty-scale", "1.0"], None, None),
            ("--alm-penalty-max", ["--alm-penalty-max", "0.05"], None, None),
            ("--alm-feas-tol", ["--alm-feas-tol", "0"], None, None),
            ("--alm-stationarity-tol", ["--alm-stationarity-tol", "0"], None, None),
            ("--alm-trust-radius-init", ["--alm-trust-radius-init", "-1"], None, None),
            ("--alm-trust-radius-min", ["--alm-trust-radius-min", "0"], None, None),
            ("--alm-trust-radius-shrink", ["--alm-trust-radius-shrink", "0"], None, None),
            ("--alm-trust-radius-shrink", ["--alm-trust-radius-shrink", "1"], None, None),
            ("--alm-trust-radius-grow", ["--alm-trust-radius-grow", "1.0"], None, None),
            ("--alm-max-inner-attempts", ["--alm-max-inner-attempts", "0"], None, None),
            (
                "--alm-max-subproblem-continuations",
                ["--alm-max-subproblem-continuations", "-1"],
                None,
                None,
            ),
            ("--alm-distance-smoothing", ["--alm-distance-smoothing", "0"], None, None),
            ("--alm-distance-smoothing", ["--alm-distance-smoothing", "1000001"], None, None),
            ("--alm-curvature-smoothing", ["--alm-curvature-smoothing", "0"], None, None),
            ("--alm-self-distance-smoothing", ["--alm-self-distance-smoothing", "0"], None, None),
            ("--hardware-keepout-weight", ["--hardware-keepout-weight", "-1"], None, None),
            ("--vessel-keepout-weight", ["--vessel-keepout-weight", "-1"], None, None),
            ("--hardware-keepout-backend", [], "hardware_keepout_backend", "other"),
            (
                "--hardware-keepout-json",
                ["--hardware-keepout-backend", "point_cloud", "--hardware-keepout-json", str(out / "missing.json")],
                None,
                None,
            ),
            (
                "--hardware-keepout-sdf-manifest",
                ["--hardware-keepout-backend", "sdf", "--hardware-keepout-sdf-manifest", str(out / "missing.json")],
                None,
                None,
            ),
            (
                "--hardware-keepout-glb",
                ["--hardware-keepout-glb", str(out / "missing.glb")],
                None,
                None,
            ),
        ]
        for flag, extra, attr, value in cases:
            with self.subTest(flag=flag, extra=extra, attr=attr):
                args = parser.parse_args(base + list(extra))
                if attr is not None:
                    setattr(args, attr, value)
                with self.assertRaises(ValueError) as caught:
                    run_stage2._stage2_settings_from_args(args)
                self.assertIn(flag, str(caught.exception))

    def test_rows_order_with_and_without_optional_rows(self):
        stage2_rows = constraint_table.STAGE_ROWS["stage2"]
        self.assertEqual(
            self.base_problem.alm_row_names(),
            tuple(name for name in stage2_rows if name != "hardware_keepout"),
        )
        self.assertIn("self_distance", self.base_problem.alm_row_names())
        self.assertNotIn("self_intersect", self.base_problem.alm_row_names())
        self.assertEqual(
            self.base_problem.alm_row_names(),
            tuple(name for name in stage2_rows if name != "hardware_keepout"),
        )
        self.assertFalse(hasattr(self.base_settings, "include_coil_surface"))
        self.assertFalse(hasattr(self.base_settings, "include_poloidal_extent"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corner = math.hypot(0.2, 0.1)
            export = schema.write_synthetic_point_cloud_export(
                root,
                groups={"mount": np.array([[0.0, 0.0, 0.0]])},
                recorded_min_distance_m=corner + 0.05,
            )
            settings = _settings(
                self.parser,
                _write_spec(root, "rows_spec.json"),
                root / "out",
                "--filament-only",
                "--hardware-keepout-backend",
                "point_cloud",
                "--hardware-keepout-json",
                str(export),
            )
            with_keepout = stage2_objectives.Stage2Problem(settings)
        self.assertEqual(with_keepout.alm_row_names(), stage2_rows)

    @unittest.skipUnless(
        alm_adapter.alm_core_available(),
        "requires optional simsopt-alm package",
    )
    def test_scaled_alm_gate_for_stage2(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "scaled_gate_spec.json")
            probe, _ = _problem(
                self.parser,
                spec,
                root / "probe",
                "--filament-only",
                "--maxiter",
                "1",
            )
            cc_min = probe._hard_curve_curve_min()
            max_curvature = float(np.max(probe.banana_curve.kappa()))
            cc_threshold = cc_min / 0.9
            curvature_threshold = max_curvature / 1.1
            problem, _ = _problem(
                self.parser,
                spec,
                root / "out",
                "--filament-only",
                "--maxiter",
                "1",
                "--cc-threshold",
                repr(cc_threshold),
                "--curvature-threshold",
                repr(curvature_threshold),
                "--alm-distance-smoothing",
                "1e-12",
                "--alm-curvature-smoothing",
                "1e-12",
            )
            raw = problem.evaluate_alm_raw(problem.x)
            self.assertFalse(raw.rejected)
            cc_index = raw.row_names.index("coil_coil_spacing")
            curvature_index = raw.row_names.index("max_curvature")
            self.assertAlmostEqual(
                float(raw.hard_values[cc_index]),
                0.1 * cc_threshold,
                places=12,
            )
            self.assertAlmostEqual(
                float(raw.hard_values[curvature_index]),
                0.1 * curvature_threshold,
                places=12,
            )
            terms = alm_adapter.augmented_terms(
                raw, "stage2", np.zeros(len(raw.row_names)), 2.0
            )
            self.assertAlmostEqual(
                float(terms.normalized_values[cc_index]), 0.1, places=9
            )
            self.assertAlmostEqual(
                float(terms.normalized_values[curvature_index]), 0.1, places=9
            )
            self.assertAlmostEqual(
                float(terms.normalized_values[cc_index]),
                float(terms.normalized_values[curvature_index]),
                places=9,
            )
            self.assertAlmostEqual(
                float(terms.term_by_row[cc_index]),
                float(terms.term_by_row[curvature_index]),
                places=9,
            )
            self.assertAlmostEqual(
                float(terms.dual_update[cc_index]),
                float(terms.dual_update[curvature_index]),
                places=9,
            )
            self.assertAlmostEqual(
                float(terms.positive_shift[cc_index]),
                float(terms.positive_shift[curvature_index]),
                places=9,
            )
            self.assertEqual(
                terms.scale_sources[cc_index], "threshold:coil_coil_spacing"
            )
            self.assertEqual(
                terms.scale_sources[curvature_index], "threshold:max_curvature"
            )

    def test_signed_rows_are_first_order(self):
        problem = self.active_problem
        raw = problem.evaluate_alm_raw(problem.x)
        self.assertFalse(raw.rejected)
        rows = raw.row_names
        width_min_index = rows.index("width_min")
        banana_index = rows.index("banana_current_upper_bound")
        for index in range(len(rows)):
            if index in (width_min_index, banana_index):
                continue
            with self.subTest(row=rows[index]):
                self.assertGreater(float(raw.hard_values[index]), 0.0)
                self.assertGreater(float(raw.values[index]), 0.0)
                self.assertLessEqual(
                    float(raw.values[index]),
                    5.0 * float(raw.hard_values[index]),
                )
                self.assertGreaterEqual(
                    float(raw.values[index]),
                    0.5 * float(raw.hard_values[index]),
                )
        x = problem.x.copy()
        current_index = next(
            index for index, name in enumerate(problem.dof_names) if "Current" in name
        )
        settings = self.active_settings
        target_current = float(settings.banana_current_max_A) + 1.0
        x[current_index] = target_current / abs(float(settings.banana_init_current_A))
        trial = problem.evaluate_alm_raw(x)
        current_row = trial.row_names.index("banana_current_upper_bound")
        self.assertAlmostEqual(float(trial.hard_values[current_row]), 1.0, places=9)
        self.assertGreater(float(trial.values[current_row]), 0.0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(
                root,
                "width_min_spec.json",
                **{
                    **ACTIVE_SPEC_OVERRIDES,
                    "width_min_m": 1.2,
                    "width_max_m": 1.3,
                },
            )
            width_problem, _ = _problem(
                self.parser,
                spec,
                root / "out",
                "--filament-only",
                "--maxiter",
                "1",
                *ACTIVE_EXTRA_ARGV,
            )
            width_raw = width_problem.evaluate_alm_raw(width_problem.x)
            index = width_raw.row_names.index("width_min")
            self.assertGreater(float(width_raw.hard_values[index]), 0.0)
            self.assertGreater(float(width_raw.values[index]), 0.0)
            self.assertLessEqual(
                float(width_raw.values[index]),
                5.0 * float(width_raw.hard_values[index]),
            )

    def test_penalty_route_does_not_apply_alm_row_scales(self):
        problem = self.active_problem
        settings = self.active_settings
        x0 = problem.x.copy()
        value, gradient = problem.value_and_grad(x0)
        terms = problem.term_values()
        length = float(CurveLength(problem.banana_curve).J())
        length_target = float(problem.thresholds["coil_length_upper_bound"])
        expected_length = (
            float(settings.length_weight)
            * 0.5
            * max(length - length_target, 0.0) ** 2
        )
        self.assertEqual(float(terms["length"]), expected_length)
        cc_term = problem._terms["cc"]
        expected_cc = cc_term.weight * float(cc_term.objective.J())
        self.assertEqual(float(terms["cc"]), expected_cc)
        self.assertGreater(terms["cs"], 0.0)
        self.assertAlmostEqual(
            value, sum(float(item) for item in terms.values()), places=9
        )
        self.assertTrue(np.all(np.isfinite(gradient)))
        resolved = constraint_table.resolve_rows(
            "stage2",
            problem.alm_row_names(),
            problem.thresholds,
            activity_tolerances=problem._alm_activity_tolerances(),
        )
        self.assertEqual(resolved.names, problem.alm_row_names())
        for name, scale, source in zip(
            resolved.names, resolved.scales, resolved.sources
        ):
            if name == "hardware_keepout":
                self.assertEqual(source, "fixed:hardware_keepout")
                self.assertEqual(float(scale), 1.0)
            else:
                self.assertEqual(source, f"threshold:{name}")
                self.assertEqual(float(scale), abs(problem.thresholds[name]))

    def test_valid_input_contract_and_dof_restoration(self):
        problem = self.base_problem
        before = problem.x.copy()
        n = len(before)
        bad_x = [
            np.zeros(0),
            np.zeros((2, 2)),
            np.zeros(n - 1),
            np.array([True] * n),
            np.array([1.0 + 1.0j] * n),
            np.array(["1.0"] * n),
            np.array([None] * n, dtype=object),
            np.array([math.nan] * n),
            np.array([math.inf] * n),
        ]
        for value in bad_x:
            with self.subTest(shape=np.shape(value), dtype=getattr(value, "dtype", None)):
                with self.assertRaises(ValueError):
                    problem.value_and_grad(value)
                self.assertTrue(np.array_equal(problem.x, before))
                with self.assertRaises(ValueError):
                    problem.evaluate_alm_raw(value)
                self.assertTrue(np.array_equal(problem.x, before))
        entry_x = problem.x.copy()
        entry_terms = dict(problem.term_values())
        entry_value = problem._last_value
        trial = entry_x.copy()
        trial[0] += 1.0e-4
        with mock.patch.object(stage2_objectives._Term, "value", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                problem.value_and_grad(trial)
        self.assertTrue(np.array_equal(problem.x, entry_x))
        with mock.patch.object(
            problem._terms["squared_flux"], "value", return_value=float("nan")
        ):
            rejected = problem.evaluate_alm_raw(trial)
        self.assertTrue(rejected.rejected)
        self.assertTrue(np.array_equal(problem.x, entry_x))
        self.assertEqual(problem.term_values(), entry_terms)
        self.assertEqual(problem._last_value, entry_value)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "contract_spec.json")
            base_args = [
                "--device-spec",
                str(spec),
                "--equilibrium-path",
                str(WOUT),
                "--output-root",
                str(root / "out"),
            ]
            for flag, extra in (
                ("--equilibrium-path", ["--equilibrium-path", str(root / "missing.nc")]),
                ("--stage2-bs-path", ["--stage2-bs-path", str(root / "missing.json")]),
                (
                    "--stage2-plasma-surface-path",
                    ["--stage2-plasma-surface-path", str(root / "missing.json")],
                ),
            ):
                with self.subTest(flag=flag):
                    argv = list(base_args)
                    if flag == "--equilibrium-path":
                        argv = [
                            x
                            for x in argv
                            if x not in ("--equilibrium-path", str(WOUT))
                        ] + extra
                    else:
                        argv += extra
                    with self.assertRaises(ValueError) as caught:
                        run_stage2.main(argv)
                    self.assertIn(flag, str(caught.exception))
                    self.assertTrue(np.array_equal(problem.x, before))
            regular_file = root / "regular.txt"
            regular_file.write_text("not a folder", encoding="utf-8")
            with self.assertRaises(ValueError) as caught:
                args = self.parser.parse_args(
                    [
                        "--device-spec",
                        str(spec),
                        "--equilibrium-path",
                        str(WOUT),
                        "--output-root",
                        str(regular_file),
                    ]
                )
                run_stage2._stage2_settings_from_args(args)
            self.assertIn("--output-root", str(caught.exception))
            with self.assertRaises(ValueError) as caught:
                nf_args = self.parser.parse_args(
                    [
                        "--equilibrium-path",
                        str(WOUT),
                        "--output-root",
                        str(root / "out2"),
                        "--nphi",
                        "7",
                    ]
                )
                run_stage2._stage2_settings_from_args(nf_args)
            self.assertIn("--nphi", str(caught.exception))
            self.assertTrue(np.array_equal(problem.x, before))
            seed = root / "empty_seed.json"
            BiotSavart([]).save(str(seed))
            empty_args = self.parser.parse_args(
                base_args + ["--stage2-bs-path", str(seed), "--filament-only"]
            )
            with self.assertRaises(ValueError):
                stage2_objectives.Stage2Problem(
                    run_stage2._stage2_settings_from_args(empty_args)
                )
            self.assertTrue(np.array_equal(problem.x, before))
            for flag, extra in (
                ("--curvature-threshold", ["--curvature-threshold", "0"]),
                ("--length-weight", ["--length-weight", "-1"]),
                ("--num-quadpoints", ["--num-quadpoints", "7"]),
                ("--theta-center", ["--theta-center", "nan"]),
            ):
                with self.subTest(flag=flag, kind="main_before_build"):
                    with self.assertRaises(ValueError) as caught:
                        run_stage2.main(
                            base_args
                            + ["--filament-only", "--output-root", str(root / "bad_out")]
                            + extra
                        )
                    self.assertIn(flag, str(caught.exception))
                    self.assertTrue(np.array_equal(problem.x, before))
            sdf_dir = root / "bad_sdf"
            sdf_dir.mkdir()
            manifest = schema.write_synthetic_sdf_export(
                sdf_dir,
                groups={
                    "mount": schema.SyntheticSdfShape(
                        kind="sphere",
                        center_m=(0.0, 0.0, 0.0),
                        size_m=(0.1, 0.1, 0.1),
                    )
                },
                safety_margin_m=0.05,
                error_budget_m=0.01,
            )
            bad_payload = json.loads(manifest.read_text())
            bad_payload["data_sha256"] = "0" * 64
            manifest.write_text(json.dumps(bad_payload), encoding="utf-8")
            bad_sdf_args = self.parser.parse_args(
                base_args
                + [
                    "--hardware-keepout-backend",
                    "sdf",
                    "--hardware-keepout-sdf-manifest",
                    str(manifest),
                ]
            )
            with self.assertRaises(ValueError) as caught:
                run_stage2._stage2_settings_from_args(bad_sdf_args)
            self.assertIn("sha256", str(caught.exception))
            self.assertTrue(np.array_equal(problem.x, before))

    def test_missing_device_spec_names_each_ds_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            before = self.base_problem.x.copy()
            for missing_flag, _dest, _value in DS_FLAGS:
                with self.subTest(flag=missing_flag):
                    argv = ["--equilibrium-path", str(WOUT), "--output-root", str(root / "out")]
                    for flag, _dest, value in DS_FLAGS:
                        if flag != missing_flag:
                            argv += [flag, value]
                    args = self.parser.parse_args(argv)
                    with self.assertRaises(ValueError) as caught:
                        run_stage2._stage2_settings_from_args(args)
                    self.assertIn(missing_flag, str(caught.exception))
                    self.assertIn("--device-spec", str(caught.exception))
                    self.assertTrue(np.array_equal(self.base_problem.x, before))
            spec = _write_spec(root, "field_spec.json")
            device = constraint_table.load_device_spec(spec)
            fields = tuple(
                field
                for field in constraint_table.DEVICE_SPEC_FIELDS
                if field != "winding_minor_radius_m"
            )
            args = self.parser.parse_args(
                ["--device-spec", str(spec), "--equilibrium-path", str(WOUT)]
            )
            with mock.patch.object(constraint_table, "DEVICE_SPEC_FIELDS", fields):
                with self.assertRaises(ValueError) as caught:
                    run_stage2._device_default(
                        args,
                        "banana_surf_radius",
                        device,
                        "winding_minor_radius_m",
                        "--banana-surf-radius",
                    )
            self.assertIn("--banana-surf-radius", str(caught.exception))
            self.assertIn("--device-spec", str(caught.exception))


class GradientTests(SharedProblemsTestCase):
    def _taylor_problem(self, problem, label):
        x0 = problem.x.copy()
        value, gradient = problem.value_and_grad(x0)
        raw = problem.evaluate_alm_raw(x0)
        self.assertFalse(raw.rejected, label)
        self.assertTrue(np.all(np.isfinite(gradient)), label)
        self.assertTrue(np.all(np.isfinite(raw.base_grad)), label)
        self.assertTrue(np.all(np.isfinite(raw.values)), label)
        self.assertTrue(np.all(np.isfinite(raw.grads)), label)
        self.assertGreater(float(np.linalg.norm(gradient)), 0.0, label)
        self.assertGreater(float(np.linalg.norm(raw.base_grad)), 0.0, label)
        for index, name in enumerate(raw.row_names):
            with self.subTest(problem=label, row=name):
                self.assertGreater(float(np.linalg.norm(raw.grads[index])), 0.0)
        terms = problem.term_values()
        for name in (
            "squared_flux",
            "length",
            "length_min",
            "cc",
            "cs",
            "poloidal",
            "width",
            "selfint",
            "self_envelope",
            "fold",
        ):
            with self.subTest(problem=label, term=name):
                self.assertGreater(float(terms[name]), 0.0)
        direction = np.random.default_rng(23).normal(size=x0.size)
        direction /= np.linalg.norm(direction)
        steps = (4.0e-5, 2.0e-5, 1.0e-5)
        value_errors = []
        base_errors = []
        row_errors = [[] for _ in raw.row_names]
        for step in steps:
            plus_x = x0 + step * direction
            minus_x = x0 - step * direction
            displacement = plus_x - minus_x
            displacement_norm = float(np.linalg.norm(displacement))
            unit_direction = displacement / displacement_norm
            plus_value, _ = problem.value_and_grad(plus_x)
            minus_value, _ = problem.value_and_grad(minus_x)
            plus = problem.evaluate_alm_raw(plus_x)
            minus = problem.evaluate_alm_raw(minus_x)
            self.assertFalse(plus.rejected)
            self.assertFalse(minus.rejected)
            value_fd = (plus_value - minus_value) / displacement_norm
            value_errors.append(
                abs(value_fd - float(gradient @ unit_direction))
                / max(1.0, abs(value_fd))
            )
            base_fd = (plus.base_value - minus.base_value) / displacement_norm
            base_errors.append(
                abs(base_fd - float(raw.base_grad @ unit_direction))
                / max(1.0, abs(base_fd))
            )
            for index in range(len(raw.row_names)):
                fd = (plus.values[index] - minus.values[index]) / displacement_norm
                analytic = float(raw.grads[index] @ unit_direction)
                row_errors[index].append(
                    abs(fd - analytic) / max(1.0, abs(fd))
                )
        for errors, item in (
            (value_errors, "value"),
            (base_errors, "base"),
            *[(row_errors[index], raw.row_names[index]) for index in range(len(raw.row_names))],
        ):
            with self.subTest(problem=label, item=item):
                self.assertTrue(all(math.isfinite(error) for error in errors))
                self.assertLess(errors[-1], 2.0e-3)
        problem.restore(self.active_snapshot if label == "filament" else self.active_finite_snapshot)

    def test_gradients_with_filament_only_and_finite_build(self):
        self._taylor_problem(self.active_problem, "filament")
        self._taylor_problem(self.active_finite_problem, "finite")

    def test_alm_base_is_the_donor_composition(self):
        problem = self.active_problem
        x0 = problem.x.copy()
        value, _gradient = problem.value_and_grad(x0)
        raw = problem.evaluate_alm_raw(x0)
        terms = problem.term_values()
        base_names = ("squared_flux", "cc", "self_envelope", "fold", "vessel_keepout")
        expected_base = sum(float(terms[name]) for name in base_names)
        self.assertGreater(abs(expected_base), 0.0)
        self.assertLessEqual(
            abs(float(raw.base_value) - expected_base),
            1.0e-12 * abs(expected_base),
        )
        self.assertGreater(abs(value - float(raw.base_value)), 1.0e-3)
        self.assertNotEqual(float(terms["length"]), 0.0)
        self.assertNotEqual(float(terms["cs"]), 0.0)
        expected_cc = 100.0 * float(problem._terms["cc"].objective.J())
        self.assertLessEqual(
            abs(float(terms["cc"]) - expected_cc),
            1.0e-12 * max(1.0, abs(expected_cc)),
        )
        problem.restore(self.active_snapshot)

    def test_alm_base_taylor(self):
        for problem, label, snapshot in (
            (self.active_problem, "filament", self.active_snapshot),
            (self.active_finite_problem, "finite", self.active_finite_snapshot),
        ):
            with self.subTest(problem=label):
                x0 = problem.x.copy()
                raw = problem.evaluate_alm_raw(x0)
                direction = np.random.default_rng(31).normal(size=x0.size)
                direction /= np.linalg.norm(direction)
                errors = []
                for step in (4.0e-5, 2.0e-5, 1.0e-5):
                    plus = problem.evaluate_alm_raw(x0 + step * direction)
                    minus = problem.evaluate_alm_raw(x0 - step * direction)
                    fd = (plus.base_value - minus.base_value) / (2.0 * step)
                    analytic = float(raw.base_grad @ direction)
                    errors.append(abs(fd - analytic) / max(1.0, abs(fd)))
                self.assertTrue(all(math.isfinite(error) for error in errors))
                self.assertLess(errors[-1], 2.0e-3)
                problem.restore(snapshot)

    def test_self_intersect_neighbor_skip_scales_with_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "order_spec.json")
            problem, _settings_value = _problem(
                self.parser,
                spec,
                root / "out",
                "--filament-only",
                "--order",
                "3",
            )
            expected_skip = int(1.5 * 3)
            self.assertEqual(coil_terms.self_intersect_neighbor_skip(problem.banana_curve), expected_skip)
            self.assertEqual(problem._self_intersect_objective.neighbor_skip, expected_skip)
            self.assertEqual(problem._self_intersect_row_skip, expected_skip)
            self.assertEqual(problem.thresholds["self_distance"], 0.5)
            raw = problem.evaluate_alm_raw(problem.x)
            index = raw.row_names.index("self_distance")
            smooth, gradient, hard = smooth_min_curve_self_signed_constraint(
                problem.banana_curve,
                problem.thresholds["self_distance"],
                expected_skip,
                0.00025,
                problem._biot_savart,
            )
            self.assertEqual(float(raw.values[index]), float(smooth))
            self.assertEqual(float(raw.hard_values[index]), float(hard))
            self.assertTrue(np.array_equal(raw.grads[index], gradient))

    def test_distance_terms_are_ordered_and_bitwise_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(
                root, "determinism_spec.json", **ACTIVE_SPEC_OVERRIDES
            )
            first, _ = _problem(
                self.parser,
                spec,
                root / "first",
                "--filament-only",
                "--maxiter",
                "1",
                *ACTIVE_EXTRA_ARGV,
            )
            second, _ = _problem(
                self.parser,
                spec,
                root / "second",
                "--filament-only",
                "--maxiter",
                "1",
                *ACTIVE_EXTRA_ARGV,
            )
            self.assertIsInstance(
                first._terms["cc"].objective, coil_terms.OrderedCurveCurveDistance
            )
            self.assertIsInstance(
                first._terms["cs"].objective, coil_terms.OrderedCurveSurfaceDistance
            )
            for name, term in (
                ("cc", first._terms["cc"].objective),
                ("cs", first._terms["cs"].objective),
            ):
                with self.subTest(term=name):
                    term.recompute_bell()
                    term.compute_candidates()
                    self.assertEqual(term.candidates, sorted(term.candidates))
                    self.assertGreater(len(term.candidates), 0)
            x0 = first.x.copy()
            self.assertTrue(np.array_equal(x0, second.x.copy()))
            first_value, first_grad = first.value_and_grad(x0)
            second_value, second_grad = second.value_and_grad(x0)
            self.assertEqual(first_value, second_value)
            self.assertEqual(first_grad.tobytes(), second_grad.tobytes())
            first_raw = first.evaluate_alm_raw(x0)
            second_raw = second.evaluate_alm_raw(x0)
            self.assertFalse(first_raw.rejected)
            self.assertEqual(first_raw.base_value, second_raw.base_value)
            for attribute in (
                "base_grad",
                "values",
                "grads",
                "hard_values",
                "dual_update_values",
            ):
                self.assertEqual(
                    getattr(first_raw, attribute).tobytes(),
                    getattr(second_raw, attribute).tobytes(),
                    attribute,
                )
            snapshot = first.snapshot()
            perturbed = x0 + 2.0e-2 * np.arange(x0.size)
            first.value_and_grad(perturbed)
            first.restore(snapshot)
            restored_value, restored_grad = first.value_and_grad(x0)
            self.assertEqual(first_value, restored_value)
            self.assertEqual(first_grad.tobytes(), restored_grad.tobytes())
            restored_raw = first.evaluate_alm_raw(x0)
            self.assertEqual(first_raw.values.tobytes(), restored_raw.values.tobytes())
            self.assertEqual(first_raw.grads.tobytes(), restored_raw.grads.tobytes())

    def test_recoverable_trial_and_all_nonfinite_run(self):
        problem = self.base_problem
        x0 = problem.x.copy()
        entry_terms = dict(problem.term_values())
        entry_value = problem._last_value
        trial_x = x0.copy()
        trial_x[0] += 1.0e-3
        with mock.patch.object(
            type(problem._flux_objective), "J", return_value=float("nan")
        ):
            recoverable = problem.evaluate_alm_raw(trial_x)
        self.assertTrue(recoverable.rejected)
        self.assertEqual(
            recoverable.diagnostics["rejected_reason"], "nonfinite_evaluation"
        )
        self.assertTrue(np.array_equal(problem.x, x0))
        self.assertEqual(problem.term_values(), entry_terms)
        self.assertEqual(problem._last_value, entry_value)
        if not alm_adapter.alm_available():
            return
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "alam_failure_spec.json")
            argv = _base_argv(
                spec,
                root / "failure_out",
                "--filament-only",
                "--constraint-method",
                "alm",
                "--maxiter",
                "1",
                "--alm-max-outer-iters",
                "1",
                "--alm-max-subproblem-continuations",
                "0",
            )
            with mock.patch.object(
                stage2_objectives.SquaredFlux,
                "J",
                return_value=float("nan"),
            ):
                code = run_stage2.main(argv)
            self.assertEqual(code, 0)
            payload = json.loads((root / "failure_out" / "results.json").read_text())
            self.assertFalse(payload["OPTIMIZER_SUCCESS"])
            self.assertFalse(payload["ALM_SUCCESS"])
            self.assertIn("rejected", str(payload["ALM_TERMINATION_REASON"]))
            self.assertIn("evaluation_rejected", str(payload["TERMINATION_MESSAGE"]))

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_recoverable_trial_reaches_real_alm_solver(self):
        problem = self.base_problem
        x0 = problem.x.copy()
        original = problem.evaluate_alm_raw

        def evaluate(x):
            if np.array_equal(np.asarray(x, dtype=float), x0):
                return original(x)
            return _rejected_raw(problem)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "alm_recover_spec.json")
            args = self.parser.parse_args(
                _base_argv(
                    spec,
                    root / "out",
                    "--filament-only",
                    "--constraint-method",
                    "alm",
                    "--maxiter",
                    "1",
                    "--alm-max-outer-iters",
                    "1",
                    "--alm-max-subproblem-continuations",
                    "0",
                    "--alm-trust-radius-init",
                    "0.05",
                )
            )
            controls = alm_adapter.alm_controls_from_args(args, stage="stage2")
            alm_problem = alm_adapter.AlmProblem(
                stage="stage2",
                x0=x0.copy(),
                dof_names=problem.dof_names,
                row_names=problem.alm_row_names(),
                evaluate=evaluate,
                snapshot_state=problem.snapshot,
                restore_state=problem.restore,
                activity_tolerances=problem._alm_activity_tolerances(),
            )
            outcome = alm_adapter.run_alm(alm_problem, controls)
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.termination_reason, "every_trial_rejected")
        self.assertGreater(outcome.unusable_evaluations, 0)
        self.assertEqual(outcome.usable_evaluations_away_from_x0, 0)
        problem.restore(self.base_snapshot)

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_row_build_code_error_propagates_and_restores(self):
        problem = self.base_problem
        x0 = problem.x.copy()
        original_row_values = problem._row_values

        def row_values(thresholds, spacing, hardware_hinge):
            if np.array_equal(problem.x, x0):
                return original_row_values(thresholds, spacing, hardware_hinge)
            raise KeyError("row build code error")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "alm_code_error_spec.json")
            args = self.parser.parse_args(
                _base_argv(
                    spec,
                    root / "out",
                    "--filament-only",
                    "--constraint-method",
                    "alm",
                    "--maxiter",
                    "1",
                    "--alm-max-outer-iters",
                    "1",
                    "--alm-max-subproblem-continuations",
                    "0",
                    "--alm-trust-radius-init",
                    "0.05",
                )
            )
            controls = alm_adapter.alm_controls_from_args(args, stage="stage2")
            alm_problem = alm_adapter.AlmProblem(
                stage="stage2",
                x0=x0.copy(),
                dof_names=problem.dof_names,
                row_names=problem.alm_row_names(),
                evaluate=problem.evaluate_alm_raw,
                snapshot_state=problem.snapshot,
                restore_state=problem.restore,
                activity_tolerances=problem._alm_activity_tolerances(),
            )
            with mock.patch.object(
                problem, "_row_values", side_effect=row_values
            ):
                with self.assertRaises(KeyError):
                    alm_adapter.run_alm(alm_problem, controls)
        self.assertTrue(np.array_equal(problem.x, x0))
        problem.restore(self.base_snapshot)


class FixRegressionTests(SharedProblemsTestCase):
    def test_tf_coils_follow_device_spec(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(
                root,
                "tf_spec.json",
                tf_coil_count=6,
                tf_coil_major_radius_m=3.2,
                tf_coil_minor_radius_m=1.8,
            )
            problem, settings = _problem(
                self.parser,
                spec,
                root / "out",
                "--filament-only",
                "--maxiter",
                "1",
            )
            device = constraint_table.load_device_spec(spec)
            expected = create_equally_spaced_curves(
                device.tf_coil_count,
                1,
                stellsym=False,
                R0=device.tf_coil_major_radius_m,
                R1=device.tf_coil_minor_radius_m,
                order=1,
            )
            self.assertEqual(len(problem._tf_coils), device.tf_coil_count)
            self.assertEqual(len(expected), device.tf_coil_count)
            for coil, curve in zip(problem._tf_coils, expected):
                self.assertEqual(
                    float(coil.current.get_value()),
                    float(settings.tf_current_A),
                )
                self.assertTrue(
                    np.array_equal(coil.curve.gamma(), curve.gamma())
                )

    def test_lcfs_mode_geometry_and_coil_surface_row(self):
        problem = self.base_problem
        settings = self.base_settings
        device = settings.device
        self.assertEqual(settings.toroidal_flux_s, 0.5)
        self.assertAlmostEqual(
            problem._plasma_geometry.lcfs_major_radius_m,
            device.target_lcfs_max_major_radius_m,
            places=12,
        )
        self.assertLessEqual(
            problem._plasma_geometry.lcfs_minor_radius_m,
            device.target_lcfs_max_minor_radius_m,
        )
        self.assertNotEqual(
            problem.working_surface.major_radius(),
            problem.lcfs_surface.major_radius(),
        )
        requested_surface = SurfaceRZFourier.from_wout(
            str(WOUT),
            range="full torus",
            nphi=settings.nphi,
            ntheta=settings.ntheta,
            s=settings.toroidal_flux_s,
        )
        unscaled_lcfs = SurfaceRZFourier.from_wout(
            str(WOUT),
            range="full torus",
            nphi=settings.nphi,
            ntheta=settings.ntheta,
            s=1.0,
        )
        scale = (
            device.target_lcfs_max_major_radius_m
            / float(unscaled_lcfs.major_radius())
        )
        expected_working_dofs = (
            np.asarray(requested_surface.get_dofs(), dtype=float) * scale
        )
        self.assertTrue(
            np.array_equal(
                problem.working_surface.get_dofs(),
                expected_working_dofs,
            )
        )
        self.assertLess(
            problem.working_surface.volume(),
            problem.lcfs_surface.volume(),
        )
        cs_term = problem._terms["cs"].objective
        self.assertIs(cs_term.surface, problem.lcfs_surface)
        raw = problem.evaluate_alm_raw(problem.x)
        self.assertFalse(raw.rejected)
        cs_index = raw.row_names.index("coil_surface_spacing")
        self.assertEqual(
            float(raw.hard_values[cs_index]),
            float(problem.thresholds["coil_surface_spacing"])
            - problem._hard_curve_surface_min(),
        )

    def test_file_surface_replaces_only_squared_flux_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "file_surface_spec.json")
            phis = np.linspace(0.0, 0.5, 8, endpoint=False)
            thetas = np.linspace(0.0, 1.0, 8, endpoint=False)
            surface = SurfaceRZFourier(
                nfp=2,
                stellsym=True,
                mpol=1,
                ntor=0,
                quadpoints_phi=phis,
                quadpoints_theta=thetas,
            )
            surface.set_rc(0, 0, 2.7)
            surface.set_rc(1, 0, 0.35)
            surface.set_zs(1, 0, 0.35)
            surface_path = root / "surface.json"
            surface.save(str(surface_path))
            problem, _ = _problem(
                self.parser,
                spec,
                root / "out",
                "--filament-only",
                "--maxiter",
                "1",
                "--stage2-plasma-surface-path",
                str(surface_path),
            )
            self.assertAlmostEqual(
                problem.working_surface.major_radius(), 2.7, places=12
            )
            self.assertAlmostEqual(
                problem.working_surface.minor_radius(), 0.35, places=12
            )
            self.assertIs(
                problem._flux_objective.surface, problem.working_surface
            )
            self.assertEqual(
                problem.lcfs_surface.major_radius(),
                self.base_problem.lcfs_surface.major_radius(),
            )
            self.assertEqual(
                problem.lcfs_surface.minor_radius(),
                self.base_problem.lcfs_surface.minor_radius(),
            )
            self.assertIs(
                problem._terms["cs"].objective.surface,
                problem.lcfs_surface,
            )
            self.assertNotEqual(
                problem.working_surface.volume(),
                self.base_problem.working_surface.volume(),
            )

    def test_preflight_target_candidates_follow_floor_and_step(self):
        candidates = (
            stage2_objectives._default_geometry_preflight_target_lcfs_major_radius_candidates(
                3.0,
                search_min_major_radius_m=2.0,
                search_step_m=0.5,
            )
        )
        self.assertEqual(candidates, (3.0, 2.5, 2.0))

    def test_preflight_target_candidates_floor_above_cap_yields_only_cap(self):
        candidates = (
            stage2_objectives._default_geometry_preflight_target_lcfs_major_radius_candidates(
                2.8,
                search_min_major_radius_m=3.0,
                search_step_m=0.5,
            )
        )
        self.assertEqual(candidates, (2.8,))

    def test_preflight_search_floor_comes_from_device_spec(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(
                root,
                "preflight_floor_spec.json",
                target_lcfs_search_min_major_radius_m=2.8,
                target_lcfs_search_step_m=0.2,
                coil_plasma_min_dist_m=0.2,
                winding_minor_radius_m=0.65,
            )
            with self.assertRaises(ValueError) as caught:
                _problem(
                    self.parser,
                    spec,
                    root / "out",
                    "--filament-only",
                    "--maxiter",
                    "1",
                )
            self.assertIn("LCFS", str(caught.exception))

    def test_lcfs_minor_radius_over_cap_raises_value_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(
                root,
                "over_cap_spec.json",
                coil_plasma_min_dist_m=0.75,
                winding_minor_radius_m=0.8,
            )
            settings = _settings(
                self.parser,
                spec,
                root / "out",
                "--filament-only",
                "--maxiter",
                "1",
            )
            with self.assertRaises(ValueError) as caught:
                stage2_objectives.Stage2Problem(settings)
            self.assertIn("LCFS", str(caught.exception))
            lcfs_major = 2.8
            lcfs_minor = 0.46661621471636455
            candidate = stage2_objectives._PlasmaGeometryPreflightCandidate(
                s_working=0.5,
                target_lcfs_major_radius_m=lcfs_major,
                scale_factor=1.0,
                lcfs_major_radius_m=lcfs_major,
                lcfs_minor_radius_m=lcfs_minor,
                plasma_vessel_min_dist_m=0.1,
                violations=(),
            )
            preflight = stage2_objectives._PlasmaGeometryPreflightResult(
                selected=candidate, candidates=(candidate,)
            )
            with mock.patch.object(
                stage2_objectives,
                "_select_plasma_geometry_preflight_candidate",
                return_value=preflight,
            ):
                with self.assertRaises(ValueError) as caught:
                    stage2_objectives.Stage2Problem(settings)
            self.assertIn("Scaled LCFS minor radius", str(caught.exception))

    def test_toroidal_flux_label_help_and_range(self):
        action = next(
            action
            for action in self.parser._actions
            if "--toroidal-flux" in action.option_strings
        )
        self.assertEqual(action.metavar, "S")
        self.assertIn("label s", action.help)
        self.assertNotIn("Wb", action.help)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "flux_spec.json")
            for bad in ("-0.1", "1.0000001", "nan", "inf"):
                with self.subTest(value=bad):
                    with self.assertRaises(ValueError) as caught:
                        _settings(
                            self.parser,
                            spec,
                            root / "out",
                            "--filament-only",
                            "--toroidal-flux",
                            bad,
                        )
                    self.assertIn("--toroidal-flux", str(caught.exception))
            for good in ("0", "1"):
                with self.subTest(value=good):
                    settings_value = _settings(
                        self.parser,
                        spec,
                        root / "out",
                        "--filament-only",
                        "--toroidal-flux",
                        good,
                    )
                    self.assertEqual(
                        settings_value.toroidal_flux_s, float(good)
                    )

    def test_adaptive_smoothing_processes_each_history_entry_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            problem = self.active_problem
            controls = self.active_settings.alm_controls
            initial_distance = float(controls.smoothing["distance"])
            initial_curvature = float(controls.smoothing["curvature"])
            floor = stage2_objectives._ALM_SMOOTHING_FLOOR_FRACTION
            smoothing_state = stage2_objectives._AlmSmoothingState(
                distance_smoothing=initial_distance,
                curvature_smoothing=initial_curvature,
                distance_smoothing_min=initial_distance * floor,
                curvature_smoothing_min=initial_curvature * floor,
            )
            callback = run_stage2._make_outer_boundary_callback(
                root, problem, controls, smoothing_state
            )
            names = list(problem.alm_row_names())
            gaps = [0.0 for _ in names]
            mismatches = [False for _ in names]
            gaps[names.index("coil_coil_spacing")] = 1.0
            gaps[names.index("max_curvature")] = 1.0
            entry = {
                "outer_iteration": 1,
                "constraint_names": names,
                "surrogate_minus_hard_normalized_gap": gaps,
                "surrogate_hard_sign_mismatch_by_constraint": mismatches,
                "effective_feasibility_tolerance": 1.0e-6,
            }
            checkpoint = alm_adapter.AlmCheckpoint(
                payload={"history": [entry]}
            )
            try:
                callback(checkpoint)
                callback(checkpoint)
                expected_factor = 1.0 / (1.0 + 0.25 * 1.0)
                self.assertEqual(
                    problem._alm_smoothing_widths(),
                    (
                        initial_distance * expected_factor,
                        initial_curvature * expected_factor,
                    ),
                )
                self.assertEqual(len(smoothing_state.events), 1)
                self.assertEqual(
                    smoothing_state.processed_outer_iterations, {1}
                )
            finally:
                problem._set_alm_smoothing(
                    initial_distance, initial_curvature
                )

    @unittest.skipUnless(
        alm_adapter.alm_core_available(),
        "requires optional simsopt-alm package",
    )
    def test_live_activity_tolerances_follow_shrunk_widths(self):
        problem = self.active_problem
        x0 = problem.x.copy()
        initial_raw = problem.evaluate_alm_raw(x0)
        self.assertIsNotNone(initial_raw.activity_tolerances)
        initial_tolerances = dict(initial_raw.activity_tolerances)
        original_distance, original_curvature = problem._alm_smoothing_widths()
        try:
            new_distance = original_distance * 0.5
            new_curvature = original_curvature * 0.5
            problem._set_alm_smoothing(new_distance, new_curvature)
            raw = problem.evaluate_alm_raw(x0)
            expected = problem._alm_activity_tolerances()
            self.assertEqual(dict(raw.activity_tolerances), expected)
            self.assertNotEqual(
                expected["coil_coil_spacing"],
                initial_tolerances["coil_coil_spacing"],
            )
            self.assertNotEqual(
                expected["max_curvature"],
                initial_tolerances["max_curvature"],
            )
            original_resolve = constraint_table.resolve_rows
            captured = {}

            def resolve_rows(*args, **kwargs):
                captured["activity_tolerances"] = kwargs.get(
                    "activity_tolerances"
                )
                return original_resolve(*args, **kwargs)

            with mock.patch.object(
                constraint_table,
                "resolve_rows",
                side_effect=resolve_rows,
            ):
                alm_adapter.augmented_terms(
                    raw,
                    "stage2",
                    np.zeros(len(raw.row_names)),
                    2.0,
                )
            self.assertEqual(
                dict(captured["activity_tolerances"]), expected
            )
        finally:
            problem._set_alm_smoothing(
                original_distance, original_curvature
            )

    def test_winding_surface_corridor_bounds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "corridor_spec.json")
            device = constraint_table.load_device_spec(spec)
            problem, _ = _problem(
                self.parser,
                spec,
                root / "out",
                "--filament-only",
                "--maxiter",
                "1",
                "--winding-surface-free-r0",
                "--winding-surface-free-minor",
                "--winding-surface-free-mpol",
                "2",
            )
            bounds = problem._alm_base_bounds()
            index = {
                name.rsplit(":", 1)[-1]: position
                for position, name in enumerate(problem.dof_names)
            }
            self.assertEqual(
                bounds[index["rc(0,0)"]],
                (
                    device.winding_surface_major_radius_min_m,
                    device.winding_surface_major_radius_max_m,
                ),
            )
            minor_bounds = (
                device.winding_minor_radius_min_m,
                device.winding_minor_radius_max_m,
            )
            self.assertEqual(bounds[index["rc(1,0)"]], minor_bounds)
            self.assertEqual(bounds[index["zs(1,0)"]], minor_bounds)
            shape_names = [
                name.rsplit(":", 1)[-1]
                for name in problem.dof_names
                if name.rsplit(":", 1)[-1]
                not in ("rc(0,0)", "rc(1,0)", "zs(1,0)")
            ]
            self.assertTrue(shape_names)
            for name in shape_names:
                self.assertEqual(bounds[index[name]], (None, None), name)

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_fresh_out_of_corridor_winding_radii_rejected_before_alm(self):
        """Fresh out-of-corridor winding radii raise before ALM runs instead of silently clipping."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(
                root,
                "out_of_corridor_spec.json",
                winding_surface_major_radius_m=3.2,
                winding_surface_major_radius_min_m=2.6,
                winding_surface_major_radius_max_m=3.0,
                winding_minor_radius_m=1.4,
                winding_minor_radius_min_m=0.5,
                winding_minor_radius_max_m=1.2,
                coil_plasma_min_dist_m=0.1,
            )
            alm_calls = [0]

            def fail_if_called(*args, **kwargs):
                alm_calls[0] += 1
                raise AssertionError("run_alm must not be called for out-of-corridor fresh radii")

            out_dir = root / "out"
            argv = _base_argv(
                spec,
                out_dir,
                "--filament-only",
                "--constraint-method",
                "alm",
                "--maxiter",
                "1",
                "--winding-surface-free-r0",
                "--winding-surface-free-minor",
            )
            with mock.patch.object(
                alm_adapter, "run_alm", side_effect=fail_if_called
            ):
                with self.assertRaisesRegex(ValueError, "outside DeviceSpec bounds"):
                    run_stage2.main(argv)
            self.assertEqual(alm_calls[0], 0)
            self.assertFalse((out_dir / "results.json").exists())
            self.assertFalse((out_dir / "biot_savart_opt.json").exists())

    def test_finite_build_inner_radius_margin_uses_device_spec(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(
                root,
                "margin_spec.json",
                channel_inner_radius_margin_m=0.07,
            )
            problem, settings = _problem(
                self.parser,
                spec,
                root / "out",
                "--maxiter",
                "1",
            )
            evaluation = problem._final_evaluation()
            metrics = problem._final_metrics(evaluation)
            fields = run_stage2._finite_build_result_fields(
                settings, problem, metrics
            )
            self.assertEqual(
                fields["FINITEBUILD_SINGLE_FILAMENT_MIN_BEND_RADIUS_M"],
                settings.device.channel_inner_radius_margin_m,
            )
            self.assertEqual(
                fields["FINITEBUILD_SINGLE_FILAMENT_MIN_BEND_RADIUS_M"],
                0.07,
            )

    def test_frame_aware_curvature_cap_includes_channel_inner_radius_margin(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(
                root,
                "frame_cap_spec.json",
                channel_width_binormal_m=0.4,
                channel_depth_normal_m=0.2,
                channel_inner_radius_margin_m=0.05,
            )
            device = constraint_table.load_device_spec(spec)
            settings = _settings(
                self.parser,
                spec,
                root / "out",
                "--maxiter",
                "1",
            )
            self.assertEqual(
                run_stage2._finite_build_frame_aware_limit(device),
                4.0,
            )
            self.assertEqual(settings.frame_aware_curvature_limit_inv_m, 4.0)
            self.assertTrue(settings.frame_aware_curvature_limit_applied)
            self.assertEqual(settings.curvature_threshold, 4.0)

    def test_loaded_pack_settings_raises_on_unreadable_metadata_and_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "pack_spec.json")
            problem, _ = _problem(
                self.parser,
                spec,
                root / "pack_out",
                "--maxiter",
                "1",
            )
            seed_dir = root / "seed"
            seed_dir.mkdir()
            (seed_dir / "results.json").write_text(
                "{not valid json", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                stage2_objectives._loaded_pack_settings(
                    problem._banana_coils,
                    problem.banana_curve,
                    seed_dir / "biot_savart_opt.json",
                )
            narrow_spec = _write_spec(
                root,
                "narrow_pack_spec.json",
                finite_build_numfilaments_n=1,
                finite_build_numfilaments_b=2,
            )
            narrow_problem, _ = _problem(
                self.parser,
                narrow_spec,
                root / "narrow_out",
                "--maxiter",
                "1",
            )
            empty_dir = root / "empty_seed"
            empty_dir.mkdir()
            with self.assertRaises(ValueError) as caught:
                stage2_objectives._loaded_pack_settings(
                    narrow_problem._banana_coils,
                    narrow_problem.banana_curve,
                    empty_dir / "biot_savart_opt.json",
                )
            self.assertIn("filament offsets", str(caught.exception))


class DriverAndResultsTests(SharedProblemsTestCase):
    def test_penalty_and_alm_spies_and_maxiter_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "spy_spec.json")
            captured = {}

            def fake_minimize(fun, x0, **kwargs):
                captured["fun"] = fun
                captured["x0"] = np.array(x0, copy=True)
                captured["kwargs"] = kwargs
                return SimpleNamespace(
                    x=np.array(x0, copy=True), nit=1, success=True, message="spy_min"
                )

            out = root / "penalty_out"
            with self._reuse_base_problem(), mock.patch.object(
                run_stage2, "minimize", side_effect=fake_minimize
            ):
                code = run_stage2.main(
                    _base_argv(spec, out, "--filament-only", "--maxiter", "2")
                )
            self.assertEqual(code, 0)
            fun = captured["fun"]
            self.assertTrue(hasattr(fun, "__self__"))
            owner = fun.__self__
            self.assertIsInstance(owner, stage2_objectives.Stage2Problem)
            self.assertTrue(callable(owner.term_values))
            bounds = captured["kwargs"].get("bounds")
            self.assertIsNotNone(bounds)
            self.assertEqual(len(bounds), len(owner.dof_names))
            self.assertEqual(captured["kwargs"]["jac"], True)
            self.assertEqual(captured["kwargs"]["method"], "L-BFGS-B")
            self.assertEqual(captured["kwargs"]["options"]["maxiter"], 2)
            payload = json.loads((out / "results.json").read_text())
            self.assertTrue(payload["OPTIMIZER_SUCCESS"])
            self.assertEqual(payload["iterations"], 1)
            self.assertEqual(payload["TERMINATION_MESSAGE"], "spy_min")

            if alm_adapter.alm_available():
                alm_captured = {}

                def fake_alm(problem, controls, *, callbacks=alm_adapter.AlmCallbacks(), resume=None):
                    alm_captured["problem"] = problem
                    alm_captured["controls"] = controls
                    alm_captured["callbacks"] = callbacks
                    return SimpleNamespace(
                        x=np.array(problem.x0, copy=True),
                        nit=3,
                        success=True,
                        termination_reason="spy_alm",
                        results_fields=lambda: {
                            "ALM_SCHEMA_VERSION": alm_adapter.ALM_SCHEMA_VERSION,
                            "ALM_SCALE_RULES_DIGEST": constraint_table.scale_rules_digest("stage2"),
                            "ALM_SUCCESS": True,
                            "ALM_CONVERGED_TO_TOLERANCES": False,
                            "ALM_TERMINATION_REASON": "spy_alm",
                            "ALM_OUTER_ITERATIONS": 1,
                            "ALM_NIT": 3,
                            "ALM_CONSTRAINT_NAMES": list(problem.row_names),
                            "ALM_RAW_CONSTRAINT_VALUES": [],
                            "ALM_NORMALIZED_CONSTRAINT_VALUES": [],
                            "ALM_CONSTRAINT_SCALES": [1.0] * len(problem.row_names),
                            "ALM_CONSTRAINT_SCALE_SOURCES": ["spy"] * len(problem.row_names),
                            "ALM_MULTIPLIERS": [0.0] * len(problem.row_names),
                            "ALM_PENALTY": 0.1,
                            "ALM_RESTORED_BEST_FEASIBLE": False,
                            "ALM_BEST_FEASIBLE_X": None,
                            "ALM_HISTORY_LENGTH": 0,
                        },
                    )

                alm_out = root / "alm_out"
                with self._reuse_base_problem(), mock.patch.object(
                    alm_adapter, "run_alm", side_effect=fake_alm
                ):
                    code = run_stage2.main(
                        _base_argv(
                            spec,
                            alm_out,
                            "--filament-only",
                            "--maxiter",
                            "2",
                            "--constraint-method",
                            "alm",
                        )
                    )
                self.assertEqual(code, 0)
                alm_problem = alm_captured["problem"]
                self.assertIsInstance(alm_problem, alm_adapter.AlmProblem)
                self.assertEqual(alm_problem.stage, "stage2")
                self.assertEqual(alm_problem.row_names, self.base_problem.alm_row_names())
                self.assertTrue(callable(alm_problem.evaluate))
                self.assertTrue(callable(alm_problem.snapshot_state))
                self.assertTrue(callable(alm_problem.restore_state))
                self.assertIsNotNone(alm_captured["callbacks"].on_outer_boundary)
                self.assertIsNotNone(alm_problem.activity_tolerances)
                alm_payload = json.loads((alm_out / "results.json").read_text())
                self.assertTrue(alm_payload["ALM_SUCCESS"])
                self.assertEqual(alm_payload["ALM_NIT"], 3)

            zero_methods = ("penalty", "alm") if alm_adapter.alm_available() else ("penalty",)
            for method in zero_methods:
                with self.subTest(method=method):
                    with self._reuse_base_problem(), mock.patch.object(
                        run_stage2, "minimize", side_effect=AssertionError("minimize called")
                    ), mock.patch.object(
                        alm_adapter, "run_alm", side_effect=AssertionError("run_alm called")
                    ):
                        out0 = root / f"zero_{method}"
                        code = run_stage2.main(
                            _base_argv(
                                spec,
                                out0,
                                "--filament-only",
                                "--constraint-method",
                                method,
                                "--maxiter",
                                "0",
                            )
                        )
                    self.assertEqual(code, 0)
                    zero_payload = json.loads((out0 / "results.json").read_text())
                    self.assertFalse(zero_payload["OPTIMIZER_SUCCESS"])
                    self.assertIn("maxiter_budget_exhausted", zero_payload["TERMINATION_MESSAGE"])
                    self.assertEqual(zero_payload["iterations"], 0)

    @unittest.skipUnless(
        alm_adapter.alm_available(),
        "requires optional simsopt-alm with simsopt_alm.measurement",
    )
    def test_alm_every_later_trial_rejected_reports_explicit_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "every_trial_rejected_spec.json")
            original = stage2_objectives.Stage2Problem.evaluate_alm_raw
            state = {"x0": None, "usable": 0}

            def evaluate(problem, x):
                trial_x = np.asarray(x, dtype=float)
                if state["x0"] is None:
                    state["x0"] = trial_x.copy()
                if np.array_equal(trial_x, state["x0"]):
                    state["usable"] += 1
                    return original(problem, x)
                return _rejected_raw(problem)

            argv = _base_argv(
                spec,
                root / "out",
                "--filament-only",
                "--constraint-method",
                "alm",
                "--maxiter",
                "2",
                "--alm-max-outer-iters",
                "2",
            )
            with mock.patch.object(
                stage2_objectives.Stage2Problem,
                "evaluate_alm_raw",
                evaluate,
            ):
                code = run_stage2.main(argv)
            self.assertEqual(code, 0)
            self.assertGreaterEqual(state["usable"], 1)
            payload = json.loads((root / "out" / "results.json").read_text())
            self.assertFalse(payload["OPTIMIZER_SUCCESS"])
            self.assertFalse(payload["ALM_SUCCESS"])
            self.assertEqual(
                payload["ALM_TERMINATION_REASON"], "every_trial_rejected"
            )
            self.assertEqual(
                payload["TERMINATION_MESSAGE"], "every_trial_rejected"
            )
            self.assertIn("ALM_SOLVER_TERMINATION_REASON", payload)
            self.assertNotEqual(
                payload["ALM_SOLVER_TERMINATION_REASON"],
                "every_trial_rejected",
            )
            self.assertGreater(payload["ALM_UNUSABLE_EVALUATIONS"], 0)
            self.assertEqual(
                payload["ALM_USABLE_EVALUATIONS_AWAY_FROM_X0"], 0
            )

    def test_final_evaluation_and_metrics_errors_propagate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "final_error_spec.json")
            for method, label in (
                ("_final_evaluation", "evaluation"),
                ("_final_metrics", "metrics"),
            ):
                with self.subTest(stage=label):
                    out = root / f"out_{label}"
                    with mock.patch.object(
                        stage2_objectives.Stage2Problem,
                        method,
                        side_effect=RuntimeError(f"{label} bug"),
                    ):
                        with self.assertRaises(RuntimeError):
                            run_stage2.main(
                                _base_argv(
                                    spec,
                                    out,
                                    "--filament-only",
                                    "--init-only",
                                )
                            )

    def test_results_keys_alm_partial_state_and_no_absolute_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "results_spec.json")
            penalty_out = root / "penalty"
            code = run_stage2.main(
                _base_argv(spec, penalty_out, "--filament-only", "--maxiter", "1")
            )
            self.assertEqual(code, 0)
            penalty = json.loads((penalty_out / "results.json").read_text())
            self.assertFalse(penalty["RESUME_PACKET_WRITTEN"])
            self.assertEqual(penalty["RESUME_PACKET_FAILURE"], "no_plasma_surface_path")
            for key in (
                "HARDWARE_KEEPOUT_BACKEND",
                "HARDWARE_KEEPOUT_EXPORT_SHA256",
                "HARDWARE_KEEPOUT_GLB_SHA256",
                "HARDWARE_KEEPOUT_GLB_VERIFIED",
                "HARDWARE_SDF_CLEARANCE_POLICY",
                "HARDWARE_SDF_EVIDENCE_STATUS",
                "HARDWARE_KEEPOUT_REQUIRED_CLEARANCE_M",
                "HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M",
                "HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_BY_GROUP_M",
            ):
                self.assertIn(key, penalty)
            self.assertNotIn("ALM_SCALE_RULES_DIGEST", penalty)
            self.assertEqual(penalty["STAGE2_PLASMA_SCALING_MODE"], "lcfs")
            self.assertEqual(penalty["TOROIDAL_FLUX"], 0.5)
            self.assertTrue((penalty_out / "biot_savart_opt.json").is_file())
            _assert_no_absolute_path(self, penalty)

            if not alm_adapter.alm_available():
                return
            alm_out = root / "alm"
            code = run_stage2.main(
                _base_argv(
                    spec,
                    alm_out,
                    "--filament-only",
                    "--constraint-method",
                    "alm",
                    "--maxiter",
                    "1",
                    "--alm-max-outer-iters",
                    "1",
                    "--alm-max-subproblem-continuations",
                    "0",
                )
            )
            self.assertEqual(code, 0)
            alm = json.loads((alm_out / "results.json").read_text())
            self.assertEqual(
                alm["ALM_SCALE_RULES_DIGEST"],
                constraint_table.scale_rules_digest("stage2"),
            )
            self.assertEqual(alm["ALM_SCHEMA_VERSION"], alm_adapter.ALM_SCHEMA_VERSION)
            self.assertEqual(alm["ALM_CONSTRAINT_NAMES"], list(self.base_problem.alm_row_names()))
            for key in (
                "ALM_SUCCESS",
                "ALM_CONVERGED_TO_TOLERANCES",
                "ALM_TERMINATION_REASON",
                "ALM_OUTER_ITERATIONS",
                "ALM_NIT",
                "ALM_CONSTRAINT_SCALES",
                "ALM_CONSTRAINT_SCALE_SOURCES",
                "ALM_MULTIPLIERS",
                "ALM_PENALTY",
                "ALM_HISTORY_LENGTH",
            ):
                self.assertIn(key, alm)
            _assert_no_absolute_path(self, alm)
            state_path = alm_out / "alm_state.partial.json"
            self.assertTrue(state_path.is_file())
            state = json.loads(state_path.read_text())
            for key in (
                "schema_version",
                "alm_schema_version",
                "stage",
                "constraint_names",
                "constraint_scales",
                "scale_rules_digest",
                "multipliers",
                "penalty",
                "x",
                "history",
            ):
                self.assertIn(key, state)
            self.assertEqual(state["stage"], "stage2")
            self.assertEqual(state["scale_rules_digest"], constraint_table.scale_rules_digest("stage2"))
            self.assertNotIn(".", [path.name for path in alm_out.iterdir() if path.name.startswith(".")])

    def test_one_spacing_function_and_results_match_raw_hard_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "spacing_spec.json")
            captured = {}

            def fake_minimize(fun, x0, **kwargs):
                captured["problem"] = fun.__self__
                return SimpleNamespace(
                    x=np.array(x0, copy=True), nit=0, success=True, message="fixed"
                )

            out = root / "out"
            with mock.patch.object(run_stage2, "minimize", side_effect=fake_minimize):
                code = run_stage2.main(
                    _base_argv(spec, out, "--filament-only", "--maxiter", "1")
                )
            self.assertEqual(code, 0)
            problem = captured["problem"]
            results = json.loads((out / "results.json").read_text())
            raw = problem.evaluate_alm_raw(problem.x)
            rows = raw.row_names
            cc_index = rows.index("coil_coil_spacing")
            cs_index = rows.index("coil_surface_spacing")
            self.assertEqual(
                float(raw.hard_values[cc_index]),
                float(problem.thresholds["coil_coil_spacing"])
                - float(results["CURVE_CURVE_MIN_DIST"]),
            )
            self.assertEqual(
                float(raw.hard_values[cs_index]),
                float(problem.thresholds["coil_surface_spacing"])
                - float(results["CURVE_SURFACE_MIN_DIST"]),
            )
            self.assertEqual(
                float(results["COIL_COIL_SPACING_HARD_SIGNED_M"]),
                float(raw.hard_values[cc_index]),
            )
            self.assertEqual(
                float(results["COIL_SURFACE_SPACING_HARD_SIGNED_M"]),
                float(raw.hard_values[cs_index]),
            )
            curves = list(problem.objective_curves)
            dense_cc = min(
                float(
                    np.min(
                        np.linalg.norm(
                            np.asarray(curves[i].gamma(), dtype=float)[:, None, :]
                            - np.asarray(curves[j].gamma(), dtype=float)[None, :, :],
                            axis=2,
                        )
                    )
                )
                for i in range(len(curves))
                for j in range(i)
            )
            self.assertEqual(float(results["CURVE_CURVE_MIN_DIST"]), dense_cc)
            surface_points = np.asarray(
                problem.lcfs_surface.gamma(), dtype=float
            ).reshape((-1, 3))
            dense_cs = min(
                float(
                    np.min(
                        np.linalg.norm(
                            np.asarray(curve.gamma(), dtype=float)[:, None, :]
                            - surface_points[None, :, :],
                            axis=2,
                        )
                    )
                )
                for curve in curves
            )
            self.assertEqual(float(results["CURVE_SURFACE_MIN_DIST"]), dense_cs)

    def test_deterministic_results_and_atomic_write(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "det_spec.json")
            outputs = []
            for name in ("first", "second"):
                out = root / name
                code = run_stage2.main(
                    _base_argv(spec, out, "--filament-only", "--maxiter", "1")
                )
                self.assertEqual(code, 0)
                outputs.append((out / "results.json").read_bytes())
            self.assertEqual(outputs[0], outputs[1])
            self.assertIsNone(run_stage2._json_ready(float("nan")))
            self.assertEqual(
                run_stage2._json_ready([np.float64("inf")]), [None]
            )
            out = root / "atomic"
            out.mkdir()
            target = out / "results.json"
            with mock.patch.object(
                run_stage2.os, "replace", side_effect=OSError("replace failed")
            ):
                with self.assertRaises(OSError):
                    run_stage2._write_json_atomic(target, {"a": 1})
            self.assertFalse(target.exists())
            self.assertEqual([p.name for p in out.iterdir()], [])
            run_stage2._write_json_atomic(target, {"a": 1})
            self.assertEqual(json.loads(target.read_text()), {"a": 1})

    def test_surface_tangent_pack_requires_fixed_major_radius(self):
        """Fresh and reloaded packs must use a frame consistent with the optimized coil."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root)
            parser = run_stage2.build_parser()
            fixed, _ = _problem(parser, spec, root / "fixed", "--winding-surface-free-minor")
            seed = root / "field.json"
            fixed.biot_savart.save(str(seed))
            reload_args = ("--stage2-bs-path", str(seed), "--winding-surface-free-minor")
            matching, _ = _problem(parser, spec, root / "matching", *reload_args)
            self.assertTrue(matching.winding_surface.is_fixed("rc(0,0)"))
            for source in ((), ("--stage2-bs-path", str(seed), "--filament-only")):
                with self.subTest(source=source):
                    with self.assertRaisesRegex(ValueError, "surface_tangent.*--winding-surface-free-r0"):
                        _problem(parser, spec, root / "free", "--winding-surface-free-r0", *source)

            # Older runs could move the surface without moving the frame axis.
            surface = fixed.winding_surface
            surface.unfix("rc(0,0)")
            surface.set_rc(0, 0, surface.get_rc(0, 0) + 0.01)
            fixed.biot_savart.save(str(seed))
            with self.assertRaisesRegex(ValueError, "surface_tangent.*does not match"):
                _problem(parser, spec, root / "stale", *reload_args)

            for frame in ("centroid", "frenet"):
                with self.subTest(frame=frame):
                    problem, _ = _problem(
                        parser, spec, root / frame, "--finitebuild-frame", frame, "--winding-surface-free-r0"
                    )
                    self.assertFalse(problem.winding_surface.is_fixed("rc(0,0)"))

    def test_finite_build_frames_and_self_envelope_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "modes_spec.json")
            for frame in ("centroid", "frenet", "surface_tangent"):
                with self.subTest(frame=frame):
                    problem, settings = _problem(
                        self.parser,
                        spec,
                        root / f"frame_{frame}",
                        "--maxiter",
                        "1",
                        "--finitebuild-frame",
                        frame,
                    )
                    self.assertIsNotNone(problem.finite_build_settings)
                    self.assertEqual(problem.finite_build_settings.frame, frame)
                    self.assertEqual(
                        len(problem.coils),
                        len(problem._tf_coils)
                        + settings.finitebuild_numfilaments_n
                        * settings.finitebuild_numfilaments_b
                        * 4,
                    )
            for mode in ("hinge", "groc", "off"):
                with self.subTest(mode=mode):
                    mode_problem, _settings_value = _problem(
                        self.parser,
                        spec,
                        root / f"mode_{mode}",
                        "--filament-only",
                        "--self-envelope-mode",
                        mode,
                    )
                    self.assertEqual(mode_problem._settings.self_envelope_mode, mode)
                    if mode == "groc":
                        self.assertIsInstance(
                            mode_problem._self_envelope_objective,
                            coil_terms.CurveGlobalRadiusOfCurvature,
                        )
                        evaluation = mode_problem._final_evaluation()
                        self.assertTrue(mode_problem._evaluation_is_finite(evaluation))
                        metrics = mode_problem._final_metrics(evaluation)
                        self.assertIsNotNone(metrics["self_envelope_groc_radius"])
                        self.assertEqual(
                            metrics["self_envelope_min_dist"],
                            2.0 * metrics["self_envelope_groc_radius"],
                        )
                    elif mode == "off":
                        self.assertEqual(
                            mode_problem._terms["self_envelope"].weight, 0.0
                        )
                        self.assertIsInstance(
                            mode_problem._self_envelope_objective,
                            coil_terms.CurveSelfDistance,
                        )
                    else:
                        self.assertEqual(
                            mode_problem._terms["self_envelope"].weight, 1.0
                        )
                        self.assertIsInstance(
                            mode_problem._self_envelope_objective,
                            coil_terms.CurveSelfDistance,
                        )


class PacketTests(SharedProblemsTestCase):
    def _packet_argv(self, spec, out, surface_path):
        return _base_argv(
            spec,
            out,
            "--init-only",
            "--stage2-plasma-surface-path",
            str(surface_path),
        )

    def test_packet_success_centreline_layout_and_mu0_G(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "packet_spec.json")
            surface_path, _sidecar, boozer = _write_plasma_surface(root)
            device = constraint_table.load_device_spec(spec)
            for extra, label in (
                (["--filament-only"], "filament"),
                ([], "finite"),
            ):
                with self.subTest(rep=label):
                    out = root / label
                    build_problem, _ = _problem(
                        self.parser,
                        spec,
                        root / f"{label}_build",
                        "--filament-only",
                        "--init-only",
                    )
                    expected_G = float(simsoptpp.MU0) * sum(
                        float(coil.current.get_value())
                        for coil in build_problem._tf_coils
                    )
                    self.assertEqual(
                        handoff._signed_G_from_tf_currents(build_problem._tf_coils),
                        expected_G,
                    )
                    solved = handoff.PacketSurface(
                        boozer_surface=boozer,
                        iota=0.1,
                        G=expected_G,
                        success=True,
                        reason=None,
                    )
                    argv = self._packet_argv(spec, out, surface_path)
                    if "--filament-only" in extra:
                        argv = argv + ["--filament-only"]
                    with mock.patch.object(
                        handoff, "solve_packet_surface", return_value=solved
                    ):
                        code = run_stage2.main(argv)
                    self.assertEqual(code, 0)
                    results = json.loads((out / "results.json").read_text())
                    self.assertTrue(results["RESUME_PACKET_WRITTEN"])
                    self.assertIsNone(results["RESUME_PACKET_FAILURE"])
                    packet_dir = out / "resume_packet"
                    packet = handoff.load_resume_packet(
                        packet_dir / "biot_savart_opt.json",
                        packet_dir / "stage2_boozer_surface.json",
                        allow_off_spec=True,
                        device=device,
                    )
                    self.assertEqual(packet.G, expected_G)
                    self.assertEqual(packet.iota, 0.1)
                    self.assertEqual(packet.schema_version, 1)
                    self.assertEqual(packet.tf_current_A, -1000.0)
                    self.assertEqual(packet.banana_init_current_A, 1000.0)
                    self.assertEqual(packet.order, 2)
                    self.assertEqual(packet.banana_surf_radius_m, 0.8)
                    self.assertEqual(packet.major_radius_m, 3.0)
                    self.assertEqual(packet.toroidal_flux_s, 0.5)
                    self.assertEqual(packet.cc_threshold_m, 0.5)
                    self.assertEqual(
                        packet.curvature_threshold_inv_m,
                        5.0 if label == "filament" else 4.0,
                    )
                    nfp = 2
                    stellsym = True
                    banana_centrelines = nfp * (1 + int(stellsym))
                    expected_tf = device.tf_coil_count
                    self.assertEqual(
                        packet.coil_groups.tf, (0, expected_tf)
                    )
                    self.assertEqual(
                        packet.coil_groups.banana,
                        (expected_tf, banana_centrelines),
                    )
                    loaded_bs = simsopt_load(str(packet_dir / "biot_savart_opt.json"))
                    self.assertEqual(
                        len(loaded_bs.coils),
                        packet.coil_groups.total,
                    )
                    banana_currents = [
                        abs(float(coil.current.get_value()))
                        for coil in loaded_bs.coils[
                            expected_tf : expected_tf + banana_centrelines
                        ]
                    ]
                    self.assertEqual(len(banana_currents), banana_centrelines)
                    for current_value in banana_currents:
                        self.assertEqual(current_value, 1000.0)
                    _assert_no_absolute_path(self, results)

    def test_packet_failure_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "packet_failure_spec.json")
            device = constraint_table.load_device_spec(spec)
            surface_path, sidecar, boozer = _write_plasma_surface(root)
            out = root / "none"
            with self._reuse_base_problem():
                code = run_stage2.main(
                    _base_argv(spec, out, "--init-only", "--filament-only")
                )
            self.assertEqual(code, 0)
            results = json.loads((out / "results.json").read_text())
            self.assertFalse(results["RESUME_PACKET_WRITTEN"])
            self.assertEqual(results["RESUME_PACKET_FAILURE"], "no_plasma_surface_path")
            self.assertFalse((out / "resume_packet").exists())

            missing_dir = root / "missing"
            missing_dir.mkdir()
            no_sidecar_path, _ignored, _boozer = _write_plasma_surface(
                missing_dir, nfp=2, sidecar=False
            )
            out2 = root / "missing"
            with self._reuse_base_problem():
                code = run_stage2.main(
                    self._packet_argv(spec, out2, no_sidecar_path)
                )
            self.assertEqual(code, 0)
            results2 = json.loads((out2 / "results.json").read_text())
            self.assertFalse(results2["RESUME_PACKET_WRITTEN"])
            self.assertEqual(results2["RESUME_PACKET_FAILURE"], "missing_state_sidecar")
            self.assertFalse((out2 / "resume_packet").exists())

            forced = handoff.PacketSurface(None, None, None, False, "forced_solve_failure")
            out3 = root / "forced"
            with self._reuse_base_problem(), mock.patch.object(
                handoff, "solve_packet_surface", return_value=forced
            ):
                code = run_stage2.main(self._packet_argv(spec, out3, surface_path))
            self.assertEqual(code, 0)
            results3 = json.loads((out3 / "results.json").read_text())
            self.assertFalse(results3["RESUME_PACKET_WRITTEN"])
            self.assertEqual(results3["RESUME_PACKET_FAILURE"], "forced_solve_failure")
            self.assertFalse((out3 / "resume_packet").exists())

            expected_G = (
                float(simsoptpp.MU0)
                * device.tf_coil_count
                * device.tf_current_default_a
            )
            solved = handoff.PacketSurface(
                boozer_surface=boozer,
                iota=0.1,
                G=expected_G,
                success=True,
                reason=None,
            )
            out4 = root / "invalid"
            with self._reuse_base_problem(), mock.patch.object(
                handoff, "solve_packet_surface", return_value=solved
            ), mock.patch.object(
                handoff,
                "write_resume_packet",
                side_effect=ValueError("packet rejected by validator"),
            ):
                code = run_stage2.main(self._packet_argv(spec, out4, surface_path))
            self.assertEqual(code, 0)
            results4 = json.loads((out4 / "results.json").read_text())
            self.assertFalse(results4["RESUME_PACKET_WRITTEN"])
            self.assertEqual(
                results4["RESUME_PACKET_FAILURE"],
                "packet_validation: packet rejected by validator",
            )
            self.assertFalse((out4 / "resume_packet").exists())
            self.assertTrue(sidecar.is_file())
            self.assertEqual(device.tf_current_hard_limit_a, 1000.0)


class KeepoutWiringTests(SharedProblemsTestCase):
    def _point_cloud_settings(self, root, name, *, point=(0.0, 0.0, 0.0), weight=1000.0):
        corner = math.hypot(0.2, 0.1)
        directory = root / name
        directory.mkdir()
        export = schema.write_synthetic_point_cloud_export(
            directory,
            groups={"mount": np.array([point])},
            recorded_min_distance_m=corner + 0.05,
        )
        return export, _settings(
            self.parser,
            _write_spec(root, f"{name}_spec.json"),
            root / f"{name}_out",
            "--filament-only",
            "--init-only",
            "--hardware-keepout-backend",
            "point_cloud",
            "--hardware-keepout-json",
            str(export),
            "--hardware-keepout-weight",
            str(weight),
        )

    def _sdf_settings(self, root, name):
        directory = root / name
        directory.mkdir()
        manifest = schema.write_synthetic_sdf_export(
            directory,
            groups={
                "mount": schema.SyntheticSdfShape(
                    kind="sphere",
                    center_m=(0.0, 0.0, 0.0),
                    size_m=(0.1, 0.1, 0.1),
                )
            },
            safety_margin_m=0.05,
            error_budget_m=0.01,
        )
        return manifest, _settings(
            self.parser,
            _write_spec(root, f"{name}_spec.json"),
            root / f"{name}_out",
            "--filament-only",
            "--init-only",
            "--hardware-keepout-backend",
            "sdf",
            "--hardware-keepout-sdf-manifest",
            str(manifest),
        )

    def test_point_cloud_and_sdf_keepout_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label, builder in (
                ("point_cloud", self._point_cloud_settings),
                ("sdf", self._sdf_settings),
            ):
                with self.subTest(backend=label):
                    export, settings = builder(root, label)
                    problem = stage2_objectives.Stage2Problem(settings)
                    self.assertIn("hardware_keepout", problem.alm_row_names())
                    self.assertIn(
                        "hardware_keepout", constraint_table.STAGE_ROWS["stage2"]
                    )
                    self.assertEqual(
                        problem.alm_row_names(),
                        constraint_table.STAGE_ROWS["stage2"],
                    )
                    raw = problem.evaluate_alm_raw(problem.x)
                    self.assertFalse(raw.rejected)
                    index = raw.row_names.index("hardware_keepout")
                    term = problem.hardware_term
                    self.assertIsNotNone(term)
                    row = term.alm_row()
                    self.assertEqual(raw.values[index], 0.0)
                    np.testing.assert_array_equal(raw.grads[index], 0.0)
                    self.assertLess(raw.hard_values[index], 0.0)
                    self.assertEqual(float(raw.hard_values[index]), float(row[2]))
                    self.assertEqual(float(raw.dual_update_values[index]), float(row[3]))
                    self.assertEqual(
                        raw.thresholds["hardware_keepout"],
                        float(problem.thresholds["hardware_keepout"]),
                    )
                    self.assertTrue(Path(export).is_file())

    def test_alm_keepout_hinge_ignores_soft_weight_and_retains_signed_clearance(self):
        """A penetrating point drives the hinge even with the soft penalty disabled."""
        point = self.base_problem.banana_curve.gamma()[0] + [0.03, -0.04, 0.01]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for weight in (0.0, 7.0):
                with self.subTest(weight=weight):
                    _, settings = self._point_cloud_settings(
                        root, f"active_{weight}", point=point, weight=weight
                    )
                    problem = stage2_objectives.Stage2Problem(settings)
                    x = problem.x.copy()
                    raw = problem.evaluate_alm_raw(x)
                    i = raw.row_names.index("hardware_keepout")
                    hinge = problem.hardware_term.J()
                    self.assertGreater(hinge, 0.0)
                    self.assertEqual(raw.values[i], hinge)
                    self.assertEqual(problem.term_values()["hardware_keepout"], weight * hinge)
                    self.assertGreater(raw.hard_values[i], 0.0)
                    self.assertEqual(raw.dual_update_values[i], raw.hard_values[i])
                    projected = problem.hardware_term.dJ(partials=True)(problem.biot_savart)
                    np.testing.assert_allclose(raw.grads[i], projected, rtol=1e-12, atol=1e-12)
                    norm = np.linalg.norm(raw.grads[i])
                    self.assertGreater(norm, 0.0)
                    step = 1e-6 * raw.grads[i] / norm
                    problem.set_x(x + step)
                    plus = problem.hardware_term.J()
                    problem.set_x(x - step)
                    minus = problem.hardware_term.J()
                    np.testing.assert_allclose((plus - minus) / 2e-6, norm, rtol=1e-6)

    def test_final_keepout_breach_survives_zero_hinge(self):
        """Isolate a hardware breach missed by the surrogate at final evaluation."""
        point = self.base_problem.banana_curve.gamma()[0] + [0.03, -0.04, 0.01]
        with tempfile.TemporaryDirectory() as directory:
            _, settings = self._point_cloud_settings(Path(directory), "miss", point=point)
            problem = stage2_objectives.Stage2Problem(settings)
            i = problem.alm_row_names().index("hardware_keepout")
            with mock.patch.object(problem.hardware_term, "J", return_value=0.0), mock.patch.object(
                problem._fold_objective, "max_abs_geodesic_curvature", return_value=0.0
            ):
                evaluation = problem._final_evaluation()
                values, grads, hard, dual = evaluation.rows
                self.assertEqual(values[i], 0.0)
                np.testing.assert_array_equal(grads[i], 0.0)
                self.assertGreater(hard[i], 0.0)
                self.assertEqual(dual[i], hard[i])
                hard[np.arange(len(hard)) != i] = -1.0
                self.assertFalse(problem._final_metrics(evaluation)["hardware_constraints_ok"])
                hard[i] = -1.0
                self.assertTrue(problem._final_metrics(evaluation)["hardware_constraints_ok"])

    def test_keepout_backends_write_results_and_packet(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            surface_path, _sidecar, boozer = _write_plasma_surface(root)
            device = constraint_table.load_device_spec(
                _write_spec(root, "wired_device_spec.json")
            )
            expected_G = (
                float(simsoptpp.MU0)
                * device.tf_coil_count
                * device.tf_current_default_a
            )
            solved = handoff.PacketSurface(
                boozer_surface=boozer,
                iota=0.1,
                G=expected_G,
                success=True,
                reason=None,
            )
            for label, builder in (
                ("point_cloud", self._point_cloud_settings),
                ("sdf", self._sdf_settings),
            ):
                with self.subTest(backend=label):
                    export, _base_settings = builder(root, f"wired_{label}")
                    out = root / f"wired_{label}_out"
                    if label == "point_cloud":
                        extra = [
                            "--hardware-keepout-backend",
                            "point_cloud",
                            "--hardware-keepout-json",
                            str(export),
                        ]
                    else:
                        extra = [
                            "--hardware-keepout-backend",
                            "sdf",
                            "--hardware-keepout-sdf-manifest",
                            str(export),
                        ]
                    argv = _base_argv(
                        _write_spec(root, f"wired_{label}_run.json"),
                        out,
                        "--filament-only",
                        "--init-only",
                        "--stage2-plasma-surface-path",
                        str(surface_path),
                        *extra,
                    )
                    with mock.patch.object(
                        handoff, "solve_packet_surface", return_value=solved
                    ):
                        code = run_stage2.main(argv)
                    self.assertEqual(code, 0)
                    results = json.loads((out / "results.json").read_text())
                    self.assertEqual(results["HARDWARE_KEEPOUT_BACKEND"], label)
                    self.assertTrue(results["RESUME_PACKET_WRITTEN"])
                    self.assertIsNone(results["RESUME_PACKET_FAILURE"])
                    self.assertTrue((out / "resume_packet" / "biot_savart_opt.json").is_file())
                    for key in results:
                        if "MIN_CLEARANCE" in key and "PROXY" not in key:
                            self.fail(f"clearance key without PROXY: {key}")
                    _assert_no_absolute_path(self, results)

    def test_stage2_seed_rejects_tf_current_above_device_limit(self):
        """Finding 2: --stage2-bs-path rejects imported TF coils above tf_current_hard_limit_a."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seed_dir = root / "seed"
            seed_spec = _write_spec(root, "seed_spec.json")
            self.assertEqual(
                run_stage2.main(
                    _base_argv(seed_spec, seed_dir, "--filament-only", "--init-only")
                ),
                0,
            )
            seed_bs = seed_dir / "biot_savart_opt.json"
            strict_spec = _write_spec(
                root,
                "strict_spec.json",
                tf_current_hard_limit_a=900.0,
                tf_current_default_a=-900.0,
            )
            with self.assertRaisesRegex(ValueError, "hard limit"):
                run_stage2.main(
                    _base_argv(
                        strict_spec,
                        root / "strict_out",
                        "--stage2-bs-path",
                        str(seed_bs),
                        "--filament-only",
                        "--init-only",
                    )
                )

    def test_stage2_penalty_warm_start_preserves_opposite_sign_banana_current(self):
        """Finding 4: penalty warm start keeps loaded negative current under positive default."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "warm_spec.json")
            for mode_flag in ("--filament-only", "--finite-build"):
                with self.subTest(mode_flag=mode_flag):
                    seed_dir = root / f"seed_{mode_flag.strip('-')}"
                    self.assertEqual(
                        run_stage2.main(
                            _base_argv(
                                spec,
                                seed_dir,
                                mode_flag,
                                "--init-only",
                                "--banana-init-current-A",
                                "-700.0",
                            )
                        ),
                        0,
                    )
                    seed_bs = seed_dir / "biot_savart_opt.json"
                    out_dir = root / f"warm_{mode_flag.strip('-')}"
                    observed_currents: list[float] = []
                    original_eval = stage2_objectives.Stage2Problem.value_and_grad

                    def spy_eval(problem_self, x):
                        val, grad = original_eval(problem_self, x)
                        observed_currents.append(
                            float(problem_self._banana_current_optimizable.get_value())
                        )
                        return val, grad

                    with mock.patch.object(
                        stage2_objectives.Stage2Problem,
                        "value_and_grad",
                        autospec=True,
                        side_effect=spy_eval,
                    ):
                        code = run_stage2.main(
                            _base_argv(
                                spec,
                                out_dir,
                                mode_flag,
                                "--stage2-bs-path",
                                str(seed_bs),
                                "--maxiter",
                                "1",
                            )
                        )
                    self.assertEqual(code, 0)
                    self.assertTrue(observed_currents)
                    self.assertAlmostEqual(observed_currents[0], -700.0, places=6)
                    res_data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
                    self.assertLess(float(res_data["BANANA_CURRENT_A"]), -600.0)

    def test_stage2_seed_rejects_tf_current_disagreement_with_cli_or_metadata(self):
        """R8 Major F2: --stage2-bs-path rejects TF current disagreeing with --tf-current-A or seed results."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seed_dir = root / "seed"
            spec = _write_spec(root, "tf_agree_spec.json")
            self.assertEqual(
                run_stage2.main(
                    _base_argv(spec, seed_dir, "--filament-only", "--init-only")
                ),
                0,
            )
            seed_bs = seed_dir / "biot_savart_opt.json"
            # Seed carries -1000 A TF current; requesting +1000 A via CLI must fail.
            with self.assertRaisesRegex(ValueError, "--tf-current-A"):
                run_stage2.main(
                    _base_argv(
                        spec,
                        root / "bad_cli",
                        "--stage2-bs-path",
                        str(seed_bs),
                        "--tf-current-A",
                        "1000.0",
                        "--filament-only",
                        "--init-only",
                    )
                )
            # Tampering sibling results.json TF_CURRENT_A while keeping CLI at -1000 A must fail.
            res_path = seed_dir / "results.json"
            data = json.loads(res_path.read_text(encoding="utf-8"))
            data["TF_CURRENT_A"] = 1000.0
            res_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seed results TF_CURRENT_A"):
                run_stage2.main(
                    _base_argv(
                        spec,
                        root / "bad_meta",
                        "--stage2-bs-path",
                        str(seed_bs),
                        "--filament-only",
                        "--init-only",
                    )
                )

    def test_inherited_winding_bounds_contract_penalty_alm_explicit_and_reload(self):
        """Inherited free size modes follow DeviceSpec, avoid projecting valid seeds, and reload cleanly."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(
                root,
                "inherited_spec.json",
                winding_surface_major_radius_m=2.8,
                winding_surface_major_radius_min_m=2.6,
                winding_surface_major_radius_max_m=3.0,
                winding_minor_radius_m=0.8,
                winding_minor_radius_min_m=0.5,
                winding_minor_radius_max_m=1.5,
            )
            device = constraint_table.load_device_spec(spec)
            surface_path, _sidecar, boozer = _write_plasma_surface(root)

            # Build a seed with mpol=1, ntor=1 (all 9 winding DOFs free), then inject
            # stale seed-excluding rc(0,0) bounds [2.75, 3.30] around a DeviceSpec-valid
            # seed rc(0,0)=2.60 and tighter valid bounds [0.80, 1.50] on rc(1,0)/zs(1,0).
            seed_problem, _ = _problem(
                self.parser,
                spec,
                root / "seed_build",
                "--filament-only",
                "--init-only",
                "--winding-surface-free-mpol",
                "1",
                "--winding-surface-free-ntor",
                "1",
                "--winding-surface-free-r0",
                "--winding-surface-free-minor",
            )
            surf = seed_problem.winding_surface
            surf.set_rc(0, 0, 2.6)
            surf.set_lower_bound("rc(0,0)", 2.75)
            surf.set_upper_bound("rc(0,0)", 3.30)
            surf.set_lower_bound("rc(1,0)", 0.80)
            surf.set_upper_bound("rc(1,0)", 1.50)
            surf.set_lower_bound("zs(1,0)", 0.80)
            surf.set_upper_bound("zs(1,0)", 1.50)
            seed_bs = root / "stale_seed.json"
            seed_problem.biot_savart.save(str(seed_bs))
            expected_free_count = len(surf.local_full_dof_names)
            self.assertEqual(expected_free_count, 9)

            expected_G = float(simsoptpp.MU0) * sum(
                float(coil.current.get_value()) for coil in seed_problem._tf_coils
            )
            solved = handoff.PacketSurface(
                boozer_surface=boozer, iota=0.1, G=expected_G, success=True, reason=None
            )

            cases = [
                ("inherited_penalty", ["--constraint-method", "penalty"], expected_free_count, True),
                (
                    "explicit_penalty",
                    [
                        "--constraint-method",
                        "penalty",
                        "--winding-surface-free-r0",
                        "--winding-surface-free-minor",
                    ],
                    3,
                    False,
                ),
            ]
            if alm_adapter.alm_available():
                cases.append(
                    (
                        "inherited_alm",
                        [
                            "--constraint-method",
                            "alm",
                            "--alm-max-outer-iters",
                            "1",
                            "--alm-max-inner-attempts",
                            "1",
                            "--alm-max-subproblem-continuations",
                            "0",
                        ],
                        expected_free_count,
                        True,
                    )
                )

            for label, extra, want_free_count, want_superseded in cases:
                with self.subTest(case=label):
                    out = root / label
                    observed_r0: list[float] = []
                    orig_vg = stage2_objectives.Stage2Problem.value_and_grad
                    orig_alm = stage2_objectives.Stage2Problem.evaluate_alm_raw

                    def spy_vg(problem_self, x, _orig=orig_vg, _obs=observed_r0):
                        res_vg = _orig(problem_self, x)
                        _obs.append(float(problem_self._winding_surface.get_rc(0, 0)))
                        return res_vg

                    def spy_alm(problem_self, x, _orig=orig_alm, _obs=observed_r0):
                        res_alm = _orig(problem_self, x)
                        _obs.append(float(problem_self._winding_surface.get_rc(0, 0)))
                        return res_alm

                    argv = _base_argv(
                        spec,
                        out,
                        "--filament-only",
                        "--stage2-bs-path",
                        str(seed_bs),
                        "--stage2-plasma-surface-path",
                        str(surface_path),
                        "--maxiter",
                        "1",
                        *extra,
                    )
                    with (
                        mock.patch.object(handoff, "solve_packet_surface", return_value=solved),
                        mock.patch.object(
                            stage2_objectives.Stage2Problem,
                            "value_and_grad",
                            autospec=True,
                            side_effect=spy_vg,
                        ),
                        mock.patch.object(
                            stage2_objectives.Stage2Problem,
                            "evaluate_alm_raw",
                            autospec=True,
                            side_effect=spy_alm,
                        ),
                    ):
                        self.assertEqual(run_stage2.main(argv), 0)

                    self.assertTrue(observed_r0)
                    # Valid 2.6 m seed must NOT be projected to stale 2.75 m.
                    self.assertAlmostEqual(observed_r0[0], 2.6, places=12)
                    for r0_val in observed_r0:
                        self.assertGreaterEqual(r0_val, 2.6)
                        self.assertLessEqual(r0_val, 3.0)

                    payload = json.loads((out / "results.json").read_text(encoding="utf-8"))
                    self.assertEqual(payload["WINDING_SURFACE_FREE_DOF_COUNT"], want_free_count)
                    self.assertTrue(payload["WINDING_SURFACE_FREE_R0"])
                    self.assertTrue(payload["WINDING_SURFACE_FREE_MINOR"])
                    self.assertTrue(payload["WINDING_SURFACE_SHAPE_DOF_ENABLED"])
                    self.assertTrue(payload["RESUME_PACKET_WRITTEN"])
                    if want_superseded:
                        self.assertIn("rc(0,0)", payload["WINDING_SURFACE_SUPERSEDED_BOUNDS"])
                    else:
                        self.assertEqual(payload["WINDING_SURFACE_SUPERSEDED_BOUNDS"], {})

                    exported = simsopt_load(str(out / "biot_savart_opt.json"))
                    self.assertFalse(np.any(np.isnan(exported.lower_bounds)))
                    self.assertFalse(np.any(np.isnan(exported.upper_bounds)))
                    _, exp_banana = stage2_objectives._partition_loaded_coils(
                        exported, out / "biot_savart_opt.json"
                    )
                    exp_surf = stage2_objectives._resolve_master_cws_curve(
                        exp_banana[0].curve
                    ).surf
                    names = list(exp_surf.local_full_dof_names)
                    lo = exp_surf.local_full_lower_bounds
                    hi = exp_surf.local_full_upper_bounds
                    self.assertEqual(
                        (lo[names.index("rc(0,0)")], hi[names.index("rc(0,0)")]),
                        (2.6, 3.0),
                    )
                    if want_superseded:
                        # Tighter valid restriction [0.80, 1.50] must be retained.
                        self.assertEqual(
                            (lo[names.index("rc(1,0)")], hi[names.index("rc(1,0)")]),
                            (0.80, 1.50),
                        )
                        self.assertEqual(
                            (lo[names.index("zs(1,0)")], hi[names.index("zs(1,0)")]),
                            (0.80, 1.50),
                        )

                    # Native single-stage reader must accept the exported resume packet.
                    pkt_dir = out / "resume_packet"
                    pkt = handoff.load_resume_packet(
                        pkt_dir / "biot_savart_opt.json",
                        pkt_dir / "stage2_boozer_surface.json",
                        allow_off_spec=True,
                        device=device,
                    )
                    ss_args = run_single_stage.build_parser().parse_args(
                        [
                            "--resume-bs-path",
                            str(pkt_dir / "biot_savart_opt.json"),
                            "--resume-surface-path",
                            str(pkt_dir / "stage2_boozer_surface.json"),
                            "--equilibrium-path",
                            str(WOUT),
                            "--device-spec",
                            str(spec),
                            "--allow-off-spec",
                            "--winding-surface-free-r0",
                            "--winding-surface-free-minor",
                            "--output-root",
                            str(out / "ss_check"),
                        ]
                    )
                    ss_settings = single_stage_objectives.single_stage_settings_from_args(
                        ss_args, pkt, None, device=device
                    )
                    fake_eval = SimpleNamespace(
                        report=single_stage_objectives.SurfaceSolveReport(
                            True, 1, 1e-12, False, 0, 0, {}
                        )
                    )
                    with (
                        mock.patch.object(
                            single_stage_objectives.SingleStageProblem,
                            "_evaluate",
                            return_value=fake_eval,
                        ),
                        mock.patch.object(
                            single_stage_objectives.SingleStageProblem,
                            "_set_qs_seed_scale",
                            return_value=None,
                        ),
                    ):
                        ss_prob = single_stage_objectives.build_single_stage_problem(
                            pkt, WOUT, ss_settings
                        )
                    self.assertGreater(len(ss_prob.dof_names), 0)

                    # Reloading the exported Stage-2 field must preserve freedoms with zero superseded bounds.
                    reload_out = out / "reload"
                    self.assertEqual(
                        run_stage2.main(
                            _base_argv(
                                spec,
                                reload_out,
                                "--filament-only",
                                "--stage2-bs-path",
                                str(out / "biot_savart_opt.json"),
                                "--init-only",
                            )
                        ),
                        0,
                    )
                    reload_res = json.loads(
                        (reload_out / "results.json").read_text(encoding="utf-8")
                    )
                    self.assertEqual(
                        reload_res["WINDING_SURFACE_FREE_DOF_COUNT"], want_free_count
                    )
                    self.assertEqual(reload_res["WINDING_SURFACE_SUPERSEDED_BOUNDS"], {})

    def test_inherited_winding_bounds_rejects_inconsistent_invalid_and_bad_export(self):
        """Reject inverted/disjoint bounds, out-of-spec free/fixed seeds, and invalid exports."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "reject_spec.json")
            base_prob, _ = _problem(
                self.parser,
                spec,
                root / "base",
                "--filament-only",
                "--init-only",
                "--winding-surface-free-mpol",
                "1",
                "--winding-surface-free-ntor",
                "1",
                "--winding-surface-free-r0",
                "--winding-surface-free-minor",
            )

            def write_mutated(tag, mutate):
                bs_copy = root / f"{tag}_seed.json"
                base_prob.biot_savart.save(str(bs_copy))
                loaded = simsopt_load(str(bs_copy))
                _, ban = stage2_objectives._partition_loaded_coils(loaded, bs_copy)
                surf = stage2_objectives._resolve_master_cws_curve(ban[0].curve).surf
                mutate(surf)
                loaded.save(str(bs_copy))
                return bs_copy

            bad_cases = [
                (
                    "inverted",
                    lambda s: (s.set_lower_bound("rc(0,0)", 2.9), s.set_upper_bound("rc(0,0)", 2.7)),
                    "inconsistent bounds",
                    [],
                ),
                (
                    "disjoint",
                    lambda s: (s.set_lower_bound("rc(0,0)", 3.2), s.set_upper_bound("rc(0,0)", 3.5)),
                    "do not intersect DeviceSpec",
                    [],
                ),
                (
                    "out_of_spec_free",
                    lambda s: s.set_rc(0, 0, 3.15),
                    "outside DeviceSpec bounds",
                    [],
                ),
                (
                    "out_of_spec_explicit",
                    lambda s: s.set_rc(0, 0, 3.15),
                    "outside DeviceSpec bounds",
                    ["--winding-surface-free-r0"],
                ),
                (
                    "invalid_fixed",
                    lambda s: (s.fix("rc(0,0)"), s.set_rc(0, 0, 3.15)),
                    "fixed winding surface DOF.*outside DeviceSpec",
                    [],
                ),
                (
                    "non_size_outside_bounds",
                    lambda s: (
                        s.set("rc(0,1)", 0.05),
                        s.set_lower_bound("rc(0,1)", -0.01),
                        s.set_upper_bound("rc(0,1)", 0.01),
                    ),
                    "outside its stored bounds",
                    [],
                ),
            ]
            for tag, mutate, pattern, extra in bad_cases:
                with self.subTest(case=tag):
                    seed_path = write_mutated(tag, mutate)
                    with self.assertRaisesRegex(ValueError, pattern):
                        run_stage2.main(
                            _base_argv(
                                spec,
                                root / f"out_{tag}",
                                "--filament-only",
                                "--stage2-bs-path",
                                str(seed_path),
                                "--init-only",
                                *extra,
                            )
                        )

            # Revalidation on export must block writing out-of-spec winding geometry.
            export_prob, _ = _problem(
                self.parser,
                spec,
                root / "export_check",
                "--filament-only",
                "--init-only",
                "--winding-surface-free-r0",
            )
            export_prob.winding_surface.set_rc(0, 0, 3.25)
            with self.assertRaisesRegex(ValueError, "exported Stage-2.*outside DeviceSpec"):
                export_prob.validate_export_winding_bounds()

    def test_fresh_out_of_corridor_banana_surf_radius_fails_fast_all_modes(self):
        """Fresh out-of-corridor --banana-surf-radius fails before optimization in all modes."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "corridor_failfast_spec.json")
            device = constraint_table.load_device_spec(spec)
            below = device.winding_minor_radius_min_m - 0.05
            above = device.winding_minor_radius_max_m + 0.05

            modes = [
                ("init_only", ["--init-only"]),
                ("penalty", ["--constraint-method", "penalty", "--maxiter", "1"]),
            ]
            if alm_adapter.alm_available():
                modes.append(
                    (
                        "alm",
                        [
                            "--constraint-method",
                            "alm",
                            "--maxiter",
                            "1",
                            "--alm-max-outer-iters",
                            "1",
                            "--alm-max-inner-attempts",
                            "1",
                            "--alm-max-subproblem-continuations",
                            "0",
                        ],
                    )
                )

            for radius_tag, radius_val in (("below", below), ("above", above)):
                for minor_tag, minor_flags in (
                    ("fixed_minor", []),
                    ("free_minor", ["--winding-surface-free-minor"]),
                ):
                    for mode_tag, mode_flags in modes:
                        with self.subTest(
                            radius=radius_tag, minor=minor_tag, mode=mode_tag
                        ):
                            out = root / f"{radius_tag}_{minor_tag}_{mode_tag}"
                            evals = [0]
                            orig_vg = stage2_objectives.Stage2Problem.value_and_grad
                            orig_alm = stage2_objectives.Stage2Problem.evaluate_alm_raw

                            def spy_vg(problem_self, x, _orig=orig_vg, _cnt=evals):
                                _cnt[0] += 1
                                return _orig(problem_self, x)

                            def spy_alm(problem_self, x, _orig=orig_alm, _cnt=evals):
                                _cnt[0] += 1
                                return _orig(problem_self, x)

                            with (
                                mock.patch.object(
                                    stage2_objectives.Stage2Problem,
                                    "value_and_grad",
                                    autospec=True,
                                    side_effect=spy_vg,
                                ),
                                mock.patch.object(
                                    stage2_objectives.Stage2Problem,
                                    "evaluate_alm_raw",
                                    autospec=True,
                                    side_effect=spy_alm,
                                ),
                            ):
                                with self.assertRaisesRegex(
                                    ValueError,
                                    "--banana-surf-radius.*outside DeviceSpec bounds",
                                ):
                                    run_stage2.main(
                                        _base_argv(
                                            spec,
                                            out,
                                            "--filament-only",
                                            "--banana-surf-radius",
                                            str(radius_val),
                                            *minor_flags,
                                            *mode_flags,
                                        )
                                    )
                            self.assertEqual(evals[0], 0)
                            self.assertFalse(out.exists())
                            self.assertFalse((out / "results.json").exists())
                            self.assertFalse((out / "biot_savart_opt.json").exists())

            # Programmatic Stage2Problem(settings) must also reject out-of-corridor fresh radii
            # in _build_fresh_coils() for both fixed and free size modes.
            for minor_tag, minor_flags in (
                ("fixed_minor", []),
                ("free_minor", ["--winding-surface-free-minor"]),
            ):
                with self.subTest(programmatic=minor_tag):
                    valid_settings = _settings(
                        self.parser,
                        spec,
                        root / f"prog_{minor_tag}",
                        "--filament-only",
                        "--init-only",
                        *minor_flags,
                    )
                    bad_settings = dataclasses.replace(
                        valid_settings, banana_surf_radius=below
                    )
                    with self.assertRaisesRegex(
                        ValueError, "fresh Stage-2 build.*outside DeviceSpec bounds"
                    ):
                        stage2_objectives.Stage2Problem(bad_settings)

            # In-corridor boundary radius still builds and exports cleanly.
            ok_out = root / "in_corridor_boundary"
            self.assertEqual(
                run_stage2.main(
                    _base_argv(
                        spec,
                        ok_out,
                        "--filament-only",
                        "--banana-surf-radius",
                        str(device.winding_minor_radius_min_m),
                        "--winding-surface-free-minor",
                        "--init-only",
                    )
                ),
                0,
            )
            self.assertTrue((ok_out / "results.json").is_file())
            self.assertTrue((ok_out / "biot_savart_opt.json").is_file())

    def test_checked_bound_pair_and_gson_reload_reject_same_sign_infinite_bounds(self):
        """Reject (+inf, +inf) and (-inf, -inf) in _checked_bound_pair, GSON reload, and bounds builders."""
        for pair in ((math.inf, math.inf), (-math.inf, -math.inf)):
            with self.subTest(pair=pair):
                with self.assertRaisesRegex(ValueError, "degenerate infinite bounds"):
                    stage2_objectives._checked_bound_pair(
                        "x", pair[0], pair[1], context="unit"
                    )
        with self.assertRaisesRegex(ValueError, "inconsistent bounds"):
            stage2_objectives._checked_bound_pair(
                "x", math.inf, -math.inf, context="unit"
            )
        for valid_pair in (
            (-math.inf, math.inf),
            (-math.inf, 1.0),
            (0.0, math.inf),
            (0.5, 1.5),
            (0.5, 0.5),
        ):
            self.assertEqual(
                stage2_objectives._checked_bound_pair(
                    "x", valid_pair[0], valid_pair[1], context="unit"
                ),
                valid_pair,
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "inf_bounds_spec.json")
            base_prob, _ = _problem(
                self.parser,
                spec,
                root / "seed_src",
                "--filament-only",
                "--init-only",
                "--winding-surface-free-mpol",
                "1",
                "--winding-surface-free-ntor",
                "1",
            )
            curve_dof = base_prob.banana_curve.local_full_dof_names[0]
            for target_kind in ("curve", "winding_surface"):
                for bound_val in (math.inf, -math.inf):
                    with self.subTest(target=target_kind, bound=bound_val):
                        seed_path = root / f"bad_{target_kind}_{bound_val}.json"
                        base_prob.biot_savart.save(str(seed_path))
                        loaded = simsopt_load(str(seed_path))
                        _, ban = stage2_objectives._partition_loaded_coils(
                            loaded, seed_path
                        )
                        master = stage2_objectives._resolve_master_cws_curve(
                            ban[0].curve
                        )
                        if target_kind == "curve":
                            master.set_lower_bound(curve_dof, bound_val)
                            master.set_upper_bound(curve_dof, bound_val)
                        else:
                            master.surf.set_lower_bound("rc(0,1)", bound_val)
                            master.surf.set_upper_bound("rc(0,1)", bound_val)
                        run_stage2._save_optimizable_atomic(loaded, seed_path)

                        for mode_flags in (
                            ["--init-only"],
                            ["--constraint-method", "penalty", "--maxiter", "1"],
                        ):
                            with self.assertRaisesRegex(
                                ValueError, "degenerate infinite bounds"
                            ):
                                run_stage2.main(
                                    _base_argv(
                                        spec,
                                        root / f"out_{target_kind}_{bound_val}_{mode_flags[0]}",
                                        "--filament-only",
                                        "--stage2-bs-path",
                                        str(seed_path),
                                        *mode_flags,
                                    )
                                )

            # Post-construction mutation must also be rejected by penalty and ALM bound builders.
            mut_prob, _ = _problem(
                self.parser, spec, root / "mut_prob", "--filament-only", "--init-only"
            )
            for bound_val in (math.inf, -math.inf):
                mut_prob.banana_curve.set_lower_bound(curve_dof, bound_val)
                mut_prob.banana_curve.set_upper_bound(curve_dof, bound_val)
                with self.assertRaisesRegex(ValueError, "degenerate infinite bounds"):
                    mut_prob._penalty_bounds()
                with self.assertRaisesRegex(ValueError, "degenerate infinite bounds"):
                    mut_prob._alm_base_bounds()

    def test_winding_surface_superseded_bounds_returns_deep_copy(self):
        """Mutating returned superseded bounds dict/lists cannot alias Stage2Problem state."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "deepcopy_spec.json")
            seed_prob, _ = _problem(
                self.parser,
                spec,
                root / "seed",
                "--filament-only",
                "--init-only",
                "--winding-surface-free-r0",
            )
            seed_prob.winding_surface.set_rc(0, 0, 2.6)
            seed_prob.winding_surface.set_lower_bound("rc(0,0)", 2.75)
            seed_prob.winding_surface.set_upper_bound("rc(0,0)", 3.10)
            seed_path = root / "stale.json"
            run_stage2._save_optimizable_atomic(seed_prob.biot_savart, seed_path)

            reloaded, _ = _problem(
                self.parser,
                spec,
                root / "reload",
                "--filament-only",
                "--stage2-bs-path",
                str(seed_path),
                "--init-only",
            )
            snapshot = reloaded.winding_surface_superseded_bounds
            self.assertEqual(snapshot["rc(0,0)"]["applied_bounds_m"], [2.6, 3.0])
            self.assertEqual(snapshot["rc(0,0)"]["stored_bounds_m"], [2.75, 3.10])

            # Mutate nested lists, nested dict, and outer dict on caller copy.
            snapshot["rc(0,0)"]["applied_bounds_m"].append(999.0)
            snapshot["rc(0,0)"]["stored_bounds_m"][0] = -123.0
            snapshot["rc(0,0)"]["value_m"] = -1.0
            snapshot["injected"] = {"value_m": 0.0}

            fresh_view = reloaded.winding_surface_superseded_bounds
            self.assertNotIn("injected", fresh_view)
            self.assertEqual(fresh_view["rc(0,0)"]["value_m"], 2.6)
            self.assertEqual(fresh_view["rc(0,0)"]["stored_bounds_m"], [2.75, 3.10])
            self.assertEqual(fresh_view["rc(0,0)"]["applied_bounds_m"], [2.6, 3.0])

            for prop_name in (
                "winding_surface_superseded_bounds",
                "actual_winding_surface_free_r0",
                "actual_winding_surface_free_minor",
                "actual_winding_surface_free_mpol",
                "actual_winding_surface_free_ntor",
            ):
                prop = getattr(stage2_objectives.Stage2Problem, prop_name)
                self.assertTrue(bool(prop.__doc__ and prop.__doc__.strip()), prop_name)

    def test_stage2_alm_single_hardware_scan_and_no_unused_smooth(self):
        """Stage-2 ALM raw evaluation runs one per-group clearance scan and zero smooth calls."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "scan_spec.json")
            cloud_path = root / "cloud.json"
            cloud_payload = {
                "schema_version": 1,
                "frame": "machine_metres_zup",
                "units": "m",
                "spacing_m": 0.05,
                "recommended_min_distance_m": math.hypot(0.2, 0.1) + 0.05,
                "provenance": {},
                "groups": [{"label": "panel", "points": [[2.8, 0.0, 0.9]]}],
            }
            cloud_path.write_text(json.dumps(cloud_payload), encoding="utf-8")
            problem, _ = _problem(
                self.parser,
                spec,
                root / "out",
                "--filament-only",
                "--init-only",
                "--hardware-keepout-backend",
                "point_cloud",
                "--hardware-keepout-json",
                str(cloud_path),
            )
            hw = problem._hardware_term
            self.assertIsNotNone(hw)
            orig_scan = keepout._point_cloud_shortest_distances
            calls = [0]

            def counted(*args, **kwargs):
                calls[0] += 1
                return orig_scan(*args, **kwargs)

            with (
                mock.patch.object(
                    keepout, "_point_cloud_shortest_distances", side_effect=counted
                ),
                mock.patch.object(
                    hw,
                    "_smooth_row_value",
                    side_effect=AssertionError("Stage 2 ALM must not compute unused smooth row"),
                ),
            ):
                ev = problem.evaluate_alm_raw(problem.x.copy())
            self.assertEqual(calls[0], 1)
            self.assertIn("hardware_keepout", ev.row_names)
            self.assertIn("hardware_keepout_proxy_min_clearance_by_group_m", ev.diagnostics)

    def test_loaded_seed_rejects_fixed_dof_invalid_bounds_and_oob_free_dofs_fail_fast(self):
        """Loaded Stage-2 seeds reject fixed-DOF NaN/degenerate/inverted bounds and OOB free DOFs before optimizing."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "fixed_bounds_spec.json")

            def _run_and_assert_fail_fast(
                argv, pattern, *, out_dir: Path, label: str
            ):
                evals = [0]
                orig_vg = stage2_objectives.Stage2Problem.value_and_grad
                orig_alm = stage2_objectives.Stage2Problem.evaluate_alm_raw

                def spy_vg(problem_self, x, _orig=orig_vg, _cnt=evals):
                    _cnt[0] += 1
                    return _orig(problem_self, x)

                def spy_alm(problem_self, x, _orig=orig_alm, _cnt=evals):
                    _cnt[0] += 1
                    return _orig(problem_self, x)

                with (
                    mock.patch.object(
                        stage2_objectives.Stage2Problem,
                        "value_and_grad",
                        autospec=True,
                        side_effect=spy_vg,
                    ),
                    mock.patch.object(
                        stage2_objectives.Stage2Problem,
                        "evaluate_alm_raw",
                        autospec=True,
                        side_effect=spy_alm,
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, pattern, msg=label):
                        run_stage2.main(argv)
                self.assertEqual(evals[0], 0, label)
                self.assertFalse((out_dir / "results.json").exists(), label)
                self.assertFalse((out_dir / "biot_savart_opt.json").exists(), label)
                self.assertFalse((out_dir / "resume_packet").exists(), label)

            modes = [
                ("init_only", ["--init-only"]),
                ("penalty", ["--constraint-method", "penalty", "--maxiter", "1"]),
            ]
            if alm_adapter.alm_available():
                modes.append(
                    (
                        "alm",
                        [
                            "--constraint-method",
                            "alm",
                            "--maxiter",
                            "1",
                            "--alm-max-outer-iters",
                            "1",
                            "--alm-max-inner-attempts",
                            "1",
                            "--alm-max-subproblem-continuations",
                            "0",
                        ],
                    )
                )

            # 1. Fixed TF coil DOF with NaN bounds (while all free DOFs have finite bounds).
            prob_tf, _ = _problem(
                self.parser, spec, root / "src_tf", "--filament-only", "--init-only"
            )
            for name in prob_tf.banana_curve.local_full_dof_names:
                val = float(prob_tf.banana_curve.get(name))
                prob_tf.banana_curve.set_lower_bound(name, val - 1.0)
                prob_tf.banana_curve.set_upper_bound(name, val + 1.0)
            leaf_tf = prob_tf._banana_current_optimizable
            while hasattr(leaf_tf, "current_to_scale"):
                leaf_tf = leaf_tf.current_to_scale
            for name in leaf_tf.local_full_dof_names:
                val = float(leaf_tf.get(name))
                leaf_tf.set_lower_bound(name, val - 10.0)
                leaf_tf.set_upper_bound(name, val + 10.0)
            tf_curve = prob_tf._tf_coils[0].curve
            tf_dof = tf_curve.local_full_dof_names[0]
            tf_curve.set_lower_bound(tf_dof, float("nan"))
            tf_curve.set_upper_bound(tf_dof, float("nan"))
            seed_tf_nan = root / "seed_tf_nan.json"
            prob_tf.biot_savart.save(str(seed_tf_nan))

            # 2. Winding-surface mode rc(0,1) with NaN bounds fixed by --winding-surface-free-r0.
            prob_w, _ = _problem(
                self.parser,
                spec,
                root / "src_w",
                "--filament-only",
                "--init-only",
                "--winding-surface-free-mpol",
                "1",
                "--winding-surface-free-ntor",
                "1",
                "--winding-surface-free-r0",
            )
            prob_w.winding_surface.set_lower_bound("rc(0,1)", float("nan"))
            prob_w.winding_surface.set_upper_bound("rc(0,1)", float("nan"))
            seed_w_flag_nan = root / "seed_w_flag_nan.json"
            prob_w.biot_savart.save(str(seed_w_flag_nan))

            # 3. Already-fixed winding-surface mode with NaN, (+inf,+inf), (-inf,-inf), and inverted bounds.
            fixed_w_seeds: list[tuple[str, Path, str]] = []
            for tag, lo_val, hi_val, pat in (
                ("fixed_w_nan", float("nan"), float("nan"), "NaN bounds"),
                ("fixed_w_posinf", math.inf, math.inf, "degenerate infinite bounds"),
                ("fixed_w_neginf", -math.inf, -math.inf, "degenerate infinite bounds"),
                ("fixed_w_inverted", 5.0, 1.0, "inconsistent bounds"),
            ):
                p_cur, _ = _problem(
                    self.parser,
                    spec,
                    root / f"src_{tag}",
                    "--filament-only",
                    "--init-only",
                    "--winding-surface-free-mpol",
                    "1",
                    "--winding-surface-free-ntor",
                    "1",
                )
                p_cur.winding_surface.fix("rc(0,1)")
                p_cur.winding_surface.set_lower_bound("rc(0,1)", lo_val)
                p_cur.winding_surface.set_upper_bound("rc(0,1)", hi_val)
                seed_p = root / f"{tag}.json"
                p_cur.biot_savart.save(str(seed_p))
                fixed_w_seeds.append((tag, seed_p, pat))

            # 4. Fixed DOF with non-finite value (NaN).
            p_nanval, _ = _problem(
                self.parser,
                spec,
                root / "src_nanval",
                "--filament-only",
                "--init-only",
                "--winding-surface-free-mpol",
                "1",
                "--winding-surface-free-ntor",
                "1",
            )
            p_nanval.winding_surface.fix("rc(0,1)")
            p_nanval.winding_surface.set("rc(0,1)", float("nan"))
            seed_fixed_nanval = root / "fixed_nanval.json"
            p_nanval.biot_savart.save(str(seed_fixed_nanval))

            # 5. Finite-build banana current leaf with NaN bounds:
            #    (a) free in seed, pinned on reload via --finitebuild-pin-current (init_only/penalty),
            #    (b) already fixed in seed (init_only/penalty/alm).
            prob_fb, _ = _problem(
                self.parser, spec, root / "src_fb", "--finite-build", "--init-only"
            )
            leaf_fb = prob_fb._banana_current_optimizable
            while hasattr(leaf_fb, "current_to_scale"):
                leaf_fb = leaf_fb.current_to_scale
            curr_dof = leaf_fb.local_full_dof_names[0]
            leaf_fb.set_lower_bound(curr_dof, float("nan"))
            leaf_fb.set_upper_bound(curr_dof, float("nan"))
            seed_fb_pin = root / "seed_fb_pin_nan.json"
            prob_fb.biot_savart.save(str(seed_fb_pin))
            leaf_fb.fix_all()
            seed_fb_prefixed = root / "seed_fb_prefixed_nan.json"
            prob_fb.biot_savart.save(str(seed_fb_prefixed))

            # 6. Free curve DOF outside its stored GSON bounds (must fail across --init-only, --maxiter 0, penalty, alm).
            prob_oob, _ = _problem(
                self.parser, spec, root / "src_oob", "--filament-only", "--init-only"
            )
            dof0 = prob_oob.banana_curve.local_full_dof_names[0]
            val0 = float(prob_oob.banana_curve.get(dof0))
            prob_oob.banana_curve.set_lower_bound(dof0, val0 + 0.1)
            prob_oob.banana_curve.set_upper_bound(dof0, val0 + 0.5)
            seed_oob_curve = root / "seed_oob_curve.json"
            run_stage2._save_optimizable_atomic(prob_oob.biot_savart, seed_oob_curve)

            for mode_name, mode_flags in modes:
                out_tf = root / f"out_tf_{mode_name}"
                with self.subTest(case="fixed_tf_nan", mode=mode_name):
                    _run_and_assert_fail_fast(
                        _base_argv(
                            spec,
                            out_tf,
                            "--filament-only",
                            "--stage2-bs-path",
                            str(seed_tf_nan),
                            *mode_flags,
                        ),
                        "NaN bounds",
                        out_dir=out_tf,
                        label=f"fixed_tf_nan/{mode_name}",
                    )

                out_wf = root / f"out_wf_{mode_name}"
                with self.subTest(case="flag_fixed_winding_nan", mode=mode_name):
                    _run_and_assert_fail_fast(
                        _base_argv(
                            spec,
                            out_wf,
                            "--filament-only",
                            "--stage2-bs-path",
                            str(seed_w_flag_nan),
                            "--winding-surface-free-r0",
                            *mode_flags,
                        ),
                        "NaN bounds",
                        out_dir=out_wf,
                        label=f"flag_fixed_winding_nan/{mode_name}",
                    )

                if mode_name != "alm":
                    out_fb = root / f"out_fb_{mode_name}"
                    with self.subTest(case="fb_pin_current_nan", mode=mode_name):
                        _run_and_assert_fail_fast(
                            _base_argv(
                                spec,
                                out_fb,
                                "--finite-build",
                                "--finitebuild-pin-current",
                                "--stage2-bs-path",
                                str(seed_fb_pin),
                                *mode_flags,
                            ),
                            "NaN bounds",
                            out_dir=out_fb,
                            label=f"fb_pin_current_nan/{mode_name}",
                        )

                out_fb_fixed = root / f"out_fb_prefixed_{mode_name}"
                with self.subTest(case="fb_prefixed_current_nan", mode=mode_name):
                    _run_and_assert_fail_fast(
                        _base_argv(
                            spec,
                            out_fb_fixed,
                            "--finite-build",
                            "--stage2-bs-path",
                            str(seed_fb_prefixed),
                            *mode_flags,
                        ),
                        "NaN bounds",
                        out_dir=out_fb_fixed,
                        label=f"fb_prefixed_current_nan/{mode_name}",
                    )

                for tag, seed_p, pat in fixed_w_seeds:
                    out_fw = root / f"out_{tag}_{mode_name}"
                    with self.subTest(case=tag, mode=mode_name):
                        _run_and_assert_fail_fast(
                            _base_argv(
                                spec,
                                out_fw,
                                "--filament-only",
                                "--stage2-bs-path",
                                str(seed_p),
                                *mode_flags,
                            ),
                            pat,
                            out_dir=out_fw,
                            label=f"{tag}/{mode_name}",
                        )

                out_nv = root / f"out_nanval_{mode_name}"
                with self.subTest(case="fixed_nan_value", mode=mode_name):
                    _run_and_assert_fail_fast(
                        _base_argv(
                            spec,
                            out_nv,
                            "--filament-only",
                            "--stage2-bs-path",
                            str(seed_fixed_nanval),
                            *mode_flags,
                        ),
                        "must be finite",
                        out_dir=out_nv,
                        label=f"fixed_nan_value/{mode_name}",
                    )

            for oob_mode, oob_flags in modes + [
                ("maxiter_0", ["--constraint-method", "penalty", "--maxiter", "0"])
            ]:
                out_oob = root / f"out_oob_{oob_mode}"
                with self.subTest(case="oob_free_curve_dof", mode=oob_mode):
                    _run_and_assert_fail_fast(
                        _base_argv(
                            spec,
                            out_oob,
                            "--filament-only",
                            "--stage2-bs-path",
                            str(seed_oob_curve),
                            *oob_flags,
                        ),
                        "outside its stored bounds",
                        out_dir=out_oob,
                        label=f"oob_free_curve_dof/{oob_mode}",
                    )

    def test_loaded_seed_rejects_non_dof_gson_nan_and_nonfinite_banana_currents_fail_fast(self):
        """Non-DOF GSON NaN attributes and non-finite banana currents fail fast with zero evals and zero outputs."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = _write_spec(root, "non_dof_nan_spec.json")

            def _run_and_assert_fail_fast(
                argv, pattern, *, out_dir: Path, label: str
            ):
                evals = [0]
                orig_vg = stage2_objectives.Stage2Problem.value_and_grad
                orig_alm = stage2_objectives.Stage2Problem.evaluate_alm_raw

                def spy_vg(problem_self, x, _orig=orig_vg, _cnt=evals):
                    _cnt[0] += 1
                    return _orig(problem_self, x)

                def spy_alm(problem_self, x, _orig=orig_alm, _cnt=evals):
                    _cnt[0] += 1
                    return _orig(problem_self, x)

                with (
                    mock.patch.object(
                        stage2_objectives.Stage2Problem,
                        "value_and_grad",
                        autospec=True,
                        side_effect=spy_vg,
                    ),
                    mock.patch.object(
                        stage2_objectives.Stage2Problem,
                        "evaluate_alm_raw",
                        autospec=True,
                        side_effect=spy_alm,
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, pattern, msg=label):
                        run_stage2.main(argv)
                self.assertEqual(evals[0], 0, label)
                self.assertFalse((out_dir / "results.json").exists(), label)
                self.assertFalse((out_dir / "biot_savart_opt.json").exists(), label)
                self.assertFalse((out_dir / "resume_packet").exists(), label)
                self.assertFalse((out_dir / "alm_state.partial.json").exists(), label)

            modes = [
                ("init_only", ["--init-only"]),
                ("penalty", ["--constraint-method", "penalty", "--maxiter", "1"]),
            ]
            if alm_adapter.alm_available():
                modes.append(
                    (
                        "alm",
                        [
                            "--constraint-method",
                            "alm",
                            "--maxiter",
                            "1",
                            "--alm-max-outer-iters",
                            "1",
                            "--alm-max-inner-attempts",
                            "1",
                            "--alm-max-subproblem-continuations",
                            "0",
                        ],
                    )
                )

            # 1. SurfaceRZFourier.quadpoints_phi NaN (non-DOF attribute untouched during optimization).
            p_surf, _ = _problem(
                self.parser, spec, root / "src_surf", "--filament-only", "--init-only"
            )
            p_surf.winding_surface.quadpoints_phi[0] = float("nan")
            seed_surf_qp = root / "seed_surf_qp_nan.json"
            p_surf.biot_savart.save(str(seed_surf_qp))

            # 2. Independent ZeroRotation.quadpoints NaN on finite-build pack.
            p_zr, _ = _problem(
                self.parser, spec, root / "src_zr", "--filament-only", "--init-only"
            )
            master_zr = p_zr.banana_curve
            bad_qp = np.array(master_zr.quadpoints, dtype=float, copy=True)
            bad_qp[0] = float("nan")
            fc_zr = FramedCurveCentroid(master_zr, ZeroRotation(bad_qp))
            fils_zr = [
                CurveFilament(fc_zr, dn, db)
                for dn in (-0.005, 0.005)
                for db in (-0.005, 0.005)
            ]
            net_zr = ScaledCurrent(Current(1), 500.0)
            fil_c_zr = ScaledCurrent(net_zr, 0.25)
            bcoils_zr = coils_via_symmetries(
                fils_zr,
                [fil_c_zr] * len(fils_zr),
                int(master_zr.surf.nfp),
                bool(master_zr.surf.stellsym),
            )
            seed_zrot_qp = root / "seed_zrot_qp_nan.json"
            BiotSavart(list(p_zr._tf_coils) + list(bcoils_zr)).save(str(seed_zrot_qp))

            # 3. RegularizedCoil.regularization NaN.
            p_reg, _ = _problem(
                self.parser, spec, root / "src_reg", "--filament-only", "--init-only"
            )
            reg_tf = [
                RegularizedCoil(c.curve, c.current, float("nan"))
                for c in p_reg._tf_coils
            ]
            seed_reg = root / "seed_reg_nan.json"
            BiotSavart(reg_tf + list(p_reg._banana_coils)).save(str(seed_reg))

            # 4. banana_coils[1].current ScaledCurrent.scale NaN and +inf.
            p_ban1_nan, _ = _problem(
                self.parser, spec, root / "src_b1n", "--filament-only", "--init-only"
            )
            p_ban1_nan._banana_coils[1].current.scale = float("nan")
            seed_ban1_nan = root / "seed_ban1_nan.json"
            p_ban1_nan.biot_savart.save(str(seed_ban1_nan))

            p_ban1_inf, _ = _problem(
                self.parser, spec, root / "src_b1i", "--filament-only", "--init-only"
            )
            p_ban1_inf._banana_coils[1].current.scale = float("inf")
            seed_ban1_inf = root / "seed_ban1_inf.json"
            p_ban1_inf.biot_savart.save(str(seed_ban1_inf))

            # 5. FrameRotation.scale NaN on finite-build pack.
            p_frot, _ = _problem(
                self.parser, spec, root / "src_frot", "--finite-build", "--init-only"
            )
            stage2_objectives._curve_component(
                p_frot._banana_coils[0].curve, CurveFilament
            ).framedcurve.rotation.scale = float("nan")
            seed_frot = root / "seed_frot_nan.json"
            p_frot.biot_savart.save(str(seed_frot))

            # 6. TF CurveXYZFourier.quadpoints NaN & TF RotatedCurve._phi NaN.
            p_tfqp, _ = _problem(
                self.parser, spec, root / "src_tfqp", "--filament-only", "--init-only"
            )
            p_tfqp._tf_coils[0].curve.quadpoints[0] = float("nan")
            seed_tf_qp = root / "seed_tf_qp_nan.json"
            p_tfqp.biot_savart.save(str(seed_tf_qp))

            p_tfrot, _ = _problem(
                self.parser, spec, root / "src_tfrot", "--filament-only", "--init-only"
            )
            tf_rot_coils = [
                Coil(
                    RotatedCurve(p_tfrot._tf_coils[0].curve, float("nan"), False),
                    p_tfrot._tf_coils[0].current,
                ),
                *p_tfrot._tf_coils[1:],
            ]
            seed_tf_rot = root / "seed_tf_rot_nan.json"
            BiotSavart(tf_rot_coils + list(p_tfrot._banana_coils)).save(
                str(seed_tf_rot)
            )

            # 7. CurveFilament.dn NaN on finite-build pack with sibling results.json
            #    (bypasses _loaded_pack_settings inference so validate_optimizable_gson catches it).
            dn_dir = root / "src_dn_dir"
            self.assertEqual(
                run_stage2.main(
                    _base_argv(spec, dn_dir, "--finite-build", "--init-only")
                ),
                0,
            )
            seed_dn = dn_dir / "biot_savart_opt.json"
            loaded_dn = simsopt_load(str(seed_dn))
            _, dn_ban = stage2_objectives._partition_loaded_coils(
                loaded_dn, seed_dn
            )
            stage2_objectives._curve_component(
                dn_ban[0].curve, CurveFilament
            ).dn = float("nan")
            loaded_dn.save(str(seed_dn))

            # 8. Primary banana_coils[0] ScaledCurrent.scale NaN/+inf for both --filament-only
            #    and --finite-build filament-to-pack promotion (mutation-testing both _real_value guards).
            nonfinite_primary_seeds: list[tuple[str, Path]] = []
            for tag, bad_scale in (("nan", float("nan")), ("inf", float("inf"))):
                p_prim, _ = _problem(
                    self.parser,
                    spec,
                    root / f"src_prim_{tag}",
                    "--filament-only",
                    "--init-only",
                )
                p_prim._banana_coils[0].current.scale = bad_scale
                seed_prim = root / f"seed_prim_{tag}.json"
                p_prim.biot_savart.save(str(seed_prim))
                nonfinite_primary_seeds.append((tag, seed_prim))

            cases = [
                ("surf_quadpoints_phi_nan", seed_surf_qp, ["--filament-only"], "GSON payload must not contain NaN"),
                ("zerorotation_quadpoints_nan", seed_zrot_qp, ["--finite-build"], "GSON payload must not contain NaN"),
                ("regularized_coil_nan", seed_reg, ["--filament-only"], "GSON payload must not contain NaN"),
                ("banana_coil1_scale_nan", seed_ban1_nan, ["--filament-only"], "loaded Stage-2 banana coil current must be finite"),
                ("banana_coil1_scale_inf", seed_ban1_inf, ["--filament-only"], "loaded Stage-2 banana coil current must be finite"),
                ("frame_rotation_scale_nan", seed_frot, ["--finite-build"], "GSON payload must not contain NaN"),
                ("tf_quadpoints_nan", seed_tf_qp, ["--filament-only"], "GSON payload must not contain NaN"),
                ("tf_rotated_phi_nan", seed_tf_rot, ["--filament-only"], "GSON payload must not contain NaN"),
                ("curve_filament_dn_nan", seed_dn, ["--finite-build"], "GSON payload must not contain NaN"),
            ]
            for tag, seed_prim in nonfinite_primary_seeds:
                cases.append(
                    (
                        f"primary_banana_scale_{tag}_filament",
                        seed_prim,
                        ["--filament-only"],
                        "loaded Stage-2 banana current must be finite",
                    )
                )
                cases.append(
                    (
                        f"primary_banana_scale_{tag}_promote_fb",
                        seed_prim,
                        ["--finite-build"],
                        "loaded Stage-2 banana current must be finite",
                    )
                )

            for case_name, seed_path, geom_flags, pattern in cases:
                for mode_name, mode_flags in modes:
                    out_dir = root / f"out_{case_name}_{mode_name}"
                    with self.subTest(case=case_name, mode=mode_name):
                        _run_and_assert_fail_fast(
                            _base_argv(
                                spec,
                                out_dir,
                                *geom_flags,
                                "--stage2-bs-path",
                                str(seed_path),
                                *mode_flags,
                            ),
                            pattern,
                            out_dir=out_dir,
                            label=f"{case_name}/{mode_name}",
                        )


if __name__ == "__main__":
    unittest.main()
